#!/usr/bin/env python3
"""
r2_03_urine_kdigo_and_echo_lvef.py
Route 2 Step 4:
  4A. Full KDIGO (SCr + Urine Output Stage 2-3) Sensitivity Outcome (MIMIC-IV, strictly post-T0, ICU-bounded):
      - Streams patientweight (kg) from read-only <MIMIC_IV_CREDENTIALED_ROOT>/icu/inputevents.csv.gz (99%+ ICU coverage)
      - Computes ICU-bounded post-T0 7-day KDIGO Stage 2 (<0.5 mL/kg/h x 12h) & Stage 3 (<0.3 mL/kg/h x 24h or 12h anuria)
        from cached mimic_5617_urine_output_events.parquet (negating GU irrigant in itemid=227488 per MIT mimic-code)
      - Evaluates BOTH locked V10.4 model transfer AND end-to-end retrained Stage 1/2/3/64-PC models on the
        sensitivity composite (strictly labeled sensitivity outcome; never replaces locked SCr primary!)
  4B. Pre-T0 MIMIC-IV-ECHO LVEF Mechanistic Attenuation & Indication-Bias Audit:
      - Properly collapses (lvef, lvef_upper) pairs to exam midpoints, excluding stress exams
      - Audits selection/indication bias (ECHO-available vs ECHO-missing patients)
      - Tests High vs Low 8-PC LVEF profile & progressive Firth attenuation ladder in OOT normotensive ECHO subset
        (alone, jointly with 12-lead machine ECG rhythm/conduction, and restricted to preserved LVEF >= 50%)
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

STUDY43 = Path(os.environ.get("STUDY43_WORKSPACE_ROOT") or Path(__file__).resolve().parent.parent.parent.parent)
ADDON = STUDY43 / "Study43_Local_Recompute_Data_Addon"
R1_DIR = STUDY43 / "route1_v11_experiments_20261209"
R1_CACHE = R1_DIR / "cache"
V10_SCRIPTS = STUDY43 / "Study43_V10_CMPB_Submission_20261206" / "06_CODE_AND_WINDOWS_SCRIPTS" / "scripts_v10"
V10_PREDS = STUDY43 / "Study43_V10_CMPB_Submission_20261206" / "05_LOCKED_TABLES_AND_RESULTS" / "v10_predictions_local"
OUT = STUDY43 / "route2_v11_sprint_20261209"
# OUT created on demand when executed as __main__

INPUTEVENTS_GZ = Path(os.environ.get("MIMIC_INPUTEVENTS_GZ", "mimic-iv-3.1/icu/inputevents.csv.gz"))

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(R1_DIR))
sys.path.insert(0, str(V10_SCRIPTS))
from r1_01_equal_budget_dim_tuning import (  # noqa: E402
    LR_GRID,
    XGB_GRID,
    calc_metrics,
    clip_prob,
    make_xgb,
    paired_boot_contrasts,
    platt_calibrate,
    prep_tabular,
    safe_logit,
)
from r1_02_supervised_proj_and_pure8pc import fit_offset_late_fusion  # noqa: E402
from r1_03_machine_ecg_benchmark_and_mech import run_firth_block  # noqa: E402


def load_or_extract_weights(df_m: pd.DataFrame) -> pd.DataFrame:
    cache_p = OUT / "mimic_5617_patientweight.parquet"
    if cache_p.exists():
        return pd.read_parquet(cache_p)

    stay_set = set(df_m["stay_id"].astype("int64").tolist())
    wt_rows = []
    for chunk in pd.read_csv(
        INPUTEVENTS_GZ,
        usecols=["stay_id", "starttime", "patientweight"],
        chunksize=400000,
        low_memory=False,
    ):
        sub = chunk[chunk["stay_id"].isin(stay_set) & chunk["patientweight"].notna()].copy()
        if len(sub):
            sub["patientweight"] = pd.to_numeric(sub["patientweight"], errors="coerce")
            sub = sub[sub["patientweight"].between(30.0, 250.0)]
            if len(sub):
                wt_rows.append(sub.sort_values(["stay_id", "starttime"]).drop_duplicates("stay_id", keep="first"))
    if wt_rows:
        df_w = pd.concat(wt_rows, ignore_index=True).sort_values(["stay_id", "starttime"]).drop_duplicates("stay_id", keep="first")
        df_w = df_w[["stay_id", "patientweight"]].rename(columns={"patientweight": "weight_kg"})
    else:
        df_w = pd.DataFrame(columns=["stay_id", "weight_kg"])
    df_w.to_parquet(cache_p, index=False)
    return df_w


def compute_kdigo_uo_flags(df_m: pd.DataFrame, df_uo: pd.DataFrame, df_w: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    ICU-bounded KDIGO 2012 Urine Output Stage 2-3 AKI flags (strictly within [intime, min(outtime, t0+7d)]):
      - Negates GU Irrigant Volume In (itemid == 227488) per official MIT mimic-code urine_output.sql
      - Allocates each charted UO interval (t_{j-1}, t_j] (capped at <= 16h monitoring gap) uniformly into
        hourly ICU bins so missing documentation after ICU discharge is NEVER misclassified as anuria.
      - Computes BOTH:
          (a) Standard MIT mimic-code sliding cumulative rate: 12h mean < 0.5 mL/kg/h (Stage 2) or
              24h mean < 0.3 mL/kg/h or 12h total == 0 mL (Stage 3) over 12/24 actively monitored post-T0 ICU hours
          (b) Strict conservative consecutive-hour criterion: all 12 consecutive monitored hours individually < 0.5 mL/kg/h
      - Also flags pre-T0 oliguria (when t0 - intime >= 12h) to isolate strictly incident post-T0 UO AKI.
    """
    meta = df_m[["stay_id", "intime", "t0", "outtime", "already_aki_stage2_at_t0", "is_baseline_esrd_or_pre_rrt"]].copy()
    meta["intime"] = pd.to_datetime(meta["intime"])
    meta["t0"] = pd.to_datetime(meta["t0"])
    meta["outtime"] = pd.to_datetime(meta["outtime"])
    meta = meta.merge(df_w, on="stay_id", how="left")
    wt_obs_n = int(meta["weight_kg"].notna().sum())
    wt_median = float(meta["weight_kg"].median())
    meta["weight_imputed"] = meta["weight_kg"].isna().astype(int)
    meta["weight_kg_use"] = meta["weight_kg"].fillna(wt_median)

    # Net UO per (stay_id, charttime)
    uo = df_uo.copy()
    uo["charttime"] = pd.to_datetime(uo["charttime"], errors="coerce")
    uo["val_net"] = np.where(uo["itemid"] == 227488, -uo["value"].astype(float), uo["value"].astype(float))
    uo = uo.groupby(["stay_id", "charttime"], as_index=False)["val_net"].sum()
    uo["val_net"] = uo["val_net"].clip(lower=0.0)
    uo = uo.merge(meta[["stay_id", "intime", "t0", "outtime", "weight_kg_use"]], on="stay_id", how="inner")

    # Relative hours from intime, and t0 / end relative to intime
    uo["h_rel"] = (uo["charttime"] - uo["intime"]).dt.total_seconds() / 3600.0
    uo["t0_rel"] = (uo["t0"] - uo["intime"]).dt.total_seconds() / 3600.0
    uo["end_rel"] = np.minimum(
        (uo["outtime"] - uo["intime"]).dt.total_seconds() / 3600.0,
        uo["t0_rel"] + 168.0,
    )
    uo = uo[(uo["h_rel"] >= -1.0) & (uo["h_rel"] <= uo["end_rel"] + 1.0)].sort_values(["stay_id", "h_rel"])

    res_map: dict[int, tuple[int, int, int, int, int]] = {}
    # (post_st2_cum, post_st3_cum, post_st23_strict_consec, pre_st23_cum, n_post_mon_hrs)
    for sid, grp in uo.groupby("stay_id", sort=False):
        t0_h = float(grp["t0_rel"].iloc[0])
        end_h = float(grp["end_rel"].iloc[0])
        wt = float(grp["weight_kg_use"].iloc[0])
        max_bin = int(math.ceil(max(end_h, t0_h + 1.0)))
        if max_bin <= 0 or max_bin > 2000:
            continue

        rates = np.full(max_bin, np.nan, dtype=np.float64)
        times = grp["h_rel"].to_numpy(dtype=np.float64)
        vals = grp["val_net"].to_numpy(dtype=np.float64)

        prev_t = 0.0
        for ct, v in zip(times, vals):
            if ct <= prev_t:
                # Same or pre-intime tick: fold into bin 0 if >= 0
                if ct >= 0.0 and prev_t == 0.0:
                    rates[0] = (0.0 if np.isnan(rates[0]) else rates[0]) + v
                continue
            dt_h = ct - prev_t
            if dt_h <= 16.0:
                # Actively monitored ICU interval: distribute uniformly per hour across covered bins
                rate_hr = v / dt_h
                b_start = max(0, int(math.floor(prev_t)))
                b_end = min(max_bin, int(math.ceil(ct)))
                for b in range(b_start, b_end):
                    ov = min(ct, float(b + 1)) - max(prev_t, float(b))
                    if ov > 0.0:
                        if np.isnan(rates[b]):
                            rates[b] = rate_hr * ov
                        else:
                            rates[b] += rate_hr * ov
            prev_t = ct

        # Convert to mL/kg/h
        ml_kg_h = rates / wt
        t0_idx = int(math.ceil(max(0.0, t0_h)))
        end_idx = min(max_bin, int(math.floor(end_h)))

        # Pre-T0 check (if >= 12h before T0)
        pre_st23 = 0
        if t0_idx >= 12:
            pre_arr = ml_kg_h[:t0_idx]
            for s in range(0, len(pre_arr) - 11):
                w12 = pre_arr[s:s + 12]
                if not np.isnan(w12).any() and float(np.mean(w12)) < 0.5:
                    pre_st23 = 1
                    break

        post_arr = ml_kg_h[t0_idx:end_idx] if end_idx > t0_idx else np.array([], dtype=np.float64)
        n_mon = int(np.sum(~np.isnan(post_arr)))
        post_st2 = 0
        post_st3 = 0
        post_strict = 0
        if len(post_arr) >= 12:
            for s in range(0, len(post_arr) - 11):
                w12 = post_arr[s:s + 12]
                if not np.isnan(w12).any():
                    m12 = float(np.mean(w12))
                    if m12 < 0.5:
                        post_st2 = 1
                    if m12 <= 1e-6:
                        post_st3 = 1
                    if bool(np.all(w12 < 0.5)):
                        post_strict = 1
        if len(post_arr) >= 24:
            for s in range(0, len(post_arr) - 23):
                w24 = post_arr[s:s + 24]
                if not np.isnan(w24).any() and float(np.mean(w24)) < 0.3:
                    post_st3 = 1
                    break
        res_map[int(sid)] = (post_st2, post_st3, post_strict, pre_st23, n_mon)

    flags = pd.DataFrame(
        [
            {"stay_id": sid, "uo_post_st2": v[0], "uo_post_st3": v[1], "uo_post_strict_consec": v[2], "uo_pre_st23": v[3], "uo_post_mon_hrs": v[4]}
            for sid, v in res_map.items()
        ]
    )
    out = meta[["stay_id", "weight_kg", "weight_imputed", "already_aki_stage2_at_t0", "is_baseline_esrd_or_pre_rrt"]].merge(flags, on="stay_id", how="left")
    for c in ("uo_post_st2", "uo_post_st3", "uo_post_strict_consec", "uo_pre_st23", "uo_post_mon_hrs"):
        out[c] = out[c].fillna(0).astype(int)

    eligible = (out["already_aki_stage2_at_t0"] == 0) & (out["is_baseline_esrd_or_pre_rrt"] == 0) & (out["uo_pre_st23"] == 0)
    out["post_t0_new_uo_stage23_aki"] = (eligible & ((out["uo_post_st2"] == 1) | (out["uo_post_st3"] == 1))).astype(int)
    out["post_t0_new_uo_stage23_strict"] = (eligible & ((out["uo_post_strict_consec"] == 1) | (out["uo_post_st3"] == 1))).astype(int)

    stats = {
        "weight_observed_n": wt_obs_n,
        "weight_observed_pct": round(100.0 * wt_obs_n / len(meta), 2),
        "weight_median_kg": round(wt_median, 2),
        "post_t0_monitored_ge12h_n": int((out["uo_post_mon_hrs"] >= 12).sum()),
        "post_t0_monitored_ge12h_pct": round(100.0 * float((out["uo_post_mon_hrs"] >= 12).mean()), 2),
        "pre_t0_uo_stage23_n": int(out["uo_pre_st23"].sum()),
        "new_post_t0_uo_stage23_standard_n": int(out["post_t0_new_uo_stage23_aki"].sum()),
        "new_post_t0_uo_stage23_strict_consec_n": int(out["post_t0_new_uo_stage23_strict"].sum()),
    }
    return out, stats


def retrain_full_kdigo_pipeline(df_m: pd.DataFrame, E: np.ndarray, y_col: str, m_m1_num: list[str], m_m2_num: list[str]) -> dict[str, Any]:
    """End-to-end zero-leakage 5-fold GroupKFold retrain & Platt calibration on Full-KDIGO sensitivity outcome."""
    tr_m = (df_m["outer_split"] == "train").to_numpy()
    ca_m = (df_m["outer_split"] == "cal").to_numpy()
    te_m = (df_m["outer_split"] == "test").to_numpy()

    df_tr = df_m.loc[tr_m].reset_index(drop=True)
    df_ca = df_m.loc[ca_m].reset_index(drop=True)
    df_te = df_m.loc[te_m].reset_index(drop=True)
    E_tr, E_ca, E_te = E[tr_m], E[ca_m], E[te_m]
    y_tr = df_tr[y_col].to_numpy(dtype=int)
    y_ca = df_ca[y_col].to_numpy(dtype=int)
    y_te = df_te[y_col].to_numpy(dtype=int)
    g_tr = df_tr["subject_id"].astype(str).to_numpy()
    outer_splits = list(GroupKFold(n_splits=5).split(df_tr, y_tr, g_tr))

    def _fit_blend(cols: list[str], k_pca: int = 0, use_reg_xgb: bool = False):
        oof_r = np.zeros(len(y_tr)); ca_l, te_l = [], []
        cfg = XGB_GRID[2] if use_reg_xgb else XGB_GRID[0]
        for tr_i, va_i in outer_splits:
            Xt_tr, Xt_va, Xt_ca, Xt_te = prep_tabular(df_tr.iloc[tr_i], df_tr.iloc[va_i], df_ca, df_te, cols, [])
            if k_pca > 0:
                sc_e = StandardScaler().fit(E_tr[tr_i])
                pca = PCA(n_components=k_pca, random_state=42, svd_solver="full").fit(sc_e.transform(E_tr[tr_i]))
                Z_tr = StandardScaler().fit(pca.transform(sc_e.transform(E_tr[tr_i])))
                Etr = np.clip(Z_tr.transform(pca.transform(sc_e.transform(E_tr[tr_i]))), -8, 8).astype(np.float32)
                Eva = np.clip(Z_tr.transform(pca.transform(sc_e.transform(E_tr[va_i]))), -8, 8).astype(np.float32)
                Eca = np.clip(Z_tr.transform(pca.transform(sc_e.transform(E_ca))), -8, 8).astype(np.float32)
                Ete = np.clip(Z_tr.transform(pca.transform(sc_e.transform(E_te))), -8, 8).astype(np.float32)
                X_tr, X_va, X_ca, X_te = np.hstack([Xt_tr, Etr]), np.hstack([Xt_va, Eva]), np.hstack([Xt_ca, Eca]), np.hstack([Xt_te, Ete])
            else:
                X_tr, X_va, X_ca, X_te = Xt_tr, Xt_va, Xt_ca, Xt_te

            pv, pc, pt = [], [], []
            c_lr = 0.01 if (k_pca > 0 and use_reg_xgb) else 0.25
            for s in (42, 43, 44):
                mx = make_xgb(cfg, s).fit(X_tr, y_tr[tr_i])
                ml = LogisticRegression(C=c_lr, max_iter=1000, random_state=s).fit(np.clip(X_tr, -8, 8), y_tr[tr_i])
                pv.append(0.7 * mx.predict_proba(X_va)[:, 1] + 0.3 * ml.predict_proba(np.clip(X_va, -8, 8))[:, 1])
                pc.append(0.7 * mx.predict_proba(X_ca)[:, 1] + 0.3 * ml.predict_proba(np.clip(X_ca, -8, 8))[:, 1])
                pt.append(0.7 * mx.predict_proba(X_te)[:, 1] + 0.3 * ml.predict_proba(np.clip(X_te, -8, 8))[:, 1])
            oof_r[va_i] = np.mean(pv, axis=0); ca_l.append(np.mean(pc, axis=0)); te_l.append(np.mean(pt, axis=0))
        return platt_calibrate(oof_r, y_tr, np.mean(ca_l, axis=0), np.mean(te_l, axis=0))

    p1_tr, p1_ca, p1_te = _fit_blend(m_m1_num, k_pca=0)
    p2_tr, p2_ca, p2_te = _fit_blend(m_m2_num, k_pca=0)
    _, _, p64_fix_te = _fit_blend(m_m2_num, k_pca=64, use_reg_xgb=False)
    _, _, p64_reg_te = _fit_blend(m_m2_num, k_pca=64, use_reg_xgb=True)

    # Pure 8-PC late fusion retrained on Full-KDIGO outcome
    prior_l = float(safe_logit(np.array([np.mean(y_tr)]))[0])
    oof_sw = np.zeros(len(y_tr)); ca_sw_l, te_sw_l = [], []
    for tr_i, va_i in outer_splits:
        sc_e = StandardScaler().fit(E_tr[tr_i])
        pca = PCA(n_components=8, random_state=42, svd_solver="full").fit(sc_e.transform(E_tr[tr_i]))
        sc_z = StandardScaler().fit(pca.transform(sc_e.transform(E_tr[tr_i])))
        Z_tr = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_tr[tr_i]))), -8, 8)
        Z_va = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_tr[va_i]))), -8, 8)
        Z_ca = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_ca))), -8, 8)
        Z_te = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_te))), -8, 8)
        in_sp = list(GroupKFold(n_splits=4).split(Z_tr, y_tr[tr_i], g_tr[tr_i]))
        bc, bll = 0.01, float("inf")
        for cv in (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0):
            lls = [log_loss(y_tr[tr_i][iva], clip_prob(LogisticRegression(C=cv, max_iter=1000).fit(Z_tr[itr], y_tr[tr_i][itr]).predict_proba(Z_tr[iva])[:, 1])) for itr, iva in in_sp]
            if float(np.mean(lls)) < bll:
                bll, bc = float(np.mean(lls)), cv
        clf = LogisticRegression(C=bc, max_iter=1000).fit(Z_tr, y_tr[tr_i])
        oof_sw[va_i] = safe_logit(clf.predict_proba(Z_va)[:, 1]) - prior_l
        ca_sw_l.append(safe_logit(clf.predict_proba(Z_ca)[:, 1]) - prior_l)
        te_sw_l.append(safe_logit(clf.predict_proba(Z_te)[:, 1]) - prior_l)
    ca_sw, te_sw = np.mean(ca_sw_l, axis=0), np.mean(te_sw_l, axis=0)
    lf8 = fit_offset_late_fusion(p2_tr, oof_sw, y_tr, p2_ca, ca_sw, y_ca, p2_te, te_sw)

    preds = {
        "Stage1_Retrained": p1_te,
        "Stage2_Retrained": p2_te,
        "Stage3_8PC_Offset_Retrained": lf8["p_offset_te"],
        "Stage3_8PC_CalGated_Retrained": lf8["p_gated_te"],
        "Fixed64PC_Concat_Retrained": p64_fix_te,
        "Reg64PC_Concat_Retrained": p64_reg_te,
    }
    metrics = {k: {mk: round(mv, 5) for mk, mv in calc_metrics(y_te, v).items()} for k, v in preds.items()}
    pairs = [
        ("Stage2_vs_Stage1", "Stage2_Retrained", "Stage1_Retrained"),
        ("Stage3_8PC_Offset_vs_Stage2", "Stage3_8PC_Offset_Retrained", "Stage2_Retrained"),
        ("Stage3_8PC_Gated_vs_Stage2", "Stage3_8PC_CalGated_Retrained", "Stage2_Retrained"),
        ("Fixed64PC_vs_Stage2", "Fixed64PC_Concat_Retrained", "Stage2_Retrained"),
        ("Reg64PC_vs_Stage2", "Reg64PC_Concat_Retrained", "Stage2_Retrained"),
    ]
    boots = paired_boot_contrasts(y_te, df_te["subject_id"].astype(str).to_numpy(), preds, pairs, n_boot=2000, seed=42)

    # Normotensive OOT Firth aOR on Full-KDIGO outcome
    mu_w, sd_w = float(np.mean(oof_sw)), max(float(np.std(oof_sw, ddof=1)), 1e-6)
    df_oot = pd.concat([df_ca, df_te], ignore_index=True)
    df_oot["wave_z_kdigo"] = (np.concatenate([ca_sw, te_sw]) - mu_w) / sd_w
    df_oot["stage2_logit_kdigo"] = safe_logit(np.concatenate([p2_ca, p2_te]))
    normo = df_oot[df_oot["twa_map_lt65"].notna() & (df_oot["twa_map_lt65"] <= 0.5) & df_oot["end6h_map_mean"].notna() & (df_oot["end6h_map_mean"] >= 65.0)].reset_index(drop=True)
    firth_normo = run_firth_block(normo, normo[y_col].to_numpy(dtype=float), normo["wave_z_kdigo"].to_numpy(dtype=float), ["stage2_logit_kdigo"])

    return {
        "train_events": int(y_tr.sum()), "train_n": int(len(y_tr)),
        "cal_events": int(y_ca.sum()), "cal_n": int(len(y_ca)),
        "test_events": int(y_te.sum()), "test_n": int(len(y_te)),
        "offset_bw": lf8["offset_bw"],
        "stack_bw": lf8["stack_bw"],
        "cal_gate_gamma": lf8["stack_gamma"],
        "test_metrics": metrics,
        "paired_bootstraps": boots,
        "oot_normotensive_firth_stage2adj": firth_normo,
    }


def build_clean_echo_lvef(df_m: pd.DataFrame) -> pd.DataFrame:
    """Collapse (subject_id, dt) ECHO LVEF rows into single exam-level LVEF (excluding stress exams)."""
    df_ef = pd.read_parquet(OUT / "mimic_echo_lvef_pre_t0_raw.parquet")
    # Strictly exclude stress echocardiogram measurements
    df_ef = df_ef[~df_ef["measurement"].str.contains("stress", case=False, na=False)].copy()
    df_ef = df_ef[df_ef["hrs_before_t0"] >= 0.0].copy()

    # Pivot per (subject_id, dt) to properly average (lvef, lvef_upper) range endpoints!
    exam_rows = []
    for (sid, dt), grp in df_ef.groupby(["subject_id", "dt"], sort=False):
        m_vals = grp.groupby("measurement")["val"].mean().to_dict()
        if "biplane_lvef" in m_vals:
            ef = float(m_vals["biplane_lvef"])
            src = "biplane_lvef"
        elif "lvef_3d" in m_vals:
            ef = float(m_vals["lvef_3d"])
            src = "lvef_3d"
        elif "lvef" in m_vals and "lvef_upper" in m_vals:
            ef = 0.5 * (float(m_vals["lvef"]) + float(m_vals["lvef_upper"]))
            src = "lvef_range_mid"
        elif "lvef" in m_vals:
            ef = float(m_vals["lvef"])
            src = "lvef_single"
        elif "rest_lvef" in m_vals and "rest_lvef_upper" in m_vals:
            ef = 0.5 * (float(m_vals["rest_lvef"]) + float(m_vals["rest_lvef_upper"]))
            src = "rest_lvef_mid"
        elif "rest_lvef" in m_vals:
            ef = float(m_vals["rest_lvef"])
            src = "rest_lvef"
        else:
            continue
        exam_rows.append({
            "subject_id": int(sid),
            "echo_dt": dt,
            "lvef_pct": ef,
            "lvef_src": src,
            "hrs_before_t0": float(grp["hrs_before_t0"].iloc[0]),
            "in_index_admit": int(dt >= grp["admittime"].iloc[0]),
        })
    df_ex = pd.DataFrame(exam_rows).sort_values(["subject_id", "hrs_before_t0"])

    # Primary: closest strictly pre-T0 within 180 days; Sensitivity: within 30 days
    e180 = df_ex[df_ex["hrs_before_t0"] <= 180.0 * 24.0].drop_duplicates("subject_id", keep="first").copy()
    e30 = df_ex[df_ex["hrs_before_t0"] <= 30.0 * 24.0].drop_duplicates("subject_id", keep="first")[["subject_id", "lvef_pct"]].rename(columns={"lvef_pct": "lvef_30d_pct"})

    out = df_m[["subject_id"]].merge(e180, on="subject_id", how="left").merge(e30, on="subject_id", how="left")
    out["has_echo_180d"] = out["lvef_pct"].notna().astype(int)
    out["has_echo_30d"] = out["lvef_30d_pct"].notna().astype(int)
    out["lvef_lt50"] = (out["lvef_pct"] < 50.0).astype(float).where(out["lvef_pct"].notna(), np.nan)
    out["lvef_le40"] = (out["lvef_pct"] <= 40.0).astype(float).where(out["lvef_pct"].notna(), np.nan)
    out.to_parquet(OUT / "mimic_5617_clean_echo_lvef.parquet", index=False)
    return out


def main() -> None:
    t0 = time.time()
    print("\n================ ROUTE 2 STEP 4: URINE KDIGO & ECHO LVEF ================")

    m_m0_num = [
        "age_at_admit", "sex_male", "race_white", "race_black", "race_asian", "race_hispanic",
        "htn", "dm", "ckd", "copd", "pad", "prior_mi", "prior_cabg_pci", "chf", "dyslipidemia", "smoking", "prior_af",
        "proc_CABG", "proc_Valve", "proc_CABG_Valve", "proc_Aortic", "proc_OtherCardiac", "pre_t0_base_cr",
    ]
    m_m1_num = [
        *m_m0_num,
        "hr_mean", "sbp_mean", "dbp_mean", "map_mean", "spo2_mean", "rr_mean", "temp_mean",
        "lactate_mean", "lactate_max", "lactate_last",
        "hemoglobin_min", "hemoglobin_mean", "wbc_max", "wbc_mean", "platelets_min", "platelets_mean",
        "bun_max", "bun_mean", "creatinine_max", "creatinine_mean", "creatinine_last",
        "glucose_max", "ph_min", "bicarb_min", "potassium_min", "potassium_max", "sodium_min", "sodium_max",
    ]
    m_m2_num = [
        *m_m1_num,
        "hr_min", "hr_max", "hr_std", "sbp_min", "sbp_max", "dbp_min", "dbp_max",
        "map_min", "map_max", "map_std", "spo2_min", "rr_max", "temp_min", "temp_max",
        "twa_map_lt65", "hours_map_lt65",
        "end6h_hr_mean", "end6h_map_mean", "end6h_sbp_mean", "end6h_shock_index", "end6h_pulse_pressure",
    ]
    meta_cols = [
        "hadm_id", "subject_id", "stay_id", "outer_split", "admittime", "intime", "t0", "outtime", "ecg_time",
        "post_t0_major_adverse_30d", "post_t0_new_stage2_3_aki", "post_t0_new_rrt_30d", "death_post_t0_30d",
        "already_aki_stage2_at_t0", "is_baseline_esrd_or_pre_rrt",
    ]
    emb_cols = [f"embedding_{i:04d}" for i in range(1024)]
    df_m = pd.read_parquet(ADDON / "mimic" / "mimic_handover_clean_master.parquet", columns=list(dict.fromkeys([*meta_cols, *m_m2_num, *emb_cols])))
    E = df_m[emb_cols].to_numpy(dtype=np.float32)
    df_m = df_m.drop(columns=emb_cols)
    gc.collect()

    df_m["ecg_time_key"] = pd.to_datetime(df_m["ecg_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    df_vp = pd.read_parquet(V10_PREDS / "mimic_v10_primary_predictions.parquet", columns=["hadm_id", "p_M1", "p_M2", "p_M3", "p_M_8pc_ungated", "p_M_naive64", "s_waveform"])
    df_m = df_m.merge(df_vp, on="hadm_id", how="left", validate="one_to_one")
    df_mm = pd.read_parquet(R1_CACHE / "mimic_machine_ecg_matched.parquet")
    df_m = df_m.merge(df_mm, on=["subject_id", "ecg_time_key"], how="left", validate="many_to_one")
    df_m["mm_matched"] = df_m["study_id"].notna().astype(int)

    # =========================================================================
    # PART 4A: FULL KDIGO (SCr + URINE OUTPUT STAGE 2-3) SENSITIVITY
    # =========================================================================
    print("  [4A] Extracting patient weights & computing ICU-bounded KDIGO Stage 2-3 UO AKI...")
    df_w = load_or_extract_weights(df_m)
    df_uo = pd.read_parquet(OUT / "mimic_5617_urine_output_events.parquet")
    uo_flags, uo_stats = compute_kdigo_uo_flags(df_m, df_uo, df_w)
    del df_uo
    gc.collect()

    df_m = df_m.merge(uo_flags[["stay_id", "weight_kg", "weight_imputed", "uo_post_mon_hrs", "uo_pre_st23", "post_t0_new_uo_stage23_aki", "post_t0_new_uo_stage23_strict"]], on="stay_id", how="left")
    df_m["y_full_kdigo_std"] = ((df_m["post_t0_major_adverse_30d"] == 1) | (df_m["post_t0_new_uo_stage23_aki"] == 1)).astype(int)
    df_m["y_full_kdigo_strict"] = ((df_m["post_t0_major_adverse_30d"] == 1) | (df_m["post_t0_new_uo_stage23_strict"] == 1)).astype(int)
    df_m["uo_only_incremental_std"] = ((df_m["post_t0_major_adverse_30d"] == 0) & (df_m["post_t0_new_uo_stage23_aki"] == 1)).astype(int)

    # 1. Locked V10.4 model transfer evaluation on Full-KDIGO sensitivity outcome (zero retraining!)
    te_df = df_m[df_m["outer_split"] == "test"].reset_index(drop=True)
    # Also grab Route 1 Tuned_OptBlend_k64 prediction if cached
    r1_p = R1_DIR / "preds" / "r1_01_preds_mimic_test.parquet"
    locked_preds = {
        "Locked_Stage1": te_df["p_M1"].to_numpy(),
        "Locked_Stage2": te_df["p_M2"].to_numpy(),
        "Locked_Stage3_8PC": te_df["p_M3"].to_numpy(),
        "Locked_Fixed64PC": te_df["p_M_naive64"].to_numpy(),
    }
    if r1_p.exists():
        rp = pd.read_parquet(r1_p)
        if "Tuned_OptBlend__k64" in rp.columns:
            locked_preds["Locked_TunedOptBlend64PC"] = rp["Tuned_OptBlend__k64"].to_numpy()

    transfer_eval = {}
    for y_name, y_col in [("Full_KDIGO_Standard", "y_full_kdigo_std"), ("Full_KDIGO_StrictConsec", "y_full_kdigo_strict")]:
        yv = te_df[y_col].to_numpy(dtype=int)
        m_dict = {k: {mk: round(mv, 5) for mk, mv in calc_metrics(yv, v).items()} for k, v in locked_preds.items()}
        pairs = [
            ("Stage2_vs_Stage1", "Locked_Stage2", "Locked_Stage1"),
            ("Stage3_8PC_vs_Stage2", "Locked_Stage3_8PC", "Locked_Stage2"),
            ("Fixed64PC_vs_Stage2", "Locked_Fixed64PC", "Locked_Stage2"),
        ]
        if "Locked_TunedOptBlend64PC" in locked_preds:
            pairs.append(("TunedOptBlend64PC_vs_Stage2", "Locked_TunedOptBlend64PC", "Locked_Stage2"))
        boots = paired_boot_contrasts(yv, te_df["subject_id"].astype(str).to_numpy(), locked_preds, pairs, n_boot=2000, seed=42)
        transfer_eval[y_name] = {
            "test_events": int(yv.sum()),
            "test_rate_pct": round(100.0 * float(yv.mean()), 2),
            "metrics": m_dict,
            "paired_bootstraps": boots,
        }

    # 2. End-to-End Retrained Pipeline on Full-KDIGO Standard Outcome
    print("  [4A] Running end-to-end 5-fold retrain on Full-KDIGO (SCr+UO) sensitivity outcome...")
    retrained_kdigo = retrain_full_kdigo_pipeline(df_m, E, "y_full_kdigo_std", m_m1_num, m_m2_num)

    # Save UO prevalence summary
    uo_prev = {}
    for sp in ("train", "cal", "test", "ALL"):
        sub = df_m if sp == "ALL" else df_m[df_m["outer_split"] == sp]
        uo_prev[sp] = {
            "n": int(len(sub)),
            "primary_scr_events": int(sub["post_t0_major_adverse_30d"].sum()),
            "primary_scr_pct": round(100.0 * float(sub["post_t0_major_adverse_30d"].mean()), 2),
            "uo_only_incremental_std_n": int(sub["uo_only_incremental_std"].sum()),
            "full_kdigo_std_events": int(sub["y_full_kdigo_std"].sum()),
            "full_kdigo_std_pct": round(100.0 * float(sub["y_full_kdigo_std"].mean()), 2),
            "full_kdigo_strict_events": int(sub["y_full_kdigo_strict"].sum()),
            "full_kdigo_strict_pct": round(100.0 * float(sub["y_full_kdigo_strict"].mean()), 2),
        }
    print("  [4A] Full-KDIGO Prevalence:", json.dumps(uo_prev["ALL"]))
    print("  [4A] Transfer AUROC (Full-KDIGO Std):", {k: v["auroc"] for k, v in transfer_eval["Full_KDIGO_Standard"]["metrics"].items()})
    print("  [4A] Retrained AUROC (Full-KDIGO Std):", {k: v["auroc"] for k, v in retrained_kdigo["test_metrics"].items()})

    # =========================================================================
    # PART 4B: PRE-T0 MIMIC-IV-ECHO LVEF MECHANISTIC ATTENUATION & BIAS AUDIT
    # =========================================================================
    print("\n  [4B] Running Pre-T0 MIMIC-IV-ECHO LVEF mechanistic attenuation & indication-bias audit...")
    df_echo = build_clean_echo_lvef(df_m)
    df_m = df_m.merge(df_echo, on="subject_id", how="left", validate="one_to_one")

    # 4B-1. Selection / Indication Bias Audit (ECHO-180d available vs missing)
    bias_audit = {}
    for scope_name, sub_df in [
        ("Full_Cohort_5617", df_m),
        ("OOT_Normotensive_1186", df_m[df_m["outer_split"].isin(["cal", "test"]) & df_m["twa_map_lt65"].notna() & (df_m["twa_map_lt65"] <= 0.5) & df_m["end6h_map_mean"].notna() & (df_m["end6h_map_mean"] >= 65.0)]),
    ]:
        has_e = sub_df["has_echo_180d"] == 1
        row_b = {
            "n_total": int(len(sub_df)),
            "n_with_echo_180d": int(has_e.sum()),
            "pct_with_echo_180d": round(100.0 * float(has_e.mean()), 2),
        }
        for col, kind in [
            ("age_at_admit", "cont"), ("chf", "bin"), ("proc_Valve", "bin"), ("proc_CABG", "bin"),
            ("p_M2", "cont"), ("post_t0_major_adverse_30d", "bin"), ("s_waveform", "cont"),
        ]:
            v1 = sub_df.loc[has_e, col].dropna().to_numpy(dtype=float)
            v0 = sub_df.loc[~has_e, col].dropna().to_numpy(dtype=float)
            if kind == "bin":
                p1, p0 = float(np.mean(v1)), float(np.mean(v0))
                smd = (p1 - p0) / max(math.sqrt(0.5 * (p1 * (1 - p1) + p0 * (1 - p0))), 1e-6)
                _, pv = fisher_exact([[int(v1.sum()), int(len(v1) - v1.sum())], [int(v0.sum()), int(len(v0) - v0.sum())]])
                row_b[col] = {"with_echo": f"{100*p1:.1f}%", "no_echo": f"{100*p0:.1f}%", "smd": round(smd, 3), "p": round(float(pv), 5)}
            else:
                smd = (float(np.mean(v1)) - float(np.mean(v0))) / max(math.sqrt(0.5 * (np.var(v1, ddof=1) + np.var(v0, ddof=1))), 1e-6)
                _, pv = mannwhitneyu(v1, v0, alternative="two-sided")
                row_b[col] = {"with_echo_med": round(float(np.median(v1)), 4), "no_echo_med": round(float(np.median(v0)), 4), "smd": round(smd, 3), "p": round(float(pv), 5)}
        bias_audit[scope_name] = row_b

    # 4B-2. High vs Low 8-PC LVEF Dissection & Progressive Firth Ladder in OOT Normotensive
    df_tr = df_m[df_m["outer_split"] == "train"]
    wave_q75 = float(np.quantile(df_tr["s_waveform"], 0.75))
    mu_w = float(np.mean(df_tr["s_waveform"]))
    sd_w = max(float(np.std(df_tr["s_waveform"], ddof=1)), 1e-6)

    df_oot = df_m[df_m["outer_split"].isin(["cal", "test"])].copy()
    df_oot["wave_z"] = (df_oot["s_waveform"] - mu_w) / sd_w
    df_oot["wave_hi"] = (df_oot["s_waveform"] >= wave_q75).astype(int)
    df_oot["stage2_logit"] = safe_logit(df_oot["p_M2"].to_numpy())
    normo_echo = df_oot[
        df_oot["twa_map_lt65"].notna() & (df_oot["twa_map_lt65"] <= 0.5) &
        df_oot["end6h_map_mean"].notna() & (df_oot["end6h_map_mean"] >= 65.0) &
        (df_oot["has_echo_180d"] == 1)
    ].reset_index(drop=True)

    hi_m = normo_echo["wave_hi"] == 1
    lvef_hi = normo_echo.loc[hi_m, "lvef_pct"].to_numpy()
    lvef_lo = normo_echo.loc[~hi_m, "lvef_pct"].to_numpy()
    _, p_lvef = mannwhitneyu(lvef_hi, lvef_lo, alternative="two-sided")
    rho_lvef, prho_lvef = spearmanr(normo_echo["wave_z"], normo_echo["lvef_pct"])
    smd_lvef = (float(np.mean(lvef_hi)) - float(np.mean(lvef_lo))) / max(math.sqrt(0.5 * (np.var(lvef_hi, ddof=1) + np.var(lvef_lo, ddof=1))), 1e-6)

    a1_50, n1 = int((lvef_hi < 50.0).sum()), int(len(lvef_hi))
    a0_50, n0 = int((lvef_lo < 50.0).sum()), int(len(lvef_lo))
    _, p_50 = fisher_exact([[a1_50, n1 - a1_50], [a0_50, n0 - a0_50]])
    a1_40 = int((lvef_hi <= 40.0).sum())
    a0_40 = int((lvef_lo <= 40.0).sum())
    _, p_40 = fisher_exact([[a1_40, n1 - a1_40], [a0_40, n0 - a0_40]])

    echo_profile = {
        "n_oot_normo_echo180d": int(len(normo_echo)),
        "events": int(normo_echo["post_t0_major_adverse_30d"].sum()),
        "lvef_cont_high_8pc_med_iqr": f"{np.median(lvef_hi):.1f} ({np.quantile(lvef_hi,0.25):.1f}-{np.quantile(lvef_hi,0.75):.1f})",
        "lvef_cont_low_8pc_med_iqr": f"{np.median(lvef_lo):.1f} ({np.quantile(lvef_lo,0.25):.1f}-{np.quantile(lvef_lo,0.75):.1f})",
        "lvef_smd": round(smd_lvef, 3),
        "lvef_mannwhitney_p": round(float(p_lvef), 6),
        "lvef_spearman_rho": round(float(rho_lvef), 4),
        "lvef_spearman_p": round(float(prho_lvef), 6),
        "lvef_lt50_high_8pc": f"{100*a1_50/n1:.1f}% ({a1_50}/{n1})",
        "lvef_lt50_low_8pc": f"{100*a0_50/n0:.1f}% ({a0_50}/{n0})",
        "lvef_lt50_fisher_p": round(float(p_50), 6),
        "lvef_le40_high_8pc": f"{100*a1_40/n1:.1f}% ({a1_40}/{n1})",
        "lvef_le40_low_8pc": f"{100*a0_40/n0:.1f}% ({a0_40}/{n0})",
        "lvef_le40_fisher_p": round(float(p_40), 6),
    }
    print("  [4B] OOT Normotensive ECHO LVEF Profile:", json.dumps(echo_profile))

    # Progressive Firth attenuation ladder on ECHO-available & ECHO+Machine-ECG matched normotensive OOT
    m_joint_covs_hr = [
        "age_at_admit", "sex_male", "htn", "dm", "ckd", "copd", "chf", "prior_af",
        "proc_CABG", "proc_Valve", "proc_CABG_Valve", "proc_Aortic",
        "pre_t0_base_cr", "creatinine_last", "lactate_max", "hemoglobin_min",
        "platelets_min", "wbc_max", "ph_min", "bicarb_min",
        "hr_mean", "map_mean", "spo2_mean", "twa_map_lt65", "end6h_map_mean", "end6h_shock_index", "end6h_hr_mean",
    ]
    ys_e = normo_echo["post_t0_major_adverse_30d"].to_numpy(dtype=float)
    wz_e = normo_echo["wave_z"].to_numpy(dtype=float)

    normo_echo_mm = normo_echo[normo_echo["mm_matched"] == 1].reset_index(drop=True)
    ys_em = normo_echo_mm["post_t0_major_adverse_30d"].to_numpy(dtype=float)
    wz_em = normo_echo_mm["wave_z"].to_numpy(dtype=float)

    normo_pef = normo_echo[normo_echo["lvef_pct"] >= 50.0].reset_index(drop=True)
    normo_pef_clean = normo_echo_mm[(normo_echo_mm["lvef_pct"] >= 50.0) & (normo_echo_mm["mm_af_afl"] == 0) & (normo_echo_mm["mm_paced"] == 0)].reset_index(drop=True)
    normo_echo30 = normo_echo[normo_echo["has_echo_30d"] == 1].reset_index(drop=True)

    firth_echo = {
        "E0_Echo180d_Stage2_only": run_firth_block(normo_echo, ys_e, wz_e, ["stage2_logit"]),
        "E1_Echo180d_Stage2_plus_LVEF_cont": run_firth_block(normo_echo, ys_e, wz_e, ["stage2_logit", "lvef_pct"]),
        "E2_Echo180d_Stage2_plus_LVEF_cont_and_lt50": run_firth_block(normo_echo, ys_e, wz_e, ["stage2_logit", "lvef_pct", "lvef_lt50"]),
        "E3_Echo180d_RetainedJointHR_only": run_firth_block(normo_echo, ys_e, wz_e, m_joint_covs_hr),
        "E4_Echo180d_RetainedJointHR_plus_LVEF": run_firth_block(normo_echo, ys_e, wz_e, m_joint_covs_hr + ["lvef_pct"]),
        "E5_EchoMM_Stage2_only": run_firth_block(normo_echo_mm, ys_em, wz_em, ["stage2_logit"]),
        "E6_EchoMM_Stage2_plus_LVEF_plus_AF_Paced": run_firth_block(normo_echo_mm, ys_em, wz_em, ["stage2_logit", "lvef_pct", "mm_af_afl", "mm_paced"]),
        "E7_EchoMM_Stage2_plus_LVEF_plus_FullMachineECG": run_firth_block(normo_echo_mm, ys_em, wz_em, ["stage2_logit", "lvef_pct", "mm_af_afl", "mm_paced", "mm_qrs_ms", "mm_qtcf_ms", "mm_bbb_ivcd", "mm_stt_abn"]),
        "E8_Restrict_PreservedLVEF_ge50_Stage2Adj": run_firth_block(normo_pef, normo_pef["post_t0_major_adverse_30d"].to_numpy(dtype=float), normo_pef["wave_z"].to_numpy(dtype=float), ["stage2_logit"]),
        "E9_Restrict_PreservedLVEF_ge50_NoAF_NoPaced": run_firth_block(normo_pef_clean, normo_pef_clean["post_t0_major_adverse_30d"].to_numpy(dtype=float), normo_pef_clean["wave_z"].to_numpy(dtype=float), ["stage2_logit"]),
        "E10_Echo30d_Stage2_plus_LVEF_cont": run_firth_block(normo_echo30, normo_echo30["post_t0_major_adverse_30d"].to_numpy(dtype=float), normo_echo30["wave_z"].to_numpy(dtype=float), ["stage2_logit", "lvef_30d_pct"]),
    }

    print("\n  [4B] FIRTH ATTENUATION LADDER — OOT NORMOTENSIVE ECHO LVEF:")
    for k_f, v_f in firth_echo.items():
        print(f"    {k_f:48s} | n={v_f['n']:4d} (ev={v_f['events']:2d}) | Firth aOR={v_f['or']:.3f} ({v_f['ci_lo']:.3f}-{v_f['ci_hi']:.3f}), PLRT P={v_f['p_plrt']:.4f}")

    # 4B-3. Does adding pre-T0 LVEF (with missingness indicator) to Stage 2 improve whole-cohort locked test prediction?
    tr_df = df_m[df_m["outer_split"] == "train"].reset_index(drop=True)
    ca_df = df_m[df_m["outer_split"] == "cal"].reset_index(drop=True)
    te_df2 = df_m[df_m["outer_split"] == "test"].reset_index(drop=True)
    med_ef = float(tr_df["lvef_pct"].median())
    sd_ef = max(float(tr_df["lvef_pct"].std(ddof=1)), 1e-6)
    X_ef_tr = np.column_stack([safe_logit(tr_df["p_M2"].to_numpy()), ((tr_df["lvef_pct"].fillna(med_ef) - med_ef) / sd_ef).to_numpy(), tr_df["has_echo_180d"].to_numpy()])
    X_ef_te = np.column_stack([safe_logit(te_df2["p_M2"].to_numpy()), ((te_df2["lvef_pct"].fillna(med_ef) - med_ef) / sd_ef).to_numpy(), te_df2["has_echo_180d"].to_numpy()])
    clf_ef = LogisticRegression(C=1.0, max_iter=1000).fit(X_ef_tr, tr_df["post_t0_major_adverse_30d"].to_numpy())
    p_s2_lvef_te = clip_prob(clf_ef.predict_proba(X_ef_te)[:, 1])
    lvef_pred_check = {
        "Stage2_Ref": {k: round(v, 5) for k, v in calc_metrics(te_df2["post_t0_major_adverse_30d"].to_numpy(), te_df2["p_M2"].to_numpy()).items()},
        "Stage2_plus_PreT0_LVEF": {k: round(v, 5) for k, v in calc_metrics(te_df2["post_t0_major_adverse_30d"].to_numpy(), p_s2_lvef_te).items()},
        "paired_boot_LVEF_vs_Stage2": paired_boot_contrasts(
            te_df2["post_t0_major_adverse_30d"].to_numpy(), te_df2["subject_id"].astype(str).to_numpy(),
            {"Stage2": te_df2["p_M2"].to_numpy(), "Stage2_LVEF": p_s2_lvef_te},
            [("Stage2_LVEF_vs_Stage2", "Stage2_LVEF", "Stage2")], n_boot=2000, seed=42,
        ),
    }

    out = {
        "elapsed_sec": round(time.time() - t0, 2),
        "part_4a_urine_kdigo": {
            "uo_processing_stats": uo_stats,
            "prevalence_by_split": uo_prev,
            "locked_model_transfer_eval": transfer_eval,
            "retrained_full_kdigo_std_pipeline": retrained_kdigo,
        },
        "part_4b_echo_lvef": {
            "indication_bias_audit": bias_audit,
            "oot_normotensive_lvef_profile": echo_profile,
            "firth_attenuation_ladder": firth_echo,
            "whole_cohort_prediction_check": lvef_pred_check,
        },
    }
    (OUT / "r2_03_urine_kdigo_and_echo_lvef.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n  [DONE] Step 4 (Urine KDIGO + ECHO LVEF) completed in {out['elapsed_sec']}s!")


if __name__ == "__main__":
    main()
