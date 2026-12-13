#!/usr/bin/env python3
"""
r1_03_machine_ecg_benchmark_and_mech.py
Route 1 Module 2: Same-ECG 12-Lead Computerized Machine Summary Benchmark &
Normotensive Rhythm/Conduction/Repolarization Mechanistic Attenuation Analysis (MIMIC-IV).

Uses cached 97.28% exact (subject_id, ecg_time) matched table from official MIMIC-IV-ECG v1.0
machine_measurements.csv (zero raw waveform decoding, strictly pre-T0, computerized interpretation
clearly distinguished from adjudicated clinical diagnosis).
"""
from __future__ import annotations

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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

STUDY43 = Path(os.environ.get("STUDY43_WORKSPACE_ROOT") or Path(__file__).resolve().parent.parent.parent.parent)
ADDON = STUDY43 / "Study43_Local_Recompute_Data_Addon"
V10_SCRIPTS = STUDY43 / "Study43_V10_CMPB_Submission_20261206" / "06_CODE_AND_WINDOWS_SCRIPTS" / "scripts_v10"
V10_PREDS = STUDY43 / "Study43_V10_CMPB_Submission_20261206" / "05_LOCKED_TABLES_AND_RESULTS" / "v10_predictions_local"
OUT = STUDY43 / "route1_v11_experiments_20261209"
CACHE = OUT / "cache"

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(V10_SCRIPTS))
from r1_01_equal_budget_dim_tuning import (  # noqa: E402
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
from v12_stats_helpers import build_joint_design, fit_firth_logit  # noqa: E402

MM_INTERVAL_COLS = [
    "mm_hr_bpm", "mm_pr_ms", "mm_qrs_ms", "mm_qtcf_ms",
    "mm_qrs_axis_sin", "mm_qrs_axis_cos", "mm_t_axis_sin", "mm_t_axis_cos", "mm_p_axis_sin", "mm_p_axis_cos",
]
MM_RHYTHM_COLS = [
    "mm_af_afl", "mm_paced", "mm_lbbb", "mm_rbbb", "mm_bbb_ivcd", "mm_stt_abn",
    "mm_qrs_wide_ge120", "mm_qtcf_prolonged_ge480",
]
MM_ALL_COLS = MM_INTERVAL_COLS + MM_RHYTHM_COLS


def fit_crossfitted_block_probe(
    X_tr: np.ndarray, valid_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray,
    X_ca: np.ndarray, valid_ca: np.ndarray,
    X_te: np.ndarray, valid_te: np.ndarray,
    outer_splits,
):
    Cs = np.logspace(-3.5, 0.5, 10)
    oof_s = np.zeros(len(y_tr), dtype=np.float64)
    ca_l, te_l = [], []
    prior_logit = float(safe_logit(np.array([np.mean(y_tr)]))[0])

    for tr_i, va_i in outer_splits:
        m_ok = valid_tr[tr_i] == 1
        imp = SimpleImputer(strategy="median").fit(X_tr[tr_i][m_ok])
        sc = RobustScaler().fit(imp.transform(X_tr[tr_i][m_ok]))
        F_tr = np.clip(sc.transform(imp.transform(X_tr[tr_i][m_ok])), -6.0, 6.0)
        F_va = np.clip(sc.transform(imp.transform(X_tr[va_i])), -6.0, 6.0)
        F_ca = np.clip(sc.transform(imp.transform(X_ca)), -6.0, 6.0)
        F_te = np.clip(sc.transform(imp.transform(X_te)), -6.0, 6.0)

        in_splits = list(GroupKFold(n_splits=4).split(F_tr, y_tr[tr_i][m_ok], g_tr[tr_i][m_ok]))
        best_c, best_ll = float(Cs[0]), float("inf")
        for cv in Cs:
            lls = [log_loss(y_tr[tr_i][m_ok][iva], clip_prob(LogisticRegression(C=float(cv), max_iter=1000).fit(F_tr[itr], y_tr[tr_i][m_ok][itr]).predict_proba(F_tr[iva])[:, 1])) for itr, iva in in_splits]
            if float(np.mean(lls)) < best_ll:
                best_ll, best_c = float(np.mean(lls)), float(cv)

        clf = LogisticRegression(C=best_c, max_iter=1000).fit(F_tr, y_tr[tr_i][m_ok])
        s_va = safe_logit(clf.predict_proba(F_va)[:, 1]) - prior_logit
        s_va[valid_tr[va_i] == 0] = 0.0
        oof_s[va_i] = s_va

        s_ca = safe_logit(clf.predict_proba(F_ca)[:, 1]) - prior_logit
        s_ca[valid_ca == 0] = 0.0
        ca_l.append(s_ca)

        s_te = safe_logit(clf.predict_proba(F_te)[:, 1]) - prior_logit
        s_te[valid_te == 0] = 0.0
        te_l.append(s_te)

    return oof_s, np.mean(ca_l, axis=0), np.mean(te_l, axis=0)


def run_firth_block(df_sub: pd.DataFrame, y_arr: np.ndarray, wz: np.ndarray, covs: list[str], extra_cols: list[str] | None = None) -> dict[str, Any]:
    cols = list(covs) + (list(extra_cols) if extra_cols else [])
    X_df, dropped = build_joint_design(df_sub, y_arr, wz, cols)
    res = fit_firth_logit(X_df.to_numpy(dtype=float), y_arr, target_idx=1)
    return {
        "n": int(len(df_sub)),
        "events": int(y_arr.sum()),
        "n_covs_retained": int(X_df.shape[1] - 2),
        "dropped": dropped,
        "or": round(res["or"], 3),
        "ci_lo": round(res["pl_ci_lo"], 3) if res.get("pl_ci_lo") is not None else float("nan"),
        "ci_hi": round(res["pl_ci_hi"], 3) if res.get("pl_ci_hi") is not None else float("nan"),
        "p_plrt": round(res["p_plrt"], 5),
    }


def main() -> None:
    t0 = time.time()
    print("\n================ MODULE 2: SAME-ECG MACHINE SUMMARY & MECHANISM ================")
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
    meta_cols = ["hadm_id", "subject_id", "stay_id", "outer_split", "ecg_time", "t0", "post_t0_major_adverse_30d"]
    df_m = pd.read_parquet(ADDON / "mimic" / "mimic_handover_clean_master.parquet", columns=list(dict.fromkeys([*meta_cols, *m_m2_num])))
    df_m["ecg_time_key"] = pd.to_datetime(df_m["ecg_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    df_m["ecg_lead_time_hr"] = (pd.to_datetime(df_m["t0"]) - pd.to_datetime(df_m["ecg_time"])).dt.total_seconds() / 3600.0

    # Merge locked V10.4 predictions & pre-T0 vasopressor audit & machine ECG measurements
    df_vp = pd.read_parquet(V10_PREDS / "mimic_v10_primary_predictions.parquet", columns=["hadm_id", "p_M1", "p_M2", "p_M3", "p_M_8pc_ungated", "s_waveform"])
    df_m = df_m.merge(df_vp, on="hadm_id", how="left", validate="one_to_one")
    df_vaso = pd.read_parquet(ADDON / "mimic" / "mimic_pre_t0_vasopressor_audit.parquet")
    vaso_col = [c for c in df_vaso.columns if "vaso" in c.lower() and ("t0" in c.lower() or "active" in c.lower() or "any" in c.lower())]
    if "stay_id" in df_vaso.columns and vaso_col:
        df_m = df_m.merge(df_vaso[["stay_id", *vaso_col]].drop_duplicates("stay_id"), on="stay_id", how="left")

    df_mm = pd.read_parquet(CACHE / "mimic_machine_ecg_matched.parquet")
    df_m = df_m.merge(df_mm, on=["subject_id", "ecg_time_key"], how="left", validate="many_to_one")
    df_m["mm_matched"] = df_m["study_id"].notna().astype(int)

    tr_m = (df_m["outer_split"] == "train").to_numpy()
    ca_m = (df_m["outer_split"] == "cal").to_numpy()
    te_m = (df_m["outer_split"] == "test").to_numpy()

    df_tr = df_m.loc[tr_m].reset_index(drop=True)
    df_ca = df_m.loc[ca_m].reset_index(drop=True)
    df_te = df_m.loc[te_m].reset_index(drop=True)
    y_tr = df_tr["post_t0_major_adverse_30d"].to_numpy(dtype=int)
    y_ca = df_ca["post_t0_major_adverse_30d"].to_numpy(dtype=int)
    y_te = df_te["post_t0_major_adverse_30d"].to_numpy(dtype=int)
    g_tr = df_tr["subject_id"].astype(str).to_numpy()
    v_tr = df_tr["mm_matched"].to_numpy(dtype=int)
    v_ca = df_ca["mm_matched"].to_numpy(dtype=int)
    v_te = df_te["mm_matched"].to_numpy(dtype=int)
    p_s2_tr, p_s2_ca, p_s2_te = df_tr["p_M2"].to_numpy(), df_ca["p_M2"].to_numpy(), df_te["p_M2"].to_numpy()
    outer_splits = list(GroupKFold(n_splits=5).split(df_tr, y_tr, g_tr))

    # 1. Cross-fitted scalar probes for Machine Intervals, Machine Rhythm, Full Machine Summary, and Combined (Machine + 8-PC)
    s_int_tr, s_int_ca, s_int_te = fit_crossfitted_block_probe(df_tr[MM_INTERVAL_COLS].to_numpy(dtype=float), v_tr, y_tr, g_tr, df_ca[MM_INTERVAL_COLS].to_numpy(dtype=float), v_ca, df_te[MM_INTERVAL_COLS].to_numpy(dtype=float), v_te, outer_splits)
    s_rhy_tr, s_rhy_ca, s_rhy_te = fit_crossfitted_block_probe(df_tr[MM_RHYTHM_COLS].to_numpy(dtype=float), v_tr, y_tr, g_tr, df_ca[MM_RHYTHM_COLS].to_numpy(dtype=float), v_ca, df_te[MM_RHYTHM_COLS].to_numpy(dtype=float), v_te, outer_splits)
    s_all_tr, s_all_ca, s_all_te = fit_crossfitted_block_probe(df_tr[MM_ALL_COLS].to_numpy(dtype=float), v_tr, y_tr, g_tr, df_ca[MM_ALL_COLS].to_numpy(dtype=float), v_ca, df_te[MM_ALL_COLS].to_numpy(dtype=float), v_te, outer_splits)

    # Combined probe: Machine All + s_waveform (8-PC)
    C_tr = np.column_stack([df_tr[MM_ALL_COLS].to_numpy(dtype=float), df_tr["s_waveform"].to_numpy(dtype=float)])
    C_ca = np.column_stack([df_ca[MM_ALL_COLS].to_numpy(dtype=float), df_ca["s_waveform"].to_numpy(dtype=float)])
    C_te = np.column_stack([df_te[MM_ALL_COLS].to_numpy(dtype=float), df_te["s_waveform"].to_numpy(dtype=float)])
    s_cmb_tr, s_cmb_ca, s_cmb_te = fit_crossfitted_block_probe(C_tr, v_tr, y_tr, g_tr, C_ca, v_ca, C_te, v_te, outer_splits)

    # Direct matched-hyperparameter concatenation of Full Machine Summary (18 features) into Stage 2 pipeline!
    oof_cat = np.zeros(len(y_tr)); ca_cat_l, te_cat_l = [], []
    mm_concat_cols = m_m2_num + MM_ALL_COLS
    for tr_i, va_i in outer_splits:
        X_tr, X_va, X_ca, X_te = prep_tabular(df_tr.iloc[tr_i], df_tr.iloc[va_i], df_ca, df_te, mm_concat_cols, [])
        pv, pc, pt = [], [], []
        for s in (42, 43, 44):
            cx = make_xgb(XGB_GRID[0], s).fit(X_tr, y_tr[tr_i])
            cl = LogisticRegression(C=0.25, max_iter=1000, random_state=s).fit(np.clip(X_tr, -8, 8), y_tr[tr_i])
            pv.append(0.7 * cx.predict_proba(X_va)[:, 1] + 0.3 * cl.predict_proba(np.clip(X_va, -8, 8))[:, 1])
            pc.append(0.7 * cx.predict_proba(X_ca)[:, 1] + 0.3 * cl.predict_proba(np.clip(X_ca, -8, 8))[:, 1])
            pt.append(0.7 * cx.predict_proba(X_te)[:, 1] + 0.3 * cl.predict_proba(np.clip(X_te, -8, 8))[:, 1])
        oof_cat[va_i] = np.mean(pv, axis=0); ca_cat_l.append(np.mean(pc, axis=0)); te_cat_l.append(np.mean(pt, axis=0))
    _, _, p_cat_te = platt_calibrate(oof_cat, y_tr, np.mean(ca_cat_l, axis=0), np.mean(te_cat_l, axis=0))

    lf_int = fit_offset_late_fusion(p_s2_tr, s_int_tr, y_tr, p_s2_ca, s_int_ca, y_ca, p_s2_te, s_int_te)
    lf_rhy = fit_offset_late_fusion(p_s2_tr, s_rhy_tr, y_tr, p_s2_ca, s_rhy_ca, y_ca, p_s2_te, s_rhy_te)
    lf_all = fit_offset_late_fusion(p_s2_tr, s_all_tr, y_tr, p_s2_ca, s_all_ca, y_ca, p_s2_te, s_all_te)
    lf_cmb = fit_offset_late_fusion(p_s2_tr, s_cmb_tr, y_tr, p_s2_ca, s_cmb_ca, y_ca, p_s2_te, s_cmb_te)

    # Apply strict fallback to Stage 2 where mm_matched == 0 on test
    def _fb(p_arr):
        return np.where(v_te == 1, p_arr, p_s2_te)

    pred_all_te = {
        "Stage2_Ref": p_s2_te,
        "Stage3_8PC_Ref": df_te["p_M3"].to_numpy(),
        "Ungated_8PC_Ref": df_te["p_M_8pc_ungated"].to_numpy(),
        "S2_plus_MM_Intervals_Offset": _fb(lf_int["p_offset_te"]),
        "S2_plus_MM_Rhythm_Offset": _fb(lf_rhy["p_offset_te"]),
        "S2_plus_MM_Full_Offset": _fb(lf_all["p_offset_te"]),
        "S2_plus_MM_Full_CalGated": _fb(lf_all["p_gated_te"]),
        "S2_plus_MM_Full_Concat": _fb(p_cat_te),
        "S2_plus_MM_and_8PC_Offset": _fb(lf_cmb["p_offset_te"]),
        "S2_plus_MM_and_8PC_CalGated": _fb(lf_cmb["p_gated_te"]),
    }

    # Evaluate on BOTH full locked test (n=1,124 with fallback) AND matched complete cases (v_te == 1)
    m_te_mask = v_te == 1
    pred_rows = []
    for name, p_arr in pred_all_te.items():
        m_all = calc_metrics(y_te, p_arr)
        m_cc = calc_metrics(y_te[m_te_mask], p_arr[m_te_mask])
        pred_rows.append({
            "model": name,
            "all_n": int(len(y_te)), "all_events": int(y_te.sum()),
            "all_auroc": round(m_all["auroc"], 5), "all_logloss": round(m_all["log_loss"], 5), "all_brier": round(m_all["brier"], 5),
            "cc_n": int(m_te_mask.sum()), "cc_events": int(y_te[m_te_mask].sum()),
            "cc_auroc": round(m_cc["auroc"], 5), "cc_logloss": round(m_cc["log_loss"], 5),
        })
        print(f"  [PRED] {name:30s} | All AUROC={m_all['auroc']:.4f} (LL={m_all['log_loss']:.4f}) | Matched-CC AUROC={m_cc['auroc']:.4f}")

    probe_only_aurocs = {
        "ECGFounder_8PC_probe_only_matched_test": round(float(roc_auc_score(y_te[m_te_mask], df_te.loc[m_te_mask, "s_waveform"])), 4),
        "MM_Intervals_probe_only_matched_test": round(float(roc_auc_score(y_te[m_te_mask], s_int_te[m_te_mask])), 4),
        "MM_Rhythm_probe_only_matched_test": round(float(roc_auc_score(y_te[m_te_mask], s_rhy_te[m_te_mask])), 4),
        "MM_Full_probe_only_matched_test": round(float(roc_auc_score(y_te[m_te_mask], s_all_te[m_te_mask])), 4),
        "MM_plus_8PC_probe_only_matched_test": round(float(roc_auc_score(y_te[m_te_mask], s_cmb_te[m_te_mask])), 4),
    }
    print("  [PROBE-ONLY MATCHED TEST AUROCs]", probe_only_aurocs)

    # Paired bootstrap on matched complete cases & all-comers
    pairs = [
        ("MM_Full_Offset_vs_Stage2", "S2_plus_MM_Full_Offset", "Stage2_Ref"),
        ("MM_Full_Concat_vs_Stage2", "S2_plus_MM_Full_Concat", "Stage2_Ref"),
        ("MM_Full_Offset_vs_Stage3_8PC", "S2_plus_MM_Full_Offset", "Stage3_8PC_Ref"),
        ("MM_and_8PC_vs_MM_Full", "S2_plus_MM_and_8PC_Offset", "S2_plus_MM_Full_Offset"),
        ("MM_and_8PC_vs_Stage2", "S2_plus_MM_and_8PC_Offset", "Stage2_Ref"),
    ]
    boot_all = paired_boot_contrasts(y_te, df_te["subject_id"].astype(str).to_numpy(), pred_all_te, pairs, n_boot=2000, seed=42)
    boot_cc = paired_boot_contrasts(
        y_te[m_te_mask], df_te.loc[m_te_mask, "subject_id"].astype(str).to_numpy(),
        {k: v[m_te_mask] for k, v in pred_all_te.items()}, pairs, n_boot=2000, seed=42
    )

    # =========================================================================
    # 2. NORMOTENSIVE MECHANISTIC DISSECTION & FIRTH ATTENUATION (OOT = cal + test)
    # =========================================================================
    wave_q75 = float(np.quantile(df_tr["s_waveform"], 0.75))
    m1_top20 = float(np.quantile(df_tr["p_M1"], 0.80))
    mu_w = float(np.mean(df_tr["s_waveform"]))
    sd_w = max(float(np.std(df_tr["s_waveform"], ddof=1)), 1e-6)

    df_oot = pd.concat([df_ca, df_te], ignore_index=True)
    df_oot["wave_z"] = (df_oot["s_waveform"] - mu_w) / sd_w
    df_oot["wave_hi"] = (df_oot["s_waveform"] >= wave_q75).astype(int)
    df_oot["stage2_logit"] = safe_logit(df_oot["p_M2"].to_numpy())
    df_oot["normo"] = (df_oot["twa_map_lt65"].notna() & (df_oot["twa_map_lt65"] <= 0.5) & df_oot["end6h_map_mean"].notna() & (df_oot["end6h_map_mean"] >= 65.0))
    df_oot["low_m1"] = df_oot["p_M1"] < m1_top20

    # Matched normotensive OOT cohort
    sub_normo = df_oot[df_oot["normo"] & (df_oot["mm_matched"] == 1)].reset_index(drop=True)
    sub_strict = df_oot[df_oot["normo"] & df_oot["low_m1"] & (df_oot["mm_matched"] == 1)].reset_index(drop=True)
    sub_test_normo = df_te.copy()
    sub_test_normo["wave_z"] = (sub_test_normo["s_waveform"] - mu_w) / sd_w
    sub_test_normo["stage2_logit"] = safe_logit(sub_test_normo["p_M2"].to_numpy())
    sub_test_normo = sub_test_normo[
        sub_test_normo["twa_map_lt65"].notna() & (sub_test_normo["twa_map_lt65"] <= 0.5) &
        sub_test_normo["end6h_map_mean"].notna() & (sub_test_normo["end6h_map_mean"] >= 65.0) &
        (sub_test_normo["mm_matched"] == 1)
    ].reset_index(drop=True)

    # 2a. Profile of High vs Low 8-PC score across machine ECG abnormalities (OOT normotensive matched)
    profile_rows = []
    hi_m = sub_normo["wave_hi"] == 1
    for col in ("mm_af_afl", "mm_paced", "mm_lbbb", "mm_rbbb", "mm_bbb_ivcd", "mm_stt_abn", "mm_sinus", "mm_qrs_wide_ge120", "mm_qtcf_prolonged_ge480"):
        a1 = int(sub_normo.loc[hi_m, col].sum()); n1 = int(hi_m.sum())
        a0 = int(sub_normo.loc[~hi_m, col].sum()); n0 = int((~hi_m).sum())
        _, pf = fisher_exact([[a1, n1 - a1], [a0, n0 - a0]])
        p1, p0 = a1 / max(n1, 1), a0 / max(n0, 1)
        smd = (p1 - p0) / max(math.sqrt(0.5 * (p1 * (1 - p1) + p0 * (1 - p0))), 1e-6)
        profile_rows.append({
            "metric": col, "type": "binary",
            "high_8pc": f"{100*p1:.1f}% ({a1}/{n1})", "low_8pc": f"{100*p0:.1f}% ({a0}/{n0})",
            "signed_smd": round(smd, 3), "p_val": round(float(pf), 5),
        })
    for col in ("mm_hr_bpm", "mm_pr_ms", "mm_qrs_ms", "mm_qtcf_ms"):
        v1 = sub_normo.loc[hi_m, col].dropna().to_numpy()
        v0 = sub_normo.loc[~hi_m, col].dropna().to_numpy()
        _, pmw = mannwhitneyu(v1, v0, alternative="two-sided")
        smd = (float(np.mean(v1)) - float(np.mean(v0))) / max(math.sqrt(0.5 * (np.var(v1, ddof=1) + np.var(v0, ddof=1))), 1e-6)
        rho, prho = spearmanr(sub_normo["wave_z"], sub_normo[col], nan_policy="omit")
        profile_rows.append({
            "metric": col, "type": "cont",
            "high_8pc": f"{np.median(v1):.1f} ({np.quantile(v1,0.25):.1f}-{np.quantile(v1,0.75):.1f})",
            "low_8pc": f"{np.median(v0):.1f} ({np.quantile(v0,0.25):.1f}-{np.quantile(v0,0.75):.1f})",
            "signed_smd": round(smd, 3), "spearman_rho": round(float(rho), 4), "p_val": round(float(pmw), 5),
        })
    pd.DataFrame(profile_rows).to_csv(OUT / "r1_03_machine_ecg_normo_profile.csv", index=False)
    print("\n  [HIGH vs LOW 8-PC MACHINE ECG PROFILE IN OOT NORMOTENSIVE (n=" + str(len(sub_normo)) + ")]")
    for r in profile_rows:
        print(f"    {r['metric']:25s} | Hi={r['high_8pc']:20s} | Lo={r['low_8pc']:20s} | SMD={r['signed_smd']:+.3f} | P={r['p_val']:.4g}")

    # 2b. Progressive Firth Attenuation Ladder
    m_joint_covs_hr = [
        "age_at_admit", "sex_male", "htn", "dm", "ckd", "copd", "chf", "prior_af",
        "proc_CABG", "proc_Valve", "proc_CABG_Valve", "proc_Aortic",
        "pre_t0_base_cr", "creatinine_last", "lactate_max", "hemoglobin_min",
        "platelets_min", "wbc_max", "ph_min", "bicarb_min",
        "hr_mean", "map_mean", "spo2_mean", "twa_map_lt65", "end6h_map_mean", "end6h_shock_index", "end6h_hr_mean",
    ]
    attenuation = {}
    for sname, sdf in [("OOT_All_Normo_Matched", sub_normo), ("OOT_Strict_LowM1_Matched", sub_strict), ("Test_Only_Normo_Matched", sub_test_normo)]:
        ys = sdf["post_t0_major_adverse_30d"].to_numpy(dtype=float)
        wz = sdf["wave_z"].to_numpy(dtype=float)
        attenuation[sname] = {
            "M0_Stage2_only": run_firth_block(sdf, ys, wz, ["stage2_logit"]),
            "M1_Stage2_plus_AF_Paced": run_firth_block(sdf, ys, wz, ["stage2_logit", "mm_af_afl", "mm_paced"]),
            "M2_Stage2_plus_AF_Paced_QRS_QTcF_BBB_STT": run_firth_block(sdf, ys, wz, ["stage2_logit", "mm_af_afl", "mm_paced", "mm_qrs_ms", "mm_qtcf_ms", "mm_bbb_ivcd", "mm_stt_abn"]),
            "M3_M2_plus_LeadTime_and_HR": run_firth_block(sdf, ys, wz, ["stage2_logit", "mm_af_afl", "mm_paced", "mm_qrs_ms", "mm_qtcf_ms", "mm_bbb_ivcd", "mm_stt_abn", "ecg_lead_time_hr", "mm_hr_bpm"]),
            "M4_RetainedJointHR_only": run_firth_block(sdf, ys, wz, m_joint_covs_hr),
            "M5_RetainedJointHR_plus_AF_Paced_QRS_QTcF": run_firth_block(sdf, ys, wz, m_joint_covs_hr + ["mm_af_afl", "mm_paced", "mm_qrs_ms", "mm_qtcf_ms"]),
        }
        # Restriction sensitivity: Strictly non-AF, non-paced sinus-compatible patients!
        sinus_only = sdf[(sdf["mm_af_afl"] == 0) & (sdf["mm_paced"] == 0)].reset_index(drop=True)
        if len(sinus_only) >= 50 and sinus_only["post_t0_major_adverse_30d"].sum() >= 5:
            ys_s = sinus_only["post_t0_major_adverse_30d"].to_numpy(dtype=float)
            wz_s = sinus_only["wave_z"].to_numpy(dtype=float)
            attenuation[sname]["M6_Restrict_NoAF_NoPaced_Stage2Adj"] = run_firth_block(sinus_only, ys_s, wz_s, ["stage2_logit"])
            attenuation[sname]["M7_Restrict_NoAF_NoPaced_Plus_QRS_QTcF"] = run_firth_block(sinus_only, ys_s, wz_s, ["stage2_logit", "mm_qrs_ms", "mm_qtcf_ms", "mm_bbb_ivcd"])
            attenuation[sname]["M8_Restrict_NoAF_NoPaced_RetainedJointHR"] = run_firth_block(sinus_only, ys_s, wz_s, m_joint_covs_hr)

        # Restriction sensitivity: Strictly non-AF, non-paced, AND normal QRS (<120 ms)!
        clean_ecg = sdf[(sdf["mm_af_afl"] == 0) & (sdf["mm_paced"] == 0) & (sdf["mm_qrs_wide_ge120"] == 0)].reset_index(drop=True)
        if len(clean_ecg) >= 50 and clean_ecg["post_t0_major_adverse_30d"].sum() >= 5:
            ys_c = clean_ecg["post_t0_major_adverse_30d"].to_numpy(dtype=float)
            wz_c = clean_ecg["wave_z"].to_numpy(dtype=float)
            attenuation[sname]["M9_Restrict_NoAF_NoPaced_NarrowQRS_Stage2Adj"] = run_firth_block(clean_ecg, ys_c, wz_c, ["stage2_logit"])

    print("\n  [FIRTH ATTENUATION LADDER — OOT ALL NORMOTENSIVE MATCHED]")
    for k_m, v_m in attenuation["OOT_All_Normo_Matched"].items():
        print(f"    {k_m:46s} | n={v_m['n']:4d} (ev={v_m['events']:2d}) | Firth aOR={v_m['or']:.3f} ({v_m['ci_lo']:.3f}-{v_m['ci_hi']:.3f}), PLRT P={v_m['p_plrt']:.4f}")

    pd.DataFrame(pred_rows).to_csv(OUT / "r1_03_machine_ecg_pred_benchmark.csv", index=False)
    out_json = {
        "elapsed_sec": round(time.time() - t0, 2),
        "match_coverage": {
            "total_n": int(len(df_m)),
            "matched_n": int(df_m["mm_matched"].sum()),
            "matched_pct": round(100.0 * float(df_m["mm_matched"].mean()), 2),
            "test_matched_n": int(m_te_mask.sum()),
            "test_total_n": int(len(df_te)),
        },
        "probe_only_matched_test_aurocs": probe_only_aurocs,
        "paired_bootstraps_all_with_fallback": boot_all,
        "paired_bootstraps_matched_complete_cases": boot_cc,
        "normotensive_profile": profile_rows,
        "normotensive_firth_attenuation": attenuation,
    }
    (OUT / "r1_03_machine_ecg_benchmark_and_mech.json").write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")
    print(f"\n  [DONE] Module 2 completed in {out_json['elapsed_sec']}s!")


if __name__ == "__main__":
    main()
