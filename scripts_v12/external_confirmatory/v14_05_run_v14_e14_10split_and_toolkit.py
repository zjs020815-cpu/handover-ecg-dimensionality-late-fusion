#!/usr/bin/env python3
"""
05_run_v14_e14_10split_and_toolkit.py

Completes the final two V14 unified post_pca_zscore_clip8 recomputation pieces:
  --shard ef12|code|hubert : 10-split stability (Regime A Natural + Regime B LowEvent-175)
                             across E1-E4 (clean no-30500 smoking, unified post_pca_zscore_clip8),
                             INCLUDING Direct_8C_vs_Fix64 and R2a_AdLF_vs_R1_8LF!
  --shard toolkit          : Re-runs unmodified handover_dim_audit v1.1.0 five-gate audit on
                             Clean E1-E4 (no 30500) + Clean E5 (NoUndatedHist & KnownBaseCr)
                             under unified post_pca_zscore_clip8!
  --shard aggregate        : Builds ALL clean V14 aggregate CSVs & JSONs ready for V14 Master,
                             including 5-cohort DL + Modified Knapp-Hartung + t-PI + exact LOO!
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

warnings.filterwarnings("ignore")

ROOT = Path(r".\Study43_External_Confirmatory_V13")
R1_CACHE = ROOT / "01_ROUTE1_MIMIC_NONCVICU" / "cache"
R2_CACHE = ROOT / "02_ROUTE2_UCI_MOVER_PROBE" / "cache"
OUT_DIR = ROOT / "04_V14_FORENSIC_REAUDIT"
V14_TABLES = OUT_DIR / "v14_aggregate_tables"
V14_TABLES.mkdir(parents=True, exist_ok=True)
TOOLKIT_DIR = Path(r".\Study43_V13_Master_20261214\06_CODE_AND_WINDOWS_SCRIPTS\handover_dim_audit")

sys.path.insert(0, str(ROOT / "01_ROUTE1_MIMIC_NONCVICU"))
sys.path.insert(0, str(OUT_DIR))
r1m = importlib.import_module("03_run_route1_blind_confirmatory")
v14m = importlib.import_module("02_test_unified_scaling_and_clean_e5")


def run_e14_stab_encoder(eid: str) -> None:
    t0 = time.time()
    df_r1, enc_mats = v14m.load_clean_e14()
    E_all = enc_mats[eid]
    rows = []
    for cid in r1m.COHORT_ORDER:
        mask = (df_r1["cohort_id"] == cid).to_numpy()
        sub = df_r1.loc[mask].reset_index(drop=True)
        X_c = sub[r1m.TABULAR_COLS].to_numpy(dtype=np.float32)
        E_c = E_all[mask]
        y_c = sub["post_t0_major_adverse_30d"].to_numpy(dtype=int)

        for reg_name, target_ev, seed_base in [("Regime_A_Natural", None, 101), ("Regime_B_LowEvent_175", 175, 201)]:
            metrics: dict[str, list[float]] = {
                "Direct_8C_vs_Fix64_dAUC": [], "Direct_8C_vs_Fix64_dLL": [],
                "R1_8LF_vs_Fix64_dAUC": [], "R1_8LF_vs_Fix64_dLL": [],
                "R1_8LF_vs_Tab0_dAUC": [], "R1_8LF_vs_Tab0_dLL": [],
                "R1_8LF_vs_8g1_dAUC": [], "R1_8LF_vs_8Concat_dAUC": [],
                "R2a_AdLF_vs_Fix64_dAUC": [], "R2a_AdLF_vs_Fix64_dLL": [],
                "R2a_AdLF_vs_R1_8LF_dAUC": [], "R2a_AdLF_vs_R1_8LF_dLL": [],
                "R2b_AdConcat_vs_Fix64_dAUC": [], "R2b_AdConcat_vs_Fix64_dLL": [],
                "R3a_BlkLR8_vs_IsoLR64_dAUC": [], "R3a_BlkLR8_vs_IsoLR64_dLL": [],
                "R3c_DownwtXGB_vs_FixXGB64_dAUC": [], "R3c_DownwtXGB_vs_FixXGB64_dLL": [],
            }
            k_adapts = []
            for si in range(10):
                sd = seed_base + si
                di, ts = next(StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=sd).split(X_c, y_c))
                trr, car = next(StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=sd).split(X_c[di], y_c[di]))
                trs, cas = di[trr], di[car]
                if target_ev is not None:
                    trs = r1m.make_low_event_subsample(trs, y_c, target_ev, seed=sd)
                p_te, info = v14m.run_suite_unified(
                    X_c, E_c, y_c, trs, cas, ts,
                    scaling_mode="post_pca_zscore_clip8", full_tuning=False, xgb_seeds=(42,),
                )
                k_adapts.append(info["k_adapt"])
                yt = y_c[ts]
                def _da(a, b): return float(roc_auc_score(yt, p_te[a]) - roc_auc_score(yt, p_te[b]))
                def _dl(a, b): return float(log_loss(yt, r1m.clip_prob(p_te[a])) - log_loss(yt, r1m.clip_prob(p_te[b])))
                metrics["Direct_8C_vs_Fix64_dAUC"].append(_da("r1c_8pc_concat", "naive_fixed64"))
                metrics["Direct_8C_vs_Fix64_dLL"].append(_dl("r1c_8pc_concat", "naive_fixed64"))
                metrics["R1_8LF_vs_Fix64_dAUC"].append(_da("r1_8pc_gated_lf", "naive_fixed64"))
                metrics["R1_8LF_vs_Fix64_dLL"].append(_dl("r1_8pc_gated_lf", "naive_fixed64"))
                metrics["R1_8LF_vs_Tab0_dAUC"].append(_da("r1_8pc_gated_lf", "tab_fixed70_30"))
                metrics["R1_8LF_vs_Tab0_dLL"].append(_dl("r1_8pc_gated_lf", "tab_fixed70_30"))
                metrics["R1_8LF_vs_8g1_dAUC"].append(_da("r1_8pc_gated_lf", "r1b_8pc_fixed_g1"))
                metrics["R1_8LF_vs_8Concat_dAUC"].append(_da("r1_8pc_gated_lf", "r1c_8pc_concat"))
                metrics["R2a_AdLF_vs_Fix64_dAUC"].append(_da("r2a_adapt_gated_lf", "naive_fixed64"))
                metrics["R2a_AdLF_vs_Fix64_dLL"].append(_dl("r2a_adapt_gated_lf", "naive_fixed64"))
                metrics["R2a_AdLF_vs_R1_8LF_dAUC"].append(_da("r2a_adapt_gated_lf", "r1_8pc_gated_lf"))
                metrics["R2a_AdLF_vs_R1_8LF_dLL"].append(_dl("r2a_adapt_gated_lf", "r1_8pc_gated_lf"))
                metrics["R2b_AdConcat_vs_Fix64_dAUC"].append(_da("r2b_adapt_concat", "naive_fixed64"))
                metrics["R2b_AdConcat_vs_Fix64_dLL"].append(_dl("r2b_adapt_concat", "naive_fixed64"))
                metrics["R3a_BlkLR8_vs_IsoLR64_dAUC"].append(_da("r3a_blockreg_lr_8cfg", "naive_iso_lr64"))
                metrics["R3a_BlkLR8_vs_IsoLR64_dLL"].append(_dl("r3a_blockreg_lr_8cfg", "naive_iso_lr64"))
                metrics["R3c_DownwtXGB_vs_FixXGB64_dAUC"].append(_da("r3c_strongdownwt_xgb", "fixed_xgb64"))
                metrics["R3c_DownwtXGB_vs_FixXGB64_dLL"].append(_dl("r3c_strongdownwt_xgb", "fixed_xgb64"))

            for mk, vals in metrics.items():
                arr = np.asarray(vals, dtype=float)
                is_ll = mk.endswith("_dLL")
                wins = int(np.sum(arr < 0.0)) if is_ll else int(np.sum(arr > 0.0))
                worst = float(np.quantile(arr, 0.95)) if is_ll else float(np.quantile(arr, 0.05))
                rows.append({
                    "encoder": eid, "cohort": cid, "regime": reg_name, "k_adapt_med": int(np.median(k_adapts)),
                    "contrast_metric": mk, "n_splits": len(arr), "wins": wins,
                    "win_rate_pct": round(100.0 * wins / len(arr), 1),
                    "mean": round(float(np.mean(arr)), 5), "sd": round(float(np.std(arr, ddof=1)), 5),
                    "median": round(float(np.median(arr)), 5), "worst_5pct_or_95pct": round(worst, 5),
                    "min": round(float(np.min(arr)), 5), "max": round(float(np.max(arr)), 5),
                })
            print(f"  [V14 10-split | {eid:6s} | {cid[:12]} | {reg_name}] done ({time.time()-t0:.1f}s)", flush=True)

    pd.DataFrame(rows).to_csv(OUT_DIR / f"v14_e14_10split_{eid}_postpca.csv", index=False)
    print(f"[DONE v14_e14_10split_{eid} in {time.time()-t0:.1f}s]", flush=True)


def run_toolkit_shard() -> None:
    t0 = time.time()
    sys.path.insert(0, str(TOOLKIT_DIR))
    from handover_dim_audit import run_full_five_gate_audit

    df_r1, enc_mats = v14m.load_clean_e14()
    tk_rows = []
    # Clean E1-E4 (ef12, post_pca_zscore_clip8 baseline probabilities)
    for cid in r1m.COHORT_ORDER:
        mask = (df_r1["cohort_id"] == cid).to_numpy()
        sub = df_r1.loc[mask].reset_index(drop=True)
        X_c = sub[r1m.TABULAR_COLS].to_numpy(dtype=np.float32)
        E_c = enc_mats["ef12"][mask]
        y_c = sub["post_t0_major_adverse_30d"].to_numpy(dtype=int)
        tr_i = np.where(sub["outer_split"] == "train")[0]
        ca_i = np.where(sub["outer_split"] == "cal")[0]
        te_i = np.where(sub["outer_split"] == "test")[0]
        # Fit base probabilities via fast suite (full_tuning=False) to get exact p_base_all
        # Compute oof/cal/test tab_fixed70_30 cleanly
        from sklearn.model_selection import StratifiedKFold
        from sklearn.linear_model import LogisticRegression
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_b = np.zeros(len(tr_i)); ca_b = np.zeros(len(ca_i)); te_b = np.zeros(len(te_i))
        for fi, (ft, fv) in enumerate(skf.split(X_c[tr_i], y_c[tr_i])):
            Xf, Xv, Xca, Xte, *_ = v14m.prep_fold_unified(
                X_c[tr_i[ft]], E_c[tr_i[ft]], X_c[tr_i[fv]], E_c[tr_i[fv]],
                X_c[ca_i], E_c[ca_i], X_c[te_i], E_c[te_i], k_max=8, scaling_mode="post_pca_zscore_clip8",
            )
            px_v, px_c, px_t = v14m.fit_xgb_seeds(Xf, y_c[tr_i[ft]], Xv, Xca, Xte, r1m.XGB_GRID[0], fi, xgb_seeds=(42, 43, 44))
            lr = LogisticRegression(C=0.25, solver="lbfgs", max_iter=1000).fit(Xf, y_c[tr_i[ft]])
            oof_b[fv] = 0.7 * px_v + 0.3 * lr.predict_proba(Xv)[:, 1]
            ca_b += (0.7 * px_c + 0.3 * lr.predict_proba(Xca)[:, 1]) / 5.0
            te_b += (0.7 * px_t + 0.3 * lr.predict_proba(Xte)[:, 1]) / 5.0
        co, cc, ct = r1m.platt_cal(oof_b, y_c[tr_i], ca_b, te_b)
        p_base_all = np.zeros(len(y_c), dtype=np.float64)
        p_base_all[tr_i], p_base_all[ca_i], p_base_all[te_i] = co, cc, ct

        df_meta = pd.DataFrame({
            "split": sub["outer_split"].astype(str).to_numpy(),
            "y": y_c,
            "group_id": sub["subject_id"].to_numpy(dtype=np.int64),
            "modality_qc": np.ones(len(sub), dtype=int),
            "feature_time": pd.to_datetime(sub["ecg_time"]).to_numpy(),
            "index_time": pd.to_datetime(sub["t0"]).to_numpy(),
            "era": sub["anchor_year_group"].fillna("UNK").astype(str).to_numpy(),
            "sex": np.where(sub["sex_male"] == 1, "Male", "Female"),
            "age_group": np.where(sub["age_at_admit"] >= 65.0, "Age>=65", "Age<65"),
        })
        rep = run_full_five_gate_audit(
            df_meta=df_meta, X_tab=X_c.astype(np.float64), E_mod=E_c.astype(np.float64), p_base=p_base_all,
            k_grid=(0, 8, 64), n_pcs=8, subgroup_cols=("sex", "age_group"),
            strata_col="era", shuffle_seeds=(101, 102, 103),
        )
        curve = {int(r["k"]): r for r in rep["Gate2"]["curve"]}
        row = {
            "cohort": cid, "overall_status": rep.get("overall_status"),
            "gate1_status": rep["Gate1"]["status"], "gate2_status": rep["Gate2"]["status"],
            "gate2_k0_test_auroc": round(float(curve[0]["tuned_test_auroc"]), 4),
            "gate2_k8_test_auroc": round(float(curve[8]["tuned_test_auroc"]), 4),
            "gate2_k64_test_auroc": round(float(curve[64]["tuned_test_auroc"]), 4),
            "gate3_status": rep["Gate3"]["status"], "gate3_cal_activated": bool(rep["Gate3"]["cal_gate_activated"]),
            "gate4_status": rep["Gate4"]["status"], "gate5_status": rep["Gate5"]["status"],
        }
        tk_rows.append(row)
        print(f"  [Toolkit V14 | {cid}] {row}", flush=True)

    # Clean E5 (NoUndatedHist AND KnownBaseCr)
    df_e5 = pd.read_parquet(R2_CACHE / "route2_mover_master_with_ef1l.parquet")
    e5_ecols = [f"ef1l_emb_{k:04d}" for k in range(1024)]
    E5_all = df_e5[e5_ecols].to_numpy(dtype=np.float32)

    for sp_name, mask_s in [
        ("E5_UCI_MOVER_Clean_NoUndatedHist", np.ones(len(df_e5), dtype=bool)),
        ("E5_UCI_MOVER_Clean_KnownBaseCr", df_e5["pre_t0_base_cr"].notna().to_numpy()),
    ]:
        sub = df_e5.loc[mask_s].reset_index(drop=True)
        X_m = sub[v14m.MOVER_CLEAN_NOHIST_COLS].to_numpy(dtype=np.float32)
        E_m = E5_all[mask_s]
        y_m = sub["primary_outcome"].to_numpy(dtype=int)
        tr_i, ca_i, te_i = v14m.make_split_e5(sub, "primary_outcome", seed=42)
        sp = np.empty(len(sub), dtype=object); sp[tr_i] = "train"; sp[ca_i] = "cal"; sp[te_i] = "test"
        from sklearn.model_selection import StratifiedKFold
        from sklearn.linear_model import LogisticRegression
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_b = np.zeros(len(tr_i)); ca_b = np.zeros(len(ca_i)); te_b = np.zeros(len(te_i))
        for fi, (ft, fv) in enumerate(skf.split(X_m[tr_i], y_m[tr_i])):
            Xf, Xv, Xca, Xte, *_ = v14m.prep_fold_unified(
                X_m[tr_i[ft]], E_m[tr_i[ft]], X_m[tr_i[fv]], E_m[tr_i[fv]],
                X_m[ca_i], E_m[ca_i], X_m[te_i], E_m[te_i], k_max=8, scaling_mode="post_pca_zscore_clip8",
            )
            px_v, px_c, px_t = v14m.fit_xgb_seeds(Xf, y_m[tr_i[ft]], Xv, Xca, Xte, r1m.XGB_GRID[0], fi, xgb_seeds=(42, 43, 44))
            lr = LogisticRegression(C=0.25, solver="lbfgs", max_iter=1000).fit(Xf, y_m[tr_i[ft]])
            oof_b[fv] = 0.7 * px_v + 0.3 * lr.predict_proba(Xv)[:, 1]
            ca_b += (0.7 * px_c + 0.3 * lr.predict_proba(Xca)[:, 1]) / 5.0
            te_b += (0.7 * px_t + 0.3 * lr.predict_proba(Xte)[:, 1]) / 5.0
        co, cc, ct = r1m.platt_cal(oof_b, y_m[tr_i], ca_b, te_b)
        p_base_all = np.zeros(len(y_m), dtype=np.float64)
        p_base_all[tr_i], p_base_all[ca_i], p_base_all[te_i] = co, cc, ct

        out_or_dt = pd.to_datetime(sub["out_or"])
        feat_dt = out_or_dt - pd.to_timedelta(sub["ecg_lead_time_min"], unit="m")
        df_meta = pd.DataFrame({
            "split": sp, "y": y_m, "group_id": sub["MRN"].astype(str).to_numpy(),
            "modality_qc": np.ones(len(sub), dtype=int),
            "feature_time": feat_dt.to_numpy(), "index_time": out_or_dt.to_numpy(),
            "asa_stratum": sub["asa"].fillna(3).astype(int).astype(str).to_numpy(),
            "sex": np.where(sub["sex_male"] == 1, "Male", "Female"),
            "age_group": np.where(sub["age"] >= 65.0, "Age>=65", "Age<65"),
        })
        rep = run_full_five_gate_audit(
            df_meta=df_meta, X_tab=X_m.astype(np.float64), E_mod=E_m.astype(np.float64), p_base=p_base_all,
            k_grid=(0, 8, 64), n_pcs=8, subgroup_cols=("sex", "age_group"),
            strata_col="asa_stratum", shuffle_seeds=(101, 102, 103),
        )
        curve = {int(r["k"]): r for r in rep["Gate2"]["curve"]}
        row = {
            "cohort": sp_name, "overall_status": rep.get("overall_status"),
            "gate1_status": rep["Gate1"]["status"], "gate2_status": rep["Gate2"]["status"],
            "gate2_k0_test_auroc": round(float(curve[0]["tuned_test_auroc"]), 4),
            "gate2_k8_test_auroc": round(float(curve[8]["tuned_test_auroc"]), 4),
            "gate2_k64_test_auroc": round(float(curve[64]["tuned_test_auroc"]), 4),
            "gate3_status": rep["Gate3"]["status"], "gate3_cal_activated": bool(rep["Gate3"]["cal_gate_activated"]),
            "gate4_status": rep["Gate4"]["status"], "gate5_status": rep["Gate5"]["status"],
        }
        tk_rows.append(row)
        print(f"  [Toolkit V14 | {sp_name}] {row}", flush=True)

    pd.DataFrame(tk_rows).to_csv(V14_TABLES / "v14_ext_5cohort_toolkit_gates.csv", index=False)
    print(f"[DONE toolkit shard in {time.time()-t0:.1f}s]", flush=True)


def run_aggregate_shard() -> None:
    """Build ALL final V14 aggregate CSV tables with exact DL + Modified KH + t-PI + LOO."""
    df_all = pd.read_csv(OUT_DIR / "v14_unified_scaling_and_clean_e5_contrasts.csv")
    df_c = pd.read_csv(OUT_DIR / "v14_blockreg_c_logs_by_scaling.csv")

    # 1. Exact cohort characteristics (TRUE paired 7d SCr + clean no-30500 smoking + E5 clean!)
    df_r1, _ = v14m.load_clean_e14()
    df_e5 = pd.read_parquet(R2_CACHE / "route2_mover_master_with_ef1l.parquet")
    coh_rows = []
    for cid, label in [
        ("E1_NonCardiac_Surgical_ICU", "E1: MIMIC-IV Non-Cardiac SICU/TSICU/Neuro-SICU"),
        ("E2_Mixed_MedSurg_ICU",       "E2: MIMIC-IV Mixed MICU/SICU"),
        ("E3_Medical_ICU",             "E3: MIMIC-IV Medical ICU (MICU)"),
        ("E4_Coronary_Care_Unit",      "E4: MIMIC-IV Coronary Care Unit (CCU)"),
    ]:
        sub = df_r1[df_r1["cohort_id"] == cid]
        n_tot = len(sub)
        ev_tot = int(sub["post_t0_major_adverse_30d"].sum())
        tr_sub = sub[sub["outer_split"] == "train"]
        te_sub = sub[sub["outer_split"] == "test"]
        true_paired = float((sub["pre_t0_base_cr"].notna() & sub["has_post_t0_cr_7d"].astype(bool)).mean() * 100.0)
        coh_rows.append({
            "cohort_id": cid, "display_name": label, "hospital": "BIDMC (Boston, USA — Non-CVICU)",
            "ecg_encoder": "12-Lead ECGFounder + CODE + HuBERT",
            "n_total": n_tot, "events_total": ev_tot, "event_rate_pct": round(100.0 * ev_tot / n_tot, 2),
            "events_train": int(tr_sub["post_t0_major_adverse_30d"].sum()),
            "events_test": int(te_sub["post_t0_major_adverse_30d"].sum()),
            "k_adapt": r1m.adaptive_k(int(tr_sub["post_t0_major_adverse_30d"].sum())),
            "age_median": round(float(sub["age_at_admit"].median()), 1),
            "male_pct": round(float(sub["sex_male"].mean() * 100.0), 1),
            "clean_smoking_pct": round(float(sub["smoking"].mean() * 100.0), 2),
            "base_cr_pct": round(float(sub["pre_t0_base_cr"].notna().mean() * 100.0), 2),
            "post7d_cr_pct": round(float(sub["has_post_t0_cr_7d"].mean() * 100.0), 2),
            "true_paired_7d_cr_pct": round(true_paired, 2),
            "n_tabular_features": len(r1m.TABULAR_COLS),
            "ecg_lead_time_median": f"{float(sub['ecg_lead_time_hr'].median()):.2f} h",
        })
    # E5 Clean NoUndatedHist
    tr5, ca5, te5 = v14m.make_split_e5(df_e5, "primary_outcome", seed=42)
    coh_rows.append({
        "cohort_id": "E5_Clean_NoUndatedHist",
        "display_name": "E5: UCI Medical Center MOVER (Clean Time-Verifiable)",
        "hospital": "UCI Medical Center (California, USA)",
        "ecg_encoder": "1-Lead ECGFounder (180->500 Hz)",
        "n_total": len(df_e5), "events_total": int(df_e5["primary_outcome"].sum()),
        "event_rate_pct": round(float(df_e5["primary_outcome"].mean() * 100.0), 2),
        "events_train": int(df_e5.iloc[tr5]["primary_outcome"].sum()),
        "events_test": int(df_e5.iloc[te5]["primary_outcome"].sum()),
        "k_adapt": r1m.adaptive_k(int(df_e5.iloc[tr5]["primary_outcome"].sum())),
        "age_median": round(float(df_e5["age"].median()), 1),
        "male_pct": round(float(df_e5["sex_male"].mean() * 100.0), 1),
        "clean_smoking_pct": np.nan,
        "base_cr_pct": round(float(df_e5["pre_t0_base_cr"].notna().mean() * 100.0), 2),
        "post7d_cr_pct": round(float(df_e5["has_post_op_cr_7d"].mean() * 100.0), 2),
        "true_paired_7d_cr_pct": round(float(df_e5["has_paired_cr_7d"].mean() * 100.0), 2),
        "n_tabular_features": len(v14m.MOVER_CLEAN_NOHIST_COLS),
        "ecg_lead_time_median": f"{float(df_e5['ecg_lead_time_min'].median()):.2f} min",
    })
    pd.DataFrame(coh_rows).to_csv(V14_TABLES / "v14_ext_cohort_characteristics.csv", index=False)

    # 2. E5 2x2 SCr Ascertainment table
    has_b5 = df_e5["pre_t0_base_cr"].notna()
    has_p5 = df_e5["has_post_op_cr_7d"].astype(bool)
    e5_te = df_e5.iloc[te5]
    rows_2x2 = []
    for bv in (True, False):
        for pv in (True, False):
            sub_a = df_e5[(has_b5 == bv) & (has_p5 == pv)]
            sub_t = e5_te[(e5_te["pre_t0_base_cr"].notna() == bv) & (e5_te["has_post_op_cr_7d"].astype(bool) == pv)]
            rows_2x2.append({
                "baseline_scr_present": bv, "post7d_scr_present": pv,
                "n_all": len(sub_a), "pct_all": round(100.0 * len(sub_a) / len(df_e5), 2),
                "primary_events_all": int(sub_a["primary_outcome"].sum()),
                "aki_s13_all": int(sub_a["post_op_aki_s13"].sum()),
                "death_all": int(sub_a["in_hosp_death"].sum()),
                "severe_all": int(sub_a["severe_outcome"].sum()),
                "n_locked_test": len(sub_t), "primary_events_test": int(sub_t["primary_outcome"].sum()),
            })
    pd.DataFrame(rows_2x2).to_csv(V14_TABLES / "v14_ext_e5_scr_2x2_ascertainment.csv", index=False)

    # 3. 5-Cohort Meta + LOO (with Modified Knapp-Hartung df=k-1 & t_{df=k-2} PI) under unified post_pca_zscore_clip8!
    meta5_rows = []
    loo_panel_rows = []
    forest_rows = []
    names5 = r1m.COHORT_ORDER + ["E5_Clean_NoUndatedHist"]
    sub4 = df_all[(df_all["scaling_mode"] == "post_pca_zscore_clip8") & (df_all["encoder"] == "ef12") & (df_all["cohort"].isin(r1m.COHORT_ORDER)) & (df_all["subset_tag"] == "Full_LockedTest")]
    sub5 = df_all[(df_all["scaling_mode"] == "post_pca_zscore_clip8") & (df_all["cohort"] == "E5_Clean_NoUndatedHist") & (df_all["subset_tag"] == "Full_LockedTest")]
    comb5 = pd.concat([sub4, sub5], ignore_index=True)

    for cname, _, _ in v14m.CONTRASTS:
        sc = comb5[comb5["contrast"] == cname].set_index("cohort").loc[names5].reset_index()
        for met, ce, cs, clo, chi, cp in [
            ("delta_auroc", "d_auroc", "d_auroc_se", "d_auroc_lo", "d_auroc_hi", "d_auroc_p_raw"),
            ("delta_logloss", "d_ll", "d_ll_se", "d_ll_lo", "d_ll_hi", "d_ll_p_raw"),
        ]:
            m_all = v14m.dl_and_kh_meta(sc[ce].tolist(), sc[cs].tolist(), names5)
            loo_ests, loo_dl_ps, loo_kh_ps = [], [], []
            for drop_i, drop_nm in enumerate(names5):
                keep_idx = [j for j in range(5) if j != drop_i]
                ml = v14m.dl_and_kh_meta([sc[ce].iloc[j] for j in keep_idx], [sc[cs].iloc[j] for j in keep_idx], [names5[j] for j in keep_idx])
                loo_ests.append(ml["pooled_est"]); loo_dl_ps.append(ml["dl_p"]); loo_kh_ps.append(ml["kh_p"])
                loo_panel_rows.append({
                    "contrast": cname, "metric": met, "omitted_cohort": drop_nm,
                    "loo_est": ml["pooled_est"], "loo_dl_lo": ml["dl_ci_lo"], "loo_dl_hi": ml["dl_ci_hi"],
                    "loo_dl_p": ml["dl_p"], "loo_kh_lo": ml["kh_ci_lo"], "loo_kh_hi": ml["kh_ci_hi"],
                    "loo_kh_p": ml["kh_p"], "loo_I2_pct": ml["I2_pct"],
                })
            meta5_rows.append({
                "contrast": cname, "metric": met, **m_all,
                "loo_est_min": min(loo_ests), "loo_est_max": max(loo_ests),
                "loo_dl_p_max": max(loo_dl_ps), "loo_kh_p_max": max(loo_kh_ps),
            })
            # Forest points
            wts = json.loads(m_all["weights_pct"])
            for _, r in sc.iterrows():
                forest_rows.append({
                    "contrast": cname, "metric": met, "cohort": r["cohort"], "is_pooled": False,
                    "est": r[ce], "se": r[cs], "ci_lo": r[clo], "ci_hi": r[chi],
                    "kh_lo": np.nan, "kh_hi": np.nan, "p_val": r[cp], "weight_pct": wts[r["cohort"]],
                })
            forest_rows.append({
                "contrast": cname, "metric": met, "cohort": "Pooled_5Cohort_RE_KH", "is_pooled": True,
                "est": m_all["pooled_est"], "se": m_all["se_kh"], "ci_lo": m_all["dl_ci_lo"], "ci_hi": m_all["dl_ci_hi"],
                "kh_lo": m_all["kh_ci_lo"], "kh_hi": m_all["kh_ci_hi"], "p_val": m_all["kh_p"], "weight_pct": 100.0,
            })

    pd.DataFrame(meta5_rows).to_csv(V14_TABLES / "v14_ext_5cohort_meta_and_loo.csv", index=False)
    pd.DataFrame(loo_panel_rows).to_csv(V14_TABLES / "v14_ext_5cohort_loo_panel.csv", index=False)
    pd.DataFrame(forest_rows).to_csv(V14_TABLES / "v14_ext_5cohort_forest_points.csv", index=False)

    # 4. Tier 1 (E1-E4 3-Encoder Meta with KH + 4-Cohort Holm) & Tier 2 (E5 6-variants summary) & Scaling Audit
    df_meta = pd.read_csv(OUT_DIR / "v14_unified_knapp_hartung_meta.csv")
    df_meta[df_meta["tier"] == "Tier1_E1_E4_4Cohort"].to_csv(V14_TABLES / "v14_ext_route1_3encoder_meta.csv", index=False)
    df_all[df_all["cohort"].str.startswith("E5_")].to_csv(V14_TABLES / "v14_ext_e5_6variants_contrasts.csv", index=False)
    df_all[df_all["cohort"].isin(r1m.COHORT_ORDER)].to_csv(V14_TABLES / "v14_ext_e14_locked_test_contrasts.csv", index=False)
    df_meta.to_csv(V14_TABLES / "v14_ext_scaling_comparison_meta.csv", index=False)

    # BlockReg C summary by scaling & encoder
    c_summ = df_c.groupby(["scaling_mode", "encoder"]).agg(
        n_folds=("c_tab", "count"),
        med_c_tab=("c_tab", "median"),
        med_c_iso64=("c_iso64", "median"),
        med_c_ecg_block=("c_ecg_block", "median"),
        pct_c_ecg_lt_c_tab=("c_ecg_block", lambda s: round(100.0 * float((s < df_c.loc[s.index, "c_tab"]).mean()), 1)),
        pct_c_ecg_at_floor_1e4=("c_ecg_block", lambda s: round(100.0 * float((s <= 0.00011).mean()), 1)),
    ).reset_index()
    c_summ.to_csv(V14_TABLES / "v14_ext_blockreg_c_scaling_audit.csv", index=False)

    # 5. Pooled 50-unique-split (Primary ECGFounder: 4x10 E1-E4 + 10 E5) & 130-correlated-eval stability!
    st_parts = [pd.read_csv(OUT_DIR / f"v14_e14_10split_{e}_postpca.csv") for e in ("ef12", "code", "hubert")]
    df_st_r1 = pd.concat(st_parts, ignore_index=True)
    df_st_r1.to_csv(V14_TABLES / "v14_ext_e14_10split_stability_postpca.csv", index=False)
    df_st_e5 = pd.read_csv(OUT_DIR / "v14_clean_e5_10split_stability_postpca.csv")
    df_st_e5.to_csv(V14_TABLES / "v14_ext_e5_10split_stability_postpca.csv", index=False)

    e5_main = df_st_e5[df_st_e5["cohort"] == "E5_Clean_NoUndatedHist"].copy()
    e5_main["encoder"] = "ef1l"
    common_cols = ["encoder", "cohort", "regime", "contrast_metric", "n_splits", "wins", "mean", "median", "min", "max"]
    pooled_50 = pd.concat([df_st_r1[df_st_r1["encoder"] == "ef12"][common_cols], e5_main[common_cols]], ignore_index=True)
    pooled_130 = pd.concat([df_st_r1[common_cols], e5_main[common_cols]], ignore_index=True)

    pool_rows = []
    for gname, gdf in [
        ("Primary_ECGFounder_5Cohorts_50unique_splits", pooled_50),
        ("All_4Encoders_5Cohorts_130correlated_evals", pooled_130),
    ]:
        for (reg, cm), grp in gdf.groupby(["regime", "contrast_metric"]):
            tot_n = int(grp["n_splits"].sum())
            tot_w = int(grp["wins"].sum())
            pool_rows.append({
                "pool_group": gname, "regime": reg, "contrast_metric": cm,
                "total_evals": tot_n, "total_wins": tot_w,
                "win_rate_pct": round(100.0 * tot_w / tot_n, 1),
                "mean_of_cohort_means": round(float(grp["mean"].mean()), 5),
                "median_of_cohort_medians": round(float(grp["median"].median()), 5),
                "min_across_all": round(float(grp["min"].min()), 5),
                "max_across_all": round(float(grp["max"].max()), 5),
            })
    df_pool = pd.DataFrame(pool_rows)
    df_pool.to_csv(V14_TABLES / "v14_ext_pooled_50unique_and_130eval_stability.csv", index=False)

    # Also copy E5 lead-time histogram & QC waterfall from V13 aggregate dir (unchanged waveform inputs!)
    v13_agg = ROOT / "03_V13_AGGREGATE_FORENSIC_TABLES"
    for fn in ("v13_ext_mover_leadtime_hist.csv", "v13_ext_mover_qc_waterfall.csv"):
        if (v13_agg / fn).exists():
            pd.read_csv(v13_agg / fn).to_csv(V14_TABLES / fn.replace("v13_", "v14_"), index=False)

    print("\n=== V14 POOLED 50-UNIQUE-SPLIT & 130-CORRELATED-EVAL STABILITY (UNIFIED POST-PCA Z-SCORE) ===")
    print(df_pool[df_pool["contrast_metric"].isin([
        "Direct_8C_vs_Fix64_dAUC", "Direct_8C_vs_Fix64_dLL",
        "R1_8LF_vs_Fix64_dAUC", "R1_8LF_vs_Fix64_dLL",
        "R2a_AdLF_vs_Fix64_dAUC", "R2a_AdLF_vs_Fix64_dLL",
        "R3a_BlkLR8_vs_IsoLR64_dAUC", "R3a_BlkLR8_vs_IsoLR64_dLL",
        "R3c_DownwtXGB_vs_FixXGB64_dAUC", "R3c_DownwtXGB_vs_FixXGB64_dLL",
        "R1_8LF_vs_Tab0_dAUC", "R1_8LF_vs_Tab0_dLL",
    ])].to_string(index=False))

    print("\n=== V14 REGIME A (NATURAL EVENTS): R2a_AdLF_vs_R1_8LF ON E1-E4 (k_adapt != 8!) ===")
    r2_vs_r1 = df_st_r1[(df_st_r1["regime"] == "Regime_A_Natural") & (df_st_r1["contrast_metric"].str.startswith("R2a_AdLF_vs_R1_8LF"))]
    print(r2_vs_r1[["encoder", "cohort", "k_adapt_med", "contrast_metric", "wins", "mean", "median"]].to_string(index=False))
    print("\n[V14 AGGREGATE TABLES BUILT CLEANLY IN:", V14_TABLES, "]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True, choices=["ef12", "code", "hubert", "toolkit", "aggregate"])
    args = ap.parse_args()
    if args.shard in ("ef12", "code", "hubert"):
        run_e14_stab_encoder(args.shard)
    elif args.shard == "toolkit":
        run_toolkit_shard()
    elif args.shard == "aggregate":
        run_aggregate_shard()


if __name__ == "__main__":
    main()
