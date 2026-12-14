#!/usr/bin/env python3
"""
05_run_route2_mover_blind_confirmatory.py

Executes the SHA-256 hash-locked FROZEN_ROUTE2_MOVER_PROTOCOL.json blind confirmatory
validation on UCI Medical Center MOVER (true 3rd independent US hospital, California;
1-Lead ECGFounder 1,024-d, 0% MOVER overlap):
  - Primary outcome: In-hospital death OR 7-day KDIGO Stage 1-3 SCr AKI (all-comers AND
    paired-SCr-tested sensitivity + severe Stage 2-3/death secondary endpoint)
  - Locked 60/20/20 test contrasts (2,000 paired patient bootstraps):
      R1 (8-PC Gated LF), R1b (8-PC Fixed g=1), R1c (8-PC Direct Concat),
      R2a/R2b (Adaptive k* = clip(floor(N_ev/20), 4, 16)),
      R3a (BlockReg_LR_8cfg vs IsoLR 64-PC),
      R3b/R3c (BlockWeight_XGB & StrongDownwt_XGB vs Tuned XGB 64-PC)
  - 10-split repeated patient-isolated stability audit in BOTH:
      * Regime A: Natural full MOVER cohort (seeds 101..110)
      * Regime B: Matched low-event surgical handover (N_events_train = 175, seeds 201..210)
  - Unmodified handover_dim_audit v1.1.0 five-gate automated decision audit
  - Cross-hospital DerSimonian-Laird 5-cohort Meta-Analysis (Route 1 E1..E4 + Route 2 UCI MOVER)
"""
from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

warnings.filterwarnings("ignore")

ROOT = Path(r"./Study43_External_Confirmatory")
PROTO_PATH = ROOT / "00_FROZEN_PROTOCOL" / "FROZEN_ROUTE2_MOVER_PROTOCOL.json"
PROTO_SHA_PATH = ROOT / "00_FROZEN_PROTOCOL" / "FROZEN_ROUTE2_MOVER_PROTOCOL.json.sha256"
CACHE = ROOT / "02_ROUTE2_UCI_MOVER_PROBE" / "cache"
OUT = ROOT / "02_ROUTE2_UCI_MOVER_PROBE" / "results"
OUT.mkdir(parents=True, exist_ok=True)
ROUTE1_RES = ROOT / "01_ROUTE1_MIMIC_NONCVICU" / "results"

# Import exact locked modeling & bootstrap helpers from Route 1 script (100% identical algorithms!)
sys.path.insert(0, str(ROOT / "01_ROUTE1_MIMIC_NONCVICU"))
import importlib
r1_mod = importlib.import_module("03_run_route1_blind_confirmatory")

TOOLKIT_DIR = Path(r"./Software_Toolkit_handover_dim_audit")

MOVER_TAB_COLS = [
    "age", "sex_male", "height_cm", "weight_kg", "bmi", "asa", "is_inpatient", "or_duration_min",
    "htn", "dm", "ckd", "copd", "pad", "prior_mi", "chf", "dyslipidemia", "prior_af", "liver_disease",
    "pre_creatinine", "pre_bun", "pre_hemoglobin", "pre_sodium", "pre_potassium", "pre_glucose",
    "pre_bicarb", "pre_chloride", "pre_anion_gap", "pre_calcium", "pre_bilirubin", "pre_t0_base_cr",
    "ecg_lead_time_min", "ecg_10s_hr", "hr_mean", "hr_std", "end15m_hr_mean",
    "has_art_line", "map_mean", "map_min", "map_max", "map_std", "end15m_map_mean",
    "twa_map_lt65", "min_map_lt65",
]

CONTRASTS = [
    ("R1_8PC_Gated_LF_vs_Naive_Fixed64",        "r1_8pc_gated_lf",        "naive_fixed64"),
    ("R1_8PC_Gated_LF_vs_Naive_TunedOptBlend64","r1_8pc_gated_lf",        "naive_tuned_optblend64"),
    ("R1_8PC_Gated_LF_vs_Tabular_k0",           "r1_8pc_gated_lf",        "tab_fixed70_30"),
    ("R1_8PC_Gated_LF_vs_8PC_Fixed_g1",         "r1_8pc_gated_lf",        "r1b_8pc_fixed_g1"),
    ("R1_8PC_Gated_LF_vs_8PC_DirectConcat",     "r1_8pc_gated_lf",        "r1c_8pc_concat"),
    ("R2a_Adapt_Gated_LF_vs_Naive_Fixed64",     "r2a_adapt_gated_lf",     "naive_fixed64"),
    ("R2b_Adapt_Concat_vs_Naive_Fixed64",       "r2b_adapt_concat",       "naive_fixed64"),
    ("R3a_BlockReg_LR8_vs_Naive_IsoLR64",       "r3a_blockreg_lr_8cfg",   "naive_iso_lr64"),
    ("R3a_BlockReg_LR8_vs_Tuned_LR_k0",         "r3a_blockreg_lr_8cfg",   "iso_lr_k0"),
    ("R3b_BlockWeight_XGB_vs_Naive_TunedXGB64", "r3b_blockweight_xgb",    "naive_tuned_xgb64"),
    ("R3c_StrongDownwt_XGB_vs_Naive_TunedXGB64","r3c_strongdownwt_xgb",   "naive_tuned_xgb64"),
]


def run_mover_toolkit(df_m: pd.DataFrame, X_m: np.ndarray, E_m: np.ndarray, p_base_all: np.ndarray, sp: np.ndarray) -> dict:
    sys.path.insert(0, str(TOOLKIT_DIR))
    from handover_dim_audit import run_full_five_gate_audit

    out_or_dt = pd.to_datetime(df_m["out_or"])
    feat_dt = out_or_dt - pd.to_timedelta(df_m["ecg_lead_time_min"], unit="m")
    df_meta = pd.DataFrame({
        "split": sp,
        "y": df_m["primary_outcome"].to_numpy(dtype=int),
        "group_id": df_m["MRN"].astype(str).to_numpy(),
        "modality_qc": np.ones(len(df_m), dtype=int),
        "feature_time": feat_dt.to_numpy(),
        "index_time": out_or_dt.to_numpy(),
        "asa_stratum": df_m["asa"].fillna(3).astype(int).astype(str).to_numpy(),
        "sex": np.where(df_m["sex_male"] == 1, "Male", "Female"),
        "age_group": np.where(df_m["age"] >= 65.0, "Age>=65", "Age<65"),
    })
    rep = run_full_five_gate_audit(
        df_meta=df_meta, X_tab=X_m.astype(np.float64), E_mod=E_m.astype(np.float64), p_base=p_base_all,
        k_grid=(0, 8, 64), n_pcs=8, subgroup_cols=("sex", "age_group"),
        strata_col="asa_stratum", shuffle_seeds=(101, 102, 103),
    )
    curve = {int(r["k"]): r for r in rep["Gate2"]["curve"]}
    return {
        "cohort": "E5_UCI_MOVER_ExternalHospital",
        "overall_status": rep.get("overall_status"),
        "gate1_status": rep["Gate1"]["status"],
        "gate2_status": rep["Gate2"]["status"],
        "gate2_k0_test_auroc": round(float(curve[0]["tuned_test_auroc"]), 4),
        "gate2_k8_test_auroc": round(float(curve[8]["tuned_test_auroc"]), 4),
        "gate2_k64_test_auroc": round(float(curve[64]["tuned_test_auroc"]), 4),
        "gate3_status": rep["Gate3"]["status"],
        "gate3_cal_activated": bool(rep["Gate3"]["cal_gate_activated"]),
        "gate4_status": rep["Gate4"]["status"],
        "gate5_status": rep["Gate5"]["status"],
    }


def main() -> None:
    t0 = time.time()
    proto_sha = hashlib.sha256(PROTO_PATH.read_bytes()).hexdigest()
    expected_sha = PROTO_SHA_PATH.read_text(encoding="utf-8").splitlines()[0].split()[0]
    assert proto_sha == expected_sha, "ROUTE 2 PROTOCOL TAMPERED!"
    print(f"[ROUTE 2 PROTOCOL LOCK VERIFIED] SHA-256 = {proto_sha}", flush=True)

    df = pd.read_parquet(CACHE / "route2_mover_master_with_ef1l.parquet")
    ecols = [f"ef1l_emb_{k:04d}" for k in range(1024)]
    X_all = df[MOVER_TAB_COLS].to_numpy(dtype=np.float32)
    E_all = df[ecols].to_numpy(dtype=np.float32)
    y_all = df["primary_outcome"].to_numpy(dtype=int)
    print(
        f"Loaded UCI MOVER external hospital master: N={len(df):,} unique patients | "
        f"primary_events={int(y_all.sum())} ({100*y_all.mean():.2f}%) | "
        f"paired_7d_cr={100*df['has_paired_cr_7d'].mean():.1f}% | "
        f"has_art_line={100*df['has_art_line'].mean():.1f}% | "
        f"median_ecg_lead={df['ecg_lead_time_min'].median():.2f} min",
        flush=True,
    )

    # Deterministic 60/20/20 patient-isolated split (seed=42, ASA x outcome)
    strat = df["asa"].fillna(3).astype(int).astype(str) + "_" + df["primary_outcome"].astype(str)
    if (strat.value_counts() < 5).any():
        strat = df["primary_outcome"].astype(str)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    dev_i, te_i = next(sss1.split(X_all, strat))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_r, ca_r = next(sss2.split(X_all[dev_i], strat.iloc[dev_i]))
    tr_i, ca_i = dev_i[tr_r], dev_i[ca_r]
    sp = np.empty(len(df), dtype=object)
    sp[tr_i] = "train"; sp[ca_i] = "cal"; sp[te_i] = "test"

    # 1. Locked 60/20/20 primary confirmatory evaluation
    t_l = time.time()
    preds_te, minfo = r1_mod.run_locked_suite_single_split(X_all, E_all, y_all, tr_i, ca_i, te_i, full_tuning=True, xgb_seeds=(42, 43, 44))
    y_te = y_all[te_i]
    m_aucs = {k: round(float(roc_auc_score(y_te, preds_te[k])), 5) for k in preds_te}
    m_lls = {k: round(float(log_loss(y_te, preds_te[k])), 5) for k in preds_te}
    print(
        f"[UCI MOVER LOCKED TEST] N={len(df)} (ev_tr={minfo['events_train']}, k*={minfo['k_adapt']}, ev_te={int(y_te.sum())}) "
        f"| Tab={m_aucs['tab_fixed70_30']:.4f} | Fix64={m_aucs['naive_fixed64']:.4f} | TunOpt64={m_aucs['naive_tuned_optblend64']:.4f} "
        f"| R1_8LF={m_aucs['r1_8pc_gated_lf']:.4f} | R2a_AdLF={m_aucs['r2a_adapt_gated_lf']:.4f} "
        f"| IsoLR64={m_aucs['naive_iso_lr64']:.4f} -> BlkLR8={m_aucs['r3a_blockreg_lr_8cfg']:.4f} "
        f"| TunXGB64={m_aucs['naive_tuned_xgb64']:.4f} -> BlkXGB={m_aucs['r3b_blockweight_xgb']:.4f} ({time.time()-t_l:.1f}s)",
        flush=True,
    )

    locked_rows = []
    for cname, k_new, k_ref in CONTRASTS:
        rb = r1_mod.paired_bootstrap_delta(y_te, preds_te[k_new], preds_te[k_ref], n_boot=2000, seed=42)
        locked_rows.append({
            "encoder": "ef1l",
            "cohort": "E5_UCI_MOVER_ExternalHospital",
            "analysis_subset": "All_Comers_Primary",
            "contrast": cname,
            "n_test": int(len(y_te)),
            "events_train": minfo["events_train"],
            "events_test": int(y_te.sum()),
            "k_adapt": minfo["k_adapt"],
            "auroc_new": m_aucs[k_new],
            "auroc_ref": m_aucs[k_ref],
            "d_auroc": rb["delta_auroc"]["est"],
            "d_auroc_se": rb["delta_auroc"]["se"],
            "d_auroc_lo": rb["delta_auroc"]["ci_lo"],
            "d_auroc_hi": rb["delta_auroc"]["ci_hi"],
            "d_auroc_p_raw": rb["delta_auroc"]["p_raw"],
            "ll_new": m_lls[k_new],
            "ll_ref": m_lls[k_ref],
            "d_ll": rb["delta_logloss"]["est"],
            "d_ll_se": rb["delta_logloss"]["se"],
            "d_ll_lo": rb["delta_logloss"]["ci_lo"],
            "d_ll_hi": rb["delta_logloss"]["ci_hi"],
            "d_ll_p_raw": rb["delta_logloss"]["p_raw"],
            "r1_gamma_star": minfo["r1_gamma_star"],
            "r2_gamma_star": minfo["r2_gamma_star"],
        })

    # Sensitivity: Paired 7-day SCr-tested subgroup on locked test (exact same locked models!)
    paired_te_mask = (df["has_paired_cr_7d"].to_numpy()[te_i] == 1)
    if int(y_te[paired_te_mask].sum()) >= 20:
        yp = y_te[paired_te_mask]
        for cname, k_new, k_ref in [
            ("R1_8PC_Gated_LF_vs_Naive_TunedOptBlend64", "r1_8pc_gated_lf", "naive_tuned_optblend64"),
            ("R1_8PC_Gated_LF_vs_Naive_Fixed64", "r1_8pc_gated_lf", "naive_fixed64"),
            ("R1_8PC_Gated_LF_vs_Tabular_k0", "r1_8pc_gated_lf", "tab_fixed70_30"),
            ("R3a_BlockReg_LR8_vs_Naive_IsoLR64", "r3a_blockreg_lr_8cfg", "naive_iso_lr64"),
            ("R3b_BlockWeight_XGB_vs_Naive_TunedXGB64", "r3b_blockweight_xgb", "naive_tuned_xgb64"),
        ]:
            rb = r1_mod.paired_bootstrap_delta(yp, preds_te[k_new][paired_te_mask], preds_te[k_ref][paired_te_mask], n_boot=2000, seed=42)
            locked_rows.append({
                "encoder": "ef1l",
                "cohort": "E5_UCI_MOVER_ExternalHospital",
                "analysis_subset": "Paired_7d_SCr_Tested_TestSubset",
                "contrast": cname,
                "n_test": int(paired_te_mask.sum()),
                "events_train": minfo["events_train"],
                "events_test": int(yp.sum()),
                "k_adapt": minfo["k_adapt"],
                "auroc_new": round(float(roc_auc_score(yp, preds_te[k_new][paired_te_mask])), 5),
                "auroc_ref": round(float(roc_auc_score(yp, preds_te[k_ref][paired_te_mask])), 5),
                "d_auroc": rb["delta_auroc"]["est"],
                "d_auroc_se": rb["delta_auroc"]["se"],
                "d_auroc_lo": rb["delta_auroc"]["ci_lo"],
                "d_auroc_hi": rb["delta_auroc"]["ci_hi"],
                "d_auroc_p_raw": rb["delta_auroc"]["p_raw"],
                "ll_new": round(float(log_loss(yp, preds_te[k_new][paired_te_mask])), 5),
                "ll_ref": round(float(log_loss(yp, preds_te[k_ref][paired_te_mask])), 5),
                "d_ll": rb["delta_logloss"]["est"],
                "d_ll_se": rb["delta_logloss"]["se"],
                "d_ll_lo": rb["delta_logloss"]["ci_lo"],
                "d_ll_hi": rb["delta_logloss"]["ci_hi"],
                "d_ll_p_raw": rb["delta_logloss"]["p_raw"],
                "r1_gamma_star": minfo["r1_gamma_star"],
                "r2_gamma_star": minfo["r2_gamma_star"],
            })

    # 2. Toolkit v1.1.0 audit
    tk_res = run_mover_toolkit(df, X_all, E_all, minfo["p_base_all"], sp)
    print(f"  [Toolkit v1.1.0 | UCI MOVER] {tk_res}", flush=True)

    # 3. 10-Split Repeated Patient-Isolated Stability Audit (Regime A Natural + Regime B LowEvent 175 if natural ev_tr > 175)
    regimes = [("Regime_A_Natural", None, 101)]
    if minfo["events_train"] > 175:
        regimes.append(("Regime_B_LowEvent_175", 175, 201))

    stability_rows = []
    for regime_name, target_ev, seed_base in regimes:
        sm = {
            "R1_8LF_vs_Fix64_dAUC": [], "R1_8LF_vs_Fix64_dLL": [],
            "R1_8LF_vs_Tab0_dAUC": [], "R1_8LF_vs_Tab0_dLL": [],
            "R1_8LF_vs_8g1_dAUC": [], "R1_8LF_vs_8Concat_dAUC": [],
            "R2a_AdLF_vs_Fix64_dAUC": [], "R2a_AdLF_vs_Fix64_dLL": [],
            "R2b_AdConcat_vs_Fix64_dAUC": [], "R2b_AdConcat_vs_Fix64_dLL": [],
            "R3a_BlkLR8_vs_IsoLR64_dAUC": [], "R3a_BlkLR8_vs_IsoLR64_dLL": [],
            "R3c_DownwtXGB_vs_FixXGB64_dAUC": [], "R3c_DownwtXGB_vs_FixXGB64_dLL": [],
        }
        for si in range(10):
            sd = seed_base + si
            s1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=sd)
            di, ts = next(s1.split(X_all, y_all))
            s2 = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=sd)
            trr, car = next(s2.split(X_all[di], y_all[di]))
            trs, cas = di[trr], di[car]
            if target_ev is not None:
                trs = r1_mod.make_low_event_subsample(trs, y_all, target_ev, seed=sd + 1000)
            pts, _ = r1_mod.run_locked_suite_single_split(X_all, E_all, y_all, trs, cas, ts, full_tuning=False, xgb_seeds=(42,))
            ys = y_all[ts]
            au = {k: float(roc_auc_score(ys, pts[k])) for k in pts}
            ll = {k: float(log_loss(ys, pts[k])) for k in pts}
            sm["R1_8LF_vs_Fix64_dAUC"].append(au["r1_8pc_gated_lf"] - au["naive_fixed64"])
            sm["R1_8LF_vs_Fix64_dLL"].append(ll["r1_8pc_gated_lf"] - ll["naive_fixed64"])
            sm["R1_8LF_vs_Tab0_dAUC"].append(au["r1_8pc_gated_lf"] - au["tab_fixed70_30"])
            sm["R1_8LF_vs_Tab0_dLL"].append(ll["r1_8pc_gated_lf"] - ll["tab_fixed70_30"])
            sm["R1_8LF_vs_8g1_dAUC"].append(au["r1_8pc_gated_lf"] - au["r1b_8pc_fixed_g1"])
            sm["R1_8LF_vs_8Concat_dAUC"].append(au["r1_8pc_gated_lf"] - au["r1c_8pc_concat"])
            sm["R2a_AdLF_vs_Fix64_dAUC"].append(au["r2a_adapt_gated_lf"] - au["naive_fixed64"])
            sm["R2a_AdLF_vs_Fix64_dLL"].append(ll["r2a_adapt_gated_lf"] - ll["naive_fixed64"])
            sm["R2b_AdConcat_vs_Fix64_dAUC"].append(au["r2b_adapt_concat"] - au["naive_fixed64"])
            sm["R2b_AdConcat_vs_Fix64_dLL"].append(ll["r2b_adapt_concat"] - ll["naive_fixed64"])
            sm["R3a_BlkLR8_vs_IsoLR64_dAUC"].append(au["r3a_blockreg_lr_8cfg"] - au["naive_iso_lr64"])
            sm["R3a_BlkLR8_vs_IsoLR64_dLL"].append(ll["r3a_blockreg_lr_8cfg"] - ll["naive_iso_lr64"])
            sm["R3c_DownwtXGB_vs_FixXGB64_dAUC"].append(au["r3c_strongdownwt_xgb"] - au["fixed_xgb64"])
            sm["R3c_DownwtXGB_vs_FixXGB64_dLL"].append(ll["r3c_strongdownwt_xgb"] - ll["fixed_xgb64"])

        for mkey, vals in sm.items():
            arr = np.asarray(vals, dtype=float)
            is_ll = mkey.endswith("_dLL")
            wins = int(np.sum(arr < 0.0)) if is_ll else int(np.sum(arr > 0.0))
            worst_q = float(np.quantile(arr, 0.95)) if is_ll else float(np.quantile(arr, 0.05))
            stability_rows.append({
                "encoder": "ef1l",
                "cohort": "E5_UCI_MOVER_ExternalHospital",
                "regime": regime_name,
                "contrast_metric": mkey,
                "n_splits": len(arr),
                "wins": wins,
                "win_rate_pct": round(100.0 * wins / len(arr), 1),
                "mean": round(float(np.mean(arr)), 5),
                "sd": round(float(np.std(arr, ddof=1)), 5),
                "median": round(float(np.median(arr)), 5),
                "worst_5pct_or_95pct": round(worst_q, 5),
                "min": round(float(np.min(arr)), 5),
                "max": round(float(np.max(arr)), 5),
            })
        print(
            f"  [UCI MOVER Stability {regime_name}] "
            f"R1>Fix64 AUC {int(np.sum(np.array(sm['R1_8LF_vs_Fix64_dAUC'])>0))}/10 ({np.mean(sm['R1_8LF_vs_Fix64_dAUC']):+.4f}) "
            f"LL {int(np.sum(np.array(sm['R1_8LF_vs_Fix64_dLL'])<0))}/10 ({np.mean(sm['R1_8LF_vs_Fix64_dLL']):+.4f}) | "
            f"BlkLR8>IsoLR64 AUC {int(np.sum(np.array(sm['R3a_BlkLR8_vs_IsoLR64_dAUC'])>0))}/10 ({np.mean(sm['R3a_BlkLR8_vs_IsoLR64_dAUC']):+.4f}) | "
            f"DownwtXGB>FixXGB64 AUC {int(np.sum(np.array(sm['R3c_DownwtXGB_vs_FixXGB64_dAUC'])>0))}/10 ({np.mean(sm['R3c_DownwtXGB_vs_FixXGB64_dAUC']):+.4f})",
            flush=True,
        )

    df_loc = pd.DataFrame(locked_rows)
    df_stb = pd.DataFrame(stability_rows)
    df_loc.to_csv(OUT / "route2_mover_locked_test_contrasts.csv", index=False)
    df_stb.to_csv(OUT / "route2_mover_10split_stability.csv", index=False)

    # 4. Cross-Hospital 5-Cohort Random-Effects Meta-Analysis (Route 1 E1..E4 ef12 + Route 2 UCI MOVER ef1l)
    r1_loc = pd.read_csv(ROUTE1_RES / "route1_locked_test_confirmatory_contrasts.csv")
    r1_ef12 = r1_loc[r1_loc["encoder"] == "ef12"].copy()
    r2_prim = df_loc[df_loc["analysis_subset"] == "All_Comers_Primary"].copy()
    meta_5cohort = {}
    for cname, _, _ in CONTRASTS:
        s1 = r1_ef12[r1_ef12["contrast"] == cname]
        s2 = r2_prim[r2_prim["contrast"] == cname]
        ests_a = list(s1["d_auroc"]) + list(s2["d_auroc"])
        ses_a = list(s1["d_auroc_se"]) + list(s2["d_auroc_se"])
        ests_l = list(s1["d_ll"]) + list(s2["d_ll"])
        ses_l = list(s1["d_ll_se"]) + list(s2["d_ll_se"])
        meta_5cohort[cname] = {
            "meta_5cohort_delta_auroc": r1_mod.dersimonian_laird_meta(ests_a, ses_a),
            "meta_5cohort_delta_logloss": r1_mod.dersimonian_laird_meta(ests_l, ses_l),
        }

    summary = {
        "protocol_sha256": proto_sha,
        "cohort": "E5_UCI_MOVER_ExternalHospital",
        "n_total": int(len(df)),
        "events_total": int(y_all.sum()),
        "events_train": minfo["events_train"],
        "events_test": int(y_te.sum()),
        "k_adapt": minfo["k_adapt"],
        "paired_7d_cr_pct": round(float(df["has_paired_cr_7d"].mean() * 100), 2),
        "has_art_line_pct": round(float(df["has_art_line"].mean() * 100), 2),
        "locked_test_aurocs": m_aucs,
        "locked_test_loglosses": m_lls,
        "toolkit_v110": tk_res,
        "meta_5cohort_ECGFounder_Route1_plus_Route2": meta_5cohort,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (OUT / "route2_mover_confirmatory_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ROUTE 2 UCI MOVER CONFIRMATORY COMPLETE in {time.time()-t0:.1f}s] Saved to {OUT}")


if __name__ == "__main__":
    main()
