#!/usr/bin/env python3
# Archived V14.4 (v4.4.1) clean blood-only E5 recomputation script (runs all 7 E5 branches including Pre-IN_OR blood-only labs and Serum 2160-0-only sensitivity, plus downstream 5-cohort meta; supersedes legacy 6-branch v14_02 E5 call).
"""
v14_4_02_recompute_clean_e5_and_meta.py

Recomputes ONLY affected UCI MOVER (E5) analyses & downstream 5-cohort synthesis using the
strictly blood-only LOINC MOVER cohort (2160-0 + 38483-4 creatinine; zero urine/body-fluid/pCO2
fallback) PLUS all newly waveform-matched patients from the 72 newly eligible surgical patients.
Keeps Discovery (N=10,766), E1-E4 (N=12,899), and Same-Cohort Paired (n=2,930) 100% FROZEN!
Writes all updated strictly aggregate non-patient CSVs (max <= 400 rows) directly into
Study43_V14_4_Master_20261215\05_LOCKED_TABLES_AND_RESULTS\data_layers_csv\.
"""
from __future__ import annotations

import gc
import importlib.util
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("STUDY43_EXT_ROOT", "work/external_confirmatory"))
OLD_R2_CACHE = ROOT / "02_ROUTE2_UCI_MOVER_PROBE" / "cache"
V14_REAUDIT = ROOT / "04_V14_FORENSIC_REAUDIT"
V14_4_DIR = ROOT / "05_V14_4_BLOOD_ONLY_MOVER"
V14_3_DL = Path(os.environ.get("STUDY43_PRIOR_DL", "aggregate_results/data_layers_csv"))
V14_4_MASTER = Path(os.environ.get("STUDY43_MASTER_DIR", "."))
V14_4_DL = V14_4_MASTER / "05_LOCKED_TABLES_AND_RESULTS" / "data_layers_csv"
V14_4_RES = V14_4_MASTER / "05_LOCKED_TABLES_AND_RESULTS" / "results_locked"

_THIS_DIR = Path(__file__).resolve().parent
_SCRIPTS_V12_DIR = _THIS_DIR.parent
_CODE_ROOT_DIR = _SCRIPTS_V12_DIR.parent
for _p in (
    _THIS_DIR,
    _SCRIPTS_V12_DIR,
    _CODE_ROOT_DIR / "handover_dim_audit",
    _CODE_ROOT_DIR / "Software_Toolkit_handover_dim_audit",
    ROOT / "01_ROUTE1_MIMIC_NONCVICU",
    V14_REAUDIT,
    V14_4_MASTER / "06_CODE_AND_WINDOWS_SCRIPTS" / "handover_dim_audit",
    V14_4_MASTER / "06_CODE_AND_WINDOWS_SCRIPTS" / "scripts_v12",
):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import importlib
r1m = importlib.import_module("03_run_route1_blind_confirmatory")
try:
    v14m = importlib.import_module("v14_02_test_unified_scaling_and_clean_e5")
except ModuleNotFoundError:
    v14m = importlib.import_module("02_test_unified_scaling_and_clean_e5")
v143_p2 = importlib.import_module("v14_3_02_external_fulld_and_singlefactor_scaling")
from handover_dim_audit.gates import run_full_five_gate_audit  # noqa: E402


def build_clean_e5_master() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Combine blood-only clinical eligible (32,729) with original + newly matched waveforms."""
    clin = pd.read_parquet(V14_4_DIR / "mover_clinical_blood_only_eligible.parquet")
    clin["MRN"] = clin["MRN"].astype(str)
    clin["PAT_ID"] = clin["PAT_ID"].astype(str)

    # Load original 3 shards + newly eligible waveform matches (strict shard 1->2->3 order)
    old_parts = [pd.read_parquet(OLD_R2_CACHE / f"mover_wave_emb_part{sh}.parquet") for sh in (1, 2, 3)]
    df_w = pd.concat(old_parts, ignore_index=True)
    df_w["MRN"] = df_w["MRN"].astype(str)
    df_w["PAT_ID"] = df_w["PAT_ID"].astype(str)
    df_w = df_w.drop_duplicates("MRN", keep="first")
    n_orig_w = len(df_w)

    new_w_p = V14_4_DIR / "newly_elig_wave_emb_all.parquet"
    n_new_added = 0
    new_mrns_added: list[str] = []
    if new_w_p.exists():
        df_nw = pd.read_parquet(new_w_p)
        df_nw["MRN"] = df_nw["MRN"].astype(str)
        df_nw["PAT_ID"] = df_nw["PAT_ID"].astype(str)
        df_nw = df_nw[~df_nw["MRN"].isin(set(df_w["MRN"]))].copy()
        n_new_added = len(df_nw)
        new_mrns_added = sorted(df_nw["MRN"].tolist())
        df_w = pd.concat([df_w, df_nw], ignore_index=True).drop_duplicates("MRN", keep="first")

    master = clin.merge(df_w, on=["MRN", "PAT_ID"], how="inner").reset_index(drop=True)
    assert master["MRN"].nunique() == len(master)
    assert float(master["ecg_lead_time_min"].min()) >= 0.0
    assert int(((master["pre_creatinine"] < 0.1) | (master["pre_creatinine"] > 25.0)).sum()) == 0
    assert int((master["pre_t0_base_cr"].fillna(0.0) >= 4.0).sum()) == 0

    master.to_parquet(V14_4_DIR / "route2_mover_blood_only_master_with_ef1l.parquet", index=False)

    # Audit newly added waveform-matched patients
    sub_new = master[master["MRN"].isin(set(new_mrns_added))]
    lt_min = master["ecg_lead_time_min"].to_numpy(dtype=float)
    lt_sec = lt_min * 60.0
    info = {
        "n_orig_wave_patients": int(n_orig_w),
        "n_newly_eligible_wave_added": int(n_new_added),
        "n_final_clean_blood_e5": int(len(master)),
        "new_added_primary_events": int(sub_new["primary_outcome"].sum()) if len(sub_new) else 0,
        "new_added_severe_events": int(sub_new["severe_outcome"].sum()) if len(sub_new) else 0,
        "new_added_paired_7d_scr": int(sub_new["has_paired_cr_7d"].sum()) if len(sub_new) else 0,
        "new_added_known_base_cr": int(sub_new["pre_t0_base_cr"].notna().sum()) if len(sub_new) else 0,
        "final_primary_events": int(master["primary_outcome"].sum()),
        "final_primary_rate_pct": round(100.0 * float(master["primary_outcome"].mean()), 2),
        "final_aki_s13_events": int(master["post_op_aki_s13"].sum()),
        "final_in_hosp_death": int(master["in_hosp_death"].sum()),
        "final_severe_events": int(master["severe_outcome"].sum()),
        "final_severe_rate_pct": round(100.0 * float(master["severe_outcome"].mean()), 2),
        "final_primary_events_serum2160_only": int(master["primary_outcome_2160"].sum()),
        "final_severe_events_serum2160_only": int(master["severe_outcome_2160"].sum()),
        "final_known_base_cr_n": int(master["pre_t0_base_cr"].notna().sum()),
        "final_paired_7d_scr_n": int(master["has_paired_cr_7d"].sum()),
        "final_paired_7d_scr_pct": round(100.0 * float(master["has_paired_cr_7d"].mean()), 2),
        "final_has_art_line_pct": round(100.0 * float(master["has_art_line"].mean()), 2),
        "final_pre_cr_min_max": [float(master["pre_creatinine"].min()), float(master["pre_creatinine"].max())],
        "lead_time_sec_min": round(float(np.min(lt_sec)), 2),
        "lead_time_min_p25": round(float(np.percentile(lt_min, 25)), 3),
        "lead_time_min_median": round(float(np.median(lt_min)), 3),
        "lead_time_min_p75": round(float(np.percentile(lt_min, 75)), 3),
        "pct_ge_10s": round(100.0 * float(np.mean(lt_sec >= 10.0)), 2),
        "pct_ge_60s": round(100.0 * float(np.mean(lt_sec >= 60.0)), 2),
        "shard_counts": {int(k): int(v) for k, v in master["wave_shard"].value_counts().sort_index().items()},
    }
    print("=== CLEAN BLOOD-ONLY E5 MASTER BUILT ===", flush=True)
    print(json.dumps(info, indent=2), flush=True)
    return master, info


def main() -> None:
    t0 = time.time()
    df_e5, e5_info = build_clean_e5_master()
    e5_ecols = [f"ef1l_emb_{k:04d}" for k in range(1024)]
    E5_all = df_e5[e5_ecols].to_numpy(dtype=np.float32)

    # ------------------------------------------------------------------
    # BLOCK A: Recompute V14 E5 6 variants + 2 original-model subsets + Serum2160 sensitivity
    # ------------------------------------------------------------------
    print("\n=== BLOCK A: E5 VARIANTS (POST-PCA & RAW-PCA) ===", flush=True)
    e5_specs = [
        ("E5_Clean_NoUndatedHist",        np.ones(len(df_e5), dtype=bool),                   v14m.MOVER_CLEAN_NOHIST_COLS,         "primary_outcome"),
        ("E5_Clean_NoHist_NoECGHR",       np.ones(len(df_e5), dtype=bool),                   v14m.MOVER_CLEAN_NOHIST_NOECGHR_COLS, "primary_outcome"),
        ("E5_Clean_NoHist_PreInORLabs",   np.ones(len(df_e5), dtype=bool),                   v14m.MOVER_CLEAN_PREINOR_COLS,        "primary_outcome"),
        ("E5_Clean_NoHist_KnownBaseCr",   df_e5["pre_t0_base_cr"].notna().to_numpy(),        v14m.MOVER_CLEAN_NOHIST_COLS,         "primary_outcome"),
        ("E5_Clean_NoHist_Paired7dSCr",   df_e5["has_paired_cr_7d"].astype(bool).to_numpy(), v14m.MOVER_CLEAN_NOHIST_COLS,         "primary_outcome"),
        ("E5_Clean_NoHist_SevereOutcome", np.ones(len(df_e5), dtype=bool),                   v14m.MOVER_CLEAN_NOHIST_COLS,         "severe_outcome"),
        ("E5_Clean_NoHist_Serum2160Only", np.ones(len(df_e5), dtype=bool),                   v14m.MOVER_CLEAN_NOHIST_COLS,         "primary_outcome_2160"),
    ]
    e5_rows, e5_clogs = [], []
    for smode in ("post_pca_zscore_clip8", "raw_pca_scores"):
        for sp_name, mask_s, cols_s, ycol in e5_specs:
            if smode == "raw_pca_scores" and sp_name == "E5_Clean_NoHist_Serum2160Only":
                continue
            sub = df_e5.loc[mask_s].reset_index(drop=True)
            if sp_name == "E5_Clean_NoHist_Serum2160Only":
                sub = sub.copy()
                sub["pre_creatinine"] = sub["pre_creatinine_2160"]
                sub["pre_t0_base_cr"] = sub["pre_t0_base_cr_2160"]
            X_s = sub[cols_s].to_numpy(dtype=np.float32)
            E_s = E5_all[mask_s]
            y_s = sub[ycol].to_numpy(dtype=int)
            tr_i, ca_i, te_i = v14m.make_split_e5(sub, ycol, seed=42)
            preds_te, info = v14m.run_suite_unified(X_s, E_s, y_s, tr_i, ca_i, te_i, scaling_mode=smode, full_tuning=True)
            y_te = y_s[te_i]
            if sp_name != "E5_Clean_NoHist_Serum2160Only":
                for fl in info["fold_c_logs"]:
                    e5_clogs.append({"scaling_mode": smode, "encoder": "ef1l", "cohort": sp_name, **fl})
            for cname, knew, kref in v14m.CONTRASTS:
                e5_rows.append(v14m.make_contrast_row(smode, "ef1l", sp_name, "Full_LockedTest", cname, knew, kref, y_te, preds_te, info))
            if sp_name == "E5_Clean_NoUndatedHist":
                for sub_tag, sub_m in [
                    ("Paired7dSCr_TestSubset", sub["has_paired_cr_7d"].to_numpy()[te_i] == 1),
                    ("KnownBaseCr_TestSubset", sub["pre_t0_base_cr"].notna().to_numpy()[te_i]),
                ]:
                    pp = {k: v[sub_m] for k, v in preds_te.items()}
                    for cname, knew, kref in v14m.CONTRASTS:
                        e5_rows.append(v14m.make_contrast_row(smode, "ef1l", sp_name, sub_tag, cname, knew, kref, y_te[sub_m], pp, info))
            print(
                f"  [{smode[:8]}|{sp_name:29s}] N={len(sub):4d} (ev_te={int(y_te.sum()):2d}) "
                f"| Tab={roc_auc_score(y_te, preds_te['tab_fixed70_30']):.4f} | Fix64={roc_auc_score(y_te, preds_te['naive_fixed64']):.4f} "
                f"| 8C={roc_auc_score(y_te, preds_te['r1c_8pc_concat']):.4f} | R1={roc_auc_score(y_te, preds_te['r1_8pc_gated_lf']):.4f} "
                f"| TunOpt64={roc_auc_score(y_te, preds_te['naive_tuned_optblend64']):.4f} "
                f"| BlkLR={roc_auc_score(y_te, preds_te['r3a_blockreg_lr_8cfg']):.4f} vs Iso64={roc_auc_score(y_te, preds_te['naive_iso_lr64']):.4f}",
                flush=True,
            )

    df_e5_ctr = pd.DataFrame(e5_rows)
    df_e5_clogs = pd.DataFrame(e5_clogs)
    df_e5_ctr.to_csv(V14_4_DIR / "shard_e5_blood_only_contrasts.csv", index=False)
    df_e5_clogs.to_csv(V14_4_DIR / "shard_e5_blood_only_clogs.csv", index=False)

    # Merge with FROZEN E1-E4 contrasts & clogs!
    df_e14_ctr = pd.concat([
        pd.read_csv(V14_REAUDIT / "shard_e14_postpca_contrasts.csv"),
        pd.read_csv(V14_REAUDIT / "shard_e14_rawpca_contrasts.csv"),
    ], ignore_index=True)
    df_all = pd.concat([df_e14_ctr, df_e5_ctr], ignore_index=True)
    df_all["d_auroc_p_holm4"] = np.nan
    df_all["d_ll_p_holm4"] = np.nan
    for smode in ("post_pca_zscore_clip8", "raw_pca_scores"):
        for eid in ("ef12", "code", "hubert"):
            for cname, _, _ in v14m.CONTRASTS:
                idx = df_all[
                    (df_all["scaling_mode"] == smode) & (df_all["encoder"] == eid)
                    & (df_all["cohort"].isin(r1m.COHORT_ORDER)) & (df_all["contrast"] == cname)
                ].index
                if len(idx) == 4:
                    df_all.loc[idx, "d_auroc_p_holm4"] = r1m.holm_adjust(df_all.loc[idx, "d_auroc_p_raw"].tolist())
                    df_all.loc[idx, "d_ll_p_holm4"] = r1m.holm_adjust(df_all.loc[idx, "d_ll_p_raw"].tolist())

    df_c = pd.concat([
        pd.read_csv(V14_REAUDIT / "shard_e14_postpca_clogs.csv"),
        pd.read_csv(V14_REAUDIT / "shard_e14_rawpca_clogs.csv"),
        df_e5_clogs,
    ], ignore_index=True)

    # Save E5 variants (keep <= 400 rows; 221 rows total including Serum2160Only!)
    df_all[df_all["cohort"].str.startswith("E5_")].to_csv(V14_4_DL / "v14_ext_e5_6variants_contrasts.csv", index=False)

    # Rebuild 5-cohort meta, LOO, forest points & scaling comparison meta
    meta_rows = []
    for smode in ("post_pca_zscore_clip8", "raw_pca_scores"):
        for eid in ("ef12", "code", "hubert"):
            sub_e = df_all[(df_all["scaling_mode"] == smode) & (df_all["encoder"] == eid) & (df_all["cohort"].isin(r1m.COHORT_ORDER)) & (df_all["subset_tag"] == "Full_LockedTest")]
            for cname, _, _ in v14m.CONTRASTS:
                sc = sub_e[sub_e["contrast"] == cname].set_index("cohort").loc[r1m.COHORT_ORDER].reset_index()
                nh_auc = int((sc["d_auroc_p_holm4"] < 0.05).sum())
                nh_ll = int((sc["d_ll_p_holm4"] < 0.05).sum())
                for met, ce, cs, nh in [("delta_auroc", "d_auroc", "d_auroc_se", nh_auc), ("delta_logloss", "d_ll", "d_ll_se", nh_ll)]:
                    m4 = v14m.dl_and_kh_meta(sc[ce].tolist(), sc[cs].tolist(), r1m.COHORT_ORDER)
                    meta_rows.append({"tier": "Tier1_E1_E4_4Cohort", "scaling_mode": smode, "encoder_or_e5": eid, "contrast": cname, "metric": met, "n_cohorts_holm_lt05": nh, **m4})
        for e5_var in ("E5_Clean_NoUndatedHist", "E5_Clean_NoHist_NoECGHR", "E5_Clean_NoHist_PreInORLabs", "E5_Clean_NoHist_KnownBaseCr"):
            sub_4 = df_all[(df_all["scaling_mode"] == smode) & (df_all["encoder"] == "ef12") & (df_all["cohort"].isin(r1m.COHORT_ORDER)) & (df_all["subset_tag"] == "Full_LockedTest")]
            sub_5 = df_all[(df_all["scaling_mode"] == smode) & (df_all["cohort"] == e5_var) & (df_all["subset_tag"] == "Full_LockedTest")]
            comb = pd.concat([sub_4, sub_5], ignore_index=True)
            names5 = r1m.COHORT_ORDER + [e5_var]
            for cname, _, _ in v14m.CONTRASTS:
                sc = comb[comb["contrast"] == cname].set_index("cohort").loc[names5].reset_index()
                for met, ce, cs in [("delta_auroc", "d_auroc", "d_auroc_se"), ("delta_logloss", "d_ll", "d_ll_se")]:
                    m5 = v14m.dl_and_kh_meta(sc[ce].tolist(), sc[cs].tolist(), names5)
                    meta_rows.append({"tier": "Tier3_5Cohort_Exploratory", "scaling_mode": smode, "encoder_or_e5": f"ef12+{e5_var}", "contrast": cname, "metric": met, "n_cohorts_holm_lt05": np.nan, **m5})
    df_meta = pd.DataFrame(meta_rows)
    df_meta.to_csv(V14_4_DL / "v14_ext_scaling_comparison_meta.csv", index=False)

    # 5-Cohort primary meta, LOO & forest points
    meta5_rows, loo_panel_rows, forest_rows = [], [], []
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
    pd.DataFrame(meta5_rows).to_csv(V14_4_DL / "v14_ext_5cohort_meta_and_loo.csv", index=False)
    pd.DataFrame(loo_panel_rows).to_csv(V14_4_DL / "v14_ext_5cohort_loo_panel.csv", index=False)
    pd.DataFrame(forest_rows).to_csv(V14_4_DL / "v14_ext_5cohort_forest_points.csv", index=False)

    # BlockReg C scaling summary
    c_summ = df_c.groupby(["scaling_mode", "encoder"]).agg(
        n_folds=("c_tab", "count"), med_c_tab=("c_tab", "median"), med_c_iso64=("c_iso64", "median"),
        med_c_ecg_block=("c_ecg_block", "median"),
        pct_c_ecg_lt_c_tab=("c_ecg_block", lambda s: round(100.0 * float((s < df_c.loc[s.index, "c_tab"]).mean()), 1)),
        pct_c_ecg_at_floor_1e4=("c_ecg_block", lambda s: round(100.0 * float((s <= 0.00011).mean()), 1)),
    ).reset_index()
    c_summ.to_csv(V14_4_DL / "v14_ext_blockreg_c_scaling_audit.csv", index=False)

    # ------------------------------------------------------------------
    # BLOCK B: E5 10-Split Stability (Regime A Natural & Regime B 175-ev)
    # ------------------------------------------------------------------
    print("\n=== BLOCK B: E5 10-SPLIT STABILITY (POST-PCA) ===", flush=True)
    stab_rows = []
    for sp_name, mask_s in [
        ("E5_Clean_NoUndatedHist", np.ones(len(df_e5), dtype=bool)),
        ("E5_Clean_NoHist_KnownBaseCr", df_e5["pre_t0_base_cr"].notna().to_numpy()),
    ]:
        sub = df_e5.loc[mask_s].reset_index(drop=True)
        X_s = sub[v14m.MOVER_CLEAN_NOHIST_COLS].to_numpy(dtype=np.float32)
        E_s = E5_all[mask_s]
        y_s = sub["primary_outcome"].to_numpy(dtype=int)
        regimes = [("Regime_A_Natural", None, 101)]
        if int(y_s.sum() * 0.6) > 175:
            regimes.append(("Regime_B_LowEvent_175", 175, 201))
        for reg_name, target_ev, seed_base in regimes:
            metrics = {k: [] for k in (
                "Direct_8C_vs_Fix64_dAUC", "Direct_8C_vs_Fix64_dLL",
                "R1_8LF_vs_Fix64_dAUC", "R1_8LF_vs_Fix64_dLL",
                "R1_8LF_vs_Tab0_dAUC", "R1_8LF_vs_Tab0_dLL",
                "R2a_AdLF_vs_Fix64_dAUC", "R2a_AdLF_vs_Fix64_dLL",
                "R3a_BlkLR8_vs_IsoLR64_dAUC", "R3a_BlkLR8_vs_IsoLR64_dLL",
                "R3c_DownwtXGB_vs_FixXGB64_dAUC", "R3c_DownwtXGB_vs_FixXGB64_dLL",
            )}
            for si in range(10):
                sd = seed_base + si
                tr_i, ca_i, te_i = v14m.make_split_e5(sub, "primary_outcome", seed=sd)
                if target_ev is not None:
                    tr_i = r1m.make_low_event_subsample(tr_i, y_s, target_ev, seed=sd)
                p_te, _ = v14m.run_suite_unified(X_s, E_s, y_s, tr_i, ca_i, te_i, scaling_mode="post_pca_zscore_clip8", full_tuning=False, xgb_seeds=(42,))
                yt = y_s[te_i]
                def _da(a, b): return float(roc_auc_score(yt, p_te[a]) - roc_auc_score(yt, p_te[b]))
                def _dl(a, b): return float(log_loss(yt, r1m.clip_prob(p_te[a])) - log_loss(yt, r1m.clip_prob(p_te[b])))
                metrics["Direct_8C_vs_Fix64_dAUC"].append(_da("r1c_8pc_concat", "naive_fixed64"))
                metrics["Direct_8C_vs_Fix64_dLL"].append(_dl("r1c_8pc_concat", "naive_fixed64"))
                metrics["R1_8LF_vs_Fix64_dAUC"].append(_da("r1_8pc_gated_lf", "naive_fixed64"))
                metrics["R1_8LF_vs_Fix64_dLL"].append(_dl("r1_8pc_gated_lf", "naive_fixed64"))
                metrics["R1_8LF_vs_Tab0_dAUC"].append(_da("r1_8pc_gated_lf", "tab_fixed70_30"))
                metrics["R1_8LF_vs_Tab0_dLL"].append(_dl("r1_8pc_gated_lf", "tab_fixed70_30"))
                metrics["R2a_AdLF_vs_Fix64_dAUC"].append(_da("r2a_adapt_gated_lf", "naive_fixed64"))
                metrics["R2a_AdLF_vs_Fix64_dLL"].append(_dl("r2a_adapt_gated_lf", "naive_fixed64"))
                metrics["R3a_BlkLR8_vs_IsoLR64_dAUC"].append(_da("r3a_blockreg_lr_8cfg", "naive_iso_lr64"))
                metrics["R3a_BlkLR8_vs_IsoLR64_dLL"].append(_dl("r3a_blockreg_lr_8cfg", "naive_iso_lr64"))
                metrics["R3c_DownwtXGB_vs_FixXGB64_dAUC"].append(_da("r3c_strongdownwt_xgb", "fixed_xgb64"))
                metrics["R3c_DownwtXGB_vs_FixXGB64_dLL"].append(_dl("r3c_strongdownwt_xgb", "fixed_xgb64"))
            for mk, vals in metrics.items():
                arr = np.asarray(vals, dtype=float)
                wins = int(np.sum(arr < 0.0)) if mk.endswith("_dLL") else int(np.sum(arr > 0.0))
                stab_rows.append({
                    "cohort": sp_name, "regime": reg_name, "contrast_metric": mk,
                    "n_splits": len(arr), "wins": wins, "win_rate_pct": round(100.0 * wins / len(arr), 1),
                    "mean": round(float(np.mean(arr)), 5), "median": round(float(np.median(arr)), 5),
                    "min": round(float(np.min(arr)), 5), "max": round(float(np.max(arr)), 5),
                })
            print(f"  [E5 10-split | {sp_name} | {reg_name}] done", flush=True)

    df_st_e5 = pd.DataFrame(stab_rows)
    df_st_e5.to_csv(V14_4_DL / "v14_ext_e5_10split_stability_postpca.csv", index=False)

    # Re-pool 50-unique & 130-eval with FROZEN E1-E4 10-split files!
    df_st_r1 = pd.concat([pd.read_csv(V14_REAUDIT / f"v14_e14_10split_{e}_postpca.csv") for e in ("ef12", "code", "hubert")], ignore_index=True)
    e5_main = df_st_e5[df_st_e5["cohort"] == "E5_Clean_NoUndatedHist"].copy()
    e5_main["encoder"] = "ef1l"
    common_cols = ["encoder", "cohort", "regime", "contrast_metric", "n_splits", "wins", "mean", "median", "min", "max"]
    pooled_50 = pd.concat([df_st_r1[df_st_r1["encoder"] == "ef12"][common_cols], e5_main[common_cols]], ignore_index=True)
    pooled_130 = pd.concat([df_st_r1[common_cols], e5_main[common_cols]], ignore_index=True)
    pool_rows = []
    for gname, gdf in [("Primary_ECGFounder_5Cohorts_50unique_splits", pooled_50), ("All_4Encoders_5Cohorts_130correlated_evals", pooled_130)]:
        for (reg, cm), grp in gdf.groupby(["regime", "contrast_metric"]):
            tot_n, tot_w = int(grp["n_splits"].sum()), int(grp["wins"].sum())
            pool_rows.append({
                "pool_group": gname, "regime": reg, "contrast_metric": cm,
                "total_evals": tot_n, "total_wins": tot_w, "win_rate_pct": round(100.0 * tot_w / tot_n, 1),
                "mean_of_cohort_means": round(float(grp["mean"].mean()), 5),
                "median_of_cohort_medians": round(float(grp["median"].median()), 5),
                "min_across_all": round(float(grp["min"].min()), 5),
                "max_across_all": round(float(grp["max"].max()), 5),
            })
    pd.DataFrame(pool_rows).to_csv(V14_4_DL / "v14_ext_pooled_50unique_and_130eval_stability.csv", index=False)

    # ------------------------------------------------------------------
    # BLOCK C: Automated Toolkit Sweep on Clean Blood-Only E5 (keep E1-E4 frozen!)
    # ------------------------------------------------------------------
    print("\n=== BLOCK C: AUTOMATED TOOLKIT ON CLEAN BLOOD-ONLY E5 ===", flush=True)
    tk_old = pd.read_csv(V14_3_DL / "v14_ext_5cohort_toolkit_gates.csv")
    tk_rows = tk_old[~tk_old["cohort"].str.startswith("E5_")].to_dict("records")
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
        df_meta_tk = pd.DataFrame({
            "split": sp, "y": y_m, "group_id": sub["MRN"].astype(str).to_numpy(),
            "modality_qc": np.ones(len(sub), dtype=int),
            "feature_time": feat_dt.to_numpy(), "index_time": out_or_dt.to_numpy(),
            "asa_stratum": sub["asa"].fillna(3).astype(int).astype(str).to_numpy(),
            "sex": np.where(sub["sex_male"] == 1, "Male", "Female"),
            "age_group": np.where(sub["age"] >= 65.0, "Age>=65", "Age<65"),
        })
        rep = run_full_five_gate_audit(
            df_meta=df_meta_tk, X_tab=X_m.astype(np.float64), E_mod=E_m.astype(np.float64), p_base=p_base_all,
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
        print(f"  [Toolkit V14.4 | {sp_name}] {row}", flush=True)
    pd.DataFrame(tk_rows).to_csv(V14_4_DL / "v14_ext_5cohort_toolkit_gates.csv", index=False)

    # ------------------------------------------------------------------
    # BLOCK D: V14.3 External Full-D Ridge Gated LF & Pure Single-Factor Post-PCA (E5 slice + re-merge!)
    # ------------------------------------------------------------------
    print("\n=== BLOCK D: E5 FULL-D RIDGE GATED LF + PURE SINGLE-FACTOR SCALING + 50-SPLIT ===", flush=True)
    CONTRASTS_EXT = [
        ("FullD_GatedLF_vs_Tab0", "fulld_gated_lf", "tab_fixed70_30"),
        ("FullD_GatedLF_vs_Naive_Fixed64", "fulld_gated_lf", "naive_fixed64"),
        ("FullD_GatedLF_vs_R1_8PC_GatedLF", "fulld_gated_lf", "r1_8pc_gated_lf"),
        ("FullD_GatedLF_vs_K64_GatedLF", "fulld_gated_lf", "k64_gated_lf"),
        ("K64_GatedLF_vs_Tab0", "k64_gated_lf", "tab_fixed70_30"),
        ("R1_8PC_GatedLF_vs_Tab0", "r1_8pc_gated_lf", "tab_fixed70_30"),
        ("R1_8PC_GatedLF_vs_Naive_Fixed64", "r1_8pc_gated_lf", "naive_fixed64"),
        ("Direct_8PC_Concat_vs_64PC_Concat", "r1c_8pc_concat", "naive_fixed64"),
        ("R3a_BlockReg_LR8_vs_Naive_IsoLR64", "r3a_blockreg_lr_8cfg", "naive_iso_lr64"),
        ("R3a_BlockReg_LR8_vs_Tab_IsoLR0", "r3a_blockreg_lr_8cfg", "iso_lr_k0"),
    ]
    old_ext = pd.read_csv(V14_3_DL / "v14_3_ext_fulld_and_singlefactor_contrasts.csv")
    old_scl = pd.read_csv(V14_3_DL / "v14_3_singlefactor_scaling_fold_logs.csv")
    old_fds = pd.read_csv(V14_3_DL / "v14_3_ext_fulld_50split_stability.csv")

    ext_e14 = old_ext[old_ext["cohort"] != "E5_Clean_NoUndatedHist"].copy()
    scl_e14 = old_scl[old_scl["cohort"] != "E5_Clean_NoUndatedHist"].copy()
    fds_e14 = old_fds[old_fds["cohort"] != "E5_Clean_NoUndatedHist"].copy()

    X_e5 = df_e5[v14m.MOVER_CLEAN_NOHIST_COLS].to_numpy(dtype=np.float32)
    y_e5 = df_e5["primary_outcome"].to_numpy(dtype=int)
    tr_5, ca_5, te_5 = v14m.make_split_e5(df_e5, "primary_outcome", seed=42)
    y_te5 = y_e5[te_5]

    new_ext_rows, new_scl_rows = [], []
    for pp_flag, mode_tag in [(True, "singlefactor_postpca_ON"), (False, "singlefactor_postpca_OFF")]:
        preds_5, info_5 = v143_p2.run_ext_single_split(X_e5, E5_all, y_e5, tr_5, ca_5, te_5, post_pca_zscore=pp_flag, include_fulld=pp_flag)
        for fl in info_5["fold_logs"]:
            new_scl_rows.append({"mode": mode_tag, "encoder": "ef1l", "cohort": "E5_Clean_NoUndatedHist", **fl})
        for cn, ka, kb in CONTRASTS_EXT:
            if (not pp_flag) and ("FullD" in cn):
                continue
            bt = v143_p2.paired_boot_unrounded(y_te5, preds_5[ka], preds_5[kb], n_boot=2000, seed=42)
            new_ext_rows.append({
                "mode": mode_tag, "encoder": "ef1l", "cohort": "E5_Clean_NoUndatedHist",
                "contrast": cn, "auroc_new": float(roc_auc_score(y_te5, v143_p2.clip_prob(preds_5[ka]))),
                "auroc_ref": float(roc_auc_score(y_te5, v143_p2.clip_prob(preds_5[kb]))),
                "gamma_fulld": info_5["gammas"].get("fulld_gated_lf", np.nan),
                "gamma_8pc": info_5["gammas"].get("r1_8pc_gated_lf", np.nan),
                **bt,
            })
        if pp_flag:
            print(
                f"  [E5 Blood-Only FullD] Tab={roc_auc_score(y_te5, preds_5['tab_fixed70_30']):.4f} "
                f"| 8LF={roc_auc_score(y_te5, preds_5['r1_8pc_gated_lf']):.4f} (g={info_5['gammas']['r1_8pc_gated_lf']}) "
                f"| 64LF={roc_auc_score(y_te5, preds_5['k64_gated_lf']):.4f} "
                f"| FullD_LF={roc_auc_score(y_te5, preds_5['fulld_gated_lf']):.4f} (g={info_5['gammas']['fulld_gated_lf']}) "
                f"| Fix64={roc_auc_score(y_te5, preds_5['naive_fixed64']):.4f} "
                f"| BlkLR={roc_auc_score(y_te5, preds_5['r3a_blockreg_lr_8cfg']):.4f} vs Iso64={roc_auc_score(y_te5, preds_5['naive_iso_lr64']):.4f}",
                flush=True,
            )

    df_ext_v4 = pd.concat([ext_e14, pd.DataFrame(new_ext_rows)], ignore_index=True)
    df_scl_v4 = pd.concat([scl_e14, pd.DataFrame(new_scl_rows)], ignore_index=True)
    df_ext_v4.to_csv(V14_4_DL / "v14_3_ext_fulld_and_singlefactor_contrasts.csv", index=False)
    df_scl_v4.to_csv(V14_4_DL / "v14_3_singlefactor_scaling_fold_logs.csv", index=False)

    # Recompute all 62 unrounded-SE meta rows
    m62 = []
    for mode_tag in ("singlefactor_postpca_ON", "singlefactor_postpca_OFF"):
        sub_m = df_ext_v4[(df_ext_v4["mode"] == mode_tag) & (df_ext_v4["encoder"].isin(["ef12", "ef1l"]))]
        for cn in sub_m["contrast"].unique():
            g = sub_m[sub_m["contrast"] == cn]
            if len(g) != 5:
                continue
            for met_name, ce, cs in [("delta_auroc", "d_auroc", "d_auroc_se"), ("delta_logloss", "d_ll", "d_ll_se")]:
                mr = v143_p2.meta_dl_kh_unrounded(g[ce].tolist(), g[cs].tolist(), g["identical_preds"].tolist())
                m62.append({"pool": "5Cohort_Primary_EF", "mode": mode_tag, "contrast": cn, "metric": met_name, **mr})
        for eid in ("ef12", "code", "hubert"):
            sub_4 = df_ext_v4[(df_ext_v4["mode"] == mode_tag) & (df_ext_v4["encoder"] == eid)]
            for cn in ("R3a_BlockReg_LR8_vs_Naive_IsoLR64", "FullD_GatedLF_vs_Naive_Fixed64", "FullD_GatedLF_vs_Tab0", "FullD_GatedLF_vs_R1_8PC_GatedLF"):
                g4 = sub_4[sub_4["contrast"] == cn]
                if len(g4) != 4:
                    continue
                for met_name, ce, cs in [("delta_auroc", "d_auroc", "d_auroc_se"), ("delta_logloss", "d_ll", "d_ll_se")]:
                    mr = v143_p2.meta_dl_kh_unrounded(g4[ce].tolist(), g4[cs].tolist(), g4["identical_preds"].tolist())
                    m62.append({"pool": f"4Cohort_E14_{eid}", "mode": mode_tag, "contrast": cn, "metric": met_name, **mr})
    df_m62 = pd.DataFrame(m62)
    df_m62.to_csv(V14_4_DL / "v14_3_ext_fulld_and_singlefactor_meta.csv", index=False)

    # E5 10-split Full-D LF stability (Regime A & B) merged with frozen E1-E4
    new_fds = []
    for reg_name, target_ev, seed_base in [("Regime_A_Natural", None, 101), ("Regime_B_LowEvent_175", 175, 201)]:
        for si in range(10):
            sd = seed_base + si
            tr_5s, ca_5s, te_5s = v14m.make_split_e5(df_e5, "primary_outcome", seed=sd)
            if target_ev is not None:
                tr_5s = r1m.make_low_event_subsample(tr_5s, y_e5, target_ev, seed=sd)
            p_te, inf = v143_p2.run_ext_single_split(
                X_e5, E5_all, y_e5, tr_5s, ca_5s, te_5s,
                post_pca_zscore=True, include_fulld=True, include_lr_block=False, include_k64_probe=False, xgb_seeds=(42,),
            )
            yt = y_e5[te_5s]
            new_fds.append({
                "regime": reg_name, "cohort": "E5_Clean_NoUndatedHist", "seed": sd, "gamma_fulld": inf["gammas"]["fulld_gated_lf"],
                "fulld_vs_fix64_dauc": float(roc_auc_score(yt, p_te["fulld_gated_lf"]) - roc_auc_score(yt, p_te["naive_fixed64"])),
                "fulld_vs_fix64_dll": float(log_loss(yt, v143_p2.clip_prob(p_te["fulld_gated_lf"])) - log_loss(yt, v143_p2.clip_prob(p_te["naive_fixed64"]))),
                "fulld_vs_tab0_dauc": float(roc_auc_score(yt, p_te["fulld_gated_lf"]) - roc_auc_score(yt, p_te["tab_fixed70_30"])),
                "fulld_vs_tab0_dll": float(log_loss(yt, v143_p2.clip_prob(p_te["fulld_gated_lf"])) - log_loss(yt, v143_p2.clip_prob(p_te["tab_fixed70_30"]))),
                "fulld_vs_8lf_dauc": float(roc_auc_score(yt, p_te["fulld_gated_lf"]) - roc_auc_score(yt, p_te["r1_8pc_gated_lf"])),
            })
    df_fds_v4 = pd.concat([fds_e14, pd.DataFrame(new_fds)], ignore_index=True)
    df_fds_v4.to_csv(V14_4_DL / "v14_3_ext_fulld_50split_stability.csv", index=False)

    # Also update cohort characteristics, 2x2 SCr ascertainment, leadtime hist, and QC waterfall!
    coh_df = pd.read_csv(V14_3_DL / "v14_ext_cohort_characteristics.csv")
    coh_df = coh_df[coh_df["cohort_id"] != "E5_Clean_NoUndatedHist"].copy()
    e5_coh = pd.DataFrame([{
        "cohort_id": "E5_Clean_NoUndatedHist",
        "display_name": "E5: UCI Medical Center MOVER (Clean Blood-Only)",
        "hospital": "UCI Medical Center (California, USA)",
        "ecg_encoder": "1-Lead ECGFounder (180->500 Hz)",
        "n_total": int(len(df_e5)), "events_total": int(df_e5["primary_outcome"].sum()),
        "event_rate_pct": round(100.0 * float(df_e5["primary_outcome"].mean()), 2),
        "events_train": int(df_e5.iloc[tr_5]["primary_outcome"].sum()),
        "events_test": int(df_e5.iloc[te_5]["primary_outcome"].sum()),
        "k_adapt": r1m.adaptive_k(int(df_e5.iloc[tr_5]["primary_outcome"].sum())),
        "age_median": round(float(df_e5["age"].median()), 1),
        "male_pct": round(100.0 * float(df_e5["sex_male"].mean()), 1),
        "clean_smoking_pct": np.nan,
        "base_cr_pct": round(100.0 * float(df_e5["pre_t0_base_cr"].notna().mean()), 2),
        "post7d_cr_pct": round(100.0 * float(df_e5["has_post_op_cr_7d"].mean()), 2),
        "true_paired_7d_cr_pct": round(100.0 * float(df_e5["has_paired_cr_7d"].mean()), 2),
        "n_tabular_features": len(v14m.MOVER_CLEAN_NOHIST_COLS),
        "ecg_lead_time_median": f"{float(df_e5['ecg_lead_time_min'].median()):.2f} min",
    }])
    pd.concat([coh_df, e5_coh], ignore_index=True).to_csv(V14_4_DL / "v14_ext_cohort_characteristics.csv", index=False)

    has_b5 = df_e5["pre_t0_base_cr"].notna()
    has_p5 = df_e5["has_post_op_cr_7d"].astype(bool)
    e5_te = df_e5.iloc[te_5]
    rows_2x2 = []
    for bv in (True, False):
        for pv in (True, False):
            sa = df_e5[(has_b5 == bv) & (has_p5 == pv)]
            st = e5_te[(e5_te["pre_t0_base_cr"].notna() == bv) & (e5_te["has_post_op_cr_7d"].astype(bool) == pv)]
            rows_2x2.append({
                "baseline_scr_present": bv, "post7d_scr_present": pv,
                "n_all": int(len(sa)), "pct_all": round(100.0 * len(sa) / len(df_e5), 2),
                "primary_events_all": int(sa["primary_outcome"].sum()),
                "aki_s13_all": int(sa["post_op_aki_s13"].sum()),
                "death_all": int(sa["in_hosp_death"].sum()),
                "severe_all": int(sa["severe_outcome"].sum()),
                "n_locked_test": int(len(st)), "primary_events_test": int(st["primary_outcome"].sum()),
            })
    pd.DataFrame(rows_2x2).to_csv(V14_4_DL / "v14_ext_e5_scr_2x2_ascertainment.csv", index=False)

    # Lead-time histogram (exact 9 bins matching existing schema!)
    bins = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 1e9]
    labels = ["0-1m", "1-2m", "2-5m", "5-10m", "10-20m", "20-30m", "30-60m", "60-120m", ">120m"]
    bcat = pd.cut(df_e5["ecg_lead_time_min"], bins=bins, labels=labels, right=False)
    vc = bcat.value_counts().reindex(labels, fill_value=0)
    pd.DataFrame([
        {"lead_time_bin": lb, "n_patients": int(vc[lb]), "pct_patients": round(100.0 * int(vc[lb]) / len(df_e5), 2)}
        for lb in labels
    ]).to_csv(V14_4_DL / "v14_ext_mover_leadtime_hist.csv", index=False)

    # QC waterfall updated cleanly
    pd.DataFrame([
        {"stage": "Adult GA ASA I-IV unique MRN", "n_patients": 34078, "note": "Earliest eligible surgery per patient"},
        {"stage": "After blood-only ESRD / Cr>=4.0 exclusion", "n_patients": 32729, "note": "Excl 1,349 (1,069 blood Cr>=4.0 + 280 undated hist); +72 recovered vs old urine fallback"},
        {"stage": "Clean pre-exit 10s ECG & GE_ART QC", "n_patients": int(len(df_e5)), "note": f"21.4% of eligible; {e5_info['n_newly_eligible_wave_added']} newly matched from 72 recovered"},
        {"stage": "Verified baseline blood SCr < 4.0", "n_patients": e5_info["final_known_base_cr_n"], "note": "KnownBaseCr sensitivity subcohort"},
        {"stage": "Paired baseline + 7-day post-op blood SCr", "n_patients": e5_info["final_paired_7d_scr_n"], "note": "Paired7dSCr sensitivity subcohort"},
    ]).to_csv(V14_4_DL / "v14_ext_mover_qc_waterfall.csv", index=False)

    # Print crisp executive summary of ALL key numbers!
    print("\n================ V14.4 CLEAN BLOOD-ONLY E5 & 5-COHORT SUMMARY ================")
    p5_on = df_m62[(df_m62["pool"] == "5Cohort_Primary_EF") & (df_m62["mode"] == "singlefactor_postpca_ON")]
    print("--- UNROUNDED-SE 5-COHORT META (POST-PCA ON) ---")
    for _, r in p5_on.iterrows():
        print(f"  {r['contrast']:36s} | {r['metric']:13s} | est={r['pooled_est']:+.5f} KH=[{r['kh_ci_lo']:+.5f}, {r['kh_ci_hi']:+.5f}] KH_P={r['kh_p']:.4f} DL_P={r['dl_p']:.4f} I2={r['I2_pct']:.1f}% tPI=[{r['t_pi_lo']:+.5f}, {r['t_pi_hi']:+.5f}]")
    print("--- V14 5-COHORT META (PRIMARY POST-PCA, incl TunOpt64 & Adapt k*) ---")
    m5_df = pd.DataFrame(meta5_rows)
    for _, r in m5_df[m5_df["contrast"].isin([
        "Direct_8PC_Concat_vs_64PC_Concat", "R1_8PC_Gated_LF_vs_Naive_TunedOptBlend64",
        "R1_8PC_Gated_LF_vs_Naive_Fixed64", "R2a_Adapt_Gated_LF_vs_Naive_Fixed64",
        "R3a_BlockReg_LR8_vs_Naive_IsoLR64", "R3b_BlockWeight_XGB_vs_Naive_TunedXGB64",
        "R1_8PC_Gated_LF_vs_Tabular_k0", "R1_8PC_Gated_LF_vs_8PC_Fixed_g1", "R1_8PC_Gated_LF_vs_8PC_DirectConcat",
    ])].iterrows():
        print(f"  {r['contrast']:42s} | {r['metric']:13s} | est={r['pooled_est']:+.5f} KH=[{r['kh_ci_lo']:+.5f}, {r['kh_ci_hi']:+.5f}] KH_P={r['kh_p']:.4f} DL_P={r['dl_p']:.4f} LOO=[{r['loo_est_min']:+.5f},{r['loo_est_max']:+.5f}]")
    print("--- 50-SPLIT FULL-D LF STABILITY (E1-E5) ---")
    for reg, g in df_fds_v4.groupby("regime"):
        ge5 = g[g["cohort"] == "E5_Clean_NoUndatedHist"]
        print(
            f"  {reg:22s}: ALL50 wins AUC={(g['fulld_vs_fix64_dauc']>0).sum()}/50 LL={(g['fulld_vs_fix64_dll']<0).sum()}/50 | "
            f"Tab0>=0 {(g['fulld_vs_tab0_dauc']>=0).sum()}/50 (g=0 in {(g['gamma_fulld']==0).sum()}/50) | "
            f"E5 10-split wins AUC={(ge5['fulld_vs_fix64_dauc']>0).sum()}/10 LL={(ge5['fulld_vs_fix64_dll']<0).sum()}/10 "
            f"mean_vs_Fix64={ge5['fulld_vs_fix64_dauc'].mean():+.5f} mean_vs_Tab0={ge5['fulld_vs_tab0_dauc'].mean():+.6f}"
        )
    print("--- SINGLE-FACTOR SCALING FOLD LOGS (65 FOLDS) ---")
    for mtag, g in df_scl_v4.groupby("mode"):
        print(f"  {mtag}: n={len(g)}, med_C_tab={g['c_tab'].median():.4f}, med_C_ecg={g['c_ecg_block'].median():.4f}, floor={(g['c_ecg_block']<=0.000101).sum()}/{len(g)} ({100*(g['c_ecg_block']<=0.000101).mean():.1f}%), lt={100*(g['c_ecg_block']<g['c_tab']).mean():.1f}%")

    # Save full receipt JSON
    rec = {
        "e5_clean_blood_master_info": e5_info,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (V14_4_RES / "v14_4_mover_blood_only_recompute_summary.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"\n[ALL V14.4 CLEAN BLOOD-ONLY E5 RECOMPUTATIONS COMPLETE in {rec['elapsed_s']}s!]", flush=True)


if __name__ == "__main__":
    main()
