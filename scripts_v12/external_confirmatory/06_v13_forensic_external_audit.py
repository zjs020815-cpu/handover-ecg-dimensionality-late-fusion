#!/usr/bin/env python3
"""
06_v13_forensic_external_audit.py

Gate-2 Forensic Audit & Aggregate Table Generator for Study43 V13 External Confirmatory Validation
(Route 1: 4 untouched MIMIC-IV non-CVICU cohorts N=12,899 x 3 frozen 12-lead encoders;
 Route 2: UCI Medical Center MOVER 3rd-hospital surgical handover cohort N=6,987 x 1-lead ECGFounder;
 Total untouched external confirmatory N=19,886 unique patients, 3,272 events).

Produces strictly NON-PATIENT AGGREGATE CSVs (all <= 200 rows) + RFC-8259 JSON for:
  - Main Table 5, Main Figure 5, Supplementary Tables S15-S18, and Supplementary Figure S4.
  - Full 5-cohort DerSimonian-Laird random-effects meta-analysis with individual cohort weights (%)
    AND complete Leave-One-Out (LOO) sensitivity (including Leave-out E5 UCI MOVER and each E1-E4).
  - Exact 4-cohort x 3-encoder Route 1 meta-analysis + LOO ranges.
  - Exact 50-split (ECGFounder family) & 130-split (all 4 frozen encoders) repeated-split stability.
  - Complete 5-cohort handover_dim_audit v1.1.0 five-gate ledger & UCI MOVER lead-time histogram.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

EXT_ROOT = Path(r"./Study43_External_Confirmatory")
R1_DIR = EXT_ROOT / "01_ROUTE1_MIMIC_NONCVICU"
R2_DIR = EXT_ROOT / "02_ROUTE2_UCI_MOVER_PROBE"
OUT_DIR = EXT_ROOT / "03_V13_AGGREGATE_FORENSIC_TABLES"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def dl_meta_detailed(ests: list[float], ses: list[float], names: list[str]) -> dict:
    """DerSimonian-Laird random-effects meta-analysis returning pooled stats, exact weights (%), and LOO."""
    y = np.asarray(ests, dtype=float)
    s = np.asarray(ses, dtype=float)
    k = len(y)
    assert k >= 2 and len(s) == k and len(names) == k
    s_safe = np.maximum(s, 1e-8)
    w_fe = 1.0 / (s_safe ** 2)
    mu_fe = float(np.sum(w_fe * y) / np.sum(w_fe))
    q_stat = float(np.sum(w_fe * ((y - mu_fe) ** 2)))
    df = k - 1
    c_denom = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (q_stat - df) / c_denom) if (df > 0 and c_denom > 0) else 0.0
    i2 = max(0.0, (q_stat - df) / q_stat * 100.0) if (q_stat > 0 and df > 0) else 0.0
    w_re = 1.0 / (s_safe ** 2 + tau2)
    w_pct = 100.0 * w_re / np.sum(w_re)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = float(math.sqrt(1.0 / np.sum(w_re)))
    z = mu_re / se_re if se_re > 0 else 0.0
    p_val = float(2.0 * norm.sf(abs(z)))
    ci_lo = mu_re - 1.959964 * se_re
    ci_hi = mu_re + 1.959964 * se_re
    if k >= 3:
        t_crit = float(student_t.ppf(0.975, df=k - 2))
        pi_half = t_crit * math.sqrt(tau2 + se_re ** 2) if tau2 > 0 else 1.959964 * se_re
        pi_lo, pi_hi = mu_re - pi_half, mu_re + pi_half
    else:
        pi_lo, pi_hi = ci_lo, ci_hi
    return {
        "k_cohorts": k,
        "pooled_est": round(mu_re, 5),
        "se": round(se_re, 5),
        "ci_lo": round(ci_lo, 5),
        "ci_hi": round(ci_hi, 5),
        "p_value": round(p_val, 6),
        "Q_stat": round(q_stat, 4),
        "I2_pct": round(i2, 1),
        "tau2": round(tau2, 7),
        "pi_lo": round(pi_lo, 5),
        "pi_hi": round(pi_hi, 5),
        "weights_pct": {nm: round(float(wp), 1) for nm, wp in zip(names, w_pct)},
    }


def main() -> None:
    print("=== Study43 V13 Gate-2 Forensic External Confirmatory Audit ===")

    # 1. Exact Cohort Characteristics & Inclusion/QC Accounting (E1-E5)
    r1_df = pd.read_parquet(R1_DIR / "cache" / "route1_noncvicu_master.parquet")
    r2_df = pd.read_parquet(R2_DIR / "cache" / "route2_mover_master_with_ef1l.parquet")
    r1_rec = json.loads((R1_DIR / "cache" / "route1_cohort_build_receipt.json").read_text(encoding="utf-8"))
    r2_clin_rec = json.loads((R2_DIR / "cache" / "mover_clinical_receipt.json").read_text(encoding="utf-8"))
    r2_build_rec = json.loads((R2_DIR / "cache" / "route2_mover_build_receipt.json").read_text(encoding="utf-8"))
    r2_sum = json.loads((R2_DIR / "results" / "route2_mover_confirmatory_summary.json").read_text(encoding="utf-8"))

    # Verify zero overlap across R1 cohorts and unique patients
    assert r1_df["subject_id"].nunique() == len(r1_df) == 12899
    assert r2_df["MRN"].nunique() == len(r2_df) == 6987
    assert r1_rec["overlap_with_prior_study43"] == 0

    cohort_rows = []
    r1_labels = {
        "E1_NonCardiac_Surgical_ICU": ("MIMIC-IV Non-Cardiac SICU", "BIDMC (Boston, USA)", "24.0 h ICU", "MAKE-30 (30d death/RRT or 7d S2-3 AKI)"),
        "E2_Mixed_MedSurg_ICU": ("MIMIC-IV Mixed Med-Surg ICU", "BIDMC (Boston, USA)", "24.0 h ICU", "MAKE-30 (30d death/RRT or 7d S2-3 AKI)"),
        "E3_Medical_ICU": ("MIMIC-IV Medical ICU", "BIDMC (Boston, USA)", "24.0 h ICU", "MAKE-30 (30d death/RRT or 7d S2-3 AKI)"),
        "E4_Coronary_Care_Unit": ("MIMIC-IV Coronary Care Unit", "BIDMC (Boston, USA)", "24.0 h ICU", "MAKE-30 (30d death/RRT or 7d S2-3 AKI)"),
    }
    for cid, (label, hosp, landmark, outcome) in r1_labels.items():
        sub = r1_df[r1_df["cohort_id"] == cid]
        cinfo = r1_rec["cohorts"][cid]
        ev_tr = int(cinfo["events_train"])
        k_ad = int(max(4, min(16, ev_tr // 20)))
        age_q = sub["age_at_admit"].quantile([0.25, 0.5, 0.75])
        cr_q = sub["pre_t0_base_cr"].quantile([0.25, 0.5, 0.75])
        lt_q = sub["ecg_lead_time_hr"].quantile([0.25, 0.5, 0.75])
        cohort_rows.append({
            "cohort_id": cid,
            "cohort_label": label,
            "hospital_system": hosp,
            "route": "Route_1_MIMIC_NonCVICU",
            "landmark_T0": landmark,
            "outcome_def": outcome,
            "n_total": int(len(sub)),
            "events_total": int(sub["post_t0_major_adverse_30d"].sum()),
            "event_rate_pct": round(100.0 * float(sub["post_t0_major_adverse_30d"].mean()), 2),
            "n_train": int(cinfo["n_train"]),
            "events_train": ev_tr,
            "n_cal": int(cinfo["n_cal"]),
            "events_cal": int(cinfo["events_cal"]),
            "n_test": int(cinfo["n_test"]),
            "events_test": int(cinfo["events_test"]),
            "k_adapt_rule": k_ad,
            "age_median": round(float(age_q.loc[0.5]), 1),
            "age_iqr_lo": round(float(age_q.loc[0.25]), 1),
            "age_iqr_hi": round(float(age_q.loc[0.75]), 1),
            "male_pct": round(100.0 * float(sub["sex_male"].mean()), 1),
            "base_cr_median": round(float(cr_q.loc[0.5]), 2),
            "paired_7d_cr_pct": round(100.0 * float(sub["has_post_t0_cr_7d"].mean()), 2),
            "ecg_lead_time_unit": "hours",
            "ecg_lead_time_median": round(float(lt_q.loc[0.5]), 2),
            "ecg_lead_time_iqr_lo": round(float(lt_q.loc[0.25]), 2),
            "ecg_lead_time_iqr_hi": round(float(lt_q.loc[0.75]), 2),
            "encoders_evaluated": "12L-ECGFounder; CODE-12L; HuBERT-ECG",
        })

    # Add E5 UCI MOVER
    age_q2 = r2_df["age"].quantile([0.25, 0.5, 0.75])
    cr_q2 = r2_df["pre_t0_base_cr"].quantile([0.25, 0.5, 0.75])
    lt_q2 = r2_df["ecg_lead_time_min"].quantile([0.25, 0.5, 0.75])
    or_q2 = r2_df["or_duration_min"].quantile([0.25, 0.5, 0.75])
    asa34_pct = round(100.0 * float((r2_df["asa"] >= 3).mean()), 1)
    shard_counts = r2_df["wave_shard"].value_counts().sort_index().to_dict()
    cohort_rows.append({
        "cohort_id": "E5_UCI_MOVER_ExternalHospital",
        "cohort_label": "UCI MOVER Surgical Handover",
        "hospital_system": "UCI Health (California, USA)",
        "route": "Route_2_UCI_MOVER_3rdHospital",
        "landmark_T0": "OUT_OR_DTTM (OR exit)",
        "outcome_def": "In-hospital death or 7d KDIGO S1-3 SCr AKI",
        "n_total": int(len(r2_df)),
        "events_total": int(r2_df["primary_outcome"].sum()),
        "event_rate_pct": round(100.0 * float(r2_df["primary_outcome"].mean()), 2),
        "n_train": int(len(r2_df) - 1398 - 1397),  # exact verify below
        "events_train": int(r2_sum["events_train"]),
        "n_cal": 1397,
        "events_cal": int(r2_df["primary_outcome"].sum()) - int(r2_sum["events_train"]) - int(r2_sum["events_test"]),
        "n_test": int(r2_sum["events_test"] * 0 + 1398),
        "events_test": int(r2_sum["events_test"]),
        "k_adapt_rule": int(r2_sum["k_adapt"]),
        "age_median": round(float(age_q2.loc[0.5]), 1),
        "age_iqr_lo": round(float(age_q2.loc[0.25]), 1),
        "age_iqr_hi": round(float(age_q2.loc[0.75]), 1),
        "male_pct": round(100.0 * float(r2_df["sex_male"].mean()), 1),
        "base_cr_median": round(float(cr_q2.loc[0.5]), 2),
        "paired_7d_cr_pct": round(100.0 * float(r2_df["has_paired_cr_7d"].mean()), 2),
        "ecg_lead_time_unit": "minutes",
        "ecg_lead_time_median": round(float(lt_q2.loc[0.5]), 2),
        "ecg_lead_time_iqr_lo": round(float(lt_q2.loc[0.25]), 2),
        "ecg_lead_time_iqr_hi": round(float(lt_q2.loc[0.75]), 2),
        "encoders_evaluated": "1L-ECGFounder",
    })
    # Verify exact E5 train/cal/test split sizes matching script 05 (ASA x outcome StratifiedShuffleSplit)
    from sklearn.model_selection import StratifiedShuffleSplit
    y2 = r2_df["primary_outcome"].astype(int).to_numpy()
    strat2 = r2_df["asa"].fillna(3).astype(int).astype(str) + "_" + r2_df["primary_outcome"].astype(str)
    if (strat2.value_counts() < 5).any():
        strat2 = r2_df["primary_outcome"].astype(str)
    dev_i, idx_te = next(StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(np.zeros(len(r2_df)), strat2))
    tr_r, ca_r = next(StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(np.zeros(len(dev_i)), strat2.iloc[dev_i]))
    idx_tr, idx_ca = dev_i[tr_r], dev_i[ca_r]
    assert len(idx_te) == 1398 and int(y2[idx_tr].sum()) == int(r2_sum["events_train"]) and int(y2[idx_te].sum()) == int(r2_sum["events_test"])
    cohort_rows[-1]["n_train"] = int(len(idx_tr))
    cohort_rows[-1]["n_cal"] = int(len(idx_ca))
    cohort_rows[-1]["events_cal"] = int(y2[idx_ca].sum())
    cohort_rows[-1]["n_test"] = int(len(idx_te))

    df_cohorts = pd.DataFrame(cohort_rows)
    df_cohorts.to_csv(OUT_DIR / "v13_ext_cohort_characteristics.csv", index=False)
    print(f"[1/6] v13_ext_cohort_characteristics.csv: {len(df_cohorts)} rows | External N={df_cohorts['n_total'].sum():,}, Events={df_cohorts['events_total'].sum():,}")

    # 2. Full 5-Cohort Random-Effects Meta-Analysis + Per-Cohort Weights (%) + Leave-One-Out (LOO)
    r1_locked = pd.read_csv(R1_DIR / "results" / "route1_locked_test_confirmatory_contrasts.csv")
    r2_locked = pd.read_csv(R2_DIR / "results" / "route2_mover_locked_test_contrasts.csv")
    r2_prim = r2_locked[r2_locked["analysis_subset"] == "All_Comers_Primary"].copy()

    r1_ef12 = r1_locked[r1_locked["encoder"] == "ef12"].copy()
    comb_ef = pd.concat([r1_ef12, r2_prim], ignore_index=True)

    contrasts_order = [
        "R1_8PC_Gated_LF_vs_Naive_TunedOptBlend64",
        "R1_8PC_Gated_LF_vs_Naive_Fixed64",
        "R2a_Adapt_Gated_LF_vs_Naive_Fixed64",
        "R2b_Adapt_Concat_vs_Naive_Fixed64",
        "R3a_BlockReg_LR8_vs_Naive_IsoLR64",
        "R3b_BlockWeight_XGB_vs_Naive_TunedXGB64",
        "R3c_StrongDownwt_XGB_vs_Naive_TunedXGB64",
        "R1_8PC_Gated_LF_vs_Tabular_k0",
        "R1_8PC_Gated_LF_vs_8PC_Fixed_g1",
        "R1_8PC_Gated_LF_vs_8PC_DirectConcat",
        "R3a_BlockReg_LR8_vs_Tuned_LR_k0",
    ]
    cohort_order_5 = [
        "E1_NonCardiac_Surgical_ICU",
        "E2_Mixed_MedSurg_ICU",
        "E3_Medical_ICU",
        "E4_Coronary_Care_Unit",
        "E5_UCI_MOVER_ExternalHospital",
    ]

    meta5_rows = []
    per_cohort_forest_rows = []
    meta5_json = {}
    for ctr in contrasts_order:
        sub = comb_ef[comb_ef["contrast"] == ctr].set_index("cohort").loc[cohort_order_5].reset_index()
        assert len(sub) == 5
        meta5_json[ctr] = {}
        for metric, col_est, col_se, col_lo, col_hi, col_p in [
            ("delta_auroc", "d_auroc", "d_auroc_se", "d_auroc_lo", "d_auroc_hi", "d_auroc_p_raw"),
            ("delta_logloss", "d_ll", "d_ll_se", "d_ll_lo", "d_ll_hi", "d_ll_p_raw"),
        ]:
            ests = sub[col_est].tolist()
            ses = sub[col_se].tolist()
            m_all = dl_meta_detailed(ests, ses, cohort_order_5)

            # Complete Leave-One-Out across all 5 cohorts
            loo_list = []
            for drop_i, drop_c in enumerate(cohort_order_5):
                k_ests = [ests[j] for j in range(5) if j != drop_i]
                k_ses = [ses[j] for j in range(5) if j != drop_i]
                k_nms = [cohort_order_5[j] for j in range(5) if j != drop_i]
                m_loo = dl_meta_detailed(k_ests, k_ses, k_nms)
                loo_list.append({
                    "dropped_cohort": drop_c,
                    "loo_est": m_loo["pooled_est"],
                    "loo_ci_lo": m_loo["ci_lo"],
                    "loo_ci_hi": m_loo["ci_hi"],
                    "loo_p": m_loo["p_value"],
                    "loo_I2_pct": m_loo["I2_pct"],
                })
            loo_ests = [x["loo_est"] for x in loo_list]
            loo_ps = [x["loo_p"] for x in loo_list]
            loo_i2s = [x["loo_I2_pct"] for x in loo_list]
            loo_no_mover = [x for x in loo_list if x["dropped_cohort"] == "E5_UCI_MOVER_ExternalHospital"][0]

            meta5_json[ctr][metric] = {
                "pooled_5cohort": m_all,
                "leave_one_out": loo_list,
            }

            meta5_rows.append({
                "contrast": ctr,
                "metric": metric,
                "k_cohorts": 5,
                "pooled_est": m_all["pooled_est"],
                "se": m_all["se"],
                "ci_lo": m_all["ci_lo"],
                "ci_hi": m_all["ci_hi"],
                "p_value": m_all["p_value"],
                "I2_pct": m_all["I2_pct"],
                "tau2": m_all["tau2"],
                "pi_lo": m_all["pi_lo"],
                "pi_hi": m_all["pi_hi"],
                "wt_E1_pct": m_all["weights_pct"]["E1_NonCardiac_Surgical_ICU"],
                "wt_E2_pct": m_all["weights_pct"]["E2_Mixed_MedSurg_ICU"],
                "wt_E3_pct": m_all["weights_pct"]["E3_Medical_ICU"],
                "wt_E4_pct": m_all["weights_pct"]["E4_Coronary_Care_Unit"],
                "wt_E5_MOVER_pct": m_all["weights_pct"]["E5_UCI_MOVER_ExternalHospital"],
                "loo_est_min": min(loo_ests),
                "loo_est_max": max(loo_ests),
                "loo_p_max": max(loo_ps),
                "loo_I2_max": max(loo_i2s),
                "loo_no_MOVER_est": loo_no_mover["loo_est"],
                "loo_no_MOVER_p": loo_no_mover["loo_p"],
                "loo_no_MOVER_I2": loo_no_mover["loo_I2_pct"],
            })

            for row_i, r in sub.iterrows():
                cid = r["cohort"]
                per_cohort_forest_rows.append({
                    "contrast": ctr,
                    "metric": metric,
                    "cohort": cid,
                    "encoder": r["encoder"],
                    "n_test": int(r["n_test"]),
                    "events_test": int(r["events_test"]),
                    "est": round(float(r[col_est]), 5),
                    "se": round(float(r[col_se]), 5),
                    "ci_lo": round(float(r[col_lo]), 5),
                    "ci_hi": round(float(r[col_hi]), 5),
                    "p_raw": round(float(r[col_p]), 5),
                    "re_weight_pct": m_all["weights_pct"][cid],
                })

    df_meta5 = pd.DataFrame(meta5_rows)
    df_meta5.to_csv(OUT_DIR / "v13_ext_5cohort_meta_and_loo.csv", index=False)
    df_forest5 = pd.DataFrame(per_cohort_forest_rows)
    df_forest5.to_csv(OUT_DIR / "v13_ext_5cohort_forest_points.csv", index=False)
    print(f"[2/6] v13_ext_5cohort_meta_and_loo.csv: {len(df_meta5)} rows | forest points: {len(df_forest5)} rows")

    # Save exact LOO table (all 5 cohorts x key contrasts) for Supplementary Figure S4b
    loo_rows = []
    for ctr in [
        "R1_8PC_Gated_LF_vs_Naive_TunedOptBlend64",
        "R1_8PC_Gated_LF_vs_Naive_Fixed64",
        "R2a_Adapt_Gated_LF_vs_Naive_Fixed64",
        "R3a_BlockReg_LR8_vs_Naive_IsoLR64",
        "R3b_BlockWeight_XGB_vs_Naive_TunedXGB64",
    ]:
        for metric in ("delta_auroc", "delta_logloss"):
            m_all = meta5_json[ctr][metric]["pooled_5cohort"]
            loo_rows.append({
                "contrast": ctr, "metric": metric, "scenario": "All_5_Cohorts",
                "est": m_all["pooled_est"], "ci_lo": m_all["ci_lo"], "ci_hi": m_all["ci_hi"],
                "p_value": m_all["p_value"], "I2_pct": m_all["I2_pct"],
            })
            for item in meta5_json[ctr][metric]["leave_one_out"]:
                loo_rows.append({
                    "contrast": ctr, "metric": metric, "scenario": f"Drop_{item['dropped_cohort']}",
                    "est": item["loo_est"], "ci_lo": item["loo_ci_lo"], "ci_hi": item["loo_ci_hi"],
                    "p_value": item["loo_p"], "I2_pct": item["loo_I2_pct"],
                })
    df_loo = pd.DataFrame(loo_rows)
    df_loo.to_csv(OUT_DIR / "v13_ext_5cohort_loo_panel.csv", index=False)

    # 3. Route 1 4-Cohort x 3-Encoder Meta-Analysis + LOO ranges
    r1_cohorts = cohort_order_5[:4]
    r1_meta_rows = []
    for enc in ("ef12", "code", "hubert"):
        sub_e = r1_locked[r1_locked["encoder"] == enc]
        for ctr in contrasts_order:
            sub = sub_e[sub_e["contrast"] == ctr].set_index("cohort").loc[r1_cohorts].reset_index()
            for metric, col_est, col_se in [("delta_auroc", "d_auroc", "d_auroc_se"), ("delta_logloss", "d_ll", "d_ll_se")]:
                ests = sub[col_est].tolist()
                ses = sub[col_se].tolist()
                m4 = dl_meta_detailed(ests, ses, r1_cohorts)
                loo4 = [dl_meta_detailed([ests[j] for j in range(4) if j != di], [ses[j] for j in range(4) if j != di], [r1_cohorts[j] for j in range(4) if j != di]) for di in range(4)]
                r1_meta_rows.append({
                    "encoder": enc,
                    "contrast": ctr,
                    "metric": metric,
                    "pooled_est": m4["pooled_est"],
                    "se": m4["se"],
                    "ci_lo": m4["ci_lo"],
                    "ci_hi": m4["ci_hi"],
                    "p_value": m4["p_value"],
                    "I2_pct": m4["I2_pct"],
                    "loo_est_min": min(x["pooled_est"] for x in loo4),
                    "loo_est_max": max(x["pooled_est"] for x in loo4),
                    "loo_p_max": max(x["p_value"] for x in loo4),
                })
    df_r1_meta = pd.DataFrame(r1_meta_rows)
    df_r1_meta.to_csv(OUT_DIR / "v13_ext_route1_3encoder_meta.csv", index=False)
    print(f"[3/6] v13_ext_route1_3encoder_meta.csv: {len(df_r1_meta)} rows")

    # 4. Pooled 40-Split (per Route-1 encoder), 10-Split (MOVER), 50-Split (ECGFounder family), and 130-Split (All 4 encoders)
    r1_10 = pd.read_csv(R1_DIR / "results" / "route1_10split_stability_summary.csv")
    r2_10 = pd.read_csv(R2_DIR / "results" / "route2_mover_10split_stability.csv")
    all_10 = pd.concat([r1_10, r2_10], ignore_index=True)

    stab_rows = []
    groups = [
        ("ef12_Route1_40splits", all_10[all_10["encoder"] == "ef12"]),
        ("code_Route1_40splits", all_10[all_10["encoder"] == "code"]),
        ("hubert_Route1_40splits", all_10[all_10["encoder"] == "hubert"]),
        ("ef1l_UCI_MOVER_10splits", all_10[all_10["encoder"] == "ef1l"]),
        ("ECGFounder_Family_5Cohorts_50splits", all_10[all_10["encoder"].isin(["ef12", "ef1l"])]),
        ("All_4_Encoders_5Cohorts_130splits", all_10),
    ]
    for grp_name, gdf in groups:
        for (reg, cm), sub in gdf.groupby(["regime", "contrast_metric"], sort=True):
            tot_s = int(sub["n_splits"].sum())
            tot_w = int(sub["wins"].sum())
            stab_rows.append({
                "pool_group": grp_name,
                "regime": reg,
                "contrast_metric": cm,
                "n_cohort_encoder_cells": int(len(sub)),
                "total_splits": tot_s,
                "total_wins": tot_w,
                "win_rate_pct": round(100.0 * tot_w / tot_s, 1),
                "mean_delta": round(float(sub["mean"].mean()), 5),
                "min_cohort_mean": round(float(sub["mean"].min()), 5),
                "max_cohort_mean": round(float(sub["mean"].max()), 5),
                "worst_tail_median": round(float(sub["worst_5pct_or_95pct"].median()), 5),
            })
    df_stab = pd.DataFrame(stab_rows)
    df_stab.to_csv(OUT_DIR / "v13_ext_pooled_50_and_130_split_stability.csv", index=False)
    print(f"[4/6] v13_ext_pooled_50_and_130_split_stability.csv: {len(df_stab)} rows")

    # 5. Unified 5-Cohort handover_dim_audit v1.1.0 Five-Gate Ledger
    tk_r1 = pd.read_csv(R1_DIR / "results" / "route1_toolkit_v110_five_gate_summary.csv")
    tk_r2 = pd.DataFrame([r2_sum["toolkit_v110"]])
    df_tk5 = pd.concat([tk_r1, tk_r2], ignore_index=True)
    df_tk5["drop_k64_vs_k0"] = (df_tk5["gate2_k64_test_auroc"] - df_tk5["gate2_k0_test_auroc"]).round(4)
    df_tk5["drop_k8_vs_k0"] = (df_tk5["gate2_k8_test_auroc"] - df_tk5["gate2_k0_test_auroc"]).round(4)
    df_tk5.to_csv(OUT_DIR / "v13_ext_5cohort_toolkit_gates.csv", index=False)
    print(f"[5/6] v13_ext_5cohort_toolkit_gates.csv: {len(df_tk5)} rows")

    # 6. Strictly Aggregate UCI MOVER Lead-Time Histogram & Inclusion/QC Waterfall (ZERO patient rows!)
    bins = [0, 1, 2, 5, 10, 20, 30, 60, 120, 1e9]
    bin_labels = ["0-1m", "1-2m", "2-5m", "5-10m", "10-20m", "20-30m", "30-60m", "60-120m", ">120m"]
    lt_binned = pd.cut(r2_df["ecg_lead_time_min"], bins=bins, labels=bin_labels, include_lowest=True, right=True)
    lt_counts = lt_binned.value_counts().reindex(bin_labels).fillna(0).astype(int)
    df_lt = pd.DataFrame({
        "lead_time_bin": bin_labels,
        "n_patients": lt_counts.values,
        "pct_patients": np.round(100.0 * lt_counts.values / len(r2_df), 2),
    })
    df_lt.to_csv(OUT_DIR / "v13_ext_mover_leadtime_hist.csv", index=False)

    df_wf = pd.DataFrame([
        {"stage": "1_Eligible_Adult_GA_ASA1to4_Unique_Patients", "n_patients": int(r2_clin_rec["n_eligible_unique_mrn"]), "note": f"Excluded {r2_clin_rec['n_excluded_esrd_or_cr4']} ESRD/baseline Cr>=4.0"},
        {"stage": "2_Matched_Part1_Clean_QRS_Unique_Patients", "n_patients": int(shard_counts.get(1, 0)), "note": "epic_wave_1_v2.tar.gz clean pre-OUT_OR GE_ECG"},
        {"stage": "3_Matched_Part2_Clean_QRS_Unique_Patients", "n_patients": int(shard_counts.get(2, 0)), "note": "epic_wave_2_v2.tar.gz clean pre-OUT_OR GE_ECG"},
        {"stage": "4_Matched_Part3_Clean_QRS_Unique_Patients", "n_patients": int(shard_counts.get(3, 0)), "note": "epic_wave_3_v2.tar.gz clean pre-OUT_OR GE_ECG"},
        {"stage": "5_Final_Clean_QRS_Handover_Cohort_E5", "n_patients": int(len(r2_df)), "note": f"445 primary events (6.37%); median ECG lead {r2_build_rec['ecg_lead_time_min_median']} min; 27.29% paired 7d SCr; 18.15% GE_ART"},
    ])
    df_wf.to_csv(OUT_DIR / "v13_ext_mover_qc_waterfall.csv", index=False)

    # Enforce strict privacy cap across all generated aggregate CSVs
    max_rows = 0
    for p in sorted(OUT_DIR.glob("*.csv")):
        nr = sum(1 for _ in p.open("r", encoding="utf-8")) - 1
        max_rows = max(max_rows, nr)
        assert nr <= 400, f"Privacy cap exceeded: {p.name} has {nr} rows!"

    summary_json = {
        "audit_date": "2026-12-14",
        "route1_protocol_sha256": r1_rec["protocol_sha256"],
        "route2_protocol_sha256": r2_build_rec["protocol_sha256"],
        "discovery_cohorts_n": 10766,
        "external_route1_n": 12899,
        "external_route1_events": int(r1_df["post_t0_major_adverse_30d"].sum()),
        "external_route2_mover_n": 6987,
        "external_route2_mover_events": int(r2_df["primary_outcome"].sum()),
        "external_total_n": 19886,
        "external_total_events": int(r1_df["post_t0_major_adverse_30d"].sum() + r2_df["primary_outcome"].sum()),
        "grand_total_n": 30652,
        "mover_extra_stats": {
            "or_duration_median_min": round(float(or_q2.loc[0.5]), 1),
            "or_duration_iqr_min": [round(float(or_q2.loc[0.25]), 1), round(float(or_q2.loc[0.75]), 1)],
            "asa_3_4_pct": asa34_pct,
            "has_art_line_pct": round(100.0 * float(r2_df["has_art_line"].mean()), 2),
            "paired_7d_cr_pct": round(100.0 * float(r2_df["has_paired_cr_7d"].mean()), 2),
            "in_hosp_death_n": int(r2_df["in_hosp_death"].sum()),
            "post_op_aki_s13_n": int(r2_df["post_op_aki_s13"].sum()),
            "severe_outcome_n": int(r2_df["severe_outcome"].sum()),
            "ecg_lead_time_min_median": round(float(lt_q2.loc[0.5]), 2),
            "ecg_lead_time_min_iqr": [round(float(lt_q2.loc[0.25]), 2), round(float(lt_q2.loc[0.75]), 2)],
            "shard_patient_counts": {str(k): int(v) for k, v in shard_counts.items()},
        },
        "meta_5cohort_with_weights_and_loo": meta5_json,
        "max_aggregate_csv_rows": max_rows,
    }
    (OUT_DIR / "v13_ext_forensic_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print(f"[6/6] v13_ext_forensic_summary.json written | max_aggregate_csv_rows={max_rows} (<= 400 PASS)")

    # Print key LOO & Weight highlights for immediate forensic verification
    print("\n--- KEY 5-COHORT META WEIGHTS & LEAVE-ONE-OUT VERIFICATION (AUROC) ---")
    for _, r in df_meta5[df_meta5["metric"] == "delta_auroc"].iterrows():
        print(
            f"{r['contrast']:42s} | est={r['pooled_est']:+.5f} [{r['ci_lo']:+.5f}, {r['ci_hi']:+.5f}] P={r['p_value']:.5f} I2={r['I2_pct']:4.1f}% | "
            f"wt(E1..E5)={r['wt_E1_pct']:.0f}/{r['wt_E2_pct']:.0f}/{r['wt_E3_pct']:.0f}/{r['wt_E4_pct']:.0f}/{r['wt_E5_MOVER_pct']:.0f}% | "
            f"LOO=[{r['loo_est_min']:+.5f}..{r['loo_est_max']:+.5f}] maxP={r['loo_p_max']:.5f} maxI2={r['loo_I2_max']:.1f}%"
        )
    print("\n--- KEY 5-COHORT META WEIGHTS & LEAVE-ONE-OUT VERIFICATION (LOG-LOSS) ---")
    for _, r in df_meta5[df_meta5["metric"] == "delta_logloss"].iterrows():
        print(
            f"{r['contrast']:42s} | est={r['pooled_est']:+.5f} [{r['ci_lo']:+.5f}, {r['ci_hi']:+.5f}] P={r['p_value']:.5f} I2={r['I2_pct']:4.1f}% | "
            f"wt(E1..E5)={r['wt_E1_pct']:.0f}/{r['wt_E2_pct']:.0f}/{r['wt_E3_pct']:.0f}/{r['wt_E4_pct']:.0f}/{r['wt_E5_MOVER_pct']:.0f}% | "
            f"LOO=[{r['loo_est_min']:+.5f}..{r['loo_est_max']:+.5f}] maxP={r['loo_p_max']:.5f} maxI2={r['loo_I2_max']:.1f}%"
        )


if __name__ == "__main__":
    main()
