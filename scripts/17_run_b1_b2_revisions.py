#!/usr/bin/env python3
"""
17_run_b1_b2_revisions.py
Executes Revision B1 & B2 without altering any locked primary tables/models:
  - B1: Hyperparameter-matched PCA dimensionality sweep k in {4, 8, 16, 32, 64}
        inside the identical Stage 2 pipeline (both MIMIC-IV and VitalDB),
        verifying exact parity at k=8 and k=64 against MASTER_ROUTEA_RESULTS_LOCKED.json.
  - B2: Strictly out-of-train (Cal + Test, zero training rows) normotensive
        High vs Low waveform strain physiological, HRV, hemodynamic, clinical,
        and ECGFounder PC1-PC8 interpretability profile.
"""
from __future__ import annotations

import importlib.util
import json
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.environ.get("STUDY_WORKDIR", "."))
VITAL_DIR = ROOT / "vitaldb"
MIMIC_DIR = ROOT / "mimic"
DATA_LAYERS = ROOT / "data_layers"
RES_DIR = ROOT / "results"
TABLES_DIR = ROOT / "tables"
TABLES_DIR.mkdir(exist_ok=True)

# Dynamically import exact locked functions from 03_run_dual_cohort_handover_modeling.py
spec = importlib.util.spec_from_file_location("m03", ROOT / "scripts/03_run_dual_cohort_handover_modeling.py")
m03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m03)


def run_b1_dimensionality_sweep() -> dict:
    t0 = time.time()
    master = json.loads((RES_DIR / "MASTER_ROUTEA_RESULTS_LOCKED.json").read_text())

    # --- Load VitalDB exactly as in 03 ---
    v_clin = pd.read_parquet(VITAL_DIR / "vitaldb_handover_clinical_hemo_hrv.parquet")
    v_emb = pd.read_parquet(VITAL_DIR / "vitaldb_handover_ecgfounder_embeddings.parquet")
    emb_mean_cols = [f"emb_mean_{j:04d}" for j in range(1024)]
    emb_end_cols = [f"emb_end_{j:04d}" for j in range(1024)]
    merged = v_clin.merge(v_emb[["caseid", *emb_mean_cols, *emb_end_cols]], on="caseid", how="left", validate="one_to_one")
    E_vital = 0.5 * merged[emb_mean_cols].fillna(0.0).to_numpy(dtype=np.float32) + 0.5 * merged[emb_end_cols].fillna(0.0).to_numpy(dtype=np.float32)
    valid_vital = (merged["ecg_valid"].fillna(0).to_numpy(dtype=int) == 1).astype(int)
    df_v = v_clin.copy()
    df_v["preop_ecg_abn"] = (~df_v["preop_ecg"].fillna("Normal Sinus Rhythm").isin(["Normal", "Normal Sinus Rhythm"])).astype(int)
    df_v["preop_pft_abn"] = (df_v["preop_pft"].fillna("Normal") != "Normal").astype(int)

    v_m0_num = ["age", "sex_male", "bmi", "asa", "is_emergency", "preop_htn", "preop_dm", "t0_egfr", "t0_hb"]
    v_m1_num = [
        *v_m0_num, "height", "weight", "preop_ecg_abn", "preop_pft_abn",
        "operation_duration_min", "elapsed_anesthesia_at_opend_min", "preop_hospital_days",
        "t0_cr", "t0_bun", "t0_alb", "t0_plt", "t0_wbc", "t0_na", "t0_k", "t0_gluc", "t0_ast", "t0_alt",
        "used_invasive_art", "map_mean", "hr_mean", "spo2_mean",
    ]
    v_m2_num = [
        *v_m1_num,
        "map_min", "map_std", "map_cv", "map_arv", "twa_map_lt65", "minutes_map_lt65", "minutes_map_lt55",
        "hr_max", "hr_std", "spo2_min", "minutes_spo2_lt92",
        "end15m_hr", "end15m_map", "end15m_spo2", "end15m_shock_index",
    ]
    v_m2_cat = ["department", "approach", "position"]

    # --- Load MIMIC-IV exactly as in 03 ---
    df_m = pd.read_parquet(MIMIC_DIR / "mimic_handover_clean_master.parquet")
    m_emb_cols = [f"embedding_{j:04d}" for j in range(1024)]
    E_mimic = df_m[m_emb_cols].fillna(0.0).to_numpy(dtype=np.float32)
    valid_mimic = df_m["ecg_embedded_ok"].fillna(0).to_numpy(dtype=int)
    df_m_tab = df_m.drop(columns=m_emb_cols).copy()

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

    pred_v = pd.read_parquet(DATA_LAYERS / "vitaldb_primary_predictions.parquet")
    pred_m = pd.read_parquet(DATA_LAYERS / "mimic_primary_predictions.parquet")

    sweep_rows = []
    out_dict = {"ks": [4, 8, 16, 32, 64], "cohorts": {}}

    for cname, df_full, E_full, v_full, num_cols, cat_cols, pid_col, y_col, pred_df, master_key in [
        ("MIMIC-IV", df_m_tab, E_mimic, valid_mimic, m_m2_num, [], "subject_id", "post_t0_major_adverse_30d", pred_m, "mimic_primary_major_adverse_30d"),
        ("VitalDB", df_v, E_vital, valid_vital, v_m2_num, v_m2_cat, "subjectid", "post_opend_de_novo_organ_injury", pred_v, "vitaldb_primary_de_novo_organ_injury"),
    ]:
        tr_m = (df_full["outer_split"] == "train").to_numpy()
        ca_m = (df_full["outer_split"] == "cal").to_numpy()
        te_m = (df_full["outer_split"] == "test").to_numpy()

        df_tr = df_full.loc[tr_m].reset_index(drop=True)
        df_ca = df_full.loc[ca_m].reset_index(drop=True)
        df_te = df_full.loc[te_m].reset_index(drop=True)
        y_tr = df_tr[y_col].to_numpy(dtype=int)
        y_te = df_te[y_col].to_numpy(dtype=int)
        g_tr = df_tr[pid_col].astype(str).to_numpy()

        # Reference M3 locked test predictions aligned by patient
        te_ref = pred_df[pred_df["outer_split"] == "test"].reset_index(drop=True)
        assert (te_ref[pid_col].astype(str).to_numpy() == df_te[pid_col].astype(str).to_numpy()).all(), f"Row alignment mismatch in {cname}!"
        m3_metrics = master[master_key]["stage_metrics"]["locked_test"]["M3"]
        m2_metrics = master[master_key]["stage_metrics"]["locked_test"]["M2"]

        c_rows = []
        for k in (4, 8, 16, 32, 64):
            _, _, p_te = m03.fit_fair_concatenated_pca_comparator(
                df_tr, E_full[tr_m], v_full[tr_m], y_tr, g_tr,
                df_ca, E_full[ca_m], v_full[ca_m],
                df_te, E_full[te_m], v_full[te_m],
                num_cols, cat_cols, n_pca=k, use_lr_blend=True,
            )
            met = m03.compute_metrics(y_te, p_te)
            eval_df = pd.DataFrame({
                pid_col: df_te[pid_col].astype(str),
                y_col: y_te,
                "p_k": p_te,
                "p_M3": te_ref["p_M3"].to_numpy(),
            })
            boot = m03.patient_cluster_bootstrap_paired(eval_df, pid_col, y_col, "p_k", "p_M3", n_boot=2000, seed=100 + k)
            row = {
                "cohort": cname,
                "k_pca": k,
                "auroc": round(met["auroc"], 4),
                "auroc_ci_lo": round(boot["auroc_ref_ci"][0], 4),
                "auroc_ci_hi": round(boot["auroc_ref_ci"][1], 4),
                "auprc": round(met["auprc"], 4),
                "log_loss": round(met["log_loss"], 4),
                "brier": round(met["brier"], 4),
                "citl": round(met["citl"], 4),
                "cal_slope": round(met["cal_slope"], 4),
                "delta_auroc_M3_minus_k": round(boot["delta_auroc"]["est"], 4),
                "delta_auroc_ci_lo": round(boot["delta_auroc"]["ci_lo"], 4),
                "delta_auroc_ci_hi": round(boot["delta_auroc"]["ci_hi"], 4),
                "p_boot_vs_M3": round(boot["delta_auroc"]["p_boot"], 4),
                "rpv_norm_M3_vs_k_pct": round(boot["rpv_entropy_norm"]["est"] * 100.0, 2),
                "m3_ref_auroc": round(m3_metrics["auroc"], 4),
                "m3_ref_log_loss": round(m3_metrics["log_loss"], 4),
                "m2_ref_auroc": round(m2_metrics["auroc"], 4),
            }
            c_rows.append(row)
            sweep_rows.append(row)
            print(f"  [B1 {cname} k={k:2d}] AUROC={row['auroc']:.4f} ({row['auroc_ci_lo']:.4f}-{row['auroc_ci_hi']:.4f}) | LL={row['log_loss']:.4f} | Slope={row['cal_slope']:.3f} | M3-k={row['delta_auroc_M3_minus_k']:+.4f} (P={row['p_boot_vs_M3']:.4f})")

        # Exact parity check vs locked Table 2 at k=8 and k=64
        locked_8 = round(master[master_key]["stage_metrics"]["locked_test"]["M_8pc_xgb"]["auroc"], 4)
        locked_64 = round(master[master_key]["stage_metrics"]["locked_test"]["M_naive64"]["auroc"], 4)
        got_8 = [r["auroc"] for r in c_rows if r["k_pca"] == 8][0]
        got_64 = [r["auroc"] for r in c_rows if r["k_pca"] == 64][0]
        assert abs(got_8 - locked_8) <= 0.0002, f"Parity mismatch k=8 {cname}: {got_8} vs {locked_8}"
        assert abs(got_64 - locked_64) <= 0.0002, f"Parity mismatch k=64 {cname}: {got_64} vs {locked_64}"
        print(f"  ✅ Exact Table 2 parity verified for {cname}: k=8 ({got_8}=={locked_8}), k=64 ({got_64}=={locked_64})")
        out_dict["cohorts"][cname] = c_rows

    pd.DataFrame(sweep_rows).to_csv(TABLES_DIR / "Supplementary_Table_S1_PCA_Dimensionality_Sensitivity.csv", index=False)
    pd.DataFrame(sweep_rows).to_csv(DATA_LAYERS / "figs2a_b_pca_dimensionality_sweep.csv", index=False)
    out_dict["elapsed_seconds"] = round(time.time() - t0, 2)
    return out_dict


def run_b2_normotensive_interpretability() -> dict:
    master = json.loads((RES_DIR / "MASTER_ROUTEA_RESULTS_LOCKED.json").read_text())
    pred_v = pd.read_parquet(DATA_LAYERS / "vitaldb_primary_predictions.parquet")
    pred_m = pd.read_parquet(DATA_LAYERS / "mimic_primary_predictions.parquet")
    v_emb = pd.read_parquet(VITAL_DIR / "vitaldb_handover_ecgfounder_embeddings.parquet")
    df_m_full = pd.read_parquet(MIMIC_DIR / "mimic_handover_clean_master.parquet")
    vaso_m = pd.read_parquet(MIMIC_DIR / "mimic_pre_t0_vasopressor_audit.parquet")

    # Merge exact MetaVision vasopressor at T0 into pred_m
    vaso_cols = [c for c in ("hadm_id", "vasopressor_active_at_t0", "vaso_active_last1h", "any_vaso_0_24h") if c in vaso_m.columns]
    if "hadm_id" in vaso_cols:
        pred_m = pred_m.merge(vaso_m[vaso_cols].drop_duplicates("hadm_id"), on="hadm_id", how="left")

    # Compute training-fitted PC1-PC8 scores for interpretability Spearman correlations
    # VitalDB embeddings
    emb_mean_cols = [f"emb_mean_{j:04d}" for j in range(1024)]
    emb_end_cols = [f"emb_end_{j:04d}" for j in range(1024)]
    v_m = pred_v.merge(v_emb[["caseid", *emb_mean_cols, *emb_end_cols]], on="caseid", how="left", validate="one_to_one")
    Ev = 0.5 * v_m[emb_mean_cols].fillna(0.0).to_numpy(dtype=np.float32) + 0.5 * v_m[emb_end_cols].fillna(0.0).to_numpy(dtype=np.float32)
    tr_v = (pred_v["outer_split"] == "train").to_numpy()
    sc_v = StandardScaler().fit(Ev[tr_v])
    pca_v = PCA(n_components=8, random_state=42, svd_solver="full").fit(sc_v.transform(Ev[tr_v]))
    Zv = pca_v.transform(sc_v.transform(Ev))
    for j in range(8):
        pred_v[f"ecg_pc{j+1}"] = Zv[:, j]

    # MIMIC embeddings
    m_emb_cols = [f"embedding_{j:04d}" for j in range(1024)]
    m_e_map = df_m_full[["hadm_id", *m_emb_cols]].drop_duplicates("hadm_id")
    m_m = pred_m.merge(m_e_map, on="hadm_id", how="left", validate="one_to_one")
    Em = m_m[m_emb_cols].fillna(0.0).to_numpy(dtype=np.float32)
    tr_m = (pred_m["outer_split"] == "train").to_numpy()
    sc_m = StandardScaler().fit(Em[tr_m])
    pca_m = PCA(n_components=8, random_state=42, svd_solver="full").fit(sc_m.transform(Em[tr_m]))
    Zm = pca_m.transform(sc_m.transform(Em))
    for j in range(8):
        pred_m[f"ecg_pc{j+1}"] = Zm[:, j]

    # Exact locked training 75th percentile waveform thresholds
    q75_v = float(master["vitaldb_primary_de_novo_organ_injury"]["locked_thresholds_from_train"]["waveform_q75_score"])
    q75_m = float(master["mimic_primary_major_adverse_30d"]["locked_thresholds_from_train"]["waveform_q75_score"])

    oot_v = pred_v[pred_v["outer_split"].isin(["cal", "test"])].copy()
    normo_v = oot_v[oot_v["twa_map_lt65"].notna() & (oot_v["twa_map_lt65"] <= 0.5) & oot_v["end15m_map"].notna() & (oot_v["end15m_map"] >= 65.0)].copy()
    normo_v["wave_hi"] = (normo_v["s_waveform"] >= q75_v).astype(int)

    oot_m = pred_m[pred_m["outer_split"].isin(["cal", "test"])].copy()
    normo_m = oot_m[oot_m["twa_map_lt65"].notna() & (oot_m["twa_map_lt65"] <= 0.5) & oot_m["end6h_map_mean"].notna() & (oot_m["end6h_map_mean"] >= 65.0)].copy()
    normo_m["wave_hi"] = (normo_m["s_waveform"] >= q75_m).astype(int)

    assert len(normo_v) == 1595 and int(normo_v["wave_hi"].sum()) == 301, f"VitalDB normo mismatch: {len(normo_v)}, {normo_v['wave_hi'].sum()}"
    assert len(normo_m) == 1186 and int(normo_m["wave_hi"].sum()) == 274, f"MIMIC normo mismatch: {len(normo_m)}, {normo_m['wave_hi'].sum()}"
    print(f"  ✅ Exact OOT normotensive cohorts verified: VitalDB n={len(normo_v)} (hi={int(normo_v['wave_hi'].sum())}), MIMIC n={len(normo_m)} (hi={int(normo_m['wave_hi'].sum())})")

    def summarize_features(df_sub: pd.DataFrame, specs: list[tuple[str, str, str, str]]) -> list[dict]:
        rows = []
        hi_df = df_sub[df_sub["wave_hi"] == 1]
        lo_df = df_sub[df_sub["wave_hi"] == 0]
        sw = df_sub["s_waveform"].to_numpy(dtype=float)

        for col, label, domain, ftype in specs:
            if col not in df_sub.columns:
                continue
            v_all = pd.to_numeric(df_sub[col], errors="coerce")
            v_hi = pd.to_numeric(hi_df[col], errors="coerce").dropna()
            v_lo = pd.to_numeric(lo_df[col], errors="coerce").dropna()
            if len(v_hi) < 5 or len(v_lo) < 5:
                continue
            mask_ok = v_all.notna().to_numpy()
            rho, p_rho = spearmanr(sw[mask_ok], v_all.to_numpy(dtype=float)[mask_ok])

            if ftype == "binary":
                p1, p0 = float(v_hi.mean()), float(v_lo.mean())
                hi_str = f"{int(v_hi.sum())} ({p1*100:.1f}%)"
                lo_str = f"{int(v_lo.sum())} ({p0*100:.1f}%)"
                pooled_sd = np.sqrt(max(0.5 * (p1 * (1 - p1) + p0 * (1 - p0)), 1e-8))
                smd = (p1 - p0) / pooled_sd
                _, pval = fisher_exact([[int(v_hi.sum()), int(len(v_hi) - v_hi.sum())], [int(v_lo.sum()), int(len(v_lo) - v_lo.sum())]])
            else:
                hi_str = f"{v_hi.median():.2f} ({v_hi.quantile(0.25):.2f}–{v_hi.quantile(0.75):.2f})"
                lo_str = f"{v_lo.median():.2f} ({v_lo.quantile(0.25):.2f}–{v_lo.quantile(0.75):.2f})"
                pooled_sd = np.sqrt(max(0.5 * (v_hi.var(ddof=1) + v_lo.var(ddof=1)), 1e-8))
                smd = (v_hi.mean() - v_lo.mean()) / pooled_sd
                _, pval = mannwhitneyu(v_hi, v_lo, alternative="two-sided")

            rows.append({
                "feature": col,
                "label": label,
                "domain": domain,
                "type": ftype,
                "high_strain": hi_str,
                "low_strain": lo_str,
                "signed_smd": round(float(smd), 3),
                "spearman_rho": round(float(rho), 3),
                "p_value": float(pval),
                "p_spearman": float(p_rho),
            })
        return rows

    vital_specs = [
        ("hrv_rmssd", "RMSSD (ms)", "Sinus HRV", "cont"),
        ("hrv_sd1", "Poincare SD1 (ms)", "Sinus HRV", "cont"),
        ("hrv_sd2", "Poincare SD2 (ms)", "Sinus HRV", "cont"),
        ("hrv_sdnn", "SDNN (ms)", "Sinus HRV", "cont"),
        ("hrv_pnn50", "pNN50 (%)", "Sinus HRV", "cont"),
        ("hrv_mean_rr", "Mean NN interval (ms)", "Sinus HRV", "cont"),
        ("hrv_cv_rr", "RR coeff. of variation", "Sinus HRV", "cont"),
        ("ecg_intraop_cosine_drift", "Intraop ECG cosine drift", "ECG Embedding", "cont"),
        ("ecg_window_dispersion", "ECG window dispersion", "ECG Embedding", "cont"),
        ("hr_mean", "Pre-T0 mean HR (bpm)", "Hemodynamics", "cont"),
        ("end15m_hr", "Terminal 15-min HR (bpm)", "Hemodynamics", "cont"),
        ("end15m_map", "Terminal 15-min MAP (mmHg)", "Hemodynamics", "cont"),
        ("end15m_shock_index", "Terminal 15-min shock index", "Hemodynamics", "cont"),
        ("twa_map_lt65", "TWA-MAP < 65 mmHg", "Hemodynamics", "cont"),
        ("age", "Age (yr)", "Clinical", "cont"),
        ("sex_male", "Male sex", "Clinical", "binary"),
        ("asa", "ASA physical status", "Clinical", "cont"),
        ("t0_egfr", "Preop eGFR (mL/min/1.73m2)", "Clinical", "cont"),
        ("t0_hb", "Preop hemoglobin (g/dL)", "Clinical", "cont"),
        ("t0_alb", "Preop albumin (g/dL)", "Clinical", "cont"),
        ("operation_duration_min", "Surgical duration (min)", "Clinical", "cont"),
        ("preop_ecg_abn", "Abnormal preop 12-lead ECG", "Clinical", "binary"),
        ("ecg_pc1", "ECGFounder PC1", "Embedding PC", "cont"),
        ("ecg_pc2", "ECGFounder PC2", "Embedding PC", "cont"),
        ("ecg_pc3", "ECGFounder PC3", "Embedding PC", "cont"),
        ("ecg_pc4", "ECGFounder PC4", "Embedding PC", "cont"),
        ("ecg_pc5", "ECGFounder PC5", "Embedding PC", "cont"),
        ("ecg_pc6", "ECGFounder PC6", "Embedding PC", "cont"),
        ("ecg_pc7", "ECGFounder PC7", "Embedding PC", "cont"),
        ("ecg_pc8", "ECGFounder PC8", "Embedding PC", "cont"),
    ]

    vaso_col_use = "vaso_active_last1h" if "vaso_active_last1h" in normo_m.columns else ("vasopressor_active_at_t0" if "vasopressor_active_at_t0" in normo_m.columns else None)
    mimic_specs = [
        ("embedding_l2_norm", "ECGFounder L2 norm", "ECG Embedding", "cont"),
        ("hr_mean", "0-24h mean HR (bpm)", "Hemodynamics", "cont"),
        ("hr_max", "0-24h max HR (bpm)", "Hemodynamics", "cont"),
        ("hr_std", "0-24h HR SD (bpm)", "Hemodynamics", "cont"),
        ("end6h_hr_mean", "Terminal 6-h HR (bpm)", "Hemodynamics", "cont"),
        ("end6h_map_mean", "Terminal 6-h MAP (mmHg)", "Hemodynamics", "cont"),
        ("end6h_shock_index", "Terminal 6-h shock index", "Hemodynamics", "cont"),
        ("twa_map_lt65", "TWA-MAP < 65 mmHg", "Hemodynamics", "cont"),
        ("spo2_mean", "0-24h mean SpO2 (%)", "Hemodynamics", "cont"),
        ("lactate_max", "Pre-T0 max lactate (mmol/L)", "Laboratory", "cont"),
        ("creatinine_last", "Last pre-T0 Cr (mg/dL)", "Laboratory", "cont"),
        ("hemoglobin_min", "Min pre-T0 Hb (g/dL)", "Laboratory", "cont"),
        ("ph_min", "Min pre-T0 arterial pH", "Laboratory", "cont"),
        ("bicarb_min", "Min pre-T0 bicarbonate", "Laboratory", "cont"),
        ("age_at_admit", "Age (yr)", "Clinical", "cont"),
        ("sex_male", "Male sex", "Clinical", "binary"),
        ("prior_af", "Prior atrial fibrillation", "Clinical", "binary"),
        ("chf", "Prior heart failure", "Clinical", "binary"),
        ("ckd", "Prior CKD", "Clinical", "binary"),
        ("proc_CABG", "Isolated CABG", "Clinical", "binary"),
        ("proc_Valve", "Valve surgery", "Clinical", "binary"),
        ("proc_CABG_Valve", "Combined CABG + valve", "Clinical", "binary"),
        ("ecg_pc1", "ECGFounder PC1", "Embedding PC", "cont"),
        ("ecg_pc2", "ECGFounder PC2", "Embedding PC", "cont"),
        ("ecg_pc3", "ECGFounder PC3", "Embedding PC", "cont"),
        ("ecg_pc4", "ECGFounder PC4", "Embedding PC", "cont"),
        ("ecg_pc5", "ECGFounder PC5", "Embedding PC", "cont"),
        ("ecg_pc6", "ECGFounder PC6", "Embedding PC", "cont"),
        ("ecg_pc7", "ECGFounder PC7", "Embedding PC", "cont"),
        ("ecg_pc8", "ECGFounder PC8", "Embedding PC", "cont"),
    ]
    if vaso_col_use:
        mimic_specs.insert(14, (vaso_col_use, "Active vasopressor at T0", "Hemodynamics", "binary"))

    v_rows = summarize_features(normo_v, vital_specs)
    m_rows = summarize_features(normo_m, mimic_specs)

    all_rows = [{"cohort": "VitalDB (n=1,595: 301 hi vs 1,294 lo)", **r} for r in v_rows] + [
        {"cohort": "MIMIC-IV (n=1,186: 274 hi vs 912 lo)", **r} for r in m_rows
    ]
    pd.DataFrame(all_rows).to_csv(TABLES_DIR / "Supplementary_Table_S2_Normotensive_Strain_Interpretability.csv", index=False)
    pd.DataFrame(v_rows).to_csv(DATA_LAYERS / "figs2c_vitaldb_strain_profile.csv", index=False)
    pd.DataFrame(m_rows).to_csv(DATA_LAYERS / "figs2d_mimic_strain_profile.csv", index=False)

    print("\n  Top VitalDB Normotensive Waveform Strain Correlates (|Spearman rho|):")
    for r in sorted([x for x in v_rows if x["domain"] != "Embedding PC"], key=lambda x: abs(x["spearman_rho"]), reverse=True)[:10]:
        print(f"    {r['label']:28s} | hi={r['high_strain']:22s} vs lo={r['low_strain']:22s} | SMD={r['signed_smd']:+.3f} | rho={r['spearman_rho']:+.3f} | P={r['p_value']:.2e}")
    print("  Top VitalDB Embedding PCs:")
    for r in sorted([x for x in v_rows if x["domain"] == "Embedding PC"], key=lambda x: abs(x["spearman_rho"]), reverse=True)[:4]:
        print(f"    {r['label']:16s} | rho={r['spearman_rho']:+.3f} | P={r['p_spearman']:.2e}")

    print("\n  Top MIMIC-IV Normotensive Waveform Strain Correlates (|Spearman rho|):")
    for r in sorted([x for x in m_rows if x["domain"] != "Embedding PC"], key=lambda x: abs(x["spearman_rho"]), reverse=True)[:10]:
        print(f"    {r['label']:28s} | hi={r['high_strain']:22s} vs lo={r['low_strain']:22s} | SMD={r['signed_smd']:+.3f} | rho={r['spearman_rho']:+.3f} | P={r['p_value']:.2e}")
    print("  Top MIMIC-IV Embedding PCs:")
    for r in sorted([x for x in m_rows if x["domain"] == "Embedding PC"], key=lambda x: abs(x["spearman_rho"]), reverse=True)[:4]:
        print(f"    {r['label']:16s} | rho={r['spearman_rho']:+.3f} | P={r['p_spearman']:.2e}")

    return {
        "vitaldb_oot_normotensive_n": int(len(normo_v)),
        "vitaldb_high_n": int(normo_v["wave_hi"].sum()),
        "mimic_oot_normotensive_n": int(len(normo_m)),
        "mimic_high_n": int(normo_m["wave_hi"].sum()),
        "vitaldb_profile": v_rows,
        "mimic_profile": m_rows,
    }


def main():
    print("=== Running B1: PCA Dimensionality Sensitivity Sweep (k = 4, 8, 16, 32, 64) ===")
    b1 = run_b1_dimensionality_sweep()
    print("\n=== Running B2: Normotensive High vs Low Waveform Strain Interpretability ===")
    b2 = run_b2_normotensive_interpretability()

    out = {"B1_pca_dimensionality_sensitivity": b1, "B2_normotensive_interpretability": b2}
    (RES_DIR / "B1_B2_REVISIONS_LOCKED.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("\n✅ Saved results/B1_B2_REVISIONS_LOCKED.json + Supplementary Tables S1 & S2!")


if __name__ == "__main__":
    main()
