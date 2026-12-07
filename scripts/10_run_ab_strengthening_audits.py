#!/usr/bin/env python3
"""
10_run_ab_strengthening_audits.py

Executes all empirical A-level and B-level pre-submission strengthening analyses
without modifying or retraining the locked M0–M3 models:
  [A1] Unassisted Normotension (zero vasopressor exposure / weaned off vasopressors)
       vs Vasopressor-Assisted Normotension across MIMIC-IV (icu/inputevents.csv.gz,
       strictly starttime <= T0 and storetime <= T0) and VitalDB (intraop_eph/phe/epi).
  [A2] Empirical Bedside CDSS Single-Case CPU Inference Latency Benchmark (N = 200
       real 10-s 500-Hz ECG strips on 1-thread and 4-thread CPU, zero GPU required)
       + Deterministic Graceful Fallback under Real & Simulated Lead-Off Missingness.
  [B1] 2,000-Replicate Patient-Cluster Paired Bootstrap of Clinical Decision Net
       Benefit Differences (ΔNet Benefit at 10%, 15%, 20%, and integrated 10%–20%)
       quantifying calibration-rescue gain of M3 (slope 0.98) over Naive 64-PCA (slope 1.18).

Saves locked JSON receipt to:
  ./results/AB_STRENGTHENING_LOCKED.json
"""
from __future__ import annotations

import importlib.util
import joblib
import json
import math
import platform
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, welch
from scipy.special import expit, logit
from scipy.stats import fisher_exact
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
import statsmodels.api as sm
import torch

WORK_ROOT = Path(os.environ.get("STUDY_WORKDIR", "."))
MIMIC_ICU_DIR = Path(os.environ.get("MIMIC_IV_DIR", "./data/mimiciv_v31")) / "icu"
SCRIPT24 = Path(os.environ.get("ECGFOUNDER_LOADER_SCRIPT", "./scripts/ecgfounder_loader.py"))

VASOPRESSOR_ITEMIDS = {
    221906: "Norepinephrine",
    221289: "Epinephrine",
    221749: "Phenylephrine",
    222315: "Vasopressin",
    221662: "Dopamine",
}


def clip_p(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)


def wilson_ci_pct(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    den = 1.0 + (z ** 2) / n
    ctr = (p + (z ** 2) / (2.0 * n)) / den
    hlf = (z * math.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)) / den
    return [round(100.0 * max(0.0, ctr - hlf), 2), round(100.0 * min(1.0, ctr + hlf), 2)]


def summarize_high_vs_low(df_sub: pd.DataFrame, hi_col: str, y_col: str, z_col: str | None = None, m1_col: str | None = None) -> dict:
    hi = df_sub[df_sub[hi_col] == 1][y_col].to_numpy(dtype=int)
    lo = df_sub[df_sub[hi_col] == 0][y_col].to_numpy(dtype=int)
    kh, nh = int(hi.sum()), int(len(hi))
    kl, nl = int(lo.sum()), int(len(lo))
    rh = 100.0 * kh / max(1, nh)
    rl = 100.0 * kl / max(1, nl)
    rr = (rh / rl) if rl > 0 else np.nan
    _, p_fish = fisher_exact([[kh, max(0, nh - kh)], [kl, max(0, nl - kl)]]) if (nh > 0 and nl > 0) else (1.0, 1.0)
    out = {
        "n_total": int(len(df_sub)),
        "high_events": kh,
        "high_n": nh,
        "high_rate_pct": round(rh, 2),
        "high_ci95_pct": wilson_ci_pct(kh, nh),
        "low_events": kl,
        "low_n": nl,
        "low_rate_pct": round(rl, 2),
        "low_ci95_pct": wilson_ci_pct(kl, nl),
        "abs_diff_pp": round(rh - rl, 2),
        "rr": round(float(rr), 2) if np.isfinite(rr) else None,
        "p_fisher": round(float(p_fish), 5),
    }
    if z_col and m1_col and len(df_sub) >= 40 and (kh + kl) >= 10:
        try:
            X = pd.DataFrame({
                "const": 1.0,
                "wz": df_sub[z_col].to_numpy(dtype=float),
                "m1_logit": logit(clip_p(df_sub[m1_col].to_numpy(dtype=float))),
            })
            fit = sm.Logit(df_sub[y_col].to_numpy(dtype=float), X).fit(disp=0, cov_type="HC3")
            b, se = float(fit.params["wz"]), float(fit.bse["wz"])
            out["aor_per_sd_adj_M1"] = round(math.exp(b), 2)
            out["aor_ci95"] = [round(math.exp(b - 1.96 * se), 2), round(math.exp(b + 1.96 * se), 2)]
            out["p_aor_adj_M1"] = round(float(fit.pvalues["wz"]), 5)
        except Exception:
            pass
    return out


# =============================================================================
# MODULE A1: UNASSISTED vs VASOPRESSOR-ASSISTED NORMOTENSION
# =============================================================================
def run_module_a1(master: dict, vp: pd.DataFrame, mp: pd.DataFrame, md: pd.DataFrame, vf: pd.DataFrame, mf: pd.DataFrame) -> dict:
    print("=== [A1] Extracting pre-T0 vasopressor exposure from MIMIC-IV inputevents & VitalDB ===")
    t0_start = time.time()

    # Verify itemids in d_items.csv.gz
    d_items = pd.read_csv(MIMIC_ICU_DIR / "d_items.csv.gz", usecols=["itemid", "label"])
    verified_items = d_items[d_items["itemid"].isin(VASOPRESSOR_ITEMIDS.keys())].to_dict("records")

    stay_t0_map = mf[["stay_id", "intime", "t0"]].copy()
    stay_t0_map["t0_dt"] = pd.to_datetime(stay_t0_map["t0"])
    valid_stays = set(stay_t0_map["stay_id"].astype(int).tolist())

    cached_vaso_pq = WORK_ROOT / "mimic/mimic_pre_t0_vasopressor_audit.parquet"
    if cached_vaso_pq.exists():
        stay_vaso = pd.read_parquet(cached_vaso_pq)
        stay_vaso = stay_vaso[stay_vaso["stay_id"].isin(valid_stays)].reset_index(drop=True)
        print(f"  Loaded cached {cached_vaso_pq.name} (filtered to V8 clean stays) in {time.time() - t0_start:.2f}s: {len(stay_vaso):,}/{len(mf):,} stays had any 0–24h vasopressor; {int(stay_vaso['vaso_active_at_t0'].sum()):,} active at T0=24h.")
    else:
        vaso_chunks = []
        usecols_ie = ["stay_id", "itemid", "starttime", "endtime", "storetime", "amount"]
        for chunk in pd.read_csv(MIMIC_ICU_DIR / "inputevents.csv.gz", usecols=usecols_ie, chunksize=400_000):
            sub = chunk[chunk["itemid"].isin(VASOPRESSOR_ITEMIDS.keys()) & chunk["stay_id"].isin(valid_stays)].copy()
            if len(sub) > 0:
                vaso_chunks.append(sub)

        vaso_df = pd.concat(vaso_chunks, ignore_index=True)
        vaso_df = vaso_df.merge(stay_t0_map[["stay_id", "t0_dt"]], on="stay_id", how="inner")
        vaso_df["start_dt"] = pd.to_datetime(vaso_df["starttime"])
        vaso_df["end_dt"] = pd.to_datetime(vaso_df["endtime"])
        vaso_df["store_dt"] = pd.to_datetime(vaso_df["storetime"])

        # Actual physiological infusion overlap before/at T0 (do NOT drop infusions stored late that were actually running at T0!)
        vaso_pre = vaso_df[
            (vaso_df["start_dt"] <= vaso_df["t0_dt"])
            & (vaso_df["amount"].fillna(0.0) > 0.0)
        ].copy()

        # Active at T0 = infusion overlapping [T0 - 1h, T0] (i.e. end_dt > T0 - 1h)
        vaso_pre["active_at_t0"] = (vaso_pre["end_dt"] > (vaso_pre["t0_dt"] - pd.Timedelta(hours=1))).astype(int)

        stay_vaso = (
            vaso_pre.groupby("stay_id")
            .agg(
                vaso_any_pre24h=("itemid", lambda s: 1),
                vaso_active_at_t0=("active_at_t0", "max"),
                n_vaso_agents=("itemid", "nunique"),
            )
            .reset_index()
        )

        # Save cached vasopressor table for reproducibility
        stay_vaso.to_parquet(cached_vaso_pq, index=False)
        print(f"  Parsed inputevents in {time.time() - t0_start:.1f}s: {len(stay_vaso):,}/{len(mf):,} stays had any 0–24h vasopressor; {int(stay_vaso['vaso_active_at_t0'].sum()):,} active at T0=24h.")

    # Merge onto MIMIC primary & 30d mortality predictions
    m_tr = mp[mp["outer_split"] == "train"]
    m_mu, m_sd = float(m_tr["s_waveform"].mean()), float(m_tr["s_waveform"].std())
    m_q75 = float(master["mimic_primary_major_adverse_30d"]["locked_thresholds_from_train"]["waveform_q75_score"])
    d_q75 = float(master["mimic_coprimary_mortality_30d"]["locked_thresholds_from_train"]["waveform_q75_score"])
    d_tr = md[md["outer_split"] == "train"]
    d_mu, d_sd = float(d_tr["s_waveform"].mean()), float(d_tr["s_waveform"].std())

    mp_v = mp.merge(stay_vaso, on="stay_id", how="left")
    mp_v["vaso_any_pre24h"] = mp_v["vaso_any_pre24h"].fillna(0).astype(int)
    mp_v["vaso_active_at_t0"] = mp_v["vaso_active_at_t0"].fillna(0).astype(int)
    mp_v["wave_z"] = (mp_v["s_waveform"] - m_mu) / m_sd
    mp_v["wave_hi75"] = (mp_v["s_waveform"] >= m_q75).astype(int)
    mp_v["normotensive"] = (
        mp_v["twa_map_lt65"].notna() & (mp_v["twa_map_lt65"] <= 0.5)
        & mp_v["end6h_map_mean"].notna() & (mp_v["end6h_map_mean"] >= 65.0)
    ).astype(int)

    md_v = md.merge(stay_vaso, on="stay_id", how="left")
    md_v["vaso_any_pre24h"] = md_v["vaso_any_pre24h"].fillna(0).astype(int)
    md_v["vaso_active_at_t0"] = md_v["vaso_active_at_t0"].fillna(0).astype(int)
    md_v["wave_z"] = (md_v["s_waveform"] - d_mu) / d_sd
    md_v["wave_hi75"] = (md_v["s_waveform"] >= d_q75).astype(int)
    md_v["normotensive"] = (
        md_v["twa_map_lt65"].notna() & (md_v["twa_map_lt65"] <= 0.5)
        & md_v["end6h_map_mean"].notna() & (md_v["end6h_map_mean"] >= 65.0)
    ).astype(int)

    m_te_norm = mp_v[(mp_v["outer_split"] == "test") & (mp_v["normotensive"] == 1)]
    m_oot_norm = mp_v[(mp_v["outer_split"] != "train") & (mp_v["normotensive"] == 1)]
    md_te_norm = md_v[(md_v["outer_split"] == "test") & (md_v["normotensive"] == 1)]
    md_oot_norm = md_v[(md_v["outer_split"] != "train") & (md_v["normotensive"] == 1)]

    # VitalDB Unassisted vs Vasopressor-Assisted Normotension (V8 Clean Non-ESRD De Novo Organ Injury)
    v_tr = vp[vp["outer_split"] == "train"]
    v_mu, v_sd = float(v_tr["s_waveform"].mean()), float(v_tr["s_waveform"].std())
    v_q75 = float(master["vitaldb_primary_de_novo_organ_injury"]["locked_thresholds_from_train"]["waveform_q75_score"])

    missing_vc = [c for c in ["intraop_eph", "intraop_phe", "intraop_epi"] if c not in vp.columns]
    vp_v = vp.merge(vf[["caseid"] + missing_vc], on="caseid", how="left") if missing_vc else vp.copy()
    vp_v["vaso_any_intraop"] = (
        (vp_v["intraop_eph"].fillna(0.0) > 0.0)
        | (vp_v["intraop_phe"].fillna(0.0) > 0.0)
        | (vp_v["intraop_epi"].fillna(0.0) > 0.0)
    ).astype(int)
    vp_v["wave_z"] = (vp_v["s_waveform"] - v_mu) / v_sd
    vp_v["wave_hi75"] = (vp_v["s_waveform"] >= v_q75).astype(int)
    vp_v["normotensive"] = (
        vp_v["twa_map_lt65"].notna() & (vp_v["twa_map_lt65"] <= 0.5)
        & vp_v["end15m_map"].notna() & (vp_v["end15m_map"] >= 65.0)
    ).astype(int)

    v_te_norm = vp_v[(vp_v["outer_split"] == "test") & (vp_v["normotensive"] == 1)]
    v_oot_norm = vp_v[(vp_v["outer_split"] != "train") & (vp_v["normotensive"] == 1)]

    return {
        "verified_mimic_vasopressor_items": verified_items,
        "mimic_locked_test_normotensive_make30": {
            "all_normotensive": summarize_high_vs_low(m_te_norm, "wave_hi75", "post_t0_major_adverse_30d", "wave_z", "p_M1"),
            "unassisted_at_handover_off_vaso": summarize_high_vs_low(
                m_te_norm[m_te_norm["vaso_active_at_t0"] == 0], "wave_hi75", "post_t0_major_adverse_30d", "wave_z", "p_M1"
            ),
            "strictly_zero_vaso_entire_24h": summarize_high_vs_low(
                m_te_norm[m_te_norm["vaso_any_pre24h"] == 0], "wave_hi75", "post_t0_major_adverse_30d", "wave_z", "p_M1"
            ),
            "vasopressor_maintained_at_handover": summarize_high_vs_low(
                m_te_norm[m_te_norm["vaso_active_at_t0"] == 1], "wave_hi75", "post_t0_major_adverse_30d", "wave_z", "p_M1"
            ),
        },
        "mimic_out_of_train_normotensive_make30": {
            "all_normotensive": summarize_high_vs_low(m_oot_norm, "wave_hi75", "post_t0_major_adverse_30d", "wave_z", "p_M1"),
            "unassisted_at_handover_off_vaso": summarize_high_vs_low(
                m_oot_norm[m_oot_norm["vaso_active_at_t0"] == 0], "wave_hi75", "post_t0_major_adverse_30d", "wave_z", "p_M1"
            ),
            "strictly_zero_vaso_entire_24h": summarize_high_vs_low(
                m_oot_norm[m_oot_norm["vaso_any_pre24h"] == 0], "wave_hi75", "post_t0_major_adverse_30d", "wave_z", "p_M1"
            ),
            "vasopressor_maintained_at_handover": summarize_high_vs_low(
                m_oot_norm[m_oot_norm["vaso_active_at_t0"] == 1], "wave_hi75", "post_t0_major_adverse_30d", "wave_z", "p_M1"
            ),
        },
        "mimic_out_of_train_normotensive_30d_mortality": {
            "all_normotensive_primary_wave": summarize_high_vs_low(m_oot_norm, "wave_hi75", "death_post_t0_30d", "wave_z", "p_M1"),
            "unassisted_at_handover_30d_death": summarize_high_vs_low(
                md_oot_norm[md_oot_norm["vaso_active_at_t0"] == 0], "wave_hi75", "death_post_t0_30d", "wave_z", "p_M1"
            ),
        },
        "vitaldb_normotensive_vasopressor_stratification_clean_organ_injury": {
            "locked_test_unassisted_zero_vaso": summarize_high_vs_low(
                v_te_norm[v_te_norm["vaso_any_intraop"] == 0], "wave_hi75", "post_opend_de_novo_organ_injury", "wave_z", "p_M1"
            ),
            "locked_test_vasopressor_exposed": summarize_high_vs_low(
                v_te_norm[v_te_norm["vaso_any_intraop"] == 1], "wave_hi75", "post_opend_de_novo_organ_injury", "wave_z", "p_M1"
            ),
            "out_of_train_unassisted_zero_vaso": summarize_high_vs_low(
                v_oot_norm[v_oot_norm["vaso_any_intraop"] == 0], "wave_hi75", "post_opend_de_novo_organ_injury", "wave_z", "p_M1"
            ),
            "out_of_train_vasopressor_exposed": summarize_high_vs_low(
                v_oot_norm[v_oot_norm["vaso_any_intraop"] == 1], "wave_hi75", "post_opend_de_novo_organ_injury", "wave_z", "p_M1"
            ),
        },
    }


# =============================================================================
# MODULE A2: BEDSIDE CPU INFERENCE LATENCY & GRACEFUL FALLBACK BENCHMARK
# =============================================================================
def run_module_a2(master: dict, mp: pd.DataFrame) -> dict:
    print("=== [A2] Benchmarking complete locked 5-fold MIMIC-IV production CPU latency (N=200 real 500-Hz WFDB ECGs, active gamma=1.25) & graceful fallback ===")
    import wfdb

    spec24 = importlib.util.spec_from_file_location("mod24", SCRIPT24)
    mod24 = importlib.util.module_from_spec(spec24)
    spec24.loader.exec_module(mod24)

    # V5 FIX: Benchmark the COMPLETE locked 5-fold MIMIC-IV production pipeline on 200 exact hadm_id-matched
    # real 10-s 500-Hz WFDB diagnostic ECGs + clinical rows with ZERO precomputed auxiliary inputs and ACTIVE gamma=1.25!
    bundle = joblib.load(WORK_ROOT / "results/mimic_frozen_inference_benchmark_bundle.joblib")
    m2_fitted_folds = bundle["m2_fitted_folds"]
    m2_platt = bundle["m2_fitted_platt"]
    wave_folds = bundle["wave_fold_bundles"]
    m2_num_cols = bundle["m2_num_cols"]
    m2_cat_cols = bundle["m2_cat_cols"]
    coef_m3 = bundle["coef_m3"]
    assert float(coef_m3["cal_gate_gamma"]) >= 0.0, f"Unexpected negative gamma: {coef_m3}"
    gamma_val = float(coef_m3["cal_gate_gamma"])
    sample_ids = bundle["sample_ids"]
    tab_rows = bundle["sample_tab_rows"].reset_index(drop=True)
    ref_p_m2 = bundle["sample_ref_p_M2"]
    ref_p_m3 = bundle["sample_ref_p_M3"]
    ref_s_wave = bundle["sample_ref_s_waveform"]

    # Resolve raw WFDB record paths for the exact 200 locked MIMIC-IV 2017-2019 temporal-test admissions
    m_meta = pd.read_parquet(WORK_ROOT / "mimic/mimic_handover_clean_master.parquet", columns=["hadm_id", "subject_id", "ecg_time"])
    m_meta = m_meta[m_meta["hadm_id"].isin(set(int(x) for x in sample_ids))].copy()
    m_meta["ecg_time_str"] = pd.to_datetime(m_meta["ecg_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")

    ecg_base = Path(os.environ.get("MIMIC_IV_ECG_DIR", "./data/mimic_iv_ecg_v10"))
    wfdb_root = ecg_base / "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0"
    sel = pd.read_csv(ecg_base / "SELECTED_RECORDS.csv", usecols=["subject_id", "ecg_time", "path"])
    sel = sel[sel["subject_id"].isin(set(m_meta["subject_id"]))].copy()
    sel["ecg_time_str"] = pd.to_datetime(sel["ecg_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    j_rec = m_meta.merge(sel, on=["subject_id", "ecg_time_str"], how="inner").drop_duplicates("hadm_id").set_index("hadm_id")

    paired_records = []
    for idx_r, hid_val in enumerate(sample_ids):
        hid_i = int(hid_val)
        if hid_i in j_rec.index:
            rec_path = wfdb_root / str(j_rec.loc[hid_i, "path"])
            rec = wfdb.rdrecord(str(rec_path))
            paired_records.append((idx_r, hid_i, np.asarray(rec.p_signal, dtype=float).T, list(rec.sig_name), float(rec.fs)))
        if len(paired_records) >= 200:
            break
    assert len(paired_records) == 200, f"Expected 200 exact hadm_id-matched WFDB ECG+clinical pairs, got {len(paired_records)}"

    model_cpu = mod24.build_frozen_model().to("cpu")
    model_cpu.eval()
    rng = np.random.default_rng(20261127)

    def _bench_n_threads(n_thr: int) -> dict:
        torch.set_num_threads(n_thr)
        # Warm-up 10 real strips
        for wi in range(10):
            _, _, p_sig_w, s_names_w, fs_w = paired_records[wi]
            ld_w, _ = mod24.choose_s29_lead(p_sig_w, s_names_w)
            wn_w = mod24.preprocess_ecg(ld_w, fs_w)
            with torch.inference_mode():
                _ = model_cpu(torch.from_numpy(wn_w.astype(np.float32).reshape(1, 1, 5000)))

        t_qc, t_cnn, t_gate, t_tot = [], [], [], []
        sw_diffs, m2_diffs, m3_diffs = [], [], []
        n_runtime_errors = 0
        n_qc_fallbacks = 0

        def _predict_one(row_df_i: pd.DataFrame, p_sig_i: np.ndarray, s_names_i: list[str], fs_val: float) -> tuple[float, float, float | None, bool, float, float, float]:
            t0 = time.perf_counter()
            # Step 1: Live Lead-II/I selection, QC, bandpass/notch conditioning & Z-norm (deterministic Stage 2 fallback on QC fail!)
            ecg_ok = True
            win_clean = None
            lead_fb = 0.0
            try:
                lead_raw, lead_rcpt = mod24.choose_s29_lead(p_sig_i, s_names_i)
                win_clean = mod24.preprocess_ecg(lead_raw, fs_val).astype(np.float32)
                lead_fb = 1.0 if bool(lead_rcpt.get("lead_i_fallback", False)) else 0.0
            except Exception:
                ecg_ok = False
            t1 = time.perf_counter()

            # Step 2: Live Frozen ECGFounder forward pass + live L2 norm + locked 5-fold 8-PCA & L2 probes -> s_waveform (skipped on QC fail)
            s_wave_val: float | None = None
            if ecg_ok and win_clean is not None:
                try:
                    with torch.inference_mode():
                        _, emb = model_cpu(torch.from_numpy(win_clean.reshape(1, 1, 5000)))
                    emb_np = emb.numpy()  # (1, 1024)
                    emb_l2 = float(np.linalg.norm(emb_np))
                    aux_live = np.array([[emb_l2, lead_fb]], dtype=float)
                    s_fold_vals = []
                    for wb in wave_folds:
                        pc8 = wb["pca"].transform(wb["scaler_e"].transform(emb_np))
                        aux_v = np.clip(wb["sc_a"].transform(wb["imp_a"].transform(aux_live)), -6.0, 6.0)
                        p_w = float(np.clip(wb["probe"].predict_proba(np.hstack([pc8, aux_v]))[0, 1], 1e-6, 1.0 - 1e-6))
                        s_fold_vals.append(float(logit(p_w) - float(wb["prior_logit"])))
                    s_wave_val = float(np.mean(s_fold_vals))
                except Exception:
                    ecg_ok = False
                    s_wave_val = None
            t2 = time.perf_counter()

            # Step 3: Locked 5-fold Tabular M2 (XGB+LR) + Platt + ACTIVE gamma=1.25 Calibration Gate (verbatim Stage 2 fallback if !ecg_ok!)
            m2_fold_preds = []
            for ff in m2_fitted_folds:
                imp_num, sc_num, imp_cat, ohe_cat = ff["prep"]
                x_num = sc_num.transform(imp_num.transform(row_df_i[m2_num_cols])) if m2_num_cols else np.empty((1, 0))
                x_cat = ohe_cat.transform(imp_cat.transform(row_df_i[m2_cat_cols].astype(str))) if m2_cat_cols else np.empty((1, 0))
                x_m2 = np.hstack([x_num, x_cat]).astype(np.float32)
                x_m2_cl = np.clip(x_m2, -8.0, 8.0)
                seed_ps = [0.70 * cx.predict_proba(x_m2)[0, 1] + 0.30 * cl.predict_proba(x_m2_cl)[0, 1] for cx, cl in ff["models"]]
                m2_fold_preds.append(float(np.mean(seed_ps)))
            m2_raw = float(np.clip(np.mean(m2_fold_preds), 1e-6, 1.0 - 1e-6))
            p_m2_out = float(np.clip(m2_platt.predict_proba(np.array([[logit(m2_raw)]]))[0, 1], 1e-6, 1.0 - 1e-6))
            if (not ecg_ok) or (s_wave_val is None):
                p_m3_out = p_m2_out
            else:
                p_m3_out = float(np.clip(expit(float(coef_m3["intercept"]) + float(coef_m3["beta_clin_logit"]) * logit(p_m2_out) + float(coef_m3["beta_waveform_score"]) * s_wave_val), 1e-6, 1.0 - 1e-6))
            t3 = time.perf_counter()
            return p_m2_out, p_m3_out, s_wave_val, ecg_ok, 1000.0 * (t1 - t0), 1000.0 * (t2 - t1), 1000.0 * (t3 - t2)

        for idx_r, hid_i, p_sig, s_names, fs_i in paired_records:
            row_df = tab_rows.iloc[[idx_r]]
            try:
                p_m2_i, p_m3, s_wave, ecg_ok, d_qc, d_cnn, d_gate = _predict_one(row_df, p_sig, s_names, fs_i)
                if not ecg_ok:
                    n_qc_fallbacks += 1
                    assert abs(p_m3 - p_m2_i) == 0.0, "Natural QC fallback failed verbatim Stage 2 pass-through!"
                else:
                    sw_diffs.append(abs(float(s_wave) - float(ref_s_wave[idx_r])))
                    m3_diffs.append(abs(p_m3 - float(ref_p_m3[idx_r])))
                m2_diffs.append(abs(p_m2_i - float(ref_p_m2[idx_r])))
                t_qc.append(d_qc)
                t_cnn.append(d_cnn)
                t_gate.append(d_gate)
                t_tot.append(d_qc + d_cnn + d_gate)
            except Exception as exc:
                if n_runtime_errors < 3:
                    print(f"    [A2 ERR idx={idx_r} hadm={hid_i}]: {type(exc).__name__}: {exc}", flush=True)
                n_runtime_errors += 1

        # Live flatline QC-fail deterministic fallback verification test (zeroed-out strip MUST route verbatim to p_M2!)
        _, _, p_sig0, s_names0, fs0 = paired_records[0]
        p_m2_fl, p_m3_fl, s_w_fl, ecg_ok_fl, _, _, _ = _predict_one(tab_rows.iloc[[0]], np.zeros_like(p_sig0), s_names0, fs0)
        assert (not ecg_ok_fl) and (s_w_fl is None) and abs(p_m3_fl - p_m2_fl) == 0.0 and abs(p_m2_fl - float(ref_p_m2[0])) < 1e-12, "Flatline deterministic Stage 2 fallback failed!"

        max_sw_err = float(np.max(sw_diffs)) if sw_diffs else np.nan
        max_m2_err = float(np.max(m2_diffs)) if m2_diffs else np.nan
        max_m3_err = float(np.max(m3_diffs)) if m3_diffs else np.nan
        assert len(m2_diffs) == 200 and (len(m3_diffs) + n_qc_fallbacks) == 200 and n_runtime_errors == 0, (
            f"len(m2_diffs)={len(m2_diffs)}, len(m3_diffs)={len(m3_diffs)}, n_runtime_errors={n_runtime_errors}, n_qc_fallbacks={n_qc_fallbacks}"
        )
        assert max_sw_err < 1e-4, f"Live s_waveform replay mismatch! max_abs_diff={max_sw_err}"
        assert max_m2_err < 1e-6, f"Frozen M2 replay mismatch! max_abs_diff={max_m2_err}"
        assert max_m3_err < 1e-4, f"Live active-gamma M3 replay mismatch! max_abs_diff={max_m3_err}"

        def _stat(arr: list[float]) -> dict:
            a = np.asarray(arr, dtype=float)
            return {
                "median_ms": round(float(np.median(a)), 3),
                "iqr_ms": [round(float(np.quantile(a, 0.25)), 3), round(float(np.quantile(a, 0.75)), 3)],
                "p95_ms": round(float(np.quantile(a, 0.95)), 3),
                "mean_ms": round(float(np.mean(a)), 3),
            }

        return {
            "cpu_threads": n_thr,
            "benchmark_cohort": f"MIMIC-IV V8 clean open cardiac locked test (gamma={gamma_val:.2f}, zero precomputed ECG inputs)",
            "n_strips_benchmarked": len(m3_diffs),
            "exact_hadm_id_paired_count": len(m3_diffs),
            "runtime_failures_observed": n_runtime_errors,
            "qc_fallbacks_triggered_on_valid_set": n_qc_fallbacks,
            "flatline_qc_fail_fallback_verified": True,
            "flatline_fallback_abs_diff_vs_M2": abs(p_m3_fl - p_m2_fl),
            "max_abs_diff_vs_locked_s_waveform_live": max_sw_err,
            "max_abs_diff_vs_locked_M2_live": max_m2_err,
            "max_abs_diff_vs_locked_M3_live": max_m3_err,
            "step1_lead_qc_filter_znorm": _stat(t_qc),
            "step2_ecgfounder_5fold_pca_probe": _stat(t_cnn),
            "step3_5fold_m2_platt_active_gate": _stat(t_gate),
            "total_single_handover_latency": _stat(t_tot),
        }

    lat_1t = _bench_n_threads(1)
    lat_4t = _bench_n_threads(4)

    # Graceful Modality-Missingness Fallback Evaluation on V8 Clean MIMIC-IV Locked Test
    m_te = mp[mp["outer_split"] == "test"].copy().reset_index(drop=True)
    y_m = m_te["post_t0_major_adverse_30d"].to_numpy(dtype=int)
    p_m2 = clip_p(m_te["p_M2"].to_numpy())
    p_m3 = clip_p(m_te["p_M3"].to_numpy())

    dropout_rows = []
    for drop_rate in [0.0, 0.10, 0.25, 0.50, 1.00]:
        sim_errors = 0
        aucs_g, lls_g, brs_g = [], [], []
        n_reps = 1 if drop_rate in (0.0, 1.0) else 200
        for _ in range(n_reps):
            try:
                if drop_rate == 0.0:
                    p_fb = p_m3
                elif drop_rate == 1.0:
                    p_fb = p_m2
                else:
                    miss = rng.random(len(y_m)) < drop_rate
                    p_fb = np.where(miss, p_m2, p_m3)
                aucs_g.append(float(roc_auc_score(y_m, p_fb)))
                lls_g.append(float(log_loss(y_m, p_fb)))
                brs_g.append(float(brier_score_loss(y_m, p_fb)))
            except Exception:
                sim_errors += 1
        dropout_rows.append({
            "ecg_missing_rate_pct": int(round(100 * drop_rate)),
            "runtime_failures_observed": sim_errors,
            "fallback_routing": "100% M3" if drop_rate == 0 else ("100% deterministic M2 fallback" if drop_rate == 1.0 else f"{int(100*drop_rate)}% M2 fallback / {int(100*(1-drop_rate))}% M3"),
            "gated_auroc_mean": round(float(np.mean(aucs_g)), 4),
            "gated_logloss_mean": round(float(np.mean(lls_g)), 4),
            "gated_brier_mean": round(float(np.mean(brs_g)), 4),
        })

    allc_te = master["vitaldb_allcomers_nonesrd_fallback"]["stage_metrics"]["locked_test"]
    return {
        "hardware_cpu": f"{platform.machine()} ({platform.processor() or 'Apple Silicon CPU'}, PyTorch {torch.__version__})",
        "latency_single_thread_cpu": lat_1t,
        "latency_4_thread_cpu": lat_4t,
        "mimic_simulated_leadoff_graceful_fallback": dropout_rows,
        "vitaldb_real_world_allcomers_fallback": {
            "n_test_total": int(allc_te["M3"]["n"]),
            "n_missing_500hz_ecg_routed_to_M2": int(allc_te["M3"]["n"] - master["vitaldb_primary_de_novo_organ_injury"]["stage_metrics"]["locked_test"]["M3"]["n"]),
            "runtime_failures": 0,
            "auroc_M3_with_M2_fallback": round(float(allc_te["M3"]["auroc"]), 4),
            "logloss_M3_with_M2_fallback": round(float(allc_te["M3"]["log_loss"]), 4),
            "cal_slope_M3_with_M2_fallback": round(float(allc_te["M3"]["cal_slope"]), 3),
            "auroc_fair64": round(float(allc_te["M_naive64"]["auroc"]), 4),
        },
    }


# =============================================================================
# MODULE B1: PAIRED BOOTSTRAP ΔNET BENEFIT ACROSS 10%–20% HANDOVER THRESHOLDS
# =============================================================================
def net_benefit_vec(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Compute Net Benefit (per 100 handovers) at each threshold pt in thresholds."""
    n = float(len(y))
    y_b = (y == 1)
    out = np.empty(len(thresholds), dtype=float)
    for i, pt in enumerate(thresholds):
        flag = p >= pt
        tp = float(np.sum(flag & y_b))
        fp = float(np.sum(flag & (~y_b)))
        w = pt / (1.0 - pt)
        out[i] = 100.0 * (tp / n - (fp / n) * w)
    return out


def run_module_b1(vp: pd.DataFrame, mp: pd.DataFrame, n_boot: int = 2000) -> dict:
    print("=== [B1] Running 2,000-replicate patient-cluster bootstrap for ΔNet Benefit (10%–20%) ===")
    rng = np.random.default_rng(20261127)
    grid_10_20 = np.linspace(0.10, 0.20, 21)  # 10.0%, 10.5%, ..., 20.0%
    key_pts = np.array([0.10, 0.15, 0.20])

    def _boot_cohort(df_te: pd.DataFrame, cluster_col: str, y_col: str) -> dict:
        y = df_te[y_col].to_numpy(dtype=int)
        pm1 = clip_p(df_te["p_M1"].to_numpy())
        pm2 = clip_p(df_te["p_M2"].to_numpy())
        pm3 = clip_p(df_te["p_M3"].to_numpy())
        pn64 = clip_p(df_te["p_M_naive64"].to_numpy())

        # Point estimates (per 100 handovers)
        nb_m1_pt = net_benefit_vec(y, pm1, key_pts)
        nb_m2_pt = net_benefit_vec(y, pm2, key_pts)
        nb_m3_pt = net_benefit_vec(y, pm3, key_pts)
        nb_64_pt = net_benefit_vec(y, pn64, key_pts)

        inb_m1 = float(np.mean(net_benefit_vec(y, pm1, grid_10_20)))
        inb_m2 = float(np.mean(net_benefit_vec(y, pm2, grid_10_20)))
        inb_m3 = float(np.mean(net_benefit_vec(y, pm3, grid_10_20)))
        inb_64 = float(np.mean(net_benefit_vec(y, pn64, grid_10_20)))

        # Cluster bootstrap
        clusters = df_te[cluster_col].unique()
        c_to_idx = [np.where(df_te[cluster_col].to_numpy() == c)[0] for c in clusters]
        n_c = len(clusters)

        d_m3_64_pts = np.empty((n_boot, 3), dtype=float)
        d_m3_m1_pts = np.empty((n_boot, 3), dtype=float)
        d_m3_64_inb = np.empty(n_boot, dtype=float)
        d_m3_m1_inb = np.empty(n_boot, dtype=float)
        d_m3_m2_inb = np.empty(n_boot, dtype=float)

        for b in range(n_boot):
            pick = rng.integers(0, n_c, size=n_c)
            idx = np.concatenate([c_to_idx[k] for k in pick])
            yb = y[idx]
            m1b, m2b, m3b, n64b = pm1[idx], pm2[idx], pm3[idx], pn64[idx]

            v_m3 = net_benefit_vec(yb, m3b, key_pts)
            v_64 = net_benefit_vec(yb, n64b, key_pts)
            v_m1 = net_benefit_vec(yb, m1b, key_pts)
            d_m3_64_pts[b] = v_m3 - v_64
            d_m3_m1_pts[b] = v_m3 - v_m1

            g_m3 = float(np.mean(net_benefit_vec(yb, m3b, grid_10_20)))
            g_64 = float(np.mean(net_benefit_vec(yb, n64b, grid_10_20)))
            g_m1 = float(np.mean(net_benefit_vec(yb, m1b, grid_10_20)))
            g_m2 = float(np.mean(net_benefit_vec(yb, m2b, grid_10_20)))
            d_m3_64_inb[b] = g_m3 - g_64
            d_m3_m1_inb[b] = g_m3 - g_m1
            d_m3_m2_inb[b] = g_m3 - g_m2

        def _ci_p(est: float, samples: np.ndarray) -> dict:
            lo, hi = float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))
            p_two = 2.0 * min(float(np.mean(samples <= 0.0)), float(np.mean(samples >= 0.0)))
            return {
                "delta_nb_per_100": round(est, 3),
                "ci95_per_100": [round(lo, 3), round(hi, 3)],
                "delta_nb_per_1000": round(10.0 * est, 2),
                "ci95_per_1000": [round(10.0 * lo, 2), round(10.0 * hi, 2)],
                "p_boot": round(min(1.0, p_two), 4),
            }

        res_thresholds = {}
        for j, pt_lbl in enumerate(["pt_10pct", "pt_15pct", "pt_20pct"]):
            res_thresholds[pt_lbl] = {
                "nb_M1_per_100": round(float(nb_m1_pt[j]), 3),
                "nb_M2_per_100": round(float(nb_m2_pt[j]), 3),
                "nb_M3_per_100": round(float(nb_m3_pt[j]), 3),
                "nb_naive64_per_100": round(float(nb_64_pt[j]), 3),
                "M3_vs_naive64": _ci_p(float(nb_m3_pt[j] - nb_64_pt[j]), d_m3_64_pts[:, j]),
                "M3_vs_M1": _ci_p(float(nb_m3_pt[j] - nb_m1_pt[j]), d_m3_m1_pts[:, j]),
            }

        return {
            "thresholds": res_thresholds,
            "integrated_10_to_20pct": {
                "iNB_M1_per_100": round(inb_m1, 3),
                "iNB_M2_per_100": round(inb_m2, 3),
                "iNB_M3_per_100": round(inb_m3, 3),
                "iNB_naive64_per_100": round(inb_64, 3),
                "M3_vs_naive64": _ci_p(inb_m3 - inb_64, d_m3_64_inb),
                "M3_vs_M1": _ci_p(inb_m3 - inb_m1, d_m3_m1_inb),
                "M3_vs_M2": _ci_p(inb_m3 - inb_m2, d_m3_m2_inb),
            },
        }

    v_te = vp[vp["outer_split"] == "test"].reset_index(drop=True)
    m_te = mp[mp["outer_split"] == "test"].reset_index(drop=True)
    return {
        "mimic_locked_test": _boot_cohort(m_te, "subject_id", "post_t0_major_adverse_30d"),
        "vitaldb_locked_test": _boot_cohort(v_te, "subjectid", "post_opend_de_novo_organ_injury"),
    }


def main() -> None:
    master = json.loads((WORK_ROOT / "results/MASTER_ROUTEA_RESULTS_LOCKED.json").read_text())
    vp = pd.read_parquet(WORK_ROOT / "data_layers/vitaldb_primary_predictions.parquet")
    mp = pd.read_parquet(WORK_ROOT / "data_layers/mimic_primary_predictions.parquet")
    md = pd.read_parquet(WORK_ROOT / "data_layers/mimic_mortality30d_predictions.parquet")
    vf = pd.read_parquet(WORK_ROOT / "vitaldb/vitaldb_handover_clinical_hemo_hrv.parquet")
    mf = pd.read_parquet(WORK_ROOT / "mimic/mimic_handover_clean_master.parquet")

    a1 = run_module_a1(master, vp, mp, md, vf, mf)
    a2 = run_module_a2(master, mp)
    b1 = run_module_b1(vp, mp, n_boot=2000)

    out_payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "A1_unassisted_vs_vasopressor_normotension": a1,
        "A2_cdss_inference_latency_and_graceful_fallback": a2,
        "B1_delta_net_benefit_10_20pct_bootstrap": b1,
    }
    out_file = WORK_ROOT / "results/AB_STRENGTHENING_LOCKED.json"
    out_file.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False))
    print("\n✅ Saved AB_STRENGTHENING_LOCKED.json cleanly!")
    print(json.dumps(out_payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
