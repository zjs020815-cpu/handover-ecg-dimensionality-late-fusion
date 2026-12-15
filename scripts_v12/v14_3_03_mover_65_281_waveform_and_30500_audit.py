#!/usr/bin/env python3
"""
v14_3_03_mover_65_281_waveform_and_30500_audit.py

V14.3 Part 3 Forensic Audit:
  1. UCI MOVER (E5) exact reconciliation of the 65-patient lab-exclusion discrepancy
     (1,140 in 03_build_mover_clinical_cohort.py vs 1,075 in v14_03) due to applying
     the [0.1, 25.0] mg/dL creatinine plausibility filter AFTER vs BEFORE pre30 extraction.
     Also inspects patient_history.csv & patient_labs.csv schema (confirming undated history
     and specimen collection vs reporting datetime columns), audits the 281 undated-history-only
     ESRD exclusions + 65 >25 mg/dL rows, and verifies zero out-of-range pre_creatinine inside
     final E5 (N=6,987).
  2. UCI MOVER (E5) waveform packet-level timing & sample-length forensic audit on all
     6,987 matched ECG segments (mover_wave_meta_part1..3 + mover_wave_ecg10s_part1..3).
  3. Discovery MIMIC-IV CVICU (N=5,617) ICD-9 30500 full-model impact audit across ALL
     primary models (Tabular k=0, Direct 8-PC, Direct 64-PC, 8-PC Gated LF, 64-PC Gated LF,
     Full-D Ridge Gated LF, Tabular LR k=0, Iso64 LR, Block-Reg LR) on both 1-Lead and
     12-Lead ECGFounder.
"""
from __future__ import annotations

import gc
import importlib
import json
import os
import sys
import tarfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("STUDY43_ROOT", "."))
OUT_DIR = ROOT / "work_v14_3_forensic_recompute"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MOVER = Path(r"E:\01_Clinical_ICU_Perioperative\01_MOVER")
MIMIC_DIR = Path(r"E:\01_Clinical_ICU_Perioperative\03_MIMIC_IV_v3.1")
R2_CACHE = ROOT / "Study43_External_Confirmatory_V13" / "02_ROUTE2_UCI_MOVER_PROBE" / "cache"
R2_V11_CACHE = ROOT / "route2_v11_sprint_20261209" / "cache"
SCRIPTS_V12 = ROOT / "Study43_V14_2_Master_20261215" / "06_CODE_AND_WINDOWS_SCRIPTS" / "scripts_v12"

sys.path.insert(0, str(SCRIPTS_V12))
m1 = importlib.import_module("r1_01_equal_budget_dim_tuning")
m2 = importlib.import_module("r1_02_supervised_proj_and_pure8pc")

ESRD_PREFIXES = ("5856", "V4511", "N186", "Z992")
LAB_LOINC_MAP = {
    "2160-0": "creatinine", "3094-0": "bun", "718-7": "hemoglobin", "2951-2": "sodium",
    "2823-3": "potassium", "2345-7": "glucose", "2028-9": "bicarb", "2075-0": "chloride",
    "33037-3": "anion_gap", "17861-6": "calcium", "1975-2": "bilirubin",
}
LAB_NAME_FALLBACK = {
    "creatinine": "creatinine", "urea nitrogen": "bun", "hemoglobin": "hemoglobin",
    "sodium": "sodium", "potassium": "potassium", "glucose": "glucose",
    "carbon dioxide": "bicarb", "chloride": "chloride", "anion gap": "anion_gap",
    "calcium": "calcium", "bilirubin": "bilirubin",
}


def audit_mover_65_and_281() -> dict:
    t0 = time.time()
    print("=== [PART 3A] UCI MOVER 65-PATIENT LAB FILTER AUDIT & 281 UNDATED-ESRD AUDIT ===", flush=True)
    mp = pd.read_csv(MOVER / "EPIC_MRN_PAT_ID.csv", dtype=str).drop_duplicates("LOG_ID")
    e5_final = pd.read_parquet(R2_CACHE / "route2_mover_master_with_ef1l.parquet")
    e5_mrns = set(e5_final["MRN"].astype(str))

    pi = None
    hist = None
    hist_cols: list[str] = []
    labs_cols: list[str] = []
    cr_chunks = []

    with tarfile.open(MOVER / "EPIC_EMR.tar.gz", "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            bn = Path(m.name).name
            if bn == "patient_information.csv":
                pi = pd.read_csv(tf.extractfile(m), low_memory=False)
                pi = pi.merge(mp[["LOG_ID", "PAT_ID"]], on="LOG_ID", how="left")
                pi["in_or"] = pd.to_datetime(pi["IN_OR_DTTM"], errors="coerce")
                pi["out_or"] = pd.to_datetime(pi["OUT_OR_DTTM"], errors="coerce")
                pi["hosp_disch"] = pd.to_datetime(pi["HOSP_DISCH_TIME"], errors="coerce")
                pi["age"] = pd.to_numeric(pi["BIRTH_DATE"], errors="coerce")
                pi["asa"] = pd.to_numeric(pi["ASA_RATING_C"], errors="coerce")
                pi["or_duration_min"] = (pi["out_or"] - pi["in_or"]).dt.total_seconds() / 60.0
                pi["in_hosp_death"] = (pi["DISCH_DISP"].astype(str).str.strip().str.lower() == "expired").astype(int)
                pi["is_inpatient"] = (pi["PATIENT_CLASS_GROUP"].astype(str).str.strip().str.lower() == "inpatient").astype(int)
                mask = (
                    (pi["age"] >= 18.0)
                    & (pi["PRIMARY_ANES_TYPE_NM"].astype(str).str.strip() == "General")
                    & (pi["asa"].isin([1.0, 2.0, 3.0, 4.0]))
                    & pi["in_or"].notna()
                    & pi["out_or"].notna()
                    & (pi["or_duration_min"] >= 30.0)
                    & (pi["or_duration_min"] <= 1440.0)
                    & (pi["hosp_disch"].isna() | (pi["hosp_disch"] >= pi["out_or"]))
                    & pi["PAT_ID"].notna()
                )
                pi = pi.loc[mask].sort_values(["MRN", "in_or", "LOG_ID"]).drop_duplicates("MRN", keep="first").reset_index(drop=True)
                pi["MRN"] = pi["MRN"].astype(str)
            elif bn == "patient_history.csv":
                hist = pd.read_csv(tf.extractfile(m), low_memory=False)
                hist_cols = list(hist.columns)
            elif bn == "patient_labs.csv":
                assert pi is not None
                elig_mrns = set(pi["MRN"])
                fobj = tf.extractfile(m)
                first_chunk = True
                for ch in pd.read_csv(fobj, dtype=str, chunksize=1_500_000, low_memory=False):
                    if first_chunk:
                        labs_cols = list(ch.columns)
                        first_chunk = False
                    ch = ch[ch["MRN"].isin(elig_mrns)]
                    if not len(ch):
                        continue
                    lc = ch["Lab Code"].fillna("").str.strip()
                    ln = ch["Lab Name"].fillna("").str.strip().str.lower()
                    var = lc.map(LAB_LOINC_MAP).combine_first(ln.map(LAB_NAME_FALLBACK))
                    keep = var == "creatinine"
                    if keep.any():
                        cols_k = [c for c in ["MRN", "Lab Code", "Lab Name", "Observation Value", "Measurement Units", "Collection Datetime"] if c in ch.columns]
                        sub = ch.loc[keep, cols_k].copy()
                        sub["val"] = pd.to_numeric(sub["Observation Value"], errors="coerce")
                        sub = sub[sub["val"].notna()]
                        if len(sub):
                            cr_chunks.append(sub)

    assert pi is not None and hist is not None
    hist = hist[hist["mrn"].astype(str).isin(set(pi["MRN"]))].copy()
    hist["clean_code"] = hist["diagnosis_code"].fillna("").astype(str).str.upper().str.replace(".", "", regex=False)
    esrd_hist_mrns = set(hist.loc[hist["clean_code"].str.startswith(ESRD_PREFIXES), "mrn"].astype(str))

    cr_raw = pd.concat(cr_chunks, ignore_index=True)
    cr_raw["dt"] = pd.to_datetime(cr_raw["Collection Datetime"], errors="coerce")
    cr_raw = cr_raw[cr_raw["dt"].notna()].merge(pi[["MRN", "in_or", "out_or"]], on="MRN", how="inner")

    # Method A: EXACT 03_build_mover_clinical_cohort.py (unfiltered pre30, filtered pre365)
    cr_pre30_unfilt = cr_raw[(cr_raw["dt"] <= cr_raw["out_or"]) & (cr_raw["dt"] >= cr_raw["out_or"] - pd.Timedelta(days=30))].sort_values("dt")
    last_unfilt = cr_pre30_unfilt.groupby("MRN").last()

    # Method B: UNIFIED [0.1, 25.0] filter BEFORE pre30 & pre365
    cr_filt = cr_raw[(cr_raw["val"] >= 0.1) & (cr_raw["val"] <= 25.0)].copy()
    cr_pre30_filt = cr_filt[(cr_filt["dt"] <= cr_filt["out_or"]) & (cr_filt["dt"] >= cr_filt["out_or"] - pd.Timedelta(days=30))].sort_values("dt")
    last_filt = cr_pre30_filt.groupby("MRN")["val"].last()
    min365_filt = cr_filt[(cr_filt["dt"] <= cr_filt["out_or"]) & (cr_filt["dt"] >= cr_filt["out_or"] - pd.Timedelta(days=365))].groupby("MRN")["val"].min()

    pi = pi.merge(last_unfilt[["val"]].rename(columns={"val": "pre30_unfilt"}), on="MRN", how="left")
    pi = pi.merge(last_filt.rename("pre30_filt"), on="MRN", how="left")
    pi = pi.merge(min365_filt.rename("min365_filt"), on="MRN", how="left")

    pi["base_cr_build"] = pi["pre30_unfilt"].combine_first(pi["min365_filt"])
    pi["base_cr_unified"] = pi["pre30_filt"].combine_first(pi["min365_filt"])

    flag_hist = pi["MRN"].isin(esrd_hist_mrns)
    flag_build_cr4 = pi["base_cr_build"].fillna(0.0) >= 4.0
    flag_unif_cr4 = pi["base_cr_unified"].fillna(0.0) >= 4.0

    # Discrepant patients between build (1,421 total) and unified (1,356 total)
    disc_build_only = pi[flag_build_cr4 & ~flag_unif_cr4].copy()
    disc_not_hist = pi[(flag_build_cr4 & ~flag_unif_cr4) & ~flag_hist].copy()
    disc_also_hist = pi[(flag_build_cr4 & ~flag_unif_cr4) & flag_hist].copy()

    # Inspect the triggering unfiltered Lab Code / Lab Name / Measurement Units / val for disc_build_only!
    trig = last_unfilt.loc[last_unfilt.index.isin(set(disc_build_only["MRN"]))].copy()
    lab_name_counts = trig["Lab Name"].value_counts(dropna=False).to_dict() if "Lab Name" in trig.columns else {}
    lab_code_counts = trig["Lab Code"].value_counts(dropna=False).to_dict() if "Lab Code" in trig.columns else {}
    unit_counts = trig["Measurement Units"].value_counts(dropna=False).to_dict() if "Measurement Units" in trig.columns else {}

    # Compute exact post-op 7d KDIGO AKI for the excluded groups (281 undated-hist-only & disc_build_only)
    def compute_aki_for_mrns(target_mrns: set[str], base_map: dict[str, float]) -> tuple[set[str], set[str]]:
        sub_w = cr_filt[
            (cr_filt["MRN"].isin(target_mrns))
            & (cr_filt["dt"] >= cr_filt["out_or"] - pd.Timedelta(hours=48))
            & (cr_filt["dt"] <= cr_filt["out_or"] + pd.Timedelta(days=7))
        ][["MRN", "dt", "out_or", "val"]].sort_values(["MRN", "dt"])
        s13, s23 = set(), set()
        for mrn, grp in sub_w.groupby("MRN", sort=False):
            bcr = base_map.get(mrn, np.nan)
            has_bcr = pd.notna(bcr) and float(bcr) > 0.0
            bcr_f = float(bcr) if has_bcr else np.nan
            ts = grp["dt"].to_numpy(dtype="datetime64[s]").astype(np.int64)
            vs = grp["val"].to_numpy(dtype=np.float64)
            t0_s = int(grp["out_or"].iloc[0].to_datetime64().astype("datetime64[s]").astype(np.int64))
            h13 = h23 = False
            for i in range(len(ts)):
                if ts[i] <= t0_s:
                    continue
                roll03 = False
                for j in range(i - 1, -1, -1):
                    dt_s = ts[i] - ts[j]
                    if dt_s > 48 * 3600:
                        break
                    if dt_s > 0 and np.round(vs[i] - vs[j], 6) >= 0.3:
                        roll03 = True
                        break
                r15 = has_bcr and (np.round(vs[i] / bcr_f, 6) >= 1.5)
                r20 = has_bcr and (np.round(vs[i] / bcr_f, 6) >= 2.0)
                m13 = roll03 or r15
                m23 = r20 or ((vs[i] >= 4.0) and m13)
                h13 = h13 or m13
                h23 = h23 or m23
            if h13:
                s13.add(mrn)
            if h23:
                s23.add(mrn)
        return s13, s23

    hist_only_unif = pi[flag_hist & ~flag_unif_cr4].copy()
    hist_only_build = pi[flag_hist & ~flag_build_cr4].copy()
    base_map_unif = pi.set_index("MRN")["base_cr_unified"].to_dict()

    s13_h, _ = compute_aki_for_mrns(set(hist_only_unif["MRN"]), base_map_unif)
    s13_d, _ = compute_aki_for_mrns(set(disc_not_hist["MRN"]), base_map_unif)

    # Check if ANY patient inside final E5 (N=6,987) had pre_creatinine < 0.1 or > 25.0 or pre_t0_base_cr >= 4.0
    e5_pre_cr = pd.to_numeric(e5_final["pre_creatinine"], errors="coerce")
    e5_base_cr = pd.to_numeric(e5_final["pre_t0_base_cr"], errors="coerce")
    e5_cr_lt01 = int((e5_pre_cr < 0.1).sum())
    e5_cr_gt25 = int((e5_pre_cr > 25.0).sum())
    e5_cr_ge4 = int((e5_base_cr >= 4.0).sum())

    # Check waveform match rate among eligible patients for upper-bound calculation
    wave_match_rate = len(e5_final) / 32657.0

    # Check if ANY of the 281 or 65 are in cached wave_meta (they shouldn't be since filtered upstream)
    cached_wave_mrns = set()
    for sh in (1, 2, 3):
        df_m = pd.read_parquet(R2_CACHE / f"mover_wave_meta_part{sh}.parquet", columns=["MRN"])
        cached_wave_mrns |= set(df_m["MRN"].astype(str))

    res = {
        "schema_audit": {
            "patient_history_columns": hist_cols,
            "patient_history_has_any_date_col": any(("date" in c.lower() or "time" in c.lower() or "dt" in c.lower()) for c in hist_cols),
            "patient_labs_columns": labs_cols,
            "patient_labs_has_result_or_report_time_col": [c for c in labs_cols if any(k in c.lower() for k in ("time", "date", "dt"))],
        },
        "exclusion_reconciliation": {
            "n_adult_ga_asa14_unique_mrn": int(len(pi)),
            "build_method_excluded_total": int((flag_hist | flag_build_cr4).sum()),
            "build_method_cr4_any": int(flag_build_cr4.sum()),
            "build_method_hist_only": int((flag_hist & ~flag_build_cr4).sum()),
            "unified_filter_excluded_total": int((flag_hist | flag_unif_cr4).sum()),
            "unified_filter_cr4_any": int(flag_unif_cr4.sum()),
            "unified_filter_hist_only": int((flag_hist & ~flag_unif_cr4).sum()),
            "discrepant_cr_gt25_total": int(len(disc_build_only)),
            "discrepant_cr_gt25_not_in_hist": int(len(disc_not_hist)),
            "discrepant_cr_gt25_also_in_hist": int(len(disc_also_hist)),
            "discrepant_trigger_val_min": round(float(trig["val"].min()), 3) if len(trig) else None,
            "discrepant_trigger_val_median": round(float(trig["val"].median()), 3) if len(trig) else None,
            "discrepant_trigger_val_max": round(float(trig["val"].max()), 3) if len(trig) else None,
            "discrepant_trigger_lab_names": lab_name_counts,
            "discrepant_trigger_lab_codes": lab_code_counts,
            "discrepant_trigger_units": unit_counts,
            "discrepant_not_hist_with_valid_serum_cr_lt4": int(disc_not_hist["base_cr_unified"].notna().sum()),
            "discrepant_not_hist_missing_valid_serum_cr": int(disc_not_hist["base_cr_unified"].isna().sum()),
            "discrepant_not_hist_aki_s13_n": int(len(s13_d)),
            "discrepant_not_hist_death_n": int(disc_not_hist["in_hosp_death"].sum()),
            "discrepant_not_hist_expected_wave_matched_n": round(len(disc_not_hist) * wave_match_rate, 1),
        },
        "undated_hist_only_audit": {
            "n_under_build_order": int(len(hist_only_build)),
            "n_under_unified_filter": int(len(hist_only_unif)),
            "known_valid_cr_lt4_n": int(hist_only_unif["base_cr_unified"].notna().sum()),
            "missing_valid_cr_n": int(hist_only_unif["base_cr_unified"].isna().sum()),
            "known_cr_median": round(float(hist_only_unif["base_cr_unified"].median()), 3) if hist_only_unif["base_cr_unified"].notna().any() else None,
            "known_cr_iqr": [
                round(float(hist_only_unif["base_cr_unified"].quantile(0.25)), 3),
                round(float(hist_only_unif["base_cr_unified"].quantile(0.75)), 3),
            ] if hist_only_unif["base_cr_unified"].notna().any() else None,
            "known_cr_lt1p5_n": int((hist_only_unif["base_cr_unified"] < 1.5).sum()),
            "known_cr_1p5_to_4_n": int(((hist_only_unif["base_cr_unified"] >= 1.5) & (hist_only_unif["base_cr_unified"] < 4.0)).sum()),
            "aki_s13_n": int(len(s13_h)),
            "in_hosp_death_n": int(hist_only_unif["in_hosp_death"].sum()),
            "inpatient_pct": round(float(100.0 * hist_only_unif["is_inpatient"].mean()), 2),
            "in_cached_wave_embeddings_n": int(len(set(hist_only_unif["MRN"]) & cached_wave_mrns)),
            "expected_wave_matched_n_at_21p4pct": round(len(hist_only_unif) * wave_match_rate, 1),
            "expected_pct_of_e5_6987": round(100.0 * (len(hist_only_unif) * wave_match_rate) / len(e5_final), 2),
        },
        "final_e5_6987_scr_integrity": {
            "n_final_e5": int(len(e5_final)),
            "n_pre_creatinine_lt_0p1": e5_cr_lt01,
            "n_pre_creatinine_gt_25": e5_cr_gt25,
            "n_pre_t0_base_cr_ge_4": e5_cr_ge4,
            "min_pre_creatinine": round(float(e5_pre_cr.min()), 4),
            "max_pre_creatinine": round(float(e5_pre_cr.max()), 4),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(json.dumps(res, indent=2), flush=True)
    del pi, hist, cr_raw, cr_filt
    gc.collect()
    return res


def audit_mover_waveform_timing() -> dict:
    print("\n=== [PART 3B] UCI MOVER (N=6,987) WAVEFORM PACKET TIMING & LENGTH AUDIT ===", flush=True)
    e5 = pd.read_parquet(R2_CACHE / "route2_mover_master_with_ef1l.parquet", columns=["MRN", "wave_shard", "ecg_lead_time_min", "ecg_10s_hr"])
    lt = e5["ecg_lead_time_min"].to_numpy(dtype=np.float64)
    lt_sec = lt * 60.0

    shard_shapes = {}
    n_nonfinite = 0
    n_trailing_zero_10 = 0
    for sh in (1, 2, 3):
        arr = np.load(R2_CACHE / f"mover_wave_ecg10s_part{sh}.npz")["ecg10s"]
        shard_shapes[f"part{sh}"] = list(arr.shape)
        n_nonfinite += int((~np.isfinite(arr)).any(axis=1).sum())
        n_trailing_zero_10 += int((np.abs(arr[:, -10:]).max(axis=1) == 0.0).sum())

    res = {
        "n_e5_patients": int(len(e5)),
        "shard_ecg10s_shapes": shard_shapes,
        "n_nonfinite_segments": n_nonfinite,
        "n_segments_with_10_trailing_zeros": n_trailing_zero_10,
        "lead_time_sec_min": round(float(np.min(lt_sec)), 2),
        "lead_time_sec_p01": round(float(np.percentile(lt_sec, 1)), 2),
        "lead_time_sec_p05": round(float(np.percentile(lt_sec, 5)), 2),
        "lead_time_sec_p10": round(float(np.percentile(lt_sec, 10)), 2),
        "lead_time_min_p25": round(float(np.percentile(lt, 25)), 3),
        "lead_time_min_median": round(float(np.median(lt)), 3),
        "lead_time_min_p75": round(float(np.percentile(lt, 75)), 3),
        "lead_time_min_max": round(float(np.max(lt)), 3),
        "n_lt_1s": int((lt_sec < 1.0).sum()),
        "n_lt_2s": int((lt_sec < 2.0).sum()),
        "n_lt_5s": int((lt_sec < 5.0).sum()),
        "n_lt_10s": int((lt_sec < 10.0).sum()),
        "n_lt_60s": int((lt_sec < 60.0).sum()),
        "pct_ge_10s_before_out_or": round(float(100.0 * (lt_sec >= 10.0).mean()), 2),
        "pct_ge_60s_before_out_or": round(float(100.0 * (lt_sec >= 60.0).mean()), 2),
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def audit_discovery_30500_all_primary_models() -> pd.DataFrame:
    print("\n=== [PART 3C] DISCOVERY MIMIC-IV CVICU (N=5,617) ICD-9 30500 FULL-MODEL AUDIT ===", flush=True)
    t0 = time.time()
    df, E_1lead, valid_ecg, num_cols, cat_cols, pid_col, id_col, y_col = m1.load_cohort("mimic")
    df_12l = pd.read_parquet(R2_V11_CACHE / "mimic_5617_ecgfounder_12lead_emb.parquet")
    e12_cols = [c for c in df_12l.columns if c.startswith("emb_") or c.startswith("ef12_")]
    df_m12 = df[["hadm_id"]].merge(df_12l[["hadm_id"] + e12_cols], on="hadm_id", how="left", validate="one_to_one")
    E_12lead = df_m12[e12_cols].to_numpy(dtype=np.float32)

    # Identify exact clean smoking flag (removing ICD-9 30500)
    dsids = set(df["subject_id"].unique())
    disc_t = pd.read_parquet(
        ROOT / "Study43_Local_Recompute_Data_Addon" / "mimic" / "mimic_handover_clean_master.parquet",
        columns=["subject_id", "hadm_id", "admittime"],
    )
    diag = pd.read_csv(
        MIMIC_DIR / "hosp/diagnoses_icd.csv.gz",
        usecols=["subject_id", "hadm_id", "icd_code", "icd_version"],
        dtype={"subject_id": "int64", "hadm_id": "int64", "icd_code": "string", "icd_version": "int8"},
    )
    diag = diag[diag["subject_id"].isin(dsids)].copy()
    diag["clean_code"] = diag["icd_code"].fillna("").str.upper().str.replace(".", "", regex=False)
    adm = pd.read_csv(MIMIC_DIR / "hosp/admissions.csv.gz", usecols=["subject_id", "hadm_id", "admittime"], parse_dates=["admittime"])
    adm = adm[adm["subject_id"].isin(dsids)].copy()
    diag = diag.merge(adm.rename(columns={"admittime": "dx_admit"}), on=["subject_id", "hadm_id"], how="left")
    prior = diag.merge(disc_t.rename(columns={"hadm_id": "index_hadm", "admittime": "index_admit"}), on="subject_id", how="inner")
    prior["index_admit"] = pd.to_datetime(prior["index_admit"])
    prior = prior[prior["dx_admit"] < prior["index_admit"]].copy()
    m_clean = ((prior["icd_version"] == 9) & prior["clean_code"].str.startswith(("3051", "V1582"))) | (
        (prior["icd_version"] == 10) & prior["clean_code"].str.startswith(("F17", "Z720"))
    )
    clean_h = set(prior.loc[m_clean, "index_hadm"].unique())
    del diag, adm, prior
    gc.collect()

    df_clean = df.copy()
    df_clean["smoking"] = df_clean["hadm_id"].isin(clean_h).astype(int)
    n_changed = int((df_clean["smoking"] != df["smoking"]).sum())
    print(f"  Verified exact flipped smoking rows in Discovery N={len(df)}: {n_changed}", flush=True)

    C_TAB_GRID = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
    C_ECG_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3)

    def fit_block_reg_lr(X_tab_tr, X_ecg_tr, y_f, g_f, X_tab_ev, X_ecg_ev):
        from scipy.optimize import minimize
        from scipy.special import expit

        n_t = X_tab_tr.shape[1]
        X_tr = np.hstack([X_tab_tr, X_ecg_tr])
        X_ev_list = [np.hstack([xt, xe]) for xt, xe in zip(X_tab_ev, X_ecg_ev)]
        in_sp = list(GroupKFold(n_splits=3).split(X_tr, y_f, g_f))

        def _fit_one(Xa, ya, ct, ce):
            p = Xa.shape[1]
            pen = np.zeros(p + 1, dtype=np.float64)
            pen[1 : 1 + n_t] = 1.0 / ct
            pen[1 + n_t :] = 1.0 / ce
            Xa_aug = np.column_stack([np.ones(len(ya)), Xa])

            def fg(w):
                z = np.clip(Xa_aug @ w, -30.0, 30.0)
                pr = expit(z)
                loss = -np.sum(ya * np.log(np.clip(pr, 1e-12, 1.0)) + (1.0 - ya) * np.log(np.clip(1.0 - pr, 1e-12, 1.0))) + 0.5 * np.sum(pen * w * w)
                grad = Xa_aug.T @ (pr - ya) + pen * w
                return float(loss), grad

            res = minimize(fg, np.zeros(p + 1), jac=True, method="L-BFGS-B", options={"maxiter": 400})
            return res.x

        # First tune C_tab on tabular only
        best_ct, best_ll = 0.03, float("inf")
        for ct in C_TAB_GRID:
            lls = []
            for itr, iva in in_sp:
                clf = LogisticRegression(C=ct, max_iter=800).fit(X_tab_tr[itr], y_f[itr])
                lls.append(log_loss(y_f[iva], m1.clip_prob(clf.predict_proba(X_tab_tr[iva])[:, 1])))
            if float(np.mean(lls)) < best_ll:
                best_ll, best_ct = float(np.mean(lls)), ct

        best_ce, best_ll2 = 1e-3, float("inf")
        for ce in C_ECG_GRID:
            lls = []
            for itr, iva in in_sp:
                w = _fit_one(X_tr[itr], y_f[itr], best_ct, ce)
                pr = expit(np.clip(np.column_stack([np.ones(len(iva)), X_tr[iva]]) @ w, -30.0, 30.0))
                lls.append(log_loss(y_f[iva], m1.clip_prob(pr)))
            if float(np.mean(lls)) < best_ll2:
                best_ll2, best_ce = float(np.mean(lls)), ce

        w_full = _fit_one(X_tr, y_f, best_ct, best_ce)
        pr_ev = [expit(np.clip(np.column_stack([np.ones(len(Xe)), Xe]) @ w_full, -30.0, 30.0)) for Xe in X_ev_list]
        return pr_ev, best_ct, best_ce

    def eval_all_models(df_in: pd.DataFrame, E_mat: np.ndarray, enc_name: str) -> dict[str, tuple[float, float]]:
        tr_m = (df_in["outer_split"] == "train").to_numpy()
        ca_m = (df_in["outer_split"] == "cal").to_numpy()
        te_m = (df_in["outer_split"] == "test").to_numpy()
        df_tr, df_ca, df_te = df_in.loc[tr_m].reset_index(drop=True), df_in.loc[ca_m].reset_index(drop=True), df_in.loc[te_m].reset_index(drop=True)
        y_tr, y_ca, y_te = df_tr[y_col].to_numpy(int), df_ca[y_col].to_numpy(int), df_te[y_col].to_numpy(int)
        g_tr = df_tr[pid_col].astype(str).to_numpy()
        E_tr, E_ca, E_te = E_mat[tr_m], E_mat[ca_m], E_mat[te_m]
        outer_sp = list(GroupKFold(n_splits=5).split(df_tr, y_tr, g_tr))
        prior_l = float(m1.safe_logit(np.array([np.mean(y_tr)]))[0])

        # Precompute tabular folds & PCA folds
        tab_folds = []
        ecg_folds = []
        for fi, (ti, vi) in enumerate(outer_sp):
            Xt_tr, Xt_va, Xt_ca, Xt_te = m1.prep_tabular(df_tr.iloc[ti], df_tr.iloc[vi], df_ca, df_te, num_cols, cat_cols)
            tab_folds.append((ti, vi, Xt_tr, Xt_va, Xt_ca, Xt_te))
            sce = StandardScaler().fit(E_tr[ti])
            S_tr, S_va, S_ca, S_te = sce.transform(E_tr[ti]), sce.transform(E_tr[vi]), sce.transform(E_ca), sce.transform(E_te)
            pca = PCA(n_components=64, random_state=42, svd_solver="full").fit(S_tr)
            scz = StandardScaler().fit(pca.transform(S_tr))
            Z_tr = np.clip(scz.transform(pca.transform(S_tr)), -8, 8).astype(np.float32)
            Z_va = np.clip(scz.transform(pca.transform(S_va)), -8, 8).astype(np.float32)
            Z_ca = np.clip(scz.transform(pca.transform(S_ca)), -8, 8).astype(np.float32)
            Z_te = np.clip(scz.transform(pca.transform(S_te)), -8, 8).astype(np.float32)
            ecg_folds.append((np.clip(S_tr, -8, 8), np.clip(S_va, -8, 8), np.clip(S_ca, -8, 8), np.clip(S_te, -8, 8), Z_tr, Z_va, Z_ca, Z_te))

        res_m: dict[str, tuple[float, float]] = {}

        # 1. Fixed 70/30 Direct (k=0, 8, 64)
        base_preds = {}
        for k in (0, 8, 64):
            oof_p = np.zeros(len(y_tr)); ca_p = np.zeros(len(y_ca)); te_p = np.zeros(len(y_te))
            for fi, ((ti, vi, Xt_tr, Xt_va, Xt_ca, Xt_te), (_, _, _, _, Z_tr, Z_va, Z_ca, Z_te)) in enumerate(zip(tab_folds, ecg_folds)):
                X1 = Xt_tr if k == 0 else np.hstack([Xt_tr, Z_tr[:, :k]])
                Xv = Xt_va if k == 0 else np.hstack([Xt_va, Z_va[:, :k]])
                Xc = Xt_ca if k == 0 else np.hstack([Xt_ca, Z_ca[:, :k]])
                Xe = Xt_te if k == 0 else np.hstack([Xt_te, Z_te[:, :k]])
                X1c, Xvc, Xcc, Xec = np.clip(X1, -8, 8), np.clip(Xv, -8, 8), np.clip(Xc, -8, 8), np.clip(Xe, -8, 8)
                yf = y_tr[ti]
                px_v = np.zeros(len(vi)); px_c = np.zeros(len(y_ca)); px_e = np.zeros(len(y_te))
                for sd in (42, 43, 44):
                    xm = m1.make_xgb(m1.XGB_GRID[0], sd + 10 * fi).fit(X1, yf)
                    px_v += xm.predict_proba(Xv)[:, 1] / 3.0
                    px_c += xm.predict_proba(Xc)[:, 1] / 3.0
                    px_e += xm.predict_proba(Xe)[:, 1] / 3.0
                lm = LogisticRegression(C=0.25, solver="lbfgs", max_iter=1000).fit(X1c, yf)
                oof_p[vi] = 0.7 * px_v + 0.3 * lm.predict_proba(Xvc)[:, 1]
                ca_p += (0.7 * px_c + 0.3 * lm.predict_proba(Xcc)[:, 1]) / 5.0
                te_p += (0.7 * px_e + 0.3 * lm.predict_proba(Xec)[:, 1]) / 5.0
            po, pc, pt = m1.platt_calibrate(oof_p, y_tr, ca_p, te_p)
            res_m[f"Direct_70_30_k{k}"] = (float(roc_auc_score(y_te, pt)), float(log_loss(y_te, m1.clip_prob(pt))))
            if k == 0:
                base_preds["oof"] = po; base_preds["ca"] = pc; base_preds["te"] = pt

        # 2. Gated Late Fusion (8-PC, 64-PC, Full-D Ridge) using identical 4-fold inner CV
        for pname, mode in (("GatedLF_8PC", "8pc"), ("GatedLF_64PC", "64pc"), ("GatedLF_FullD", "fulld")):
            oof_s = np.zeros(len(y_tr)); ca_s = np.zeros(len(y_ca)); te_s = np.zeros(len(y_te))
            for (ti, vi, *_), (S_tr, S_va, S_ca, S_te, Z_tr, Z_va, Z_ca, Z_te) in zip(tab_folds, ecg_folds):
                yf = y_tr[ti]
                in_sp = list(GroupKFold(n_splits=4).split(S_tr, yf, g_tr[ti]))
                if mode == "8pc":
                    F_tr, F_va, F_ca, F_te = Z_tr[:, :8], Z_va[:, :8], Z_ca[:, :8], Z_te[:, :8]
                elif mode == "64pc":
                    F_tr, F_va, F_ca, F_te = Z_tr[:, :64], Z_va[:, :64], Z_ca[:, :64], Z_te[:, :64]
                else:
                    F_tr, F_va, F_ca, F_te = S_tr, S_va, S_ca, S_te
                bc, bll = 1e-3, float("inf")
                for cv in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0):
                    lls = [log_loss(yf[itr_v], m1.clip_prob(LogisticRegression(C=cv, max_iter=800).fit(F_tr[itr_i], yf[itr_i]).predict_proba(F_tr[itr_v])[:, 1])) for itr_i, itr_v in in_sp]
                    if float(np.mean(lls)) < bll:
                        bll, bc = float(np.mean(lls)), cv
                clf = LogisticRegression(C=bc, max_iter=1000).fit(F_tr, yf)
                oof_s[vi] = m1.safe_logit(clf.predict_proba(F_va)[:, 1]) - prior_l
                ca_s += (m1.safe_logit(clf.predict_proba(F_ca)[:, 1]) - prior_l) / 5.0
                te_s += (m1.safe_logit(clf.predict_proba(F_te)[:, 1]) - prior_l) / 5.0
            # Cal-gated late fusion on cal split
            lf = m2.fit_offset_late_fusion(base_preds["oof"], oof_s, y_tr, base_preds["ca"], ca_s, y_ca, base_preds["te"], te_s)
            p_lf = lf["p_gated_te"]
            res_m[pname] = (float(roc_auc_score(y_te, p_lf)), float(log_loss(y_te, m1.clip_prob(p_lf))))

        # 3. Tabular LR k=0, Iso64 LR, Block-Reg LR (64-PC)
        oof_t0, ca_t0, te_t0 = np.zeros(len(y_tr)), np.zeros(len(y_ca)), np.zeros(len(y_te))
        oof_i64, ca_i64, te_i64 = np.zeros(len(y_tr)), np.zeros(len(y_ca)), np.zeros(len(y_te))
        oof_br, ca_br, te_br = np.zeros(len(y_tr)), np.zeros(len(y_ca)), np.zeros(len(y_te))
        for (ti, vi, Xt_tr, Xt_va, Xt_ca, Xt_te), (_, _, _, _, Z_tr, Z_va, Z_ca, Z_te) in zip(tab_folds, ecg_folds):
            yf = y_tr[ti]
            gf = g_tr[ti]
            X1c, Xvc, Xcc, Xec = np.clip(Xt_tr, -8, 8), np.clip(Xt_va, -8, 8), np.clip(Xt_ca, -8, 8), np.clip(Xt_te, -8, 8)
            in_sp = list(GroupKFold(n_splits=3).split(X1c, yf, gf))
            # Tab LR k=0
            bc, bll = 0.03, float("inf")
            for cv in C_TAB_GRID:
                lls = [log_loss(yf[iva], m1.clip_prob(LogisticRegression(C=cv, max_iter=800).fit(X1c[itr], yf[itr]).predict_proba(X1c[iva])[:, 1])) for itr, iva in in_sp]
                if float(np.mean(lls)) < bll:
                    bll, bc = float(np.mean(lls)), cv
            cl0 = LogisticRegression(C=bc, max_iter=1000).fit(X1c, yf)
            oof_t0[vi] = cl0.predict_proba(Xvc)[:, 1]; ca_t0 += cl0.predict_proba(Xcc)[:, 1] / 5.0; te_t0 += cl0.predict_proba(Xec)[:, 1] / 5.0
            # Iso64 LR
            X64_1, X64_v, X64_c, X64_e = np.hstack([X1c, Z_tr]), np.hstack([Xvc, Z_va]), np.hstack([Xcc, Z_ca]), np.hstack([Xec, Z_te])
            bc6, bll6 = 0.01, float("inf")
            for cv in (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0):
                lls = [log_loss(yf[iva], m1.clip_prob(LogisticRegression(C=cv, max_iter=800).fit(X64_1[itr], yf[itr]).predict_proba(X64_1[iva])[:, 1])) for itr, iva in in_sp]
                if float(np.mean(lls)) < bll6:
                    bll6, bc6 = float(np.mean(lls)), cv
            cl6 = LogisticRegression(C=bc6, max_iter=1000).fit(X64_1, yf)
            oof_i64[vi] = cl6.predict_proba(X64_v)[:, 1]; ca_i64 += cl6.predict_proba(X64_c)[:, 1] / 5.0; te_i64 += cl6.predict_proba(X64_e)[:, 1] / 5.0
            # Block-Reg LR
            [pv_b, pc_b, pe_b], _, _ = fit_block_reg_lr(X1c, Z_tr, yf, gf, [Xvc, Xcc, Xec], [Z_va, Z_ca, Z_te])
            oof_br[vi] = pv_b; ca_br += pc_b / 5.0; te_br += pe_b / 5.0

        for mname, (oo, cc, tt) in (
            ("Tabular_LR_k0", (oof_t0, ca_t0, te_t0)),
            ("Iso64_LR", (oof_i64, ca_i64, te_i64)),
            ("BlockReg_LR_64PC", (oof_br, ca_br, te_br)),
        ):
            _, _, pt = m1.platt_calibrate(oo, y_tr, cc, tt)
            res_m[mname] = (float(roc_auc_score(y_te, pt)), float(log_loss(y_te, m1.clip_prob(pt))))

        return res_m

    rows = []
    for enc_name, E_mat in (("ECGFounder_1Lead_LeadII", E_1lead), ("ECGFounder_12Lead", E_12lead)):
        print(f"  Evaluating ALL 9 primary models on {enc_name} (OLD vs CLEAN)...", flush=True)
        r_old = eval_all_models(df, E_mat, enc_name)
        r_cln = eval_all_models(df_clean, E_mat, enc_name)
        for mname in r_old:
            a_o, l_o = r_old[mname]
            a_c, l_c = r_cln[mname]
            rows.append({
                "encoder": enc_name,
                "model": mname,
                "auroc_old": round(a_o, 5),
                "auroc_clean": round(a_c, 5),
                "delta_auroc_clean_minus_old": round(a_c - a_o, 5),
                "logloss_old": round(l_o, 5),
                "logloss_clean": round(l_c, 5),
                "delta_logloss_clean_minus_old": round(l_c - l_o, 5),
            })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "v14_3_discovery_30500_all_primary_models.csv", index=False)
    print(df_out.to_string(index=False), flush=True)
    print(f"  Max |delta_AUROC| = {df_out['delta_auroc_clean_minus_old'].abs().max():.5f}, Max |delta_LogLoss| = {df_out['delta_logloss_clean_minus_old'].abs().max():.5f} ({time.time()-t0:.1f}s)", flush=True)
    return df_out


def main() -> None:
    t0 = time.time()
    m65 = audit_mover_65_and_281()
    mwav = audit_mover_waveform_timing()
    d305 = audit_discovery_30500_all_primary_models()

    summary = {
        "mover_65_and_281_audit": m65,
        "mover_waveform_timing_audit": mwav,
        "discovery_30500_max_abs_delta_auroc": round(float(d305["delta_auroc_clean_minus_old"].abs().max()), 5),
        "discovery_30500_max_abs_delta_logloss": round(float(d305["delta_logloss_clean_minus_old"].abs().max()), 5),
        "total_elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "v14_3_part3_mover_waveform_and_30500_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[PART 3 COMPLETE in {time.time()-t0:.1f}s] Saved summary JSON & CSV!", flush=True)


if __name__ == "__main__":
    main()
