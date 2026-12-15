#!/usr/bin/env python3
# Archived V14.4 (v4.4.1) strict blood-only LOINC MOVER clinical cohort builder (rebuilds all 11 pre-OUT_OR & pre-IN_OR blood-only labs + 2160-0-only outcomes; supersedes legacy v14_03 pre-IN_OR builder).
"""
v14_4_01b_rebuild_clean_blood_mover_clinical.py

Strictly READ-ONLY rebuild of UCI MOVER clinical eligible cohort & pre-IN_OR labs using
100% explicit blood/serum/plasma LOINC allowlists (ZERO unsafe LAB_NAME_FALLBACK!):
  - Creatinine Rule A (primary): Serum/Plasma (2160-0) + Whole Blood POC (38483-4, ref 0.6-1.3 mg/dL)
    Explicitly blocks Urine (2161-8), 24h Urine (20624-3, 2162-6), and Body/Drain Fluid (12190-5)
  - Creatinine Rule B (sensitivity): Strict Serum/Plasma ONLY (2160-0)
  - All 10 non-creatinine labs also restricted to verified blood/serum/plasma LOINCs
    (blocking urine dipstick/electrolytes/urea and blood-gas pCO2 in mmHg!)
Outputs into 05_V14_4_BLOOD_ONLY_MOVER (keeps V13/V14/V14.3 caches 100% untouched!).
"""
from __future__ import annotations

import gc
import json
import os
import re
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

MOVER = Path(os.environ.get("STUDY43_MOVER_RAW_DIR", "data/mover"))
OLD_CACHE = Path(os.environ.get("STUDY43_R2_CACHE_DIR", "work/route2_mover_cache"))
OUT_DIR = Path(os.environ.get("STUDY43_V14_4_MOVER_DIR", "work/v14_4_blood_only_mover"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

ESRD_PREFIXES = ("5856", "V4511", "N186", "Z992")

# 100% explicit Regenstrief-verified BLOOD/SERUM/PLASMA LOINC allowlist (zero urine, zero body fluid, zero mmHg pCO2!)
STRICT_BLOOD_LOINC_MAP = {
    "2160-0":  "creatinine",   # Serum/Plasma Creatinine (mg/dL, 0.6-1.3)
    "38483-4": "creatinine",   # Whole Blood POC Creatinine (mg/dL, 0.6-1.3)
    "3094-0":  "bun",          # Serum/Plasma Urea Nitrogen
    "12962-7": "bun",          # Blood Urea Nitrogen (POC)
    "718-7":   "hemoglobin",   # Blood Hemoglobin (g/dL)
    "30350-3": "hemoglobin",   # Venous Blood Hemoglobin (g/dL)
    "14775-1": "hemoglobin",   # Arterial Blood Hemoglobin (g/dL)
    "2951-2":  "sodium",       # Serum/Plasma Sodium (mmol/L)
    "2947-0":  "sodium",       # Whole Blood Sodium (mmol/L)
    "2823-3":  "potassium",    # Serum/Plasma Potassium (mmol/L)
    "6298-4":  "potassium",    # Whole Blood Potassium (mmol/L)
    "2345-7":  "glucose",      # Serum/Plasma Glucose (mg/dL)
    "2339-0":  "glucose",      # Whole Blood Glucose (mg/dL)
    "2028-9":  "bicarb",       # Serum/Plasma CO2/Bicarb (mmol/L)
    "20565-8": "bicarb",       # Blood CO2/Bicarb (mmol/L) [blocks pCO2 mmHg 2019-8, 11557-6, 19212-0, 2021-4!]
    "2075-0":  "chloride",     # Serum/Plasma Chloride (mmol/L)
    "2069-3":  "chloride",     # Whole Blood Chloride (mmol/L)
    "33037-3": "anion_gap",    # Serum/Plasma Anion Gap
    "17861-6": "calcium",      # Serum/Plasma Calcium (mg/dL)
    "1975-2":  "bilirubin",    # Serum/Plasma Total Bilirubin (mg/dL)
}
ALL_LAB_VARS = sorted(set(STRICT_BLOOD_LOINC_MAP.values()))


def parse_height_cm(s: pd.Series) -> np.ndarray:
    out = np.full(len(s), np.nan, dtype=np.float64)
    pat = re.compile(r"(\d+)\s*'\s*(\d+(?:\.\d+)?)")
    for i, val in enumerate(s):
        if pd.isna(val):
            continue
        st = str(val).strip()
        m = pat.search(st)
        if m:
            cm = (float(m.group(1)) * 12.0 + float(m.group(2))) * 2.54
            if 100.0 <= cm <= 240.0:
                out[i] = cm
        else:
            try:
                v = float(st)
                if 40.0 <= v <= 95.0:
                    out[i] = v * 2.54
                elif 100.0 <= v <= 240.0:
                    out[i] = v
            except Exception:
                pass
    return out


def parse_weight_kg(s: pd.Series) -> np.ndarray:
    raw = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
    med = float(np.nanmedian(raw)) if np.isfinite(raw).any() else 2700.0
    kg = raw / 35.27396195 if med > 500.0 else raw
    kg[(kg < 25.0) | (kg > 300.0)] = np.nan
    return kg


def compute_kdigo_labels(pi_df: pd.DataFrame, cr_df: pd.DataFrame, base_col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bmap = pi_df.set_index("MRN")[base_col].to_dict()
    cpost = cr_df[(cr_df["dt"] > cr_df["out_or"]) & (cr_df["dt"] <= cr_df["out_or"] + pd.Timedelta(days=7))]
    has_post = pi_df["MRN"].isin(set(cpost["MRN"].unique())).astype(int).to_numpy()
    has_paired = ((has_post == 1) & pi_df[base_col].notna().to_numpy()).astype(int)

    cwin = cr_df[
        (cr_df["dt"] >= cr_df["out_or"] - pd.Timedelta(hours=48))
        & (cr_df["dt"] <= cr_df["out_or"] + pd.Timedelta(days=7))
    ][["MRN", "dt", "out_or", "val", "orig_row_idx"]].sort_values(["MRN", "dt", "orig_row_idx"], kind="mergesort")

    s13, s23 = set(), set()
    for mrn, grp in cwin.groupby("MRN", sort=False):
        bcr = bmap.get(mrn, np.nan)
        has_bcr = pd.notna(bcr) and float(bcr) > 0.0
        bcr_f = float(bcr) if has_bcr else np.nan
        ts = grp["dt"].to_numpy(dtype="datetime64[s]").astype(np.int64)
        vs = grp["val"].to_numpy(dtype=np.float64)
        t0_s = int(grp["out_or"].iloc[0].to_datetime64().astype("datetime64[s]").astype(np.int64))
        hit13 = hit23 = False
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
            ratio15 = has_bcr and (np.round(vs[i] / bcr_f, 6) >= 1.5)
            ratio20 = has_bcr and (np.round(vs[i] / bcr_f, 6) >= 2.0)
            m13 = roll03 or ratio15
            m23 = ratio20 or ((vs[i] >= 4.0) and m13)
            hit13 = hit13 or m13
            hit23 = hit23 or m23
        if hit13:
            s13.add(mrn)
        if hit23:
            s23.add(mrn)
    return (
        has_post,
        has_paired,
        pi_df["MRN"].isin(s13).astype(int).to_numpy(),
        pi_df["MRN"].isin(s23).astype(int).to_numpy(),
    )


def main() -> None:
    t0 = time.time()
    print("=== REBUILDING STRICT BLOOD-ONLY MOVER CLINICAL COHORT (V14.4) ===", flush=True)
    mp = pd.read_csv(MOVER / "EPIC_MRN_PAT_ID.csv", dtype=str).drop_duplicates("LOG_ID")
    pi = None
    hist = None
    lab_chunks = []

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
                pi["hosp_admsn"] = pd.to_datetime(pi["HOSP_ADMSN_TIME"], errors="coerce")
                pi["hosp_disch"] = pd.to_datetime(pi["HOSP_DISCH_TIME"], errors="coerce")
                pi["age"] = pd.to_numeric(pi["BIRTH_DATE"], errors="coerce")
                pi["asa"] = pd.to_numeric(pi["ASA_RATING_C"], errors="coerce")
                pi["or_duration_min"] = (pi["out_or"] - pi["in_or"]).dt.total_seconds() / 60.0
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
                pi["PAT_ID"] = pi["PAT_ID"].astype(str)
                elig_mrns = set(pi["MRN"])
                print(f"  Eligible adult GA ASA I-IV unique MRN: {len(pi):,}", flush=True)
            elif bn == "patient_history.csv":
                hist = pd.read_csv(tf.extractfile(m), low_memory=False)
            elif bn == "patient_labs.csv":
                print("  Streaming patient_labs.csv (strict blood LOINCs only, zero fallback)...", flush=True)
                row_offset = 0
                n_ch = 0
                for ch in pd.read_csv(
                    tf.extractfile(m),
                    usecols=["MRN", "Lab Code", "Observation Value", "Collection Datetime"],
                    dtype=str,
                    chunksize=1_000_000,
                    low_memory=False,
                ):
                    n_ch += 1
                    ch["orig_row_idx"] = np.arange(row_offset, row_offset + len(ch), dtype=np.int64)
                    row_offset += len(ch)
                    ch = ch[ch["MRN"].isin(elig_mrns)]
                    if not len(ch):
                        continue
                    lc = ch["Lab Code"].fillna("").str.strip()
                    var = lc.map(STRICT_BLOOD_LOINC_MAP)
                    keep = var.notna()
                    if keep.any():
                        sub = ch.loc[keep, ["orig_row_idx", "MRN", "Collection Datetime"]].copy()
                        sub["lab_code"] = lc.loc[keep].to_numpy()
                        sub["var"] = var.loc[keep].to_numpy()
                        sub["val"] = pd.to_numeric(ch.loc[keep, "Observation Value"], errors="coerce").to_numpy()
                        sub = sub[sub["val"].notna()]
                        if len(sub):
                            lab_chunks.append(sub)
                    if n_ch % 10 == 0:
                        print(f"    streamed {n_ch}M rows ({time.time()-t0:.1f}s)...", flush=True)

    hist = hist[hist["mrn"].astype(str).isin(elig_mrns)].copy()
    hist["clean_code"] = hist["diagnosis_code"].fillna("").astype(str).str.upper().str.replace(".", "", regex=False)
    esrd_mrns = set(hist.loc[hist["clean_code"].str.startswith(ESRD_PREFIXES), "mrn"].astype(str))
    del hist
    gc.collect()

    pi["sex_male"] = (pi["SEX"].astype(str).str.strip().str.lower() == "male").astype(int)
    pi["height_cm"] = parse_height_cm(pi["HEIGHT"])
    pi["weight_kg"] = parse_weight_kg(pi["WEIGHT"])
    pi["bmi"] = pi["weight_kg"] / ((pi["height_cm"] / 100.0) ** 2)
    pi.loc[(pi["bmi"] < 12.0) | (pi["bmi"] > 80.0), "bmi"] = np.nan
    pi["is_inpatient"] = (pi["PATIENT_CLASS_GROUP"].astype(str).str.strip().str.lower() == "inpatient").astype(int)
    pi["in_hosp_death"] = (pi["DISCH_DISP"].astype(str).str.strip().str.lower() == "expired").astype(int)
    pi["icu_admin"] = (pi["ICU_ADMIN_FLAG"].astype(str).str.strip().str.lower() == "yes").astype(int)

    labs = pd.concat(lab_chunks, ignore_index=True)
    del lab_chunks
    gc.collect()
    labs["dt"] = pd.to_datetime(labs["Collection Datetime"], errors="coerce")
    labs = labs[labs["dt"].notna()].merge(pi[["MRN", "in_or", "out_or"]], on="MRN", how="inner")

    # Unified physiological creatinine filter [0.1, 25.0] BEFORE pre_creatinine & KDIGO!
    is_cr = labs["var"] == "creatinine"
    labs = labs[(~is_cr) | ((labs["val"] >= 0.1) & (labs["val"] <= 25.0))].copy()

    # 1. Pre-OUT_OR 30-day blood labs (strictly <= out_or, stable row-order tie-break)
    pre30 = labs[(labs["dt"] <= labs["out_or"]) & (labs["dt"] >= labs["out_or"] - pd.Timedelta(days=30))].sort_values(
        ["dt", "orig_row_idx"], kind="mergesort"
    )
    for vname in ALL_LAB_VARS:
        sub = pre30[pre30["var"] == vname]
        pi = pi.merge(sub.groupby("MRN")["val"].last().rename(f"pre_{vname}"), on="MRN", how="left")

    # 2. Pre-IN_OR 30-day blood labs (strictly <= in_or, for Pre-IN_OR sensitivity!)
    pre_inor = labs[(labs["dt"] <= labs["in_or"]) & (labs["dt"] >= labs["in_or"] - pd.Timedelta(days=30))].sort_values(
        ["dt", "orig_row_idx"], kind="mergesort"
    )
    for vname in ALL_LAB_VARS:
        sub = pre_inor[pre_inor["var"] == vname]
        pi = pi.merge(sub.groupby("MRN")["val"].last().rename(f"preinor_{vname}"), on="MRN", how="left")

    # 3. Rule A Blood Creatinine (2160-0 + 38483-4) 365-day min & base Cr
    cr_blood = labs[labs["var"] == "creatinine"].copy()
    cr365 = cr_blood[(cr_blood["dt"] <= cr_blood["out_or"]) & (cr_blood["dt"] >= cr_blood["out_or"] - pd.Timedelta(days=365))].groupby("MRN")["val"].min().rename("pre_cr_365_min")
    pi = pi.merge(cr365, on="MRN", how="left")
    pi["pre_t0_base_cr"] = pi["pre_creatinine"].combine_first(pi["pre_cr_365_min"])

    cr365_inor = cr_blood[(cr_blood["dt"] <= cr_blood["in_or"]) & (cr_blood["dt"] >= cr_blood["in_or"] - pd.Timedelta(days=365))].groupby("MRN")["val"].min().rename("preinor_cr_365_min")
    pi = pi.merge(cr365_inor, on="MRN", how="left")
    pi["preinor_base_cr"] = pi["preinor_creatinine"].combine_first(pi["preinor_cr_365_min"])

    # 4. Rule B Strict Serum-Only (2160-0 ONLY) sensitivity baseline & KDIGO
    cr_2160 = cr_blood[cr_blood["lab_code"] == "2160-0"].copy()
    pre30_2160 = cr_2160[(cr_2160["dt"] <= cr_2160["out_or"]) & (cr_2160["dt"] >= cr_2160["out_or"] - pd.Timedelta(days=30))].sort_values(
        ["dt", "orig_row_idx"], kind="mergesort"
    )
    pi = pi.merge(pre30_2160.groupby("MRN")["val"].last().rename("pre_creatinine_2160"), on="MRN", how="left")
    cr365_2160 = cr_2160[(cr_2160["dt"] <= cr_2160["out_or"]) & (cr_2160["dt"] >= cr_2160["out_or"] - pd.Timedelta(days=365))].groupby("MRN")["val"].min().rename("pre_cr_365_min_2160")
    pi = pi.merge(cr365_2160, on="MRN", how="left")
    pi["pre_t0_base_cr_2160"] = pi["pre_creatinine_2160"].combine_first(pi["pre_cr_365_min_2160"])

    # Exclusions under Rule A
    pi["in_esrd_hist"] = pi["MRN"].isin(esrd_mrns).astype(int)
    pi["cr_ge_4"] = (pi["pre_t0_base_cr"].fillna(0.0) >= 4.0).astype(int)
    pi["is_esrd_excl"] = ((pi["in_esrd_hist"] == 1) | (pi["cr_ge_4"] == 1)).astype(int)
    n_excl = int(pi["is_esrd_excl"].sum())
    n_cr4 = int(pi["cr_ge_4"].sum())
    n_ho = int(((pi["in_esrd_hist"] == 1) & (pi["cr_ge_4"] == 0)).sum())
    pi_elig = pi[pi["is_esrd_excl"] == 0].reset_index(drop=True)
    print(f"  Rule A exclusions: {n_excl:,} (cr>=4: {n_cr4:,}, hist_only: {n_ho:,}) -> eligible = {len(pi_elig):,}", flush=True)

    # KDIGO labels (Rule A blood-only & Rule B strict 2160-0 sensitivity)
    hp, hpair, s13, s23 = compute_kdigo_labels(pi_elig, cr_blood[cr_blood["MRN"].isin(set(pi_elig["MRN"]))], "pre_t0_base_cr")
    pi_elig["has_post_op_cr_7d"] = hp
    pi_elig["has_paired_cr_7d"] = hpair
    pi_elig["post_op_aki_s13"] = s13
    pi_elig["post_op_aki_s23"] = s23
    pi_elig["primary_outcome"] = ((pi_elig["in_hosp_death"] == 1) | (pi_elig["post_op_aki_s13"] == 1)).astype(int)
    pi_elig["severe_outcome"] = ((pi_elig["in_hosp_death"] == 1) | (pi_elig["post_op_aki_s23"] == 1)).astype(int)

    hp2, hpair2, s13_2, s23_2 = compute_kdigo_labels(pi_elig, cr_2160[cr_2160["MRN"].isin(set(pi_elig["MRN"]))], "pre_t0_base_cr_2160")
    pi_elig["has_paired_cr_7d_2160"] = hpair2
    pi_elig["post_op_aki_s13_2160"] = s13_2
    pi_elig["post_op_aki_s23_2160"] = s23_2
    pi_elig["primary_outcome_2160"] = ((pi_elig["in_hosp_death"] == 1) | (pi_elig["post_op_aki_s13_2160"] == 1)).astype(int)
    pi_elig["severe_outcome_2160"] = ((pi_elig["in_hosp_death"] == 1) | (pi_elig["post_op_aki_s23_2160"] == 1)).astype(int)

    pi_elig.to_parquet(OUT_DIR / "mover_clinical_blood_only_eligible.parquet", index=False)

    # Compare all 11 lab features against old locked E5 6,987
    e5_old = pd.read_parquet(OLD_CACHE / "route2_mover_master_with_ef1l.parquet")
    e5_old["MRN"] = e5_old["MRN"].astype(str)
    m = e5_old[["MRN"] + [f"pre_{v}" for v in ALL_LAB_VARS] + ["pre_t0_base_cr", "primary_outcome", "severe_outcome"]].merge(
        pi_elig[["MRN"] + [f"pre_{v}" for v in ALL_LAB_VARS] + ["pre_t0_base_cr", "primary_outcome", "severe_outcome"]],
        on="MRN",
        suffixes=("_old", "_new"),
    )
    lab_diffs = {}
    for col in [f"pre_{v}" for v in ALL_LAB_VARS] + ["pre_t0_base_cr"]:
        a, b = m[f"{col}_old"], m[f"{col}_new"]
        nd = int((a.isna() != b.isna()).sum() + ((~a.isna()) & (~b.isna()) & (np.abs(a.fillna(0) - b.fillna(0)) > 1e-6)).sum())
        lab_diffs[col] = nd

    rec = {
        "n_adult_ga_asa14": int(len(pi)),
        "ruleA_excluded_total": n_excl,
        "ruleA_excluded_cr_ge_4": n_cr4,
        "ruleA_excluded_hist_only": n_ho,
        "ruleA_eligible_total": int(len(pi_elig)),
        "e5_6987_lab_feature_diffs_vs_old": lab_diffs,
        "e5_6987_primary_old_to_new": [int(m["primary_outcome_old"].sum()), int(m["primary_outcome_new"].sum())],
        "e5_6987_severe_old_to_new": [int(m["severe_outcome_old"].sum()), int(m["severe_outcome_new"].sum())],
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "mover_clinical_blood_only_receipt.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print("\n=== BLOOD-ONLY MOVER CLINICAL REBUILD RECEIPT ===")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
