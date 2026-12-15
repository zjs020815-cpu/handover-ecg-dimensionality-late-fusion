#!/usr/bin/env python3
"""
03_build_mover_clinical_cohort.py

Strictly READ-ONLY streaming clinical cohort builder for UCI Medical Center MOVER (EPIC_EMR).
Follows SHA-256 locked FROZEN_ROUTE2_MOVER_PROTOCOL.json verbatim:
  - Adult (>=18), General anesthesia, ASA I-IV, OR duration 30..1440 min, HOSP_DISCH >= OUT_OR_DTTM
  - Excludes baseline ESRD/chronic dialysis and pre-op Cr >= 4.0 mg/dL
  - Extracts pre-op comorbidities (patient_history.csv), pre-op baseline labs (<= OUT_OR_DTTM),
    and textbook KDIGO 2012 post-op 7-day SCr AKI + in-hospital death (DISCH_DISP == 'Expired')
  - Deterministic 1 earliest eligible operation per unique biological patient (MRN)
"""
from __future__ import annotations

import gc
import hashlib
import json
import re
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"./Study43_External_Confirmatory")
PROTO_PATH = ROOT / "00_FROZEN_PROTOCOL" / "FROZEN_ROUTE2_MOVER_PROTOCOL.json"
PROTO_SHA_PATH = ROOT / "00_FROZEN_PROTOCOL" / "FROZEN_ROUTE2_MOVER_PROTOCOL.json.sha256"
CACHE = ROOT / "02_ROUTE2_UCI_MOVER_PROBE" / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
MOVER = Path(r"E:\01_Clinical_ICU_Perioperative\01_MOVER")

COMORB_PATTERNS = {
    "htn":           ("401", "402", "403", "404", "405", "I10", "I11", "I12", "I13", "I15"),
    "dm":            ("250", "E10", "E11", "E13"),
    "ckd":           ("585", "N18"),
    "copd":          ("490", "491", "492", "494", "496", "J40", "J41", "J42", "J43", "J44"),
    "pad":           ("440", "443", "444", "445", "I70", "I73", "I74"),
    "prior_mi":      ("412", "I21", "I22", "I252"),
    "chf":           ("428", "I50"),
    "dyslipidemia":  ("272", "E78"),
    "prior_af":      ("42731", "42732", "I48"),
    "liver_disease": ("571", "572", "K70", "K72", "K73", "K74"),
}
ESRD_PREFIXES = ("5856", "V4511", "N186", "Z992")

# Strict blood/serum/plasma LOINC allowlist (zero urine/body-fluid/blood-gas mmHg fallback!)
LAB_LOINC_MAP = {
    "2160-0":  "creatinine",   # Serum/Plasma Creatinine (mg/dL)
    "38483-4": "creatinine",   # Whole Blood POC Creatinine (mg/dL, ref 0.6-1.3)
    "3094-0":  "bun",          # Serum/Plasma Urea Nitrogen
    "12962-7": "bun",          # Whole Blood Urea Nitrogen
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
    "20565-8": "bicarb",       # Whole Blood CO2/Bicarb (mmol/L)
    "2075-0":  "chloride",     # Serum/Plasma Chloride (mmol/L)
    "2069-3":  "chloride",     # Whole Blood Chloride (mmol/L)
    "33037-3": "anion_gap",    # Serum/Plasma Anion Gap
    "17861-6": "calcium",      # Serum/Plasma Calcium (mg/dL)
    "1975-2":  "bilirubin",    # Serum/Plasma Total Bilirubin (mg/dL)
}


def parse_height_cm(s: pd.Series) -> np.ndarray:
    out = np.full(len(s), np.nan, dtype=np.float64)
    pat = re.compile(r"(\d+)\s*'\s*(\d+(?:\.\d+)?)")
    for i, val in enumerate(s):
        if pd.isna(val):
            continue
        st = str(val).strip()
        m = pat.search(st)
        if m:
            ft, inch = float(m.group(1)), float(m.group(2))
            cm = (ft * 12.0 + inch) * 2.54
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
    # Epic MOVER stores weight in ounces (median ~2700 oz -> ~76.5 kg)
    med = float(np.nanmedian(raw)) if np.isfinite(raw).any() else 2700.0
    if med > 500.0:
        kg = raw / 35.27396195
    else:
        kg = raw
    kg[(kg < 25.0) | (kg > 300.0)] = np.nan
    return kg


def main() -> None:
    t0 = time.time()
    proto_sha = hashlib.sha256(PROTO_PATH.read_bytes()).hexdigest()
    expected_sha = PROTO_SHA_PATH.read_text(encoding="utf-8").splitlines()[0].split()[0]
    assert proto_sha == expected_sha, "ROUTE 2 PROTOCOL SHA MISMATCH!"
    print(f"[ROUTE 2 PROTOCOL LOCK VERIFIED] SHA-256 = {proto_sha}", flush=True)

    mp = pd.read_csv(MOVER / "EPIC_MRN_PAT_ID.csv", dtype=str).drop_duplicates("LOG_ID")
    print(f"[1/4] Loaded EPIC_MRN_PAT_ID.csv ({len(mp):,} rows, {mp['PAT_ID'].nunique():,} unique PAT_ID)", flush=True)

    pi = None
    hist = None
    lab_chunks = []

    with tarfile.open(MOVER / "EPIC_EMR.tar.gz", "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            bn = Path(m.name).name
            if bn == "patient_information.csv":
                print("  Reading patient_information.csv...", flush=True)
                pi = pd.read_csv(tf.extractfile(m), low_memory=False)
                pi = pi.merge(mp[["LOG_ID", "PAT_ID"]], on="LOG_ID", how="left")
                # Parse timestamps and eligibility before streaming 3.57 GB labs!
                pi["in_or"] = pd.to_datetime(pi["IN_OR_DTTM"], errors="coerce")
                pi["out_or"] = pd.to_datetime(pi["OUT_OR_DTTM"], errors="coerce")
                pi["hosp_admsn"] = pd.to_datetime(pi["HOSP_ADMSN_TIME"], errors="coerce")
                pi["hosp_disch"] = pd.to_datetime(pi["HOSP_DISCH_TIME"], errors="coerce")
                pi["age"] = pd.to_numeric(pi["BIRTH_DATE"], errors="coerce")
                pi["asa"] = pd.to_numeric(pi["ASA_RATING_C"], errors="coerce")
                pi["or_duration_min"] = (pi["out_or"] - pi["in_or"]).dt.total_seconds() / 60.0

                n_raw = len(pi)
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
                pi = pi.loc[mask].copy()
                # Deterministic 1 earliest eligible surgery per unique MRN
                pi = pi.sort_values(["MRN", "in_or", "LOG_ID"]).drop_duplicates("MRN", keep="first").reset_index(drop=True)
                print(f"  Eligible adult GA ASA I-IV unique patients (MRN): {len(pi):,} / {n_raw:,} surgeries", flush=True)
                elig_mrns = set(pi["MRN"].astype(str))
            elif bn == "patient_history.csv":
                print("  Reading patient_history.csv...", flush=True)
                hist = pd.read_csv(tf.extractfile(m), low_memory=False)
            elif bn == "patient_labs.csv":
                print("  Streaming patient_labs.csv (3.57 GB uncompressed; strict blood LOINCs only)...", flush=True)
                assert pi is not None, "Expected patient_information.csv before patient_labs.csv!"
                elig_mrns = set(pi["MRN"].astype(str))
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
                    var = lc.map(LAB_LOINC_MAP)
                    keep = var.notna()
                    if keep.any():
                        sub = ch.loc[keep, ["orig_row_idx", "MRN", "Observation Value", "Collection Datetime"]].copy()
                        sub["var"] = var.loc[keep].to_numpy()
                        sub["val"] = pd.to_numeric(sub["Observation Value"], errors="coerce")
                        sub = sub[sub["val"].notna()][["orig_row_idx", "MRN", "var", "val", "Collection Datetime"]]
                        if len(sub):
                            lab_chunks.append(sub)
                    if n_ch % 10 == 0:
                        print(f"    processed {n_ch}M lab rows...", flush=True)

    assert pi is not None and hist is not None
    print(f"[2/4] Processing pre-op comorbidities & ESRD exclusion ({time.time()-t0:.1f}s)...", flush=True)
    elig_mrns = set(pi["MRN"].astype(str))
    hist = hist[hist["mrn"].astype(str).isin(elig_mrns)].copy()
    hist["clean_code"] = hist["diagnosis_code"].fillna("").astype(str).str.upper().str.replace(".", "", regex=False)
    esrd_mrns = set(hist.loc[hist["clean_code"].str.startswith(ESRD_PREFIXES), "mrn"].astype(str))
    for cname, prefs in COMORB_PATTERNS.items():
        hist[cname] = hist["clean_code"].str.startswith(prefs).astype(np.int8)
    comb = hist.groupby("mrn", as_index=False)[list(COMORB_PATTERNS.keys())].max().rename(columns={"mrn": "MRN"})
    pi = pi.merge(comb, on="MRN", how="left")
    for cname in COMORB_PATTERNS:
        pi[cname] = pi[cname].fillna(0).astype(int)
    del hist, comb
    gc.collect()

    pi["sex_male"] = (pi["SEX"].astype(str).str.strip().str.lower() == "male").astype(int)
    pi["height_cm"] = parse_height_cm(pi["HEIGHT"])
    pi["weight_kg"] = parse_weight_kg(pi["WEIGHT"])
    pi["bmi"] = pi["weight_kg"] / ((pi["height_cm"] / 100.0) ** 2)
    pi.loc[(pi["bmi"] < 12.0) | (pi["bmi"] > 80.0), "bmi"] = np.nan
    pi["is_inpatient"] = (pi["PATIENT_CLASS_GROUP"].astype(str).str.strip().str.lower() == "inpatient").astype(int)
    pi["in_hosp_death"] = (pi["DISCH_DISP"].astype(str).str.strip().str.lower() == "expired").astype(int)

    print(f"[3/4] Computing pre-op baseline labs (<= OUT_OR_DTTM) & exact KDIGO 2012 7d SCr AKI ({time.time()-t0:.1f}s)...", flush=True)
    labs = pd.concat(lab_chunks, ignore_index=True)
    del lab_chunks
    gc.collect()
    labs["dt"] = pd.to_datetime(labs["Collection Datetime"], errors="coerce")
    labs = labs[labs["dt"].notna()].merge(pi[["MRN", "in_or", "out_or"]], on="MRN", how="inner")

    # Apply unified physiological blood creatinine filter [0.1, 25.0] BEFORE pre_creatinine & KDIGO
    is_cr = labs["var"] == "creatinine"
    labs = labs[(~is_cr) | ((labs["val"] >= 0.1) & (labs["val"] <= 25.0))].copy()

    # Pre-op baseline labs strictly <= out_or (nearest within 30 days, stable row-order tie-break)
    pre30 = labs[(labs["dt"] <= labs["out_or"]) & (labs["dt"] >= labs["out_or"] - pd.Timedelta(days=30))].sort_values(["dt", "orig_row_idx"], kind="mergesort")
    for vname in sorted(set(LAB_LOINC_MAP.values())):
        sub = pre30[pre30["var"] == vname]
        s_last = sub.groupby("MRN")["val"].last().rename(f"pre_{vname}")
        pi = pi.merge(s_last, on="MRN", how="left")

    # Baseline SCr: nearest pre-op within 30d, else min in [-365d, out_or]
    cr = labs[labs["var"] == "creatinine"].copy()
    cr_pre365 = cr[(cr["dt"] <= cr["out_or"]) & (cr["dt"] >= cr["out_or"] - pd.Timedelta(days=365))].groupby("MRN")["val"].min().rename("pre_cr_365_min")
    pi = pi.merge(cr_pre365, on="MRN", how="left")
    pi["pre_t0_base_cr"] = pi["pre_creatinine"].combine_first(pi["pre_cr_365_min"])

    # Exclude baseline ESRD / chronic dialysis or pre_t0_base_cr >= 4.0 mg/dL
    pi["is_esrd_excl"] = (pi["MRN"].isin(esrd_mrns) | (pi["pre_t0_base_cr"].fillna(0.0) >= 4.0)).astype(int)
    n_esrd = int(pi["is_esrd_excl"].sum())
    pi = pi[pi["is_esrd_excl"] == 0].reset_index(drop=True)
    print(f"  Excluded {n_esrd:,} baseline ESRD / Cr>=4.0 patients -> remaining unique MRN = {len(pi):,}", flush=True)

    # Exact KDIGO 2012 post-op 7-day SCr AKI strictly in (out_or, out_or + 7d]
    base_cr_map = pi.set_index("MRN")["pre_t0_base_cr"].to_dict()
    cr_post = cr[(cr["dt"] > cr["out_or"]) & (cr["dt"] <= cr["out_or"] + pd.Timedelta(days=7))]
    has_post_cr_mrns = set(cr_post["MRN"].unique())
    pi["has_post_op_cr_7d"] = pi["MRN"].isin(has_post_cr_mrns).astype(int)
    pi["has_paired_cr_7d"] = ((pi["has_post_op_cr_7d"] == 1) & pi["pre_t0_base_cr"].notna()).astype(int)

    cr_win = cr[
        (cr["MRN"].isin(set(pi["MRN"])))
        & (cr["dt"] >= cr["out_or"] - pd.Timedelta(hours=48))
        & (cr["dt"] <= cr["out_or"] + pd.Timedelta(days=7))
    ][["MRN", "dt", "out_or", "val"]].sort_values(["MRN", "dt"])

    s13_hit, s23_hit = set(), set()
    for mrn, grp in cr_win.groupby("MRN", sort=False):
        bcr = base_cr_map.get(mrn, np.nan)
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
            s13_hit.add(mrn)
        if hit23:
            s23_hit.add(mrn)

    pi["post_op_aki_s13"] = pi["MRN"].isin(s13_hit).astype(int)
    pi["post_op_aki_s23"] = pi["MRN"].isin(s23_hit).astype(int)
    pi["primary_outcome"] = ((pi["in_hosp_death"] == 1) | (pi["post_op_aki_s13"] == 1)).astype(int)
    pi["severe_outcome"] = ((pi["in_hosp_death"] == 1) | (pi["post_op_aki_s23"] == 1)).astype(int)
    pi["icu_admin"] = (pi["ICU_ADMIN_FLAG"].astype(str).str.strip().str.lower() == "yes").astype(int)

    out_pq = CACHE / "mover_clinical_eligible.parquet"
    pi.to_parquet(out_pq, index=False)

    rec = {
        "protocol_sha256": proto_sha,
        "n_eligible_unique_mrn": int(len(pi)),
        "n_excluded_esrd_or_cr4": n_esrd,
        "paired_7d_cr_pct": round(float(pi["has_paired_cr_7d"].mean() * 100), 2),
        "post_op_cr_7d_pct": round(float(pi["has_post_op_cr_7d"].mean() * 100), 2),
        "in_hosp_death_n": int(pi["in_hosp_death"].sum()),
        "post_op_aki_s13_n": int(pi["post_op_aki_s13"].sum()),
        "post_op_aki_s23_n": int(pi["post_op_aki_s23"].sum()),
        "primary_outcome_n": int(pi["primary_outcome"].sum()),
        "primary_outcome_pct": round(float(pi["primary_outcome"].mean() * 100), 2),
        "severe_outcome_n": int(pi["severe_outcome"].sum()),
        "severe_outcome_pct": round(float(pi["severe_outcome"].mean() * 100), 2),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (CACHE / "mover_clinical_receipt.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print("[4/4] DONE! MOVER clinical cohort receipt:")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
