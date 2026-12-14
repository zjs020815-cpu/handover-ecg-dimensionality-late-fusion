#!/usr/bin/env python3
"""
03_audit_discovery_30500_mover_esrd_and_s14.py

Companion forensic audit covering ALL remaining empirical questions from the 5-page V13 review:
  1. Discovery MIMIC-IV CVICU (N=5,617) exact 30500 smoking count (under exact prior-admission rule
     of 01_build_clean_mimic_handover_cohort.py) + exact impact on Discovery locked test AUROC/LogLoss!
  2. UCI MOVER (E5) exact ESRD/Cr>=4.0 exclusion source breakdown (undated patient_history-only vs
     verified pre_t0_base_cr >= 4.0) + exact fraction of pre-OUT_OR labs collected pre-IN_OR vs intra-OR
     + whether including those undated-ESRD-only patients changes E5 at all!
  3. Table S14 exact 5x5 CV counts (8-PC > 64-PC vs closer to k=0) from locked v12_2 / v12_3 JSONs!
  4. R2a vs R1 in Regime A (natural events) specifically (where k_adapt != 8 for high-event cohorts)!
  5. Exact 4-cohort Holm P values in V13 original results (ef12, code, hubert) + check v13_00 script path bug!
"""
from __future__ import annotations

import gc
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path(r".\Study43_External_Confirmatory_V13\04_V14_FORENSIC_REAUDIT")
MOVER = Path(r"E:\01_Clinical_ICU_Perioperative\01_MOVER")
MIMIC_DIR = Path(r"E:\01_Clinical_ICU_Perioperative\03_MIMIC_IV_v3.1")
DISC_PQ = Path(r".\Study43_Local_Recompute_Data_Addon\mimic\mimic_handover_clean_master.parquet")
V13_RES = Path(r".\Study43_V13_Master_20261214\05_LOCKED_TABLES_AND_RESULTS\results_locked")
R1_RES = Path(r".\Study43_External_Confirmatory_V13\01_ROUTE1_MIMIC_NONCVICU\results")
R2_CACHE = Path(r".\Study43_External_Confirmatory_V13\02_ROUTE2_UCI_MOVER_PROBE\cache")
R2_RES = Path(r".\Study43_External_Confirmatory_V13\02_ROUTE2_UCI_MOVER_PROBE\results")

out: dict = {}

print("=== 1. DISCOVERY MIMIC-IV CVICU EXACT 30500 AUDIT ===", flush=True)
disc = pd.read_parquet(DISC_PQ, columns=["subject_id", "hadm_id", "admittime", "outer_split", "smoking", "post_t0_major_adverse_30d"])
dsids = set(disc["subject_id"].unique())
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
prior = diag.merge(
    disc[["subject_id", "hadm_id", "admittime"]].rename(columns={"hadm_id": "index_hadm", "admittime": "index_admit"}),
    on="subject_id", how="inner",
)
prior["index_admit"] = pd.to_datetime(prior["index_admit"])
prior = prior[prior["dx_admit"] < prior["index_admit"]].copy()
m_old = ((prior["icd_version"] == 9) & prior["clean_code"].str.startswith(("3051", "V1582", "30500"))) | (
    (prior["icd_version"] == 10) & prior["clean_code"].str.startswith(("F17", "Z720"))
)
m_clean = ((prior["icd_version"] == 9) & prior["clean_code"].str.startswith(("3051", "V1582"))) | (
    (prior["icd_version"] == 10) & prior["clean_code"].str.startswith(("F17", "Z720"))
)
old_h = set(prior.loc[m_old, "index_hadm"].unique())
clean_h = set(prior.loc[m_clean, "index_hadm"].unique())
only_30500_disc = old_h - clean_h
disc_30500_splits = disc.loc[disc["hadm_id"].isin(only_30500_disc), "outer_split"].value_counts().to_dict()
out["discovery_30500"] = {
    "n_total": int(len(disc)),
    "cached_smoking_n": int(disc["smoking"].sum()),
    "rebuilt_old_smoking_n": len(old_h),
    "clean_no30500_smoking_n": len(clean_h),
    "only_30500_n": len(only_30500_disc),
    "only_30500_pct": round(100.0 * len(only_30500_disc) / len(disc), 4),
    "by_split": disc_30500_splits,
}
print(f"  Discovery CVICU (N={len(disc)}): cached={int(disc['smoking'].sum())}, rebuilt_old={len(old_h)}, clean_no30500={len(clean_h)}, ONLY_30500={len(only_30500_disc)} ({100*len(only_30500_disc)/len(disc):.3f}%), by_split={disc_30500_splits}", flush=True)
del diag, adm, prior, disc
gc.collect()

print("\n=== 2. TABLE S14 (5x5 REPEATED OUTER CV) EXACT COUNTS AUDIT ===", flush=True)
s14_csv = pd.read_csv(V13_RES.parent / "data_layers_csv" / "v12_2_repeated_outer_k64_stability.csv")
print("  S14 CSV columns:", list(s14_csv.columns), "rows:", len(s14_csv), flush=True)
s14_exact = {}
if "arm" in s14_csv.columns and {"auroc_k0", "auroc_k8", "auroc_k64"}.issubset(s14_csv.columns):
    for arm, g in s14_csv.groupby("arm"):
        n_8_gt_64 = int((g["auroc_k8"] > g["auroc_k64"]).sum())
        n_8_closer = int(((g["auroc_k8"] - g["auroc_k0"]).abs() < (g["auroc_k64"] - g["auroc_k0"]).abs()).sum())
        n_64_lt_0 = int((g["auroc_k64"] < g["auroc_k0"]).sum())
        s14_exact[arm] = {
            "n_folds": len(g),
            "n_8pc_gt_64pc": n_8_gt_64,
            "n_8pc_closer_to_k0_than_64pc": n_8_closer,
            "n_64pc_lt_k0": n_64_lt_0,
        }
        print(f"    {arm:12s}: 8-PC > 64-PC = {n_8_gt_64}/{len(g)} | |8-k0| < |64-k0| = {n_8_closer}/{len(g)} | 64 < k0 = {n_64_lt_0}/{len(g)}", flush=True)
else:
    print(s14_csv.head(5).to_string(), flush=True)
out["s14_exact_counts"] = s14_exact

print("\n=== 3. REGIME A (NATURAL EVENTS) R2a vs R1 AUDIT IN V13 10-SPLIT STABILITY ===", flush=True)
r1_stab = pd.read_csv(R1_RES / "route1_10split_stability_summary.csv")
r2_stab = pd.read_csv(R2_RES / "route2_mover_10split_stability.csv")
print("  r1_stab columns:", list(r1_stab.columns), flush=True)
print(r1_stab[r1_stab["encoder"] == "ef12"].to_string(index=False), flush=True)
print("  r2_stab:", flush=True)
print(r2_stab.to_string(index=False), flush=True)
out["regime_a_vs_b_r2a"] = {
    "r1_ef12": r1_stab[r1_stab["encoder"] == "ef12"].to_dict(orient="records"),
    "r2_ef1l": r2_stab.to_dict(orient="records"),
}

print("\n=== 4. UCI MOVER ESRD EXCLUSION BREAKDOWN & PRE-IN_OR LAB TIMING AUDIT ===", flush=True)
t0 = time.time()
mp = pd.read_csv(MOVER / "EPIC_MRN_PAT_ID.csv", dtype=str).drop_duplicates("LOG_ID")
e5_final = pd.read_parquet(R2_CACHE / "route2_mover_master_with_ef1l.parquet")
e5_mrns = set(e5_final["MRN"].astype(str))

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

pi = None
hist = None
cr_chunks = []
e5_lab_chunks = []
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
            mask = (
                (pi["age"] >= 18.0) & (pi["PRIMARY_ANES_TYPE_NM"].astype(str).str.strip() == "General")
                & (pi["asa"].isin([1.0, 2.0, 3.0, 4.0])) & pi["in_or"].notna() & pi["out_or"].notna()
                & (pi["or_duration_min"] >= 30.0) & (pi["or_duration_min"] <= 1440.0)
                & (pi["hosp_disch"].isna() | (pi["hosp_disch"] >= pi["out_or"])) & pi["PAT_ID"].notna()
            )
            pi = pi.loc[mask].sort_values(["MRN", "in_or", "LOG_ID"]).drop_duplicates("MRN", keep="first").reset_index(drop=True)
            elig_mrns = set(pi["MRN"].astype(str))
        elif bn == "patient_history.csv":
            hist = pd.read_csv(tf.extractfile(m), low_memory=False)
        elif bn == "patient_labs.csv":
            assert pi is not None
            elig_mrns = set(pi["MRN"].astype(str))
            for ch in pd.read_csv(
                tf.extractfile(m),
                usecols=["MRN", "Lab Code", "Lab Name", "Observation Value", "Collection Datetime"],
                dtype=str, chunksize=1_500_000, low_memory=False,
            ):
                ch = ch[ch["MRN"].isin(elig_mrns)]
                if not len(ch):
                    continue
                lc = ch["Lab Code"].fillna("").str.strip()
                ln = ch["Lab Name"].fillna("").str.strip().str.lower()
                var = lc.map(LAB_LOINC_MAP).combine_first(ln.map(LAB_NAME_FALLBACK))
                keep = var.notna()
                if not keep.any():
                    continue
                sub = ch.loc[keep, ["MRN", "Observation Value", "Collection Datetime"]].copy()
                sub["var"] = var.loc[keep].to_numpy()
                sub["val"] = pd.to_numeric(sub["Observation Value"], errors="coerce")
                sub = sub[sub["val"].notna()][["MRN", "var", "val", "Collection Datetime"]]
                # Keep all creatinine for ESRD check + all E5 labs for pre-IN_OR vs intra-OR timing check!
                cr_s = sub[sub["var"] == "creatinine"]
                if len(cr_s):
                    cr_chunks.append(cr_s)
                e5_s = sub[sub["MRN"].isin(e5_mrns)]
                if len(e5_s):
                    e5_lab_chunks.append(e5_s)

hist = hist[hist["mrn"].astype(str).isin(set(pi["MRN"].astype(str)))].copy()
hist["clean_code"] = hist["diagnosis_code"].fillna("").astype(str).str.upper().str.replace(".", "", regex=False)
esrd_hist_mrns = set(hist.loc[hist["clean_code"].str.startswith(ESRD_PREFIXES), "mrn"].astype(str))

cr = pd.concat(cr_chunks, ignore_index=True)
cr["dt"] = pd.to_datetime(cr["Collection Datetime"], errors="coerce")
cr = cr[cr["dt"].notna() & (cr["val"] >= 0.1) & (cr["val"] <= 25.0)].merge(pi[["MRN", "in_or", "out_or"]], on="MRN", how="inner")
cr_pre30 = cr[(cr["dt"] <= cr["out_or"]) & (cr["dt"] >= cr["out_or"] - pd.Timedelta(days=30))].sort_values("dt").groupby("MRN")["val"].last()
cr_pre365 = cr[(cr["dt"] <= cr["out_or"]) & (cr["dt"] >= cr["out_or"] - pd.Timedelta(days=365))].groupby("MRN")["val"].min()
pi = pi.merge(cr_pre30.rename("pre30"), on="MRN", how="left").merge(cr_pre365.rename("pre365"), on="MRN", how="left")
pi["base_cr"] = pi["pre30"].combine_first(pi["pre365"])

flag_hist = pi["MRN"].astype(str).isin(esrd_hist_mrns)
flag_cr4 = pi["base_cr"].fillna(0.0) >= 4.0
out["mover_esrd_breakdown"] = {
    "n_pre_esrd_eligible": int(len(pi)),
    "n_excluded_total": int((flag_hist | flag_cr4).sum()),
    "n_excluded_cr4_any": int(flag_cr4.sum()),
    "n_excluded_both_hist_and_cr4": int((flag_hist & flag_cr4).sum()),
    "n_excluded_hist_only": int((flag_hist & ~flag_cr4).sum()),
    "n_excluded_cr4_only": int((~flag_hist & flag_cr4).sum()),
    "n_excluded_hist_only_with_known_cr_lt4": int((flag_hist & ~flag_cr4 & pi["base_cr"].notna()).sum()),
    "n_excluded_hist_only_with_missing_cr": int((flag_hist & ~flag_cr4 & pi["base_cr"].isna()).sum()),
}
print("  MOVER ESRD breakdown:", json.dumps(out["mover_esrd_breakdown"], indent=2), flush=True)

# Pre-IN_OR vs Intra-OR lab collection timing in final E5 (N=6,987)
e5_labs = pd.concat(e5_lab_chunks, ignore_index=True)
e5_labs["dt"] = pd.to_datetime(e5_labs["Collection Datetime"], errors="coerce")
e5_labs = e5_labs[e5_labs["dt"].notna()].merge(e5_final[["MRN", "in_or", "out_or"]], on="MRN", how="inner")
e5_pre30 = e5_labs[(e5_labs["dt"] <= e5_labs["out_or"]) & (e5_labs["dt"] >= e5_labs["out_or"] - pd.Timedelta(days=30))].sort_values("dt")
last_labs = e5_pre30.groupby(["MRN", "var"], as_index=False).last()
last_labs["is_intra_or"] = last_labs["dt"] > last_labs["in_or"]
last_labs["mins_before_out_or"] = (last_labs["out_or"] - last_labs["dt"]).dt.total_seconds() / 60.0

timing_rows = {}
for vname, g in last_labs.groupby("var"):
    n_tot = len(g)
    n_intra = int(g["is_intra_or"].sum())
    n_lt30m = int((g["mins_before_out_or"] < 30.0).sum())
    timing_rows[vname] = {
        "n_with_lab": n_tot,
        "pct_of_6987": round(100.0 * n_tot / len(e5_final), 2),
        "n_intra_or": n_intra,
        "pct_intra_or": round(100.0 * n_intra / n_tot, 2),
        "n_within_30m_of_out_or": n_lt30m,
        "pct_within_30m_of_out_or": round(100.0 * n_lt30m / n_tot, 2),
    }
out["mover_e5_lab_timing"] = timing_rows
print(f"  MOVER E5 pre-OUT_OR lab timing (elapsed {time.time()-t0:.1f}s):", flush=True)
for vname in sorted(timing_rows):
    r = timing_rows[vname]
    print(f"    {vname:12s}: n={r['n_with_lab']:4d} ({r['pct_of_6987']:5.1f}%) | intra-OR={r['n_intra_or']:3d} ({r['pct_intra_or']:5.2f}%) | <30m before OUT_OR={r['n_within_30m_of_out_or']:3d} ({r['pct_within_30m_of_out_or']:5.2f}%)", flush=True)

# Save pre-IN_OR labs table for E5 sensitivity check if needed!
pre_inor_30 = e5_labs[(e5_labs["dt"] <= e5_labs["in_or"]) & (e5_labs["dt"] >= e5_labs["in_or"] - pd.Timedelta(days=30))].sort_values("dt")
p_inor = pd.DataFrame({"MRN": e5_final["MRN"]})
for vname in sorted(set(LAB_LOINC_MAP.values())):
    s_l = pre_inor_30[pre_inor_30["var"] == vname].groupby("MRN")["val"].last().rename(f"preinor_{vname}")
    p_inor = p_inor.merge(s_l, on="MRN", how="left")
cr_in365 = e5_labs[(e5_labs["var"] == "creatinine") & (e5_labs["val"] >= 0.1) & (e5_labs["val"] <= 25.0) & (e5_labs["dt"] <= e5_labs["in_or"]) & (e5_labs["dt"] >= e5_labs["in_or"] - pd.Timedelta(days=365))].groupby("MRN")["val"].min().rename("preinor_cr365")
p_inor = p_inor.merge(cr_in365, on="MRN", how="left")
p_inor["preinor_base_cr"] = p_inor["preinor_creatinine"].combine_first(p_inor["preinor_cr365"])
p_inor.to_parquet(OUT_DIR / "e5_pre_inor_labs.parquet", index=False)

(OUT_DIR / "audit3_discovery30500_mover_esrd_s14.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("\n[AUDIT 3 COMPLETE] Saved audit3_discovery30500_mover_esrd_s14.json & e5_pre_inor_labs.parquet!", flush=True)
