#!/usr/bin/env python3
"""Forensic Audit 1: Quantify exact impact of EVERY P0 data/code defect flagged in the V13 review."""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path(r".\Study43_External_Confirmatory_V13\04_V14_FORENSIC_REAUDIT")
OUT_DIR.mkdir(parents=True, exist_ok=True)

R1_PARQ = Path(r".\Study43_External_Confirmatory_V13\01_ROUTE1_MIMIC_NONCVICU\cache\route1_noncvicu_master.parquet")
E5_PARQ = Path(r".\Study43_External_Confirmatory_V13\02_ROUTE2_UCI_MOVER_PROBE\cache\route2_mover_master_with_ef1l.parquet")

print("=== CHECK A: MIMIC-IV ICD-9 30500 (Alcohol Abuse) IN SMOKING ===")
r1 = pd.read_parquet(R1_PARQ)
disc_cands = list(Path(r".\Study43_Local_Recompute_Data_Addon").rglob("*mimic*master*.parquet"))
disc_p = disc_cands[0] if disc_cands else None
print("Discovery MIMIC parquet:", disc_p)
disc = pd.read_parquet(disc_p) if disc_p else None
if disc is not None:
    print("  Discovery shape:", disc.shape, "| smoking col present:", "smoking" in disc.columns)
    if "smoking" in disc.columns:
        print("  Discovery current smoking==1:", int(disc["smoking"].sum()))

diag_cands = list(Path(r"E:\01_Clinical_ICU_Perioperative").rglob("diagnoses_icd.csv.gz"))
print("MIMIC diagnoses_icd:", diag_cands[:2])
diag = pd.read_csv(diag_cands[0], usecols=["subject_id", "hadm_id", "icd_code"])
adm = pd.read_csv(diag_cands[0].parent / "admissions.csv.gz", usecols=["subject_id", "hadm_id", "admittime"])
all_sids = set(r1["subject_id"].unique())
if disc is not None:
    all_sids |= set(disc["subject_id"].unique())
diag = diag[diag["subject_id"].isin(all_sids)].copy()
diag["icd_clean"] = diag["icd_code"].astype(str).str.strip().str.upper()
adm = adm[adm["subject_id"].isin(all_sids)].copy()
diag = diag.merge(adm, on=["subject_id", "hadm_id"], how="left")
diag["admittime"] = pd.to_datetime(diag["admittime"])

smoking_audit = {}
for name, df_c in [("External_E1_E4", r1), ("Discovery_CVICU", disc)]:
    if df_c is None:
        continue
    tcol = "admittime" if "admittime" in df_c.columns else "intime"
    tmap = df_c[["subject_id", tcol]].copy()
    tmap["idx_t"] = pd.to_datetime(tmap[tcol])
    m = diag.merge(tmap[["subject_id", "idx_t"]], on="subject_id", how="inner")
    prior = m[m["admittime"] < m["idx_t"]]
    old_pref = ("3051", "30500", "V1582", "F17", "Z87891", "Z720")
    new_pref = ("3051", "V1582", "F17", "Z87891", "Z720")
    s_old = set(prior.loc[prior["icd_clean"].str.startswith(old_pref), "subject_id"].unique())
    s_new = set(prior.loc[prior["icd_clean"].str.startswith(new_pref), "subject_id"].unique())
    only_30500 = s_old - s_new
    smoking_audit[name] = {
        "n_total": int(len(df_c)),
        "old_smoking_n": len(s_old),
        "clean_smoking_n": len(s_new),
        "only_from_30500_n": len(only_30500),
        "only_from_30500_pct": round(100.0 * len(only_30500) / len(df_c), 3),
    }
    print(f"  {name}: N={len(df_c)} | old_smoking={len(s_old)} | clean_smoking={len(s_new)} | ONLY_from_30500={len(only_30500)} ({100*len(only_30500)/len(df_c):.3f}%)")
    if name == "External_E1_E4":
        for cid, sub in df_c.groupby("cohort_id"):
            hit_c = len(set(sub["subject_id"]) & only_30500)
            print(f"    {cid}: ONLY_from_30500 = {hit_c}/{len(sub)}")

print("\n=== CHECK B1: E1-E4 TRUE PAIRED 7d SCr (BASELINE & POST-T0) ===")
e14_paired = {}
for cid, sub in r1.groupby("cohort_id"):
    has_b = sub["pre_t0_base_cr"].notna()
    has_p = sub["has_post_t0_cr_7d"].astype(bool)
    e14_paired[cid] = {
        "n": int(len(sub)),
        "base_present_pct": round(100.0 * float(has_b.mean()), 2),
        "post7d_only_pct": round(100.0 * float(has_p.mean()), 2),
        "true_paired_pct": round(100.0 * float((has_b & has_p).mean()), 2),
    }
    print(f"  {cid}: base={100*has_b.mean():.2f}% | post7d={100*has_p.mean():.2f}% | TRUE_paired={100*(has_b & has_p).mean():.2f}%")

print("\n=== CHECK B2: UCI MOVER E5 BASELINE x POST-OP 7d SCr 2x2 ===")
e5 = pd.read_parquet(E5_PARQ)
has_b5 = e5["pre_t0_base_cr"].notna()
has_p5 = e5["has_post_op_cr_7d"].astype(bool)
e5_2x2 = []
for b_val in (True, False):
    for p_val in (True, False):
        m = (has_b5 == b_val) & (has_p5 == p_val)
        sub = e5[m]
        row = {
            "baseline_scr_present": b_val,
            "post7d_scr_present": p_val,
            "n_patients": int(len(sub)),
            "pct_patients": round(100.0 * len(sub) / len(e5), 2),
            "primary_events": int(sub["primary_outcome"].sum()),
            "aki_s13": int(sub["post_op_aki_s13"].sum()),
            "in_hosp_death": int(sub["in_hosp_death"].sum()),
            "severe_outcome": int(sub["severe_outcome"].sum()),
        }
        e5_2x2.append(row)
        print(f"  BaseCr={str(b_val):5s} | Post7dCr={str(p_val):5s}: n={row['n_patients']:4d} ({row['pct_patients']:5.2f}%) | prim={row['primary_events']:3d} | aki={row['aki_s13']:3d} | death={row['in_hosp_death']:2d} | severe={row['severe_outcome']:2d}")

# Check exact locked test split (seed=42) 2x2 breakdown!
from sklearn.model_selection import StratifiedShuffleSplit
strat2 = e5["asa"].fillna(3).astype(int).astype(str) + "_" + e5["primary_outcome"].astype(str)
if (strat2.value_counts() < 5).any():
    strat2 = e5["primary_outcome"].astype(str)
_, te_i = next(StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(np.zeros(len(e5)), strat2))
e5_te = e5.iloc[te_i]
print("  [Locked Test n=1,398 2x2]:")
for b_val in (True, False):
    for p_val in (True, False):
        sub = e5_te[(e5_te["pre_t0_base_cr"].notna() == b_val) & (e5_te["has_post_op_cr_7d"].astype(bool) == p_val)]
        print(f"    BaseCr={str(b_val):5s} | Post7dCr={str(p_val):5s}: n={len(sub):4d} | prim={int(sub['primary_outcome'].sum()):2d} | aki={int(sub['post_op_aki_s13'].sum()):2d} | death={int(sub['in_hosp_death'].sum()):2d}")

# Check MOVER EPIC_EMR tables for ANY dated diagnosis columns & ESRD exclusion breakdown
mover_emr = Path(r"E:\01_Clinical_ICU_Perioperative\MOVER\EPIC_EMR.tar.gz")
if not mover_emr.exists():
    mover_cands = list(Path(r"E:\01_Clinical_ICU_Perioperative").rglob("EPIC_EMR*.tar*"))
    mover_emr = mover_cands[0] if mover_cands else None
print("\n=== CHECK B3: UCI MOVER EPIC_EMR TABLES & COLUMNS ===")
print("MOVER EMR tar:", mover_emr)
if mover_emr and mover_emr.exists():
    with tarfile.open(mover_emr, "r:gz") as tf:
        for mem in tf.getmembers():
            if mem.isfile() and mem.name.endswith(".csv"):
                f = tf.extractfile(mem)
                hdr = f.readline().decode("utf-8", errors="ignore").strip()
                print(f"  {mem.name} ({mem.size/1e6:.1f} MB): {hdr}")

res = {
    "smoking_30500_audit": smoking_audit,
    "e1_e4_true_paired_7d_scr": e14_paired,
    "e5_mover_baseline_x_post7d_2x2": e5_2x2,
}
(OUT_DIR / "audit1_p0_data_defects.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("\nSaved audit1_p0_data_defects.json")
