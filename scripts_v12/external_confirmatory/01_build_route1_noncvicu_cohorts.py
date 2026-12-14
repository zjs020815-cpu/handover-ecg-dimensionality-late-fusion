#!/usr/bin/env python3
"""
01_build_route1_noncvicu_cohorts.py

Builds four completely untouched, zero-patient-overlap MIMIC-IV v3.1 + MIMIC-IV-ECG v1.0
independent clinical ICU validation cohorts (E1 Non-Cardiac Surgical ICU, E2 MICU/SICU,
E3 MICU, E4 CCU) strictly following FROZEN_EXTERNAL_PROTOCOL.json and identical
Study43 feature-engineering, storetime <= T0 gating, and post-T0 MAKE-30 outcome logic.

Strictly READ-ONLY on E:\; writes exclusively to ./Study43_External_Confirmatory.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(r"./Study43_External_Confirmatory")
PROTO_PATH = ROOT / "00_FROZEN_PROTOCOL" / "FROZEN_EXTERNAL_PROTOCOL.json"
OUT_DIR = ROOT / "01_ROUTE1_MIMIC_NONCVICU" / "cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MIMIC_DIR = Path(r"E:\01_Clinical_ICU_Perioperative\03_MIMIC_IV_v3.1")
ECG_META = Path(r"E:\01_Clinical_ICU_Perioperative\04_MIMIC_IV_ECG_v1.0\metadata\record_list.csv")
ECG_ZIP = Path(r"E:\01_Clinical_ICU_Perioperative\04_MIMIC_IV_ECG_v1.0\mimic-iv-ecg-1.0.zip")
ZIP_PREFIX = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0/"
PRIOR_STUDY_PARQUET = Path(r"./workspace\Study43_Local_Recompute_Data_Addon\mimic\mimic_handover_clean_master.parquet")

COMORB_PATTERNS = {
    "htn":            {"icd9": ("401", "402", "403", "404", "405"), "icd10": ("I10", "I11", "I12", "I13", "I15")},
    "dm":             {"icd9": ("250",), "icd10": ("E10", "E11", "E13")},
    "ckd":            {"icd9": ("585",), "icd10": ("N18",)},
    "copd":           {"icd9": ("490", "491", "492", "494", "496"), "icd10": ("J40", "J41", "J42", "J43", "J44")},
    "pad":            {"icd9": ("440", "443", "444", "445"), "icd10": ("I70", "I73", "I74")},
    "prior_mi":       {"icd9": ("412",), "icd10": ("I21", "I22", "I252")},
    "prior_cabg_pci": {"icd9": ("V4581", "V4582"), "icd10": ("Z951", "Z955")},
    "chf":            {"icd9": ("428",), "icd10": ("I50",)},
    "dyslipidemia":   {"icd9": ("272",), "icd10": ("E78",)},
    "smoking":        {"icd9": ("3051", "V1582", "30500"), "icd10": ("F17", "Z720")},
    "prior_af":       {"icd9": ("42731", "42732"), "icd10": ("I48",)},
}

VITAL_ITEMS = {
    "hr": [220045],
    "sbp": [220050, 220179],
    "dbp": [220051, 220180],
    "map": [220052, 220181, 225312],
    "spo2": [220277],
    "rr": [220210, 224690],
    "tempc": [223762],
    "tempf": [223761],
}

LAB_ITEMS = {
    "lactate": 50813,
    "hemoglobin": 51222,
    "wbc": 51301,
    "platelets": 51265,
    "bun": 51006,
    "creatinine": 50912,
    "glucose": 50931,
    "ph": 50820,
    "bicarb": 50882,
    "potassium": 50971,
    "sodium": 50983,
}

RRT_THERAPEUTIC_ITEMIDS = {225441, 225802, 225803, 225805, 225809, 225955}


def compute_twa_lt_threshold(times_hr: np.ndarray, vals: np.ndarray, window_hr: float = 24.0, thresh: float = 65.0) -> tuple[float, float]:
    if len(vals) == 0:
        return np.nan, np.nan
    order = np.argsort(times_hr, kind="mergesort")
    t = np.clip(times_hr[order], 0.0, window_hr)
    v = vals[order]
    deficit = np.maximum(0.0, thresh - v)
    below = (v < thresh).astype(float)
    if len(t) == 1:
        return float(deficit[0]), float(below[0] * window_hr)
    dt = np.diff(t)
    dt_capped = np.minimum(dt, 2.0)
    total_obs_hr = float(np.sum(dt_capped))
    if total_obs_hr <= 1e-6:
        return float(np.mean(deficit)), 0.0
    area_def = float(np.sum(0.5 * (deficit[:-1] + deficit[1:]) * dt_capped))
    hrs_below = float(np.sum(0.5 * (below[:-1] + below[1:]) * dt_capped))
    return area_def / total_obs_hr, hrs_below


def main() -> None:
    t0_wall = time.time()
    proto = json.loads(PROTO_PATH.read_text(encoding="utf-8"))
    proto_sha = hashlib.sha256(PROTO_PATH.read_bytes()).hexdigest()
    service_map: dict[str, str] = {}
    for cname, units in proto["route1_cohorts"]["mutually_exclusive_clinical_services"].items():
        for u in units:
            service_map[u] = cname

    print(f"[1/6] Loading locked prior-study subjects & screening zero-overlap non-CVICU stays (protocol {proto_sha[:12]})...", flush=True)
    prior_sids = set(pd.read_parquet(PRIOR_STUDY_PARQUET, columns=["subject_id"])["subject_id"].astype("int64").unique())
    print(f"  Prior Study43 CVICU subjects strictly excluded: {len(prior_sids):,}", flush=True)

    icu = pd.read_csv(
        MIMIC_DIR / "icu/icustays.csv.gz",
        usecols=["subject_id", "hadm_id", "stay_id", "first_careunit", "intime", "outtime", "los"],
        dtype={"subject_id": "int64", "hadm_id": "int64", "stay_id": "int64", "first_careunit": "string", "los": "float64"},
        parse_dates=["intime", "outtime"],
    )
    icu = icu[icu["first_careunit"].isin(service_map.keys())].copy()
    icu = icu[(icu["los"] >= 1.0) & (~icu["subject_id"].isin(prior_sids))].copy()
    icu["cohort_id"] = icu["first_careunit"].map(service_map)
    icu["t0"] = icu["intime"] + pd.Timedelta(hours=24)

    adm = pd.read_csv(
        MIMIC_DIR / "hosp/admissions.csv.gz",
        usecols=["subject_id", "hadm_id", "admittime", "dischtime", "deathtime", "race"],
        dtype={"subject_id": "int64", "hadm_id": "int64", "race": "string"},
        parse_dates=["admittime", "dischtime", "deathtime"],
    )
    pat = pd.read_csv(
        MIMIC_DIR / "hosp/patients.csv.gz",
        usecols=["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group", "dod"],
        dtype={"subject_id": "int64", "gender": "string", "anchor_age": "float64", "anchor_year": "int64", "anchor_year_group": "string"},
        parse_dates=["dod"],
    )
    base = icu.merge(adm, on=["subject_id", "hadm_id"], how="inner")
    base = base.merge(pat, on="subject_id", how="inner")
    base["age_at_admit"] = base["anchor_age"] + (base["admittime"].dt.year - base["anchor_year"])
    # Adult (>=18), alive & not discharged at T0
    base = base[base["age_at_admit"] >= 18.0].copy()
    base = base[base["dischtime"].isna() | (base["dischtime"] >= base["t0"])].copy()
    base = base[base["deathtime"].isna() | (base["deathtime"] > base["t0"])].copy()
    base = base[base["outtime"].isna() | (base["outtime"] >= base["t0"])].copy()

    # Link in-ICU [intime, T0] 12-lead diagnostic ECGs; choose nearest to T0 (smallest lead time >= 0)
    ecgs = pd.read_csv(
        ECG_META,
        usecols=["subject_id", "study_id", "ecg_time", "path"],
        dtype={"subject_id": "int64", "study_id": "int64", "path": "string"},
        parse_dates=["ecg_time"],
    )
    ecgs = ecgs[ecgs["subject_id"].isin(set(base["subject_id"]))].copy()
    # Verify exact .hea/.dat presence in ZIP before locking ECG selection
    with zipfile.ZipFile(ECG_ZIP, "r") as zf:
        znames = set(zf.namelist())
    has_wfdb = [
        (ZIP_PREFIX + p + ".hea") in znames and (ZIP_PREFIX + p + ".dat") in znames
        for p in ecgs["path"].astype(str)
    ]
    ecgs = ecgs[has_wfdb].copy()
    del znames
    gc.collect()

    m_ecg = base[["stay_id", "subject_id", "intime", "t0"]].merge(ecgs, on="subject_id", how="inner")
    m_ecg = m_ecg[(m_ecg["ecg_time"] >= m_ecg["intime"]) & (m_ecg["ecg_time"] <= m_ecg["t0"])].copy()
    m_ecg["ecg_lead_time_hr"] = (m_ecg["t0"] - m_ecg["ecg_time"]).dt.total_seconds() / 3600.0
    # Nearest to T0 (minimum lead time), deterministic tie-break by study_id
    m_ecg = m_ecg.sort_values(["stay_id", "ecg_lead_time_hr", "study_id"]).drop_duplicates("stay_id", keep="first")

    base = base.merge(m_ecg[["stay_id", "study_id", "ecg_time", "path", "ecg_lead_time_hr"]], on="stay_id", how="inner")
    # Earliest eligible ICU stay per unique biological patient -> 1 row per patient
    base = base.sort_values(["subject_id", "intime", "stay_id"]).drop_duplicates("subject_id", keep="first").reset_index(drop=True)
    assert len(set(base["subject_id"]) & prior_sids) == 0, "FATAL: patient overlap with Study43!"
    print(f"  Candidate zero-overlap patients with in-ICU [0,24h] WFDB ECG: {len(base):,}", flush=True)
    print(base["cohort_id"].value_counts().to_string(), flush=True)

    # Demographics
    base["sex_male"] = (base["gender"] == "M").astype(int)
    base["race_white"] = base["race"].fillna("").str.contains("WHITE", case=False).astype(int)
    base["race_black"] = base["race"].fillna("").str.contains("BLACK|AFRICAN", case=False).astype(int)
    base["race_asian"] = base["race"].fillna("").str.contains("ASIAN", case=False).astype(int)
    base["race_hispanic"] = base["race"].fillna("").str.contains("HISP|LATINO", case=False).astype(int)

    # [2/6] Strictly prior-admission comorbidities (dot-stripped)
    print("[2/6] Extracting strictly prior-admission ICD comorbidities...", flush=True)
    subs = set(base["subject_id"])
    dx = pd.read_csv(
        MIMIC_DIR / "hosp/diagnoses_icd.csv.gz",
        dtype={"subject_id": "int64", "hadm_id": "int64", "icd_code": "string", "icd_version": "int8"},
    )
    dx = dx[dx["subject_id"].isin(subs)].copy()
    adm_sub = adm[adm["subject_id"].isin(subs)][["subject_id", "hadm_id", "admittime"]].rename(columns={"admittime": "dx_admit"})
    adm_chk = adm_sub.merge(
        base[["subject_id", "hadm_id", "admittime"]].rename(columns={"hadm_id": "index_hadm", "admittime": "index_admit"}),
        on="subject_id",
        how="inner",
    )
    prior_adm_set = set(adm_chk.loc[adm_chk["dx_admit"] < adm_chk["index_admit"], "index_hadm"])
    base["has_prior_adm"] = base["hadm_id"].isin(prior_adm_set).astype(int)
    dx = dx.merge(adm_sub, on=["subject_id", "hadm_id"], how="left")
    dx_prior = dx.merge(
        base[["subject_id", "hadm_id", "admittime"]].rename(columns={"hadm_id": "index_hadm", "admittime": "index_admit"}),
        on="subject_id",
        how="inner",
    )
    dx_prior = dx_prior[dx_prior["dx_admit"] < dx_prior["index_admit"]].copy()
    dx_prior["clean_code"] = dx_prior["icd_code"].fillna("").str.upper().str.replace(".", "", regex=False)
    for cname, pat_d in COMORB_PATTERNS.items():
        m9 = (dx_prior["icd_version"] == 9) & dx_prior["clean_code"].str.startswith(pat_d["icd9"])
        m10 = (dx_prior["icd_version"] == 10) & dx_prior["clean_code"].str.startswith(pat_d["icd10"])
        dx_prior[cname] = (m9 | m10).astype(int)
    comb = dx_prior.groupby("index_hadm", as_index=False)[list(COMORB_PATTERNS.keys())].max().rename(columns={"index_hadm": "hadm_id"})
    base = base.merge(comb, on="hadm_id", how="left")
    for cname in COMORB_PATTERNS:
        base[cname] = base[cname].fillna(0).astype(int)
    prior_dial_dx = set(
        int(x) for x in dx_prior[dx_prior["clean_code"].str.startswith(("V4511", "Z992", "5856", "N186"))]["index_hadm"].unique()
    )
    del dx, dx_prior, adm_sub, adm_chk, adm, pat
    gc.collect()

    # [3/6] Bedside vitals with strict storetime <= T0
    print("[3/6] Streaming 24h bedside vitals (charttime <= T0 AND storetime <= T0)...", flush=True)
    stays = set(base["stay_id"])
    vital_ids = set().union(*VITAL_ITEMS.values())
    v_chunks = []
    for ch in pd.read_csv(
        MIMIC_DIR / "icu/chartevents.csv.gz",
        usecols=["stay_id", "charttime", "storetime", "itemid", "valuenum"],
        dtype={"stay_id": "Int64", "itemid": "int32", "valuenum": "float32"},
        chunksize=4_000_000,
    ):
        ch = ch[ch["stay_id"].isin(stays) & ch["itemid"].isin(vital_ids) & ch["valuenum"].notna()]
        if len(ch):
            v_chunks.append(ch)
    v = pd.concat(v_chunks, ignore_index=True)
    del v_chunks
    gc.collect()
    v["stay_id"] = v["stay_id"].astype("int64")
    v["charttime"] = pd.to_datetime(v["charttime"])
    v["storetime"] = pd.to_datetime(v["storetime"])
    v = v.merge(base[["stay_id", "intime", "t0"]], on="stay_id", how="inner")
    v_ok = (v["charttime"] >= v["intime"]) & (v["charttime"] <= v["t0"]) & v["storetime"].notna() & (v["storetime"] <= v["t0"])
    v = v[v_ok].copy()
    is_f = v["itemid"] == 223761
    v.loc[is_f, "valuenum"] = (v.loc[is_f, "valuenum"] - 32.0) * (5.0 / 9.0)
    bounds = {
        "hr": (20, 250), "sbp": (30, 300), "dbp": (15, 200), "map": (20, 220),
        "spo2": (40, 100), "rr": (4, 60), "temp": (30.0, 43.0),
    }
    item_to_var = {i: ("temp" if k in ("tempc", "tempf") else k) for k, ids in VITAL_ITEMS.items() for i in ids}
    v["var"] = v["itemid"].map(item_to_var)
    valid_mask = pd.Series(False, index=v.index)
    for k_norm, (lo, hi) in bounds.items():
        valid_mask |= (v["var"] == k_norm) & v["valuenum"].between(lo, hi)
    v = v[valid_mask].copy()
    v["rel_hr"] = (v["charttime"] - v["intime"]).dt.total_seconds() / 3600.0

    vit_frames = []
    for k_norm in ["hr", "sbp", "dbp", "map", "spo2", "rr", "temp"]:
        sub = v[v["var"] == k_norm]
        grp = sub.groupby("stay_id")["valuenum"]
        vit_frames.append(pd.DataFrame({
            f"{k_norm}_min": grp.min(),
            f"{k_norm}_max": grp.max(),
            f"{k_norm}_mean": grp.mean(),
            f"{k_norm}_std": grp.std(),
            f"{k_norm}_n": grp.count(),
        }))
    vit_agg = pd.concat(vit_frames, axis=1).reset_index()

    v_end6 = v[v["rel_hr"] >= 18.0]
    end_hr = v_end6[v_end6["var"] == "hr"].groupby("stay_id")["valuenum"].mean().rename("end6h_hr_mean")
    end_map = v_end6[v_end6["var"] == "map"].groupby("stay_id")["valuenum"].mean().rename("end6h_map_mean")
    end_sbp = v_end6[v_end6["var"] == "sbp"].groupby("stay_id")["valuenum"].mean().rename("end6h_sbp_mean")
    end_dbp = v_end6[v_end6["var"] == "dbp"].groupby("stay_id")["valuenum"].mean().rename("end6h_dbp_mean")

    twa_rows = []
    for sid, g in v[v["var"] == "map"].groupby("stay_id"):
        twa65, hrs65 = compute_twa_lt_threshold(g["rel_hr"].to_numpy(), g["valuenum"].to_numpy(), 24.0, 65.0)
        twa_rows.append((sid, twa65, hrs65))
    twa_df = pd.DataFrame(twa_rows, columns=["stay_id", "twa_map_lt65", "hours_map_lt65"])
    del v, v_end6
    gc.collect()

    base = base.merge(vit_agg, on="stay_id", how="left")
    for s_end in (end_hr, end_map, end_sbp, end_dbp):
        base = base.merge(s_end, on="stay_id", how="left")
    base = base.merge(twa_df, on="stay_id", how="left")
    base["end6h_shock_index"] = base["end6h_hr_mean"] / base["end6h_sbp_mean"].replace(0, np.nan)
    base["end6h_pulse_pressure"] = base["end6h_sbp_mean"] - base["end6h_dbp_mean"]

    vital_total_n = base[["hr_n", "map_n", "sbp_n", "spo2_n"]].fillna(0).sum(axis=1)
    n_ghost = int((vital_total_n == 0).sum())
    base = base[vital_total_n > 0].reset_index(drop=True)
    print(f"  After bedside vitality gate (excluded {n_ghost} ghost stays): {len(base):,}", flush=True)

    # [4/6] Streaming labs (storetime <= T0) & textbook KDIGO 2012 SCr staging
    print("[4/6] Streaming labs (storetime <= T0 features & post-T0 KDIGO AKI)...", flush=True)
    hadms = set(base["hadm_id"])
    subs_clean = set(base["subject_id"])
    lab_ids = set(LAB_ITEMS.values())
    l_chunks = []
    for ch in pd.read_csv(
        MIMIC_DIR / "hosp/labevents.csv.gz",
        usecols=["subject_id", "hadm_id", "itemid", "charttime", "storetime", "valuenum"],
        dtype={"subject_id": "int64", "hadm_id": "Int64", "itemid": "int32", "valuenum": "float64"},
        chunksize=4_000_000,
    ):
        ch = ch[ch["subject_id"].isin(subs_clean) & ch["itemid"].isin(lab_ids) & ch["valuenum"].notna()]
        if len(ch):
            l_chunks.append(ch)
    L_all = pd.concat(l_chunks, ignore_index=True)
    del l_chunks
    gc.collect()
    L_all["charttime"] = pd.to_datetime(L_all["charttime"])
    L_all["storetime"] = pd.to_datetime(L_all["storetime"])

    L_adm = L_all[L_all["hadm_id"].isin(hadms)].copy()
    L_adm["hadm_id"] = L_adm["hadm_id"].astype("int64")
    L_adm = L_adm.merge(base[["hadm_id", "intime", "t0"]], on="hadm_id", how="inner")
    L_feat = L_adm[
        (L_adm["charttime"] >= L_adm["intime"])
        & (L_adm["charttime"] <= L_adm["t0"])
        & L_adm["storetime"].notna()
        & (L_adm["storetime"] <= L_adm["t0"])
    ].copy()

    lab_frames = []
    for lname, lid in LAB_ITEMS.items():
        sub = L_feat[L_feat["itemid"] == lid]
        grp = sub.groupby("hadm_id")["valuenum"]
        df_l = pd.DataFrame({
            f"{lname}_min": grp.min(),
            f"{lname}_max": grp.max(),
            f"{lname}_mean": grp.mean(),
        })
        if lname in ("lactate", "creatinine"):
            last_v = sub.sort_values("charttime").groupby("hadm_id")["valuenum"].last().rename(f"{lname}_last")
            df_l = df_l.join(last_v, how="left")
        lab_frames.append(df_l)
    lab_agg = pd.concat(lab_frames, axis=1).reset_index()
    base = base.merge(lab_agg, on="hadm_id", how="left")
    del L_adm, L_feat
    gc.collect()

    cr_all = L_all[L_all["itemid"] == 50912].merge(
        base[["subject_id", "hadm_id", "intime", "t0"]],
        on="subject_id",
        how="inner",
        suffixes=("_lab", ""),
    )
    del L_all
    gc.collect()

    pre_icu = cr_all[
        (cr_all["charttime"] >= cr_all["intime"] - pd.Timedelta(days=365))
        & (cr_all["charttime"] < cr_all["intime"])
        & cr_all["storetime"].notna()
        & (cr_all["storetime"] <= cr_all["t0"])
    ]
    b_30d = pre_icu[pre_icu["charttime"] >= pre_icu["intime"] - pd.Timedelta(days=30)].sort_values("charttime").groupby("hadm_id")["valuenum"].last()
    b_365 = pre_icu.groupby("hadm_id")["valuenum"].min()
    early_6h = cr_all[
        (cr_all["charttime"] >= cr_all["intime"])
        & (cr_all["charttime"] <= cr_all["intime"] + pd.Timedelta(hours=6))
        & cr_all["storetime"].notna()
        & (cr_all["storetime"] <= cr_all["t0"])
    ].sort_values("charttime").groupby("hadm_id")["valuenum"].first()
    b_cr = b_30d.combine_first(b_365).combine_first(early_6h).rename("pre_t0_base_cr")

    in_24h_cr = cr_all[
        (cr_all["charttime"] >= cr_all["intime"])
        & (cr_all["charttime"] <= cr_all["t0"])
        & cr_all["storetime"].notna()
        & (cr_all["storetime"] <= cr_all["t0"])
    ].groupby("hadm_id")["valuenum"].max().rename("t0_peak_cr")
    post_7d_cr = cr_all[
        (cr_all["charttime"] > cr_all["t0"])
        & (cr_all["charttime"] <= cr_all["t0"] + pd.Timedelta(days=7))
    ].groupby("hadm_id")["valuenum"].max().rename("post_t0_7d_peak_cr")

    base = base.merge(b_cr, on="hadm_id", how="left")
    base = base.merge(in_24h_cr, on="hadm_id", how="left")
    base = base.merge(post_7d_cr, on="hadm_id", how="left")
    base["has_post_t0_cr_7d"] = base["post_t0_7d_peak_cr"].notna().astype(int)

    # Exact KDIGO 2012 §2.1.1 measurement-level staging
    base_cr_map = base.set_index("hadm_id")["pre_t0_base_cr"].to_dict()
    cr_pre_roll = cr_all[
        (cr_all["charttime"] >= cr_all["intime"] - pd.Timedelta(hours=48))
        & (cr_all["charttime"] <= cr_all["t0"])
        & cr_all["storetime"].notna()
        & (cr_all["storetime"] <= cr_all["t0"])
    ][["hadm_id", "charttime", "intime", "valuenum"]].sort_values(["hadm_id", "charttime"])
    pre_s1, pre_s23 = set(), set()
    for hid, grp in cr_pre_roll.groupby("hadm_id", sort=False):
        hid_i = int(hid)
        bcr = base_cr_map.get(hid_i, np.nan)
        has_bcr = pd.notna(bcr) and float(bcr) > 0.0
        bcr_f = float(bcr) if has_bcr else np.nan
        ts = grp["charttime"].to_numpy(dtype="datetime64[s]").astype(np.int64)
        vs = grp["valuenum"].to_numpy(dtype=np.float64)
        in_s = int(grp["intime"].iloc[0].to_datetime64().astype("datetime64[s]").astype(np.int64))
        s1_any = s23_any = False
        for i in range(len(ts)):
            if ts[i] < in_s:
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
            meas_s1 = roll03 or ratio15
            meas_s23 = ratio20 or ((vs[i] >= 4.0) and meas_s1)
            s1_any = s1_any or meas_s1
            s23_any = s23_any or meas_s23
        if s1_any:
            pre_s1.add(hid_i)
        if s23_any:
            pre_s23.add(hid_i)
    base["already_aki_stage1_at_t0"] = base["hadm_id"].isin(pre_s1).astype(int)
    base["already_aki_stage2_at_t0"] = base["hadm_id"].isin(pre_s23).astype(int)

    cr_roll = cr_all[
        (cr_all["charttime"] >= cr_all["t0"] - pd.Timedelta(hours=48))
        & (cr_all["charttime"] <= cr_all["t0"] + pd.Timedelta(days=7))
    ][["hadm_id", "charttime", "t0", "valuenum"]].sort_values(["hadm_id", "charttime"])
    post_s1, post_s23 = set(), set()
    for hid, grp in cr_roll.groupby("hadm_id", sort=False):
        hid_i = int(hid)
        bcr = base_cr_map.get(hid_i, np.nan)
        has_bcr = pd.notna(bcr) and float(bcr) > 0.0
        bcr_f = float(bcr) if has_bcr else np.nan
        ts = grp["charttime"].to_numpy(dtype="datetime64[s]").astype(np.int64)
        vs = grp["valuenum"].to_numpy(dtype=np.float64)
        t0_s = int(grp["t0"].iloc[0].to_datetime64().astype("datetime64[s]").astype(np.int64))
        s1_any = s23_any = False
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
            meas_s1 = roll03 or ratio15
            meas_s23 = ratio20 or ((vs[i] >= 4.0) and meas_s1)
            s1_any = s1_any or meas_s1
            s23_any = s23_any or meas_s23
        if s1_any:
            post_s1.add(hid_i)
        if s23_any:
            post_s23.add(hid_i)
    base["post_t0_incident_aki"] = (base["hadm_id"].isin(post_s1) & (base["already_aki_stage1_at_t0"] == 0)).astype(int)
    base["post_t0_new_stage2_3_aki"] = (base["hadm_id"].isin(post_s23) & (base["already_aki_stage2_at_t0"] == 0)).astype(int)
    del cr_all, cr_pre_roll, cr_roll
    gc.collect()

    # [5/6] Pre-T0 RRT/ESRD exclusion & Post-T0 MAKE-30
    print("[5/6] Applying pre-T0 RRT/ESRD exclusion and post-T0 MAKE-30 outcomes...", flush=True)
    pe = pd.read_csv(
        MIMIC_DIR / "icu/procedureevents.csv.gz",
        usecols=["subject_id", "hadm_id", "itemid", "starttime", "statusdescription"],
        dtype={"subject_id": "int64", "hadm_id": "Int64", "itemid": "int32", "statusdescription": "string"},
    )
    pe = pe[pe["itemid"].isin(RRT_THERAPEUTIC_ITEMIDS) & pe["subject_id"].isin(subs_clean)].copy()
    pe = pe[~pe["statusdescription"].fillna("").str.contains("cancel|rewritten", case=False)]
    pe["starttime"] = pd.to_datetime(pe["starttime"])
    pe_m = pe[["subject_id", "starttime"]].merge(base[["subject_id", "hadm_id", "t0"]], on="subject_id", how="inner")
    pre_rrt_hadms = set(pe_m.loc[pe_m["starttime"] <= pe_m["t0"], "hadm_id"]) | prior_dial_dx
    post_rrt_hadms = set(
        pe_m.loc[(pe_m["starttime"] > pe_m["t0"]) & (pe_m["starttime"] <= pe_m["t0"] + pd.Timedelta(days=30)), "hadm_id"]
    )
    base["pre_t0_rrt"] = base["hadm_id"].isin(pre_rrt_hadms).astype(int)
    base["post_t0_new_rrt_30d"] = base["hadm_id"].isin(post_rrt_hadms - pre_rrt_hadms).astype(int)
    base["is_baseline_esrd_or_pre_rrt"] = ((base["pre_t0_rrt"] == 1) | (base["pre_t0_base_cr"].fillna(0.0) >= 4.0)).astype(int)

    n_esrd = int(base["is_baseline_esrd_or_pre_rrt"].sum())
    base = base[base["is_baseline_esrd_or_pre_rrt"] == 0].reset_index(drop=True)
    print(f"  Excluded {n_esrd:,} baseline ESRD / pre-T0 RRT stays -> final untouched N = {len(base):,}", flush=True)

    t0_s = pd.to_datetime(base["t0"])
    dth_in = pd.to_datetime(base["deathtime"])
    dod_day = pd.to_datetime(base["dod"])
    base["death_post_t0_30d"] = (
        (dth_in.notna() & (dth_in > t0_s) & (dth_in <= t0_s + pd.Timedelta(days=30)))
        | (dth_in.isna() & dod_day.notna() & (dod_day >= t0_s.dt.normalize()) & (dod_day <= (t0_s + pd.Timedelta(days=30)).dt.normalize()))
    ).astype(int)
    base["post_t0_major_adverse_30d"] = (
        (base["death_post_t0_30d"] == 1)
        | (base["post_t0_new_rrt_30d"] == 1)
        | (base["post_t0_new_stage2_3_aki"] == 1)
    ).astype(int)

    # Strict invariants
    assert base["subject_id"].nunique() == len(base)
    assert len(set(base["subject_id"]) & prior_sids) == 0
    assert float(base["ecg_lead_time_hr"].min()) >= 0.0 and float(base["ecg_lead_time_hr"].max()) <= 24.0 + 1e-6

    # Deterministic 60/20/20 patient-isolated split PER COHORT (seed=42, anchor_year_group x outcome)
    split_col = np.empty(len(base), dtype=object)
    cohort_stats = {}
    for cid, grp in base.groupby("cohort_id"):
        idx = grp.index.to_numpy()
        strat = grp["anchor_year_group"].fillna("UNK").astype(str) + "_" + grp["post_t0_major_adverse_30d"].astype(str)
        # Merge ultra-rare strata (<5) cleanly to outcome-only fallback if needed
        vc = strat.value_counts()
        if (vc < 5).any():
            strat = grp["post_t0_major_adverse_30d"].astype(str)
        sss_te = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
        dev_rel, te_rel = next(sss_te.split(grp, strat))
        sss_ca = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
        tr_rel, ca_rel = next(sss_ca.split(grp.iloc[dev_rel], strat.iloc[dev_rel]))
        split_col[idx[dev_rel[tr_rel]]] = "train"
        split_col[idx[dev_rel[ca_rel]]] = "cal"
        split_col[idx[te_rel]] = "test"
        y = grp["post_t0_major_adverse_30d"]
        cohort_stats[cid] = {
            "n_total": int(len(grp)),
            "events_total": int(y.sum()),
            "event_rate_pct": round(float(y.mean() * 100), 2),
            "n_train": int(len(tr_rel)),
            "events_train": int(y.iloc[dev_rel[tr_rel]].sum()),
            "n_cal": int(len(ca_rel)),
            "events_cal": int(y.iloc[dev_rel[ca_rel]].sum()),
            "n_test": int(len(te_rel)),
            "events_test": int(y.iloc[te_rel].sum()),
            "death_30d_n": int(grp["death_post_t0_30d"].sum()),
            "new_rrt_30d_n": int(grp["post_t0_new_rrt_30d"].sum()),
            "new_s23_aki_7d_n": int(grp["post_t0_new_stage2_3_aki"].sum()),
            "ecg_lead_time_median_hr": round(float(grp["ecg_lead_time_hr"].median()), 2),
        }
    base["outer_split"] = split_col

    # [6/6] Save combined master parquet + WFDB path manifest + receipt
    out_pq = OUT_DIR / "route1_noncvicu_master.parquet"
    base.to_parquet(out_pq, index=False)
    base[["subject_id", "hadm_id", "stay_id", "cohort_id", "age_at_admit", "path"]].to_parquet(
        OUT_DIR / "route1_wfdb_paths.parquet", index=False
    )

    receipt = {
        "protocol_id": proto["protocol_id"],
        "protocol_sha256": proto_sha,
        "prior_study43_subjects_excluded": len(prior_sids),
        "overlap_with_prior_study43": 0,
        "n_excluded_ghost_zero_vitals": n_ghost,
        "n_excluded_esrd_or_pre_rrt": n_esrd,
        "total_untouched_patients": int(len(base)),
        "cohorts": cohort_stats,
        "elapsed_seconds": round(time.time() - t0_wall, 1),
    }
    (OUT_DIR / "route1_cohort_build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("[6/6] DONE! Receipt:")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
