#!/usr/bin/env python3
"""
r2_00_feasibility_probe.py
Fast (<60s), low-RAM, strictly read-only feasibility audit for Route 2 (1-week sprint):
  1. Checks local Python packages (torch, transformers, timm, wfdb, huggingface_hub) & cached weights on D:\
  2. Streams E:\...\07_MIMIC_IV_ECHO_v1.0.1\structured-measurement.csv.gz to measure exact pre-T0 &
     peri-index LVEF coverage across our 5,617 locked MIMIC-IV cardiac ICU patients.
  3. Streams E:\...\03_MIMIC_IV_v3.1\icu\outputevents.csv.gz to measure exact post-T0 7-day urine
     output coverage across our 5,617 locked MIMIC-IV stay_ids.
  4. Verifies exact WFDB .hea/.dat path presence inside E:\...\04_MIMIC_IV_ECG_v1.0\mimic-iv-ecg-1.0.zip
     for our 5,617 locked patients (via record_list.csv).
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import os
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

STUDY43 = Path(os.environ.get("STUDY43_ROOT", "."))
ADDON = STUDY43 / "Study43_Local_Recompute_Data_Addon"
R1_CACHE = STUDY43 / "route1_v11_experiments_20261209" / "cache"
OUT = STUDY43 / "route2_v11_sprint_20261209"
OUT.mkdir(parents=True, exist_ok=True)

E_BASE = Path(r"E:\01_Clinical_ICU_Perioperative")
ECHO_GZ = E_BASE / "07_MIMIC_IV_ECHO_v1.0.1" / "structured-measurement.csv.gz"
OUTEV_GZ = E_BASE / "03_MIMIC_IV_v3.1" / "icu" / "outputevents.csv.gz"
ECG_RL = E_BASE / "04_MIMIC_IV_ECG_v1.0" / "metadata" / "record_list.csv"
ECG_ZIP = E_BASE / "04_MIMIC_IV_ECG_v1.0" / "mimic-iv-ecg-1.0.zip"


def main() -> None:
    t0 = time.time()
    rep: dict = {}

    # 1. Local packages & cached model weights
    pkgs = {}
    for m in ("torch", "transformers", "huggingface_hub", "wfdb", "scipy", "xgboost", "lightgbm", "onnxruntime", "pytest"):
        spec = importlib.util.find_spec(m)
        if spec is not None:
            try:
                mod = __import__(m)
                pkgs[m] = getattr(mod, "__version__", "installed")
            except Exception as e:
                pkgs[m] = f"import_err:{e}"
        else:
            pkgs[m] = None
    rep["packages"] = pkgs

    cached_weights = []
    for root in (Path(r"./cache\torch"), Path(r"./cache\huggingface"), Path(r"D:\_Models")):
        if root.exists():
            for p in root.rglob("*"):
                if p.is_file() and p.suffix.lower() in (".pth", ".pt", ".bin", ".safetensors", ".onnx", ".ckpt"):
                    cached_weights.append({"path": str(p), "mb": round(p.stat().st_size / 1e6, 2)})
    rep["cached_weights_on_D"] = cached_weights[:30]

    # Load 5,617 locked MIMIC-IV keys
    df_m = pd.read_parquet(
        ADDON / "mimic" / "mimic_handover_clean_master.parquet",
        columns=["subject_id", "hadm_id", "stay_id", "outer_split", "admittime", "intime", "t0", "ecg_time", "post_t0_major_adverse_30d", "twa_map_lt65", "end6h_map_mean"],
    )
    df_m["admittime"] = pd.to_datetime(df_m["admittime"])
    df_m["intime"] = pd.to_datetime(df_m["intime"])
    df_m["t0"] = pd.to_datetime(df_m["t0"])
    df_m["ecg_time_key"] = pd.to_datetime(df_m["ecg_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    subj_set = set(df_m["subject_id"].astype("int64").tolist())
    stay_set = set(df_m["stay_id"].astype("int64").tolist())
    meta_by_subj = df_m.set_index("subject_id")[["admittime", "intime", "t0", "outer_split", "twa_map_lt65", "end6h_map_mean"]].to_dict("index")

    # 2. Check MIMIC-IV-ECG record_list exact WFDB path match
    rl = pd.read_csv(ECG_RL, usecols=["subject_id", "study_id", "ecg_time", "path"])
    rl_sub = rl[rl["subject_id"].isin(subj_set)].copy()
    rl_sub["ecg_time_key"] = pd.to_datetime(rl_sub["ecg_time"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
    rl_sub = rl_sub.sort_values(["subject_id", "ecg_time_key", "study_id"]).drop_duplicates(["subject_id", "ecg_time_key"], keep="first")
    m_rl = df_m[["subject_id", "hadm_id", "ecg_time_key"]].merge(rl_sub[["subject_id", "ecg_time_key", "study_id", "path"]], on=["subject_id", "ecg_time_key"], how="left")
    n_rl_matched = int(m_rl["path"].notna().sum())
    # Verify 3 sample .hea/.dat exist inside ZIP
    sample_paths = m_rl["path"].dropna().head(3).tolist()
    zip_ok = {}
    with zipfile.ZipFile(ECG_ZIP, "r") as zf:
        znames = set(zf.namelist())
        for sp in sample_paths:
            prefix = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0/" + sp
            zip_ok[sp] = {"hea": (prefix + ".hea") in znames, "dat": (prefix + ".dat") in znames}
    rep["wfdb_12lead_access"] = {
        "exact_path_matched_n": n_rl_matched,
        "exact_path_matched_pct": round(100.0 * n_rl_matched / len(df_m), 2),
        "sample_zip_members_verified": zip_ok,
    }
    m_rl.to_parquet(OUT / "mimic_5617_wfdb_paths.parquet", index=False)

    # 3. Stream MIMIC-IV-ECHO structured-measurement.csv.gz for LVEF coverage
    echo_hits = []
    lvef_names = set()
    echo_scanned = 0
    for chunk in pd.read_csv(ECHO_GZ, chunksize=100000, low_memory=False):
        echo_scanned += len(chunk)
        sub = chunk[chunk["subject_id"].isin(subj_set)]
        if len(sub) == 0:
            continue
        # Match EF / LVEF measurements
        m_col = sub["measurement"].astype(str)
        d_col = sub["measurement_description"].astype(str)
        is_ef = m_col.str.contains(r"LVEF|EF\b|EJECTION", case=False, na=False) | d_col.str.contains(r"EJECTION FRACTION|LVEF", case=False, na=False)
        ef_sub = sub.loc[is_ef, ["subject_id", "measurement_datetime", "measurement", "measurement_description", "result", "unit"]].copy()
        if len(ef_sub):
            lvef_names.update(ef_sub["measurement"].dropna().unique().tolist())
            echo_hits.append(ef_sub)

    if echo_hits:
        df_ef = pd.concat(echo_hits, ignore_index=True)
        df_ef["dt"] = pd.to_datetime(df_ef["measurement_datetime"], errors="coerce")
        df_ef["val"] = pd.to_numeric(df_ef["result"], errors="coerce")
        # Keep plausible LVEF 5..90
        df_ef = df_ef[df_ef["val"].between(5.0, 90.0)].copy()
        df_ef = df_ef.merge(df_m[["subject_id", "admittime", "intime", "t0", "outer_split", "twa_map_lt65", "end6h_map_mean"]], on="subject_id", how="inner")
        df_ef["hrs_before_t0"] = (df_ef["t0"] - df_ef["dt"]).dt.total_seconds() / 3600.0
        # Strict pre-T0 windows: within 180d before T0, within 30d before T0, within index admit..T0
        pre_t0_any = df_ef[df_ef["hrs_before_t0"] >= 0]
        pre_t0_180d = df_ef[(df_ef["hrs_before_t0"] >= 0) & (df_ef["hrs_before_t0"] <= 180 * 24)]
        pre_t0_30d = df_ef[(df_ef["hrs_before_t0"] >= 0) & (df_ef["hrs_before_t0"] <= 30 * 24)]
        in_hosp_pre_t0 = df_ef[(df_ef["dt"] >= df_ef["admittime"]) & (df_ef["dt"] <= df_ef["t0"])]
        oot_normo_subjs = set(df_m.loc[df_m["outer_split"].isin(["cal", "test"]) & (df_m["twa_map_lt65"] <= 0.5) & (df_m["end6h_map_mean"] >= 65.0), "subject_id"])
        rep["mimic_echo_lvef_coverage"] = {
            "rows_scanned": int(echo_scanned),
            "lvef_measurement_names_sample": sorted(list(lvef_names))[:15],
            "any_time_subjects": int(df_ef["subject_id"].nunique()),
            "pre_t0_any_subjects": int(pre_t0_any["subject_id"].nunique()),
            "pre_t0_any_pct": round(100.0 * pre_t0_any["subject_id"].nunique() / len(df_m), 2),
            "pre_t0_180d_subjects": int(pre_t0_180d["subject_id"].nunique()),
            "pre_t0_180d_pct": round(100.0 * pre_t0_180d["subject_id"].nunique() / len(df_m), 2),
            "pre_t0_30d_subjects": int(pre_t0_30d["subject_id"].nunique()),
            "pre_t0_30d_pct": round(100.0 * pre_t0_30d["subject_id"].nunique() / len(df_m), 2),
            "in_index_admit_pre_t0_subjects": int(in_hosp_pre_t0["subject_id"].nunique()),
            "oot_normo_pre_t0_180d_subjects": int(len(set(pre_t0_180d["subject_id"]) & oot_normo_subjs)),
            "oot_normo_total": int(len(oot_normo_subjs)),
        }
        pre_t0_any.to_parquet(OUT / "mimic_echo_lvef_pre_t0_raw.parquet", index=False)
    else:
        rep["mimic_echo_lvef_coverage"] = {"rows_scanned": int(echo_scanned), "pre_t0_any_subjects": 0}

    # 4. Stream MIMIC-IV icu/outputevents.csv.gz for post-T0 urine output coverage
    # Standard MIMIC-IV urine output itemids (Foley, Void, Condom Cath, Suprapubic, Ileoconduit, Nephrostomy, Straight Cath, GU irrigant net)
    UO_ITEMIDS = {226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567, 226557, 226558, 227488, 227489}
    uo_chunks = []
    oe_scanned = 0
    for chunk in pd.read_csv(OUTEV_GZ, usecols=["subject_id", "stay_id", "charttime", "itemid", "value"], chunksize=250000, low_memory=False):
        oe_scanned += len(chunk)
        sub = chunk[chunk["stay_id"].isin(stay_set) & chunk["itemid"].isin(UO_ITEMIDS)]
        if len(sub):
            uo_chunks.append(sub)
    if uo_chunks:
        df_uo = pd.concat(uo_chunks, ignore_index=True)
        df_uo["charttime"] = pd.to_datetime(df_uo["charttime"], errors="coerce")
        df_uo = df_uo.merge(df_m[["stay_id", "intime", "t0"]], on="stay_id", how="inner")
        post_t0_uo = df_uo[(df_uo["charttime"] > df_uo["t0"]) & (df_uo["charttime"] <= df_uo["t0"] + pd.Timedelta(days=7))]
        pre_t0_uo = df_uo[(df_uo["charttime"] >= df_uo["intime"]) & (df_uo["charttime"] <= df_uo["t0"])]
        rep["mimic_urine_output_coverage"] = {
            "outputevents_rows_scanned": int(oe_scanned),
            "pre_t0_uo_stays": int(pre_t0_uo["stay_id"].nunique()),
            "pre_t0_uo_pct": round(100.0 * pre_t0_uo["stay_id"].nunique() / len(df_m), 2),
            "post_t0_7d_uo_stays": int(post_t0_uo["stay_id"].nunique()),
            "post_t0_7d_uo_pct": round(100.0 * post_t0_uo["stay_id"].nunique() / len(df_m), 2),
            "post_t0_uo_rows": int(len(post_t0_uo)),
        }
        df_uo[["stay_id", "charttime", "itemid", "value"]].to_parquet(OUT / "mimic_5617_urine_output_events.parquet", index=False)
    else:
        rep["mimic_urine_output_coverage"] = {"outputevents_rows_scanned": int(oe_scanned), "post_t0_7d_uo_stays": 0}

    rep["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT / "r2_00_feasibility_probe.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
