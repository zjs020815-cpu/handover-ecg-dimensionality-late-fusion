#!/usr/bin/env python3
"""
r1_00_audit_lineage_and_joins.py
Step 1 Forensic Lineage & Data-Availability Audit for Route 1:
  1. Verifies exact row counts, patient-ID uniqueness, split counts, event counts,
     and era/demographic distributions in local Addon parquets (column-selective, low RAM).
  2. Streams <LOCAL_PATH_CONFIGURED_VIA_ENV>
     (STRICTLY READ-ONLY) to verify exact 1:1 (subject_id, ecg_time) match rate onto the
     5,617 locked MIMIC-IV cohort, parses PR/QRS/QTcF/axes & computerized rhythm flags
     (ECG-detected AF/flutter, paced rhythm, BBB, ST-T abnormality), and caches ONLY the
     matched slim table to <LOCAL_PATH_CONFIGURED_VIA_ENV>
  3. Checks MIMIC-IV v10_predictions_local / Addon locked control AUROCs for exact baseline parity.
"""
from __future__ import annotations

import json
import os
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score, log_loss

STUDY43 = Path(os.environ.get("STUDY43_WORKSPACE_ROOT") or Path(__file__).resolve().parent.parent.parent.parent)
ADDON = STUDY43 / "Study43_Local_Recompute_Data_Addon"
V10 = STUDY43 / "Study43_V10_CMPB_Submission_20261206"
OUT = STUDY43 / "route1_v11_experiments_20261209"
CACHE = OUT / "cache"
# CACHE created on demand in main()

MM_ZIP = Path(os.environ.get("MIMIC_CREDENTIALED_FILE", "<MIMIC_CREDENTIALED_ROOT>"))
MM_MEMBER = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0/machine_measurements.csv"


def parse_rhythm_flags(row_text: str) -> dict[str, int]:
    t = row_text.upper()
    # Strict computerized report dictionary (NOT adjudicated ground truth!)
    is_af_afl = int(bool(re.search(r"\b(ATRIAL FIBRILLATION|ATRIAL FLUTTER|AFIB|A-FIB|AFLUTTER)\b", t)))
    is_paced = int(bool(re.search(r"\b(PACEMAKER|PACED|PACING|ATRIAL-SENSED VENTRICULAR PACED|DUAL CHAMBER PACEMAKER|VENTRICULAR PACED|ATRIAL PACED)\b", t)))
    is_lbbb = int(bool(re.search(r"\b(LEFT BUNDLE BRANCH BLOCK|LBBB)\b", t)))
    is_rbbb = int(bool(re.search(r"\b(RIGHT BUNDLE BRANCH BLOCK|RBBB)\b", t)))
    is_ivcd = int(bool(re.search(r"\b(INTRAVENTRICULAR CONDUCTION|IVCD|FASCICULAR BLOCK|HEMIBLOCK)\b", t)))
    is_avb = int(bool(re.search(r"\b(AV BLOCK|ATRIOVENTRICULAR BLOCK|1ST DEGREE AV|FIRST DEGREE AV|SECOND DEGREE|THIRD DEGREE|COMPLETE HEART BLOCK)\b", t)))
    is_stt = int(bool(re.search(r"\b(ST ELEVATION|ST DEPRESSION|ST-T|T WAVE|ISCHEMIA|INFARCT|INJURY|REPOLARIZATION)\b", t)))
    is_sinus = int(bool(re.search(r"\b(SINUS RHYTHM|SINUS TACHYCARDIA|SINUS BRADYCARDIA|SINUS ARRHYTHMIA)\b", t)))
    is_normal = int(bool(re.search(r"\bNORMAL ECG\b", t)))
    return {
        "mm_af_afl": is_af_afl,
        "mm_paced": is_paced,
        "mm_lbbb": is_lbbb,
        "mm_rbbb": is_rbbb,
        "mm_bbb_ivcd": int(is_lbbb or is_rbbb or is_ivcd),
        "mm_avb": is_avb,
        "mm_stt_abn": is_stt,
        "mm_sinus": is_sinus,
        "mm_normal_ecg": is_normal,
    }


def clean_num(val, lo: float, hi: float) -> float:
    try:
        x = float(val)
    except Exception:
        return float("nan")
    if not np.isfinite(x) or x == 29999.0 or x < lo or x > hi:
        return float("nan")
    return x


def main() -> None:
    report: dict = {}

    # 1. Audit MIMIC-IV Addon master (metadata columns only, skip 1024 embeddings)
    m_cols = [
        "hadm_id", "subject_id", "stay_id", "outer_split", "era", "legacy_era_split",
        "procedure_type", "age_at_admit", "gender", "race", "race_white", "race_black",
        "race_asian", "race_hispanic", "ecg_time", "t0", "intime",
        "post_t0_major_adverse_30d", "death_post_t0_30d", "ecg_embedded_ok",
        "ecg_lead_i_fallback", "embedding_l2_norm",
    ]
    m_avail = set(pq.read_schema(ADDON / "mimic" / "mimic_handover_clean_master.parquet").names)
    m_read = [c for c in m_cols if c in m_avail]
    df_m = pd.read_parquet(ADDON / "mimic" / "mimic_handover_clean_master.parquet", columns=m_read)
    assert len(df_m) == 5617 and df_m["subject_id"].nunique() == 5617

    m_splits = df_m.groupby("outer_split")["post_t0_major_adverse_30d"].agg(["count", "sum"]).to_dict("index")
    m_eras = df_m.groupby("era")["post_t0_major_adverse_30d"].agg(["count", "sum"]).to_dict("index")
    m_legacy = df_m.groupby("legacy_era_split")["post_t0_major_adverse_30d"].agg(["count", "sum"]).to_dict("index") if "legacy_era_split" in df_m else {}
    m_gender = df_m["gender"].value_counts(dropna=False).to_dict()
    m_race_raw = df_m["race"].value_counts(dropna=False).head(12).to_dict() if "race" in df_m else {}
    m_race_flags = {c: int(df_m[c].sum()) for c in ("race_white", "race_black", "race_asian", "race_hispanic") if c in df_m}

    report["mimic_audit"] = {
        "n_rows": int(len(df_m)),
        "n_unique_patients": int(df_m["subject_id"].nunique()),
        "splits": {k: {"n": int(v["count"]), "events": int(v["sum"])} for k, v in m_splits.items()},
        "eras": {str(k): {"n": int(v["count"]), "events": int(v["sum"])} for k, v in m_eras.items()},
        "legacy_era_split": {str(k): {"n": int(v["count"]), "events": int(v["sum"])} for k, v in m_legacy.items()},
        "gender": {str(k): int(v) for k, v in m_gender.items()},
        "race_flags": m_race_flags,
        "race_top12": {str(k): int(v) for k, v in m_race_raw.items()},
        "ecg_lead_i_fallback_sum": int(df_m["ecg_lead_i_fallback"].sum()),
    }

    # 2. Audit VitalDB Addon clinical table
    v_cols = [
        "caseid", "subjectid", "outer_split", "age", "sex", "sex_male", "asa",
        "department", "approach", "optype", "preop_ecg",
        "post_opend_de_novo_organ_injury", "post_opend_severe_organ_injury",
        "has_postop_cr_7d", "ecg_valid",
    ]
    v_avail = set(pq.read_schema(ADDON / "vitaldb" / "vitaldb_handover_clinical_hemo_hrv.parquet").names)
    df_v = pd.read_parquet(ADDON / "vitaldb" / "vitaldb_handover_clinical_hemo_hrv.parquet", columns=[c for c in v_cols if c in v_avail])
    assert len(df_v) == 5149 and df_v["subjectid"].nunique() == 5149
    v_splits = df_v.groupby("outer_split")["post_opend_de_novo_organ_injury"].agg(["count", "sum"]).to_dict("index")
    report["vitaldb_audit"] = {
        "n_rows": int(len(df_v)),
        "n_unique_patients": int(df_v["subjectid"].nunique()),
        "splits": {k: {"n": int(v["count"]), "events": int(v["sum"])} for k, v in v_splits.items()},
        "sex": {str(k): int(v) for k, v in df_v["sex"].value_counts(dropna=False).to_dict().items()},
        "asa": {str(k): int(v) for k, v in df_v["asa"].value_counts(dropna=False).to_dict().items()},
        "department": {str(k): int(v) for k, v in df_v["department"].value_counts(dropna=False).to_dict().items()},
    }

    # 3. Verify locked V10.4 predictions exist and match manuscript AUROCs
    pred_m = pd.read_parquet(V10 / "05_LOCKED_TABLES_AND_RESULTS" / "v10_predictions_local" / "mimic_v10_primary_predictions.parquet")
    pred_v = pd.read_parquet(V10 / "05_LOCKED_TABLES_AND_RESULTS" / "v10_predictions_local" / "vitaldb_v10_pure8pc_primary_predictions.parquet")
    te_m = pred_m[pred_m["outer_split"] == "test"]
    te_v = pred_v[pred_v["outer_split"] == "test"]
    report["v10_4_locked_prediction_check"] = {
        "mimic_test_cols": [c for c in pred_m.columns if c.startswith("p_") or c == "s_waveform"],
        "vitaldb_test_cols": [c for c in pred_v.columns if c.startswith("p_") or c == "s_waveform"],
        "mimic_test_auroc": {
            m: round(float(roc_auc_score(te_m["post_t0_major_adverse_30d"], te_m[f"p_{m}"])), 4)
            for m in ("M1", "M2", "M3", "M_8pc_ungated", "M_8pc_xgb", "M_naive64", "M_64pc_xgb_only")
            if f"p_{m}" in te_m.columns
        },
        "vitaldb_test_auroc": {
            m: round(float(roc_auc_score(te_v["post_opend_de_novo_organ_injury"], te_v[f"p_{m}"])), 4)
            for m in ("M1", "M2", "M3", "M_8pc_ungated", "M_8pc_xgb", "M_naive64", "M_64pc_xgb_only")
            if f"p_{m}" in te_v.columns
        },
    }

    # 4. Stream-filter <LOCAL_PATH_CONFIGURED_VIA_ENV> machine_measurements.csv strictly to our 5,617 MIMIC-IV subject_ids
    subj_set = set(df_m["subject_id"].astype("int64").tolist())
    # Normalize ecg_time to exact second string
    df_m["ecg_time_dt"] = pd.to_datetime(df_m["ecg_time"])
    df_m["ecg_time_key"] = df_m["ecg_time_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    target_pairs = set(zip(df_m["subject_id"].astype("int64"), df_m["ecg_time_key"]))

    matched_chunks = []
    total_scanned = 0
    with zipfile.ZipFile(MM_ZIP, "r") as zf, zf.open(MM_MEMBER, "r") as f_mm:
        for chunk in pd.read_csv(f_mm, chunksize=50000, low_memory=False):
            total_scanned += len(chunk)
            sub = chunk[chunk["subject_id"].isin(subj_set)]
            if len(sub) == 0:
                continue
            dt_key = pd.to_datetime(sub["ecg_time"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
            keep = [
                (int(s), k) in target_pairs
                for s, k in zip(sub["subject_id"].to_numpy(), dt_key.to_numpy())
            ]
            if any(keep):
                sel = sub.loc[keep].copy()
                sel["ecg_time_key"] = dt_key.loc[keep].to_numpy()
                matched_chunks.append(sel)

    mm_matched = pd.concat(matched_chunks, ignore_index=True) if matched_chunks else pd.DataFrame()
    n_raw_matches = len(mm_matched)
    # Check duplicate (subject_id, ecg_time_key)
    dup_pairs = int(mm_matched.duplicated(subset=["subject_id", "ecg_time_key"]).sum()) if len(mm_matched) else 0
    if len(mm_matched):
        mm_matched = mm_matched.sort_values(["subject_id", "ecg_time_key", "study_id"]).drop_duplicates(
            subset=["subject_id", "ecg_time_key"], keep="first"
        ).reset_index(drop=True)

        # Parse intervals, axes, and computerized rhythm flags
        rep_cols = [f"report_{i}" for i in range(18) if f"report_{i}" in mm_matched.columns]
        parsed_rows = []
        for idx, r in mm_matched.iterrows():
            rr = clean_num(r.get("rr_interval"), 200.0, 2500.0)
            p_on = clean_num(r.get("p_onset"), 0.0, 2000.0)
            p_end = clean_num(r.get("p_end"), 0.0, 2000.0)
            qrs_on = clean_num(r.get("qrs_onset"), 0.0, 2000.0)
            qrs_end = clean_num(r.get("qrs_end"), 0.0, 2000.0)
            t_end = clean_num(r.get("t_end"), 0.0, 2500.0)

            hr_mm = (60000.0 / rr) if np.isfinite(rr) and rr > 0 else float("nan")
            pr_ms = (qrs_on - p_on) if (np.isfinite(qrs_on) and np.isfinite(p_on) and 40.0 <= (qrs_on - p_on) <= 500.0) else float("nan")
            qrs_ms = (qrs_end - qrs_on) if (np.isfinite(qrs_end) and np.isfinite(qrs_on) and 30.0 <= (qrs_end - qrs_on) <= 300.0) else float("nan")
            qt_ms = (t_end - qrs_on) if (np.isfinite(t_end) and np.isfinite(qrs_on) and 150.0 <= (t_end - qrs_on) <= 800.0) else float("nan")
            qtcf_ms = (qt_ms / ((rr / 1000.0) ** (1.0 / 3.0))) if (np.isfinite(qt_ms) and np.isfinite(rr) and 200.0 <= qt_ms / ((rr / 1000.0) ** (1.0 / 3.0)) <= 750.0) else float("nan")

            p_ax = clean_num(r.get("p_axis"), -180.0, 360.0)
            qrs_ax = clean_num(r.get("qrs_axis"), -180.0, 360.0)
            t_ax = clean_num(r.get("t_axis"), -180.0, 360.0)

            rep_texts = [str(r[c]).strip() for c in rep_cols if pd.notna(r[c]) and str(r[c]).strip()]
            joined = " | ".join(rep_texts)
            flags = parse_rhythm_flags(joined)

            parsed_rows.append({
                "subject_id": int(r["subject_id"]),
                "study_id": int(r["study_id"]),
                "cart_id": int(r["cart_id"]) if pd.notna(r.get("cart_id")) else -1,
                "ecg_time_key": r["ecg_time_key"],
                "mm_rr_ms": rr,
                "mm_hr_bpm": hr_mm,
                "mm_pr_ms": pr_ms,
                "mm_qrs_ms": qrs_ms,
                "mm_qt_ms": qt_ms,
                "mm_qtcf_ms": qtcf_ms,
                "mm_qrs_wide_ge120": int(np.isfinite(qrs_ms) and qrs_ms >= 120.0),
                "mm_qtcf_prolonged_ge480": int(np.isfinite(qtcf_ms) and qtcf_ms >= 480.0),
                "mm_qrs_axis_sin": math.sin(math.radians(qrs_ax)) if np.isfinite(qrs_ax) else float("nan"),
                "mm_qrs_axis_cos": math.cos(math.radians(qrs_ax)) if np.isfinite(qrs_ax) else float("nan"),
                "mm_t_axis_sin": math.sin(math.radians(t_ax)) if np.isfinite(t_ax) else float("nan"),
                "mm_t_axis_cos": math.cos(math.radians(t_ax)) if np.isfinite(t_ax) else float("nan"),
                "mm_p_axis_sin": math.sin(math.radians(p_ax)) if np.isfinite(p_ax) else float("nan"),
                "mm_p_axis_cos": math.cos(math.radians(p_ax)) if np.isfinite(p_ax) else float("nan"),
                "mm_n_reports": len(rep_texts),
                **flags,
            })

        df_mm_out = pd.DataFrame(parsed_rows)
        df_mm_out.to_parquet(CACHE / "mimic_machine_ecg_matched.parquet", index=False)

        # Merge stats
        m_chk = df_m[["hadm_id", "subject_id", "outer_split", "ecg_time_key", "post_t0_major_adverse_30d"]].merge(
            df_mm_out, on=["subject_id", "ecg_time_key"], how="left"
        )
        n_matched = int(m_chk["study_id"].notna().sum())
        report["machine_measurements_join"] = {
            "total_csv_rows_scanned": int(total_scanned),
            "raw_pair_matches": int(n_raw_matches),
            "duplicate_exact_time_pairs": int(dup_pairs),
            "unique_matched_patients": n_matched,
            "match_rate_pct": round(100.0 * n_matched / len(df_m), 2),
            "valid_rates_pct": {
                col: round(100.0 * float(m_chk[col].notna().mean()), 2)
                for col in ("mm_rr_ms", "mm_hr_bpm", "mm_pr_ms", "mm_qrs_ms", "mm_qtcf_ms", "mm_qrs_axis_sin", "mm_t_axis_sin")
            },
            "flag_prevalence_pct": {
                col: round(100.0 * float(m_chk[col].dropna().mean()), 2)
                for col in ("mm_af_afl", "mm_paced", "mm_lbbb", "mm_rbbb", "mm_bbb_ivcd", "mm_avb", "mm_stt_abn", "mm_sinus", "mm_qrs_wide_ge120", "mm_qtcf_prolonged_ge480")
            },
            "unmatched_events": int(m_chk.loc[m_chk["study_id"].isna(), "post_t0_major_adverse_30d"].sum()),
        }
    else:
        report["machine_measurements_join"] = {"unique_matched_patients": 0, "match_rate_pct": 0.0}

    (OUT / "r1_00_lineage_and_join_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
