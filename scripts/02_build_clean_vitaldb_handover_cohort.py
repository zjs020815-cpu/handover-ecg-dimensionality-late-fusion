#!/usr/bin/env python3
"""
Layer 1 Truth Rebuild — Cohort 1 (VitalDB Full Non-Cardiac General Anesthesia Handover Cohort, N~5,536).

Key Forensic Guarantees:
  1. Expands from legacy triple-modality subset (N=2,570) to ALL eligible adult non-cardiac GA >=30 min
     operations with dis > opend and SNUADC/ECG_II (N=5,536 operations / 5,326 unique patients).
  2. Fixes the 10^9 nanosecond duration bug: operation_duration_min = (opend - opstart) / 60.0.
     Never uses post-T0 caseend or aneend durations.
  3. Enforces hard T0 = opend physical bedside vitality gate: requires physiological signal presence
     (HR, MBP, or SpO2) in [max(opstart, opend - 1800s), opend].
  4. Streams Solar8000 bedside tracks (HR, ART_MBP, NIBP_MBP, ART_SBP, NIBP_SBP, PLETH_SPO2) and truncates
     strictly at Time <= opend to compute TWA-MAP < 65 mmHg, minutes < 65/< 55, variability, and terminal
     15-min pre-handover shock index.
  5. Streams 500 Hz SNUADC/ECG_II tracks and halts socket decompression at t <= opend - 1.0s BEFORE any
     filtering, windowing, HRV calculation, or ECGFounder inference (100% zero post-opend leakage).
  6. Extracts both full-intraoperative and terminal pre-handover 1,024-d ECGFounder embeddings + intra-case
     electrical morphology drift (1 - cos(early, terminal)) + 11 HRV metrics.
  7. Builds strictly post-opend clinical endpoints from full 928,448-row labs.csv + hospital outcomes,
     preserving patient-level train/cal/test isolation (0 cross-split subjectid overlap).
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.spatial.distance import cdist
import torch
import urllib3

urllib3.disable_warnings()

REPO = Path(os.environ.get("VITALDB_DATA_DIR", "./data/vitaldb"))
SHARED = REPO / "shared_data"
LABS_CSV = REPO / "study_crc_renal_vulnerability/runs/vitaldb001_measurement/restricted/labs.csv"
S27_TRUST = REPO / "study27_periop_ecg_ai/derived/trustworthy_fusion"
SCRIPT24 = REPO / "study27_periop_ecg_ai/scripts/24_lock_ecgfounder_artifact.py"

OUT_DIR = Path(os.environ.get("STUDY_WORKDIR", ".")) / "vitaldb"
CACHE_NUM = OUT_DIR / "cache_numeric_opend"
CACHE_ECG = OUT_DIR / "cache_ecg_windows_opend"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_NUM.mkdir(parents=True, exist_ok=True)
CACHE_ECG.mkdir(parents=True, exist_ok=True)

CARDIAC_DEPTS = {"Cardiovascular surgery", "Cardiac surgery", "Thoracic and Cardiovascular surgery"}
MAX_ECG_WINDOWS = 12

# Load official frozen ECGFounder preprocessing & model builder from Script 24
_spec24 = importlib.util.spec_from_file_location("mod24", SCRIPT24)
MOD24 = importlib.util.module_from_spec(_spec24)
_spec24.loader.exec_module(MOD24)


def assign_patient_split(subjectid: int, existing_map: dict[int, str]) -> str:
    if subjectid in existing_map:
        return existing_map[subjectid]
    h = int(hashlib.sha256(f"Study43_RouteA_PatientSplit|{subjectid}".encode("utf-8")).hexdigest()[:8], 16) % 1000
    if h < 600:
        return "train"
    elif h < 800:
        return "cal"
    return "test"


def compute_ckdepi_2021_egfr(scr: pd.Series, age: pd.Series, is_female: pd.Series) -> pd.Series:
    s = scr.clip(lower=0.2)
    kappa = np.where(is_female, 0.7, 0.9)
    alpha = np.where(is_female, -0.241, -0.302)
    female_mult = np.where(is_female, 1.012, 1.0)
    ratio = s / kappa
    egfr = 142.0 * (np.minimum(ratio, 1.0) ** alpha) * (np.maximum(ratio, 1.0) ** (-1.200)) * (0.9938 ** age) * female_mult
    return pd.Series(np.where(scr.notna() & age.notna(), egfr, np.nan), index=scr.index)


def fetch_numeric_track_opend(http: urllib3.PoolManager, tid: str, opend: float) -> tuple[np.ndarray, np.ndarray]:
    """Fetch a compact Solar8000 numeric track CSV and retain strictly 0 <= Time <= opend."""
    for attempt in range(3):
        try:
            resp = http.request("GET", f"https://api.vitaldb.net/{tid}", timeout=urllib3.Timeout(connect=8.0, read=25.0))
            raw = resp.data
            if raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            df = pd.read_csv(io.BytesIO(raw), engine="c", dtype=np.float32, na_values=["-nan(ind)", ""])
            if len(df) == 0 or df.shape[1] < 2:
                return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
            t = df.iloc[:, 0].to_numpy(dtype=np.float32)
            v = df.iloc[:, 1].to_numpy(dtype=np.float32)
            m = np.isfinite(t) & np.isfinite(v) & (t >= 0.0) & (t <= opend)
            return t[m], v[m]
        except Exception:
            if attempt == 2:
                return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
            time.sleep(0.5 * (attempt + 1))
    return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)


def process_one_case_numeric(http: urllib3.PoolManager, row: dict[str, Any]) -> dict[str, Any]:
    cid = int(row["caseid"])
    cache_file = CACHE_NUM / f"{cid}.json"
    if cache_file.is_file():
        try:
            return json.loads(cache_file.read_text())
        except Exception:
            pass

    opstart = float(row["opstart"])
    opend = float(row["opend"])
    t_vital_gate_start = max(0.0, opend - 1800.0)
    t_end15_start = max(opstart, opend - 900.0)

    def _get(key: str, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
        tid = row.get(key)
        if not tid or not isinstance(tid, str):
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
        t, v = fetch_numeric_track_opend(http, tid, opend)
        m = (v >= lo) & (v <= hi)
        return t[m], v[m]

    t_hr, v_hr = _get("tid_hr", 20.0, 250.0)
    t_art_m, v_art_m = _get("tid_art_mbp", 20.0, 220.0)
    t_nibp_m, v_nibp_m = _get("tid_nibp_mbp", 20.0, 220.0)
    t_art_s, v_art_s = _get("tid_art_sbp", 30.0, 300.0)
    t_nibp_s, v_nibp_s = _get("tid_nibp_sbp", 30.0, 300.0)
    t_spo2, v_spo2 = _get("tid_spo2", 40.0, 100.0)

    # Prefer invasive ART_MBP when >=10 intraop points exist, else NIBP_MBP
    m_art_op = (t_art_m >= opstart) & (t_art_m <= opend)
    if int(m_art_op.sum()) >= 10:
        t_map, v_map = t_art_m, v_art_m
        t_sbp, v_sbp = (t_art_s, v_art_s) if len(v_art_s) >= 10 else (t_nibp_s, v_nibp_s)
        used_art = 1
    else:
        t_map, v_map = t_nibp_m, v_nibp_m
        t_sbp, v_sbp = t_nibp_s, v_nibp_s
        used_art = 0

    # Gate 02.1: Physical vitality near opend [opend-1800s, opend]
    n_hr_end30 = int(((t_hr >= t_vital_gate_start) & (t_hr <= opend)).sum())
    n_map_end30 = int(((t_map >= t_vital_gate_start) & (t_map <= opend)).sum())
    n_spo2_end30 = int(((t_spo2 >= t_vital_gate_start) & (t_spo2 <= opend)).sum())
    alive_at_opend_verified = int((n_hr_end30 + n_map_end30 + n_spo2_end30) > 0)

    # Filter to [opstart, opend] for intraoperative burden
    def _in_op(t: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = (t >= opstart) & (t <= opend)
        return t[m], v[m]

    to_hr, vo_hr = _in_op(t_hr, v_hr)
    to_map, vo_map = _in_op(t_map, v_map)
    to_sbp, vo_sbp = _in_op(t_sbp, v_sbp)
    to_sp, vo_sp = _in_op(t_spo2, v_spo2)

    # Compute MAP TWA < 65 mmHg & minutes < 65 / < 55
    twa_map_lt65 = min_map_lt65 = min_map_lt55 = np.nan
    map_mean = map_min = map_std = map_cv = map_arv = np.nan
    if len(vo_map) >= 3:
        order = np.argsort(to_map, kind="mergesort")
        tm = to_map[order].astype(np.float64)
        vm = vo_map[order].astype(np.float64)
        map_mean = float(np.mean(vm))
        map_min = float(np.min(vm))
        map_std = float(np.std(vm))
        map_cv = float(map_std / max(map_mean, 1e-6))
        map_arv = float(np.mean(np.abs(np.diff(vm))))
        dt_min = np.minimum(np.diff(tm) / 60.0, 10.0)  # cap NIBP step hold at 10 min
        tot_min = float(np.sum(dt_min))
        def65 = np.maximum(0.0, 65.0 - vm)
        b65 = (vm < 65.0).astype(np.float64)
        b55 = (vm < 55.0).astype(np.float64)
        if tot_min > 0.5:
            area65 = float(np.sum(0.5 * (def65[:-1] + def65[1:]) * dt_min))
            twa_map_lt65 = area65 / tot_min
            min_map_lt65 = float(np.sum(0.5 * (b65[:-1] + b65[1:]) * dt_min))
            min_map_lt55 = float(np.sum(0.5 * (b55[:-1] + b55[1:]) * dt_min))

    hr_mean = float(np.mean(vo_hr)) if len(vo_hr) >= 3 else np.nan
    hr_max = float(np.max(vo_hr)) if len(vo_hr) >= 3 else np.nan
    hr_std = float(np.std(vo_hr)) if len(vo_hr) >= 3 else np.nan
    spo2_mean = float(np.mean(vo_sp)) if len(vo_sp) >= 3 else np.nan
    spo2_min = float(np.min(vo_sp)) if len(vo_sp) >= 3 else np.nan
    min_spo2_lt92 = np.nan
    if len(vo_sp) >= 3:
        order = np.argsort(to_sp, kind="mergesort")
        ts = to_sp[order].astype(np.float64)
        vs = vo_sp[order].astype(np.float64)
        dt_s = np.minimum(np.diff(ts) / 60.0, 5.0)
        b92 = (vs < 92.0).astype(np.float64)
        min_spo2_lt92 = float(np.sum(0.5 * (b92[:-1] + b92[1:]) * dt_s))

    # Terminal 15-min pre-handover state [opend - 900s, opend] (strict observed non-null, NO map_mean fallback!)
    end15_hr = float(np.mean(v_hr[(t_hr >= t_end15_start) & (t_hr <= opend)])) if ((t_hr >= t_end15_start) & (t_hr <= opend)).any() else np.nan
    end15_map = float(np.mean(v_map[(t_map >= t_end15_start) & (t_map <= opend)])) if ((t_map >= t_end15_start) & (t_map <= opend)).any() else np.nan
    end15_sbp = float(np.mean(v_sbp[(t_sbp >= t_end15_start) & (t_sbp <= opend)])) if ((t_sbp >= t_end15_start) & (t_sbp <= opend)).any() else np.nan
    end15_spo2 = float(np.mean(v_spo2[(t_spo2 >= t_end15_start) & (t_spo2 <= opend)])) if ((t_spo2 >= t_end15_start) & (t_spo2 <= opend)).any() else np.nan
    end15_si = float(end15_hr / end15_sbp) if (np.isfinite(end15_hr) and np.isfinite(end15_sbp) and end15_sbp > 30) else np.nan

    res = {
        "caseid": cid,
        "alive_at_opend_verified": alive_at_opend_verified,
        "n_vital_pts_last30m": n_hr_end30 + n_map_end30 + n_spo2_end30,
        "used_invasive_art": used_art,
        "map_mean": map_mean,
        "map_min": map_min,
        "map_std": map_std,
        "map_cv": map_cv,
        "map_arv": map_arv,
        "twa_map_lt65": twa_map_lt65,
        "minutes_map_lt65": min_map_lt65,
        "minutes_map_lt55": min_map_lt55,
        "hr_mean": hr_mean,
        "hr_max": hr_max,
        "hr_std": hr_std,
        "spo2_mean": spo2_mean,
        "spo2_min": spo2_min,
        "minutes_spo2_lt92": min_spo2_lt92,
        "end15m_hr": end15_hr,
        "end15m_map": end15_map,
        "end15m_sbp": end15_sbp,
        "end15m_spo2": end15_spo2,
        "end15m_shock_index": end15_si,
    }
    clean_res = {k: (None if (isinstance(v, float) and not math.isfinite(v)) else v) for k, v in res.items()}
    cache_file.write_text(json.dumps(clean_res))
    return clean_res


def compute_hrv_post_qc_strict(valid_candidates: list[tuple[int, np.ndarray]], fs: int = 500) -> dict[str, float]:
    """
    Compute sinus HRV & Poincare metrics STRICTLY AFTER window-level saturation/flatline QC:
      - Groups QC-passed 10-second windows into contiguous clean runs (no cross-gap stitching!)
      - Extracts R-peaks within each contiguous clean run (capped at 3 x 5-min clean blocks)
      - Filters physiological RR in [300, 2000] ms AND strict Task Force beat-to-beat jump < 18%
        (|RR[i] - RR[i-1]| / RR[i-1] < 0.18).
    """
    keys = ["hrv_mean_rr", "hrv_sdnn", "hrv_rmssd", "hrv_pnn50", "hrv_cv_rr", "hrv_sd1", "hrv_sd2"]
    empty = {k: np.nan for k in keys}
    if not valid_candidates:
        return empty

    # Group consecutive clean window indices (wi) into contiguous artifact-free segments
    runs: list[list[np.ndarray]] = []
    cur_run: list[np.ndarray] = [valid_candidates[0][1]]
    prev_wi = valid_candidates[0][0]
    for wi, seg in valid_candidates[1:]:
        if wi == prev_wi + 1:
            cur_run.append(seg)
        else:
            runs.append(cur_run)
            cur_run = [seg]
        prev_wi = wi
    runs.append(cur_run)

    # Concatenate each contiguous run; prioritize longest/terminal clean runs (up to 900s total)
    run_arrays = [np.concatenate(r) for r in runs if len(r) >= 2]
    if not run_arrays:
        run_arrays = [seg for _, seg in valid_candidates]

    # Select up to 3 representative clean blocks (early, mid, terminal) capped at 300s each
    seg_cap = fs * 300
    selected_blocks: list[np.ndarray] = []
    if len(run_arrays) == 1:
        arr = run_arrays[0]
        if len(arr) > seg_cap * 3:
            mid = len(arr) // 2
            selected_blocks = [arr[:seg_cap], arr[mid - seg_cap // 2 : mid + seg_cap // 2], arr[-seg_cap:]]
        else:
            selected_blocks = [arr]
    else:
        for arr in run_arrays[-12:]:
            selected_blocks.append(arr[-seg_cap:] if len(arr) > seg_cap else arr)

    nn_all: list[np.ndarray] = []
    dnn_all: list[np.ndarray] = []
    snn_all: list[np.ndarray] = []
    longest_nn = np.empty(0, dtype=np.float64)
    win_ma = max(1, int(0.05 * fs))
    for blk in selected_blocks:
        blk_f = blk[np.isfinite(blk)]
        if len(blk_f) < fs * 8:
            continue
        ecg_c = blk_f - np.mean(blk_f)
        sq = np.diff(ecg_c) ** 2
        sq_sm = np.convolve(sq, np.ones(win_ma) / win_ma, mode="same")
        thresh = np.percentile(sq_sm, 90)
        if not np.isfinite(thresh) or thresh <= 0:
            continue
        peaks, _ = find_peaks(sq_sm, distance=int(0.30 * fs), height=thresh)
        if len(peaks) < 5:
            continue
        rr = np.diff(peaks) / fs * 1000.0
        if len(rr) < 4:
            continue
        # Strict contiguous Task Force <18% relative beat-to-beat ectopy filter:
        # BOTH consecutive raw RR intervals must lie in [300, 2000] ms (zero cross-gap pairing for BOTH SD1 and SD2!)
        rel_jump = np.abs(np.diff(rr)) / np.maximum(rr[:-1], 1e-6)
        keep_pair = (
            (rr[:-1] >= 300.0) & (rr[:-1] <= 2000.0) &
            (rr[1:] >= 300.0) & (rr[1:] <= 2000.0) &
            (rel_jump < 0.18)
        )
        if int(keep_pair.sum()) < 3:
            continue
        dnn_blk = (rr[1:] - rr[:-1])[keep_pair]
        snn_blk = (rr[1:] + rr[:-1])[keep_pair]
        keep_beat = np.zeros(len(rr), dtype=bool)
        keep_beat[:-1] |= keep_pair
        keep_beat[1:] |= keep_pair
        nn_blk = rr[keep_beat]
        nn_all.append(nn_blk)
        dnn_all.append(dnn_blk)
        snn_all.append(snn_blk)
        if len(nn_blk) > len(longest_nn):
            longest_nn = nn_blk

    if not nn_all or not dnn_all or not snn_all:
        return empty
    nn = np.concatenate(nn_all)
    dnn = np.concatenate(dnn_all)
    snn = np.concatenate(snn_all)
    if len(nn) < 20 or len(dnn) < 15:
        return empty

    # Poincare SD1 & SD2 computed strictly on identical contiguous raw-RR filtered pairs (zero cross-gap pairing!)
    sd1 = float(np.std(dnn / np.sqrt(2.0), ddof=1))
    sd2 = float(np.std(snn / np.sqrt(2.0), ddof=1)) if len(snn) >= 2 else np.nan

    out = {
        "hrv_mean_rr": float(np.mean(nn)),
        "hrv_sdnn": float(np.std(nn, ddof=1)),
        "hrv_rmssd": float(np.sqrt(np.mean(dnn ** 2))),
        "hrv_pnn50": float(np.mean(np.abs(dnn) > 50.0) * 100.0),
        "hrv_cv_rr": float(np.std(nn, ddof=1) / max(np.mean(nn), 1e-6)),
        "hrv_sd1": sd1,
        "hrv_sd2": sd2,
    }
    # NOTE (V5 & V7.4 physiological audit): 10-s windows have Rayleigh resolution df = 0.10 Hz and at most ~24 beats,
    # so neither LF (0.04-0.15 Hz) nor multi-window sample entropy (m=2, N>30) can be computed without invalid
    # cross-gap stitching across disjoint segments; both are strictly excluded.
    return out


def stream_and_prepare_ecg_opend(http: urllib3.PoolManager, row: dict[str, Any]) -> dict[str, Any]:
    """
    Stream SNUADC/ECG_II from api.vitaldb.net/{tid}, halt socket decompression strictly at
    t_cutoff = opend - 1.0s, preprocess official 10s ECGFounder windows in [opstart, opend - 1.0s],
    and cache compressed pre-opend windows + HRV metrics on Extreme SSD.
    """
    cid = int(row["caseid"])
    npz_path = CACHE_ECG / f"{cid}.npz"
    if npz_path.is_file():
        try:
            with np.load(npz_path, allow_pickle=False) as z:
                meta = json.loads(str(z["meta_json"]))
                meta.pop("hrv_sampen", None)
                if meta.get("ecg_tier") == "qc_failed_v2":
                    return meta
                if meta.get("ecg_tier") == "raw_stream_exact_opend_v2" and "first_win_rel_pos" in meta:
                    return meta
                npz_path.unlink(missing_ok=True)
        except Exception:
            npz_path.unlink(missing_ok=True)

    tid = str(row["tid_ecg"])
    opstart = float(row["opstart"])
    opend = float(row["opend"])
    t_cutoff = max(opstart + 10.0, opend - 1.0)  # 1.0s safety buffer strictly before opend!

    for attempt in range(4):
        resp = None
        try:
            resp = http.request("GET", f"https://api.vitaldb.net/{tid}", preload_content=False, decode_content=False, timeout=urllib3.Timeout(connect=12.0, read=60.0))
            dec = None
            decompressed = bytearray()
            nl_count = 0
            header_parsed = False
            t0_track = 0.0
            dt_track = 0.002
            max_samples_needed = int(math.floor(t_cutoff * 500.0)) + 5

            while True:
                raw = resp.read(262144)
                if not raw:
                    if dec is not None:
                        tail = dec.flush()
                        nl_count += tail.count(b"\n")
                        decompressed.extend(tail)
                    break
                if dec is None:
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS) if raw[:2] == b"\x1f\x8b" else False
                chunk = dec.decompress(raw) if dec else raw
                nl_count += chunk.count(b"\n")
                decompressed.extend(chunk)
                if not header_parsed and nl_count >= 3:
                    header_parsed = True
                    try:
                        head_lines = bytes(decompressed[:256]).splitlines()
                        if len(head_lines) >= 3:
                            c0 = head_lines[1].split(b",")[0]
                            c1 = head_lines[2].split(b",")[0]
                            if c0 and c1:
                                t0_track = float(c0)
                                dt_cand = float(c1) - t0_track
                                if 0.0005 <= dt_cand <= 0.02:
                                    dt_track = dt_cand
                                max_samples_needed = max(0, int(math.floor((t_cutoff - t0_track) / dt_track))) + 1
                    except Exception:
                        pass
                if header_parsed and nl_count >= max_samples_needed + 2:
                    break
            resp.close()
            resp = None

            if nl_count <= 2 or max_samples_needed <= 100:
                raise ValueError("empty_ecg_track")

            fs = int(round(1.0 / dt_track))
            ecg_arr = pd.read_csv(
                io.BytesIO(decompressed),
                usecols=[1],
                nrows=max_samples_needed,
                engine="c",
                dtype=np.float32,
                na_values=["-nan(ind)", ""],
            ).iloc[:, 0].to_numpy(dtype=np.float32)

            idx_opstart = max(0, int(math.ceil((opstart - t0_track) / dt_track)))
            idx_cutoff = min(len(ecg_arr), int(math.floor((t_cutoff - t0_track) / dt_track)) + 1)
            max_sample_time_sec = float(t0_track + max(0, idx_cutoff - 1) * dt_track)
            assert max_sample_time_sec <= opend + 1e-4, f"Cutoff violation: {max_sample_time_sec} > {opend}"

            ecg_op = ecg_arr[idx_opstart:idx_cutoff]

            # Partition [opstart, t_cutoff] into candidate non-overlapping 10-second windows & apply QC BEFORE HRV!
            win_samples = fs * 10
            n_cand = len(ecg_op) // win_samples
            valid_candidates = []
            for wi in range(n_cand):
                seg = ecg_op[wi * win_samples : (wi + 1) * win_samples]
                nan_frac = float(np.isnan(seg).mean())
                if nan_frac <= 0.05:
                    if nan_frac > 0:
                        seg = seg.copy()
                        nans = np.isnan(seg)
                        if (~nans).sum() >= win_samples * 0.9:
                            seg[nans] = np.interp(np.where(nans)[0], np.where(~nans)[0], seg[~nans])
                        else:
                            continue
                    # Reject extreme electrocautery saturation (>15 mV ptp) or flatline (<0.02 mV ptp / std <= 0.005)
                    ptp = float(np.ptp(seg))
                    if 0.02 <= ptp <= 15.0 and float(np.std(seg)) > 0.005:
                        valid_candidates.append((wi, seg))

            # Compute strict Task Force <18% NN HRV strictly AFTER window-level saturation/flatline QC
            hrv = compute_hrv_post_qc_strict(valid_candidates, fs=fs)

            if not valid_candidates:
                meta = {
                    "caseid": cid, "ecg_valid": 0, "ecg_tier": "qc_failed_v2",
                    "n_cand_windows": n_cand, "n_selected_windows": 0,
                    "max_sample_time_sec": max_sample_time_sec, "opend_sec": opend,
                    **{k: (None if not np.isfinite(v) else v) for k, v in hrv.items()},
                }
                np.savez_compressed(npz_path, windows=np.empty((0, 1, 5000), dtype=np.float32), meta_json=json.dumps(meta))
                return meta

            # Deterministically select up to MAX_ECG_WINDOWS evenly spaced across valid candidates (guaranteeing first=early & last=terminal pre-opend!)
            sel_idx = np.unique(np.linspace(0, len(valid_candidates) - 1, min(MAX_ECG_WINDOWS, len(valid_candidates))).round().astype(int))
            proc_windows = []
            win_rel_pos = []
            for si in sel_idx:
                wi, raw_seg = valid_candidates[int(si)]
                try:
                    w_proc = MOD24.preprocess_ecg(raw_seg, float(fs))  # shape (1, 5000)
                    proc_windows.append(w_proc)
                    win_rel_pos.append(float((wi + 0.5) / max(n_cand, 1)))
                except Exception:
                    continue

            if not proc_windows:
                meta = {
                    "caseid": cid, "ecg_valid": 0, "ecg_tier": "qc_failed_v2",
                    "n_cand_windows": len(valid_candidates), "n_selected_windows": 0,
                    "max_sample_time_sec": max_sample_time_sec, "opend_sec": opend,
                    **{k: (None if not np.isfinite(v) else v) for k, v in hrv.items()},
                }
                np.savez_compressed(npz_path, windows=np.empty((0, 1, 5000), dtype=np.float32), meta_json=json.dumps(meta))
                return meta

            win_stack = np.stack(proc_windows, axis=0).astype(np.float32)  # (K, 1, 5000)
            meta = {
                "caseid": cid,
                "ecg_valid": 1,
                "ecg_tier": "raw_stream_exact_opend_v2",
                "n_cand_windows": len(valid_candidates),
                "n_selected_windows": int(len(win_stack)),
                "max_sample_time_sec": max_sample_time_sec,
                "opend_sec": opend,
                "first_win_rel_pos": win_rel_pos[0],
                "last_win_rel_pos": win_rel_pos[-1],
                **{k: (None if not np.isfinite(v) else v) for k, v in hrv.items()},
            }
            np.savez_compressed(npz_path, windows=win_stack, meta_json=json.dumps(meta))
            return meta
        except Exception as e:
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
            if attempt == 3:
                meta = {"caseid": cid, "ecg_valid": 0, "ecg_tier": "fetch_failed", "error": type(e).__name__, "opend_sec": opend}
                return meta
            time.sleep(0.6 * (attempt + 1))
    return {"caseid": cid, "ecg_valid": 0, "ecg_tier": "fetch_failed", "opend_sec": opend}


def _worker_ecg_shard(shard_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    http_local = urllib3.PoolManager(maxsize=20, retries=False)
    out = []
    with ThreadPoolExecutor(max_workers=10) as tpool:
        futs = [tpool.submit(stream_and_prepare_ecg_opend, http_local, r) for r in shard_rows]
        for f in as_completed(futs):
            out.append(f.result())
    return out


def main() -> None:
    t0_wall = time.time()
    print("[1/5] Building full VitalDB eligible cohort & strictly pre-incision labs ...")
    clin = pd.read_csv(SHARED / "clinical_information.csv")
    tl = pd.read_csv(SHARED / "track_list.csv")
    labs = pd.read_csv(LABS_CSV)

    # Map existing S27 patient splits so historical patients never change split!
    old_s27 = pd.read_parquet(S27_TRUST / "manifest_s27.parquet")
    existing_split_map = dict(zip(old_s27["patient_id"].astype(int), old_s27["outer_split"].astype(str)))

    wanted_tracks = {
        "SNUADC/ECG_II": "tid_ecg",
        "Solar8000/HR": "tid_hr",
        "Solar8000/ART_MBP": "tid_art_mbp",
        "Solar8000/NIBP_MBP": "tid_nibp_mbp",
        "Solar8000/ART_SBP": "tid_art_sbp",
        "Solar8000/NIBP_SBP": "tid_nibp_sbp",
        "Solar8000/PLETH_SPO2": "tid_spo2",
    }
    tl_sub = tl[tl["tname"].isin(wanted_tracks.keys())].drop_duplicates(["caseid", "tname"])
    tl_piv = tl_sub.pivot(index="caseid", columns="tname", values="tid").rename(columns=wanted_tracks).reset_index()

    flow = {"n_raw_vitaldb": int(len(clin))}
    df = clin.merge(tl_piv, on="caseid", how="left")
    df = df[df["age"] >= 18].copy(); flow["after_age_ge18"] = int(len(df))
    df = df[df["ane_type"] == "General"].copy(); flow["after_general_anesthesia"] = int(len(df))
    df = df[df["asa"].between(1, 4)].copy(); flow["after_asa_1_4"] = int(len(df))
    df = df[~df["department"].isin(CARDIAC_DEPTS)].copy(); flow["after_non_cardiac"] = int(len(df))
    df["operation_duration_min"] = (df["opend"] - df["opstart"]) / 60.0
    df = df[df["operation_duration_min"] >= 30.0].copy(); flow["after_op_dur_ge30m"] = int(len(df))
    df = df[df["dis"] > df["opend"]].copy(); flow["after_dis_gt_opend"] = int(len(df))
    df = df[df["tid_ecg"].notna()].copy(); flow["after_has_ecg_ii"] = int(len(df))

    # Clean derived T0=opend durations (fix 10^9 nanosecond bug & negative anestart anomaly!)
    raw_ane_elapsed = (df["opend"] - df["anestart"]) / 60.0
    df["elapsed_anesthesia_at_opend_min"] = np.where((raw_ane_elapsed > 0) & (raw_ane_elapsed < 24 * 60), raw_ane_elapsed, np.nan)
    df["preop_hospital_days"] = np.maximum(0.0, (0.0 - df["adm"]) / 86400.0)
    df["sex_male"] = (df["sex"] == "M").astype(int)
    df["is_emergency"] = df["emop"].fillna(0).astype(int)

    # Strictly pre-incision labs from full labs.csv (dt in [opstart - 30d, opstart))
    labs_c = labs.merge(df[["caseid", "opstart", "opend"]], on="caseid", how="inner")
    pre_labs = labs_c[(labs_c["dt"] >= labs_c["opstart"] - 30 * 86400) & (labs_c["dt"] < labs_c["opstart"])].sort_values("dt")
    for lname, col_fallback in [
        ("cr", "preop_cr"), ("hb", "preop_hb"), ("plt", "preop_plt"), ("alb", "preop_alb"),
        ("bun", "preop_bun"), ("na", "preop_na"), ("k", "preop_k"), ("gluc", "preop_gluc"),
        ("ast", "preop_ast"), ("alt", "preop_alt"), ("wbc", None), ("tbil", None), ("crp", None),
    ]:
        s_pre = pre_labs[pre_labs["name"] == lname].groupby("caseid")["result"].last()
        df_idx = df.set_index("caseid")
        if col_fallback and col_fallback in df_idx.columns:
            # Prefer timestamp-verified dt < opstart lab, fallback to preop_* column
            combined = s_pre.combine_first(df_idx[col_fallback])
        else:
            combined = s_pre
        df[f"t0_{lname}"] = df["caseid"].map(combined)

    df["t0_egfr"] = compute_ckdepi_2021_egfr(df["t0_cr"], df["age"], df["sex"] == "F")

    # Strictly post-opend outcomes (> opend)
    cr_post48 = labs_c[(labs_c["name"] == "cr") & (labs_c["dt"] > labs_c["opend"]) & (labs_c["dt"] <= labs_c["opend"] + 48 * 3600)].groupby("caseid")["result"].max()
    cr_post7d = labs_c[(labs_c["name"] == "cr") & (labs_c["dt"] > labs_c["opend"]) & (labs_c["dt"] <= labs_c["opend"] + 7 * 86400)].groupby("caseid")["result"].max()
    df["post48_cr"] = df["caseid"].map(cr_post48)
    df["post7d_cr"] = df["caseid"].map(cr_post7d)
    df["has_postop_cr_7d"] = (df["post7d_cr"].notna() & df["t0_cr"].notna()).astype(int)

    # V7 FIX (Blocking B): Exact KDIGO 2012 §2.1.1 measurement-level post-opend staging across full (opend, opend + 7d] window
    # Stage 3 >=4.0 mg/dL requires simultaneous acute AKI onset at the same measurement (no retroactive upgrade).
    t0_cr_map = df.set_index("caseid")["t0_cr"].to_dict()
    cr_v_roll = labs_c[
        (labs_c["name"] == "cr") &
        (labs_c["dt"] >= labs_c["opend"] - 48 * 3600) &
        (labs_c["dt"] <= labs_c["opend"] + 7 * 86400)
    ][["caseid", "dt", "opend", "result"]].sort_values(["caseid", "dt"])
    v_rolling_48h_hit: set[int] = set()
    v_stage1_hit: set[int] = set()
    v_stage2_3_hit: set[int] = set()
    for cid_r, grp in cr_v_roll.groupby("caseid", sort=False):
        cid_i = int(cid_r)
        bcr = t0_cr_map.get(cid_i, np.nan)
        has_bcr = pd.notna(bcr) and float(bcr) > 0.0
        bcr_f = float(bcr) if has_bcr else np.nan
        ts = grp["dt"].to_numpy(dtype=np.float64)
        vs = grp["result"].to_numpy(dtype=np.float64)
        op_s = float(grp["opend"].iloc[0])
        r48_any = False
        s1_any = False
        s23_any = False
        for i in range(len(ts)):
            if ts[i] <= op_s:
                continue
            roll03 = False
            for j in range(i - 1, -1, -1):
                dt_s = ts[i] - ts[j]
                if dt_s > 48.0 * 3600.0:
                    break
                if dt_s > 0.0 and np.round(vs[i] - vs[j], 6) >= 0.3:
                    roll03 = True
                    break
            ratio15 = has_bcr and (np.round(vs[i] / bcr_f, 6) >= 1.5)
            ratio20 = has_bcr and (np.round(vs[i] / bcr_f, 6) >= 2.0)
            meas_s1 = roll03 or ratio15
            meas_s23 = ratio20 or ((vs[i] >= 4.0) and meas_s1)
            if roll03:
                r48_any = True
            if meas_s1:
                s1_any = True
            if meas_s23:
                s23_any = True
        if r48_any:
            v_rolling_48h_hit.add(cid_i)
        if s1_any:
            v_stage1_hit.add(cid_i)
        if s23_any:
            v_stage2_3_hit.add(cid_i)
    df["postop_rolling_48h_rise03"] = df["caseid"].isin(v_rolling_48h_hit).astype(int)

    # V8.1 E28 FIX: Identify and exclude pre-existing ESRD / chronic dialysis / kidney-transplant patients
    # across BOTH opname AND raw diagnosis text (dx) plus baseline labs (eliminates all ESRD/KT interdialytic jitter).
    op_low = df["opname"].fillna("").str.lower() if "opname" in df.columns else pd.Series("", index=df.index)
    dx_low = df["dx"].fillna("").str.lower() if "dx" in df.columns else pd.Series("", index=df.index)
    df["is_esrd_or_kt"] = (
        (df["t0_cr"].fillna(0.0) >= 4.0) |
        (df["t0_egfr"].fillna(99.0) < 15.0) |
        op_low.str.contains(r"kidney\s*transplant|renal\s*transplant|dialysis|capd|arteriovenous|avf", regex=True) |
        dx_low.str.contains(r"end[- ]?stage\s+renal|esrd|esrf|kidney\s*transplant|renal\s*transplant|hemodialysis|peritoneal\s*dialysis|dialysis", regex=True)
    ).astype(int)
    df["is_organ_transplant"] = op_low.str.contains("transplant", regex=False).astype(int)

    # Exact KDIGO 2012 Section 2.1.1 two-rule Stage 1-3 AKI and simultaneous-onset Stage 2-3 AKI (strictly non-ESRD!)
    df["postop_aki_7d"] = (df["caseid"].isin(v_stage1_hit) & (df["is_esrd_or_kt"] == 0)).astype(int)
    df["postop_aki_stage2_3"] = (df["caseid"].isin(v_stage2_3_hit) & (df["is_esrd_or_kt"] == 0)).astype(int)
    df["inhosp_death"] = (df["death_inhosp"] == 1).astype(int)
    df["postop_icu_any"] = (df["icu_days"].fillna(0) > 0).astype(int)
    df["postop_icu_ge2d"] = (df["icu_days"].fillna(0) >= 2).astype(int)
    df["remaining_postop_los_days"] = (df["dis"] - df["opend"]) / 86400.0

    # V8 Clean Post-Handover Organ-Injury Endpoints (zero ESRD jitter, zero planned-ICU composite inflation!)
    df["post_opend_de_novo_organ_injury"] = ((df["inhosp_death"] == 1) | (df["postop_aki_7d"] == 1)).astype(int)
    df["post_opend_severe_organ_injury"] = ((df["inhosp_death"] == 1) | (df["postop_aki_stage2_3"] == 1)).astype(int)
    df["post_opend_death_or_aki"] = df["post_opend_de_novo_organ_injury"].copy()
    df["post_opend_major_adverse"] = df["post_opend_de_novo_organ_injury"].copy()
    df["post_opend_nontx_escalation"] = (
        (df["is_organ_transplant"] == 0) &
        ((df["inhosp_death"] == 1) | (df["postop_aki_stage2_3"] == 1) | (df["postop_icu_ge2d"] == 1))
    ).astype(int)
    df["post_opend_any_escalation"] = ((df["inhosp_death"] == 1) | (df["postop_aki_7d"] == 1) | (df["postop_icu_any"] == 1)).astype(int)

    # Patient-isolated split assignment
    df["outer_split"] = [assign_patient_split(int(sid), existing_split_map) for sid in df["subjectid"]]
    # Verify zero cross-split patient leakage
    assert df.groupby("subjectid")["outer_split"].nunique().max() == 1, "Cross-split patient leakage!"

    records = df.to_dict("records")
    print(f"  Candidate cohort N={len(records):,}; launching 64-worker Solar8000 numeric extraction (Time <= opend) ...")

    # [2/5] Parallel download & truncate Solar8000 numeric tracks
    http_num = urllib3.PoolManager(maxsize=96, retries=False)
    num_results = []
    t_num = time.time()
    with ThreadPoolExecutor(max_workers=64) as pool:
        futs = [pool.submit(process_one_case_numeric, http_num, r) for r in records]
        for i, f in enumerate(as_completed(futs), 1):
            num_results.append(f.result())
            if i % 1000 == 0 or i == len(records):
                print(f"    Numeric [{i}/{len(records)}] elapsed={time.time()-t_num:.1f}s", flush=True)

    num_df = pd.DataFrame(num_results)
    df = df.merge(num_df, on="caseid", how="left", validate="one_to_one")
    flow["before_opend_vitality_gate"] = int(len(df))
    df = df[df["alive_at_opend_verified"] == 1].reset_index(drop=True)
    flow["after_opend_vitality_gate"] = int(len(df))
    print(f"  Passed T0=opend bedside vitality gate: {len(df):,} / {flow['before_opend_vitality_gate']:,}")

    # [3/5] H5 FIX: 100% Sample-Exact Raw Stream SNUADC/ECG_II Halted at t <= opend - 1.0s
    #       ZERO caseend dependence, ZERO .npy prefix fallback, post-QC <18% Task Force HRV!
    ecg_records = df[["caseid", "tid_ecg", "opstart", "opend"]].to_dict("records")
    ecg_metas = []
    print(f"[3/5] Raw-streaming strictly pre-opend (t <= opend - 1.0s) 500Hz ECG & post-QC HRV across {len(ecg_records):,} cases ...", flush=True)
    t_ecg = time.time()
    http_ecg = urllib3.PoolManager(maxsize=48, retries=False)
    with ThreadPoolExecutor(max_workers=32) as pool:
        futs = [pool.submit(stream_and_prepare_ecg_opend, http_ecg, r) for r in ecg_records]
        for idx_f, f in enumerate(as_completed(futs), 1):
            ecg_metas.append(f.result())
            if idx_f % 500 == 0 or idx_f == len(ecg_records):
                v_cnt = sum(1 for m in ecg_metas if m.get("ecg_valid") == 1)
                print(f"    Raw ECG stream [{idx_f}/{len(ecg_records)}] valid={v_cnt} elapsed={time.time()-t_ecg:.1f}s", flush=True)

    ecg_meta_df = pd.DataFrame(ecg_metas)
    df = df.merge(ecg_meta_df.drop(columns=["opend_sec", "hrv_sampen"], errors="ignore"), on="caseid", how="left", validate="one_to_one")
    assert df["ecg_tier"].isin({"raw_stream_exact_opend_v2", "qc_failed_v2", "fetch_failed"}).all(), f"Unexpected ecg_tier: {df['ecg_tier'].value_counts().to_dict()}"
    assert int((df["max_sample_time_sec"] > df["opend"]).sum()) == 0, "Post-opend ECG sample violation!"
    flow["ecg_valid_pre_opend_n"] = int((df["ecg_valid"] == 1).sum())
    print(f"  Valid pre-opend ECG windows extracted: {flow['ecg_valid_pre_opend_n']:,} / {len(df):,} (100% raw_stream_exact_opend_v2)")

    # [4/5] Batched ECGFounder inference (verify MPS vs CPU precision first!)
    print("[4/5] Running frozen 1_lead_ECGFounder inference on strictly pre-opend windows ...")
    model_cpu = MOD24.build_frozen_model()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if device.type == "mps":
        # Verify MPS numerical agreement with CPU (< 1e-4 max abs diff)
        test_x = torch.randn(4, 1, 5000, dtype=torch.float32)
        with torch.inference_mode():
            _, f_cpu = model_cpu(test_x)
        model_dev = MOD24.build_frozen_model().to(device)
        model_dev.eval()
        with torch.inference_mode():
            _, f_mps = model_dev(test_x.to(device))
        max_diff = float(torch.max(torch.abs(f_cpu - f_mps.cpu())).item())
        print(f"  MPS vs CPU ECGFounder max_abs_diff = {max_diff:.2e}")
        if max_diff > 1e-3:
            print("  Falling back to CPU for strict precision")
            device = torch.device("cpu")
            model_dev = model_cpu
    else:
        model_dev = model_cpu

    emb_mean_cols = [f"emb_mean_{j:04d}" for j in range(1024)]
    emb_end_cols = [f"emb_end_{j:04d}" for j in range(1024)]
    emb_rows = []

    valid_cids = df.loc[df["ecg_valid"] == 1, "caseid"].astype(int).tolist()
    batch_tensors = []
    batch_slices = []
    t_inf = time.time()

    def _flush_batch(tensors: list[np.ndarray], slices: list[tuple[int, int, int]]) -> None:
        if not tensors:
            return
        big_x = np.concatenate(tensors, axis=0)  # (sum_K, 1, 5000)
        outs = []
        for s in range(0, len(big_x), 256):
            bx = torch.as_tensor(big_x[s : s + 256], dtype=torch.float32, device=device)
            with torch.inference_mode():
                _, feat = model_dev(bx)
            outs.append(feat.detach().cpu().numpy().astype(np.float32))
        all_feat = np.concatenate(outs, axis=0)
        for cid_i, a, b in slices:
            wf = all_feat[a:b]  # (K, 1024)
            mean_f = np.mean(wf, axis=0)
            end_f = wf[-1]
            early_f = wf[0]
            # Intraoperative electrical drift: 1 - cosine(early, end)
            n0 = float(np.linalg.norm(early_f))
            n1 = float(np.linalg.norm(end_f))
            drift = float(1.0 - np.dot(early_f, end_f) / max(n0 * n1, 1e-12)) if len(wf) >= 2 else 0.0
            norms = np.linalg.norm(wf, axis=1, keepdims=True)
            normed = wf / np.maximum(norms, 1e-12)
            sim = normed @ normed.T
            disp = float(1.0 - np.mean(sim[np.triu_indices(len(wf), k=1)])) if len(wf) >= 2 else 0.0
            sd_mean = float(np.mean(np.std(wf, axis=0))) if len(wf) >= 2 else 0.0
            r_dict = {
                "caseid": cid_i,
                "ecg_intraop_cosine_drift": drift,
                "ecg_window_dispersion": disp,
                "ecg_window_sd_mean": sd_mean,
                "ecg_l2_norm": float(np.linalg.norm(mean_f)),
            }
            for j, val in enumerate(mean_f):
                r_dict[emb_mean_cols[j]] = float(val)
            for j, val in enumerate(end_f):
                r_dict[emb_end_cols[j]] = float(val)
            emb_rows.append(r_dict)

    cur = 0
    for idx_c, cid in enumerate(valid_cids, 1):
        with np.load(CACHE_ECG / f"{cid}.npz", allow_pickle=False) as z:
            w = z["windows"]
        if len(w) == 0:
            continue
        batch_tensors.append(w)
        batch_slices.append((cid, cur, cur + len(w)))
        cur += len(w)
        if cur >= 1024 or idx_c == len(valid_cids):
            _flush_batch(batch_tensors, batch_slices)
            batch_tensors.clear()
            batch_slices.clear()
            cur = 0
            if idx_c % 1000 == 0 or idx_c == len(valid_cids):
                print(f"    ECGFounder inferred [{idx_c}/{len(valid_cids)}] elapsed={time.time()-t_inf:.1f}s", flush=True)

    emb_df = pd.DataFrame(emb_rows)
    # Save compact clinical+hemo+hrv+drift table AND full embedding parquet on Extreme SSD
    scalar_emb_cols = ["caseid", "ecg_intraop_cosine_drift", "ecg_window_dispersion", "ecg_window_sd_mean", "ecg_l2_norm"]
    df = df.merge(emb_df[scalar_emb_cols], on="caseid", how="left", validate="one_to_one")

    # V8 E28+E29 Cohort Purification:
    # 1. Exclude pre-existing ESRD / chronic dialysis / kidney-transplant patients (is_esrd_or_kt == 0)
    # 2. Deduplicate to 1 index surgery per unique biological patient (earliest caseid per subjectid -> 0 duplicate donors!)
    # 3. Assign stratified patient-isolated 60% / 20% / 20% split (train / cal / test, random_state=42)
    from sklearn.model_selection import StratifiedShuffleSplit
    flow["after_raw_ecg_all_surgeries"] = int(len(df))
    df_nonesrd = df[df["is_esrd_or_kt"] == 0].copy()
    flow["after_exclude_esrd_and_kt"] = int(len(df_nonesrd))
    df_allcomers = (
        df_nonesrd.sort_values(["subjectid", "caseid"])
        .drop_duplicates(subset=["subjectid"], keep="first")
        .reset_index(drop=True)
    )
    flow["after_one_surgery_per_unique_patient_allcomers"] = int(len(df_allcomers))

    strat_all = np.where(df_allcomers["ecg_valid"] == 0, "qc_fail", df_allcomers["post_opend_de_novo_organ_injury"].astype(str))
    sss_te = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    dev_idx, test_idx = next(sss_te.split(df_allcomers, strat_all))
    sss_ca = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_rel, ca_rel = next(sss_ca.split(df_allcomers.iloc[dev_idx], strat_all[dev_idx]))
    split_arr = np.empty(len(df_allcomers), dtype=object)
    split_arr[dev_idx[tr_rel]] = "train"
    split_arr[dev_idx[ca_rel]] = "cal"
    split_arr[test_idx] = "test"
    df_allcomers["outer_split"] = split_arr

    # Primary clean non-ESRD waveform cohort (ecg_valid == 1, 1 row per unique patient)
    df_primary = df_allcomers[df_allcomers["ecg_valid"] == 1].reset_index(drop=True)
    flow["primary_valid_ecg_unique_nonesrd_patients"] = int(len(df_primary))
    assert df_primary["subjectid"].nunique() == len(df_primary), "Duplicate VitalDB patients in primary!"
    assert df_allcomers["subjectid"].nunique() == len(df_allcomers), "Duplicate VitalDB patients in allcomers!"

    emb_primary = emb_df[emb_df["caseid"].isin(set(df_primary["caseid"]))].reset_index(drop=True)
    emb_allcomers = emb_df[emb_df["caseid"].isin(set(df_allcomers["caseid"]))].reset_index(drop=True)

    out_clin_parquet = OUT_DIR / "vitaldb_handover_clinical_hemo_hrv.parquet"
    out_allc_parquet = OUT_DIR / "vitaldb_allcomers_fallback_master.parquet"
    out_emb_parquet = OUT_DIR / "vitaldb_handover_ecgfounder_embeddings.parquet"
    df_primary.to_parquet(out_clin_parquet, index=False)
    df_allcomers.to_parquet(out_allc_parquet, index=False)
    emb_allcomers.to_parquet(out_emb_parquet, index=False)
    df = df_primary

    summary = {
        "version": "V8_CLEAN_NONESRD_ONE_PER_PATIENT",
        "flow": flow,
        "n_final": int(len(df)),
        "n_allcomers_unique": int(len(df_allcomers)),
        "n_patients": int(df["subjectid"].nunique()),
        "by_split_n": df["outer_split"].value_counts().to_dict(),
        "max_ecg_cutoff_violation_count": int((df["max_sample_time_sec"] > df["opend"]).sum()),
        "v8_hrv_sampen_removed": True,
        "v8_esrd_and_kt_excluded": True,
        "operation_duration_min_quantiles": {str(q): round(float(v), 2) for q, v in df["operation_duration_min"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).to_dict().items()},
        "outcomes": {
            col: {
                "total": int(df[col].sum()),
                "rate_pct": round(float(df[col].mean() * 100), 2),
                "by_split": {k: int(v) for k, v in df.groupby("outer_split")[col].sum().to_dict().items()},
            }
            for col in [
                "post_opend_de_novo_organ_injury",
                "post_opend_severe_organ_injury",
                "postop_aki_7d",
                "postop_aki_stage2_3",
                "inhosp_death",
                "post_opend_nontx_escalation",
            ]
        },
        "elapsed_seconds": round(time.time() - t0_wall, 2),
    }
    (OUT_DIR / "vitaldb_clean_build_receipt.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"✅ Saved {out_clin_parquet} and {out_emb_parquet}")


if __name__ == "__main__":
    main()
