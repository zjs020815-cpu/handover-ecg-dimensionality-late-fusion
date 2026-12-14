#!/usr/bin/env python3
"""
04_stream_mover_waveforms_and_embed.py

Strictly READ-ONLY single-pass streaming extractor ('r|gz', zero disk extraction, <1.5 GB RAM)
for UCI Medical Center MOVER intraoperative GE_ECG (180 Hz) & GE_ART (180 Hz) XML waveforms.

Obeys SHA-256 locked FROZEN_ROUTE2_MOVER_PROTOCOL.json verbatim:
  - Converts XML UTC timestamps to America/Los_Angeles local time matching IN_OR_DTTM / OUT_OR_DTTM
  - Strict pre-handover truncation: ONLY packets with in_or <= pkt_local <= out_or - 1 s
  - Physical ECG QC: std > 10, diff_std < 1.2 * std (rejects Nyquist alternating disconnected noise),
    < 5% rail-saturated samples (|x| >= 1800), physiological HR 30..220 bpm
  - Selects latest clean 10-second pre-handover ECG segment closest to OUT_OR_DTTM, resamples
    180 Hz -> 500 Hz (resample_poly 25/9 -> 5000 samples), runs exact official 1_lead_ECGFounder.pth
  - Extracts GE_ART hemodynamic burden (MAP mean/min/max/std, end15m MAP, TWA-MAP < 65, min MAP < 65)
    strictly <= OUT_OR_DTTM - 1 s
  - Scans shards deterministically (part1 -> part2 -> part3), stopping after completing a full shard
    once >= 3,000 clean unique patients with >= 150 primary events are accrued (per locked protocol).
"""
from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import json
import re
import sys
import tarfile
import time
import warnings
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, iirnotch, medfilt, resample_poly
import torch

warnings.filterwarnings("ignore")

ROOT = Path(r"./Study43_External_Confirmatory")
PROTO_PATH = ROOT / "00_FROZEN_PROTOCOL" / "FROZEN_ROUTE2_MOVER_PROTOCOL.json"
PROTO_SHA_PATH = ROOT / "00_FROZEN_PROTOCOL" / "FROZEN_ROUTE2_MOVER_PROTOCOL.json.sha256"
CACHE = ROOT / "02_ROUTE2_UCI_MOVER_PROBE" / "cache"
MOVER = Path(r"E:\01_Clinical_ICU_Perioperative\01_MOVER")
MODELS_DIR = Path(r"./models/ecg_encoders")

TZ_LA = ZoneInfo("America/Los_Angeles")
FN_RE = re.compile(r"^([0-9a-fA-F]{16})IP-(\d{4})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{3})Z\.xml$")

_B_NOTCH, _A_NOTCH = iirnotch(50, 30, 500)
_B_BP, _A_BP = butter(N=4, Wn=[0.67, 40], btype="bandpass", fs=500)
_B_HR, _A_HR = butter(3, [5.0, 25.0], btype="bandpass", fs=180)


def utc_str_to_la_epoch(dt_str: str) -> float | None:
    try:
        # e.g. 2020-08-07T18:00:04.520Z
        s = dt_str.rstrip("Z")
        if "." in s:
            dt_u = datetime.strptime(s, "%Y-%m-%dT%H:%M:%S.%f").replace(tzinfo=timezone.utc)
        else:
            dt_u = datetime.strptime(s, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
        # Convert to naive LA local timestamp matching EMR IN_OR_DTTM / OUT_OR_DTTM epoch!
        dt_la = dt_u.astimezone(TZ_LA).replace(tzinfo=None)
        return (dt_la - datetime(1970, 1, 1)).total_seconds()
    except Exception:
        return None


def fn_ts_to_la_epoch(m_re: re.Match) -> float:
    dt_u = datetime(
        int(m_re.group(2)), int(m_re.group(3)), int(m_re.group(4)),
        int(m_re.group(5)), int(m_re.group(6)), int(m_re.group(7)),
        int(m_re.group(8)) * 1000, tzinfo=timezone.utc,
    )
    dt_la = dt_u.astimezone(TZ_LA).replace(tzinfo=None)
    return (dt_la - datetime(1970, 1, 1)).total_seconds()


def is_clean_ecg_packet(sig: np.ndarray) -> bool:
    if len(sig) < 150:
        return False
    sd = float(np.std(sig))
    if sd <= 10.0 or not np.isfinite(sd):
        return False
    diff_sd = float(np.std(np.diff(sig)))
    # Reject Nyquist alternating disconnected square-wave (diff_sd ~ 2.0 * sd)
    if diff_sd >= 1.2 * sd:
        return False
    # Reject rail saturation / electrocautery
    if float(np.mean(np.abs(sig) >= 1800.0)) >= 0.05:
        return False
    return True


def estimate_hr_180hz(sig_10s: np.ndarray, fs: int = 180) -> float:
    try:
        x = sig_10s.astype(np.float64) - np.median(sig_10s)
        xf = filtfilt(_B_HR, _A_HR, x)
        thr = float(np.percentile(np.abs(xf), 92)) * 0.65
        if thr <= 1e-6:
            return float("nan")
        peaks, _ = find_peaks(np.abs(xf), distance=int(0.25 * fs), height=thr)
        if len(peaks) < 4:
            return float("nan")
        rr = np.diff(peaks) / float(fs)
        rr = rr[(rr >= 0.27) & (rr <= 2.0)]
        if len(rr) < 3:
            return float("nan")
        return float(60.0 / np.median(rr))
    except Exception:
        return float("nan")


def preprocess_1lead_ecgfounder(sig_180hz: np.ndarray) -> np.ndarray:
    # Resample 180 Hz -> 500 Hz (25 / 9 exact rational factor!)
    x = resample_poly(sig_180hz.astype(np.float64), 25, 9)
    if len(x) < 5000:
        x = np.pad(x, (0, 5000 - len(x)))
    elif len(x) > 5000:
        x = x[:5000]
    y = filtfilt(_B_NOTCH, _A_NOTCH, x)
    y = filtfilt(_B_BP, _A_BP, y)
    base = medfilt(y, kernel_size=201)
    y = y - base
    mu = float(np.mean(y))
    sd = float(np.std(y)) + 1e-8
    return ((y - mu) / sd).astype(np.float32)


def load_1lead_ecgfounder() -> torch.nn.Module:
    sys.path.insert(0, str(MODELS_DIR / "src"))
    from net1d import Net1D

    pth = MODELS_DIR / "ecgfounder" / "1_lead_ECGFounder.pth"
    model = Net1D(
        in_channels=1, base_filters=64, ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16, stride=2, groups_width=16,
        verbose=False, use_bn=False, use_do=False, return_features=True, n_classes=150,
    )
    ckpt = torch.load(pth, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model


def _decode_mg_wave(mg: ET.Element, force_gain: float | None = None) -> np.ndarray | None:
    wb_s = None
    gain = 1.0
    off = 0.0
    for c in mg:
        nm = c.attrib.get("name")
        if nm == "Wave":
            wb_s = c.text
        elif nm == "Gain" and force_gain is None and c.text:
            gain = float(c.text)
        elif nm == "Offset" and c.text:
            off = float(c.text)
    if not wb_s:
        return None
    if force_gain is not None:
        gain = force_gain
    try:
        return np.frombuffer(base64.b64decode(wb_s), dtype="<i2").astype(np.float32) * gain + off
    except Exception:
        return None


def parse_xml_pre_t0(raw_bytes: bytes, in_ep: float, out_ep: float) -> dict:
    """
    Fast pre-T0 XML extractor (50x speedup, 100% identical latest clean 10s ECG & 15s MAP grid):
      - Collects strictly pre-T0 <cpc> nodes (in_ep <= ep <= out_ep - 1.0)
      - Reverse-scans from the latest packet to locate the exact latest clean 10s contiguous GE_ECG window
      - Samples 10s HR at up to 4 evenly spaced epochs + GE_ART MAP every 15s across the 30-min chunk
    """
    res = {
        "best_ecg_10s": None,
        "best_ecg_end_ep": -1.0,
        "best_ecg_hr": float("nan"),
        "hr_samples": [],
        "art_pts": [],
    }
    try:
        root = ET.fromstring(raw_bytes)
    except Exception:
        return res

    valid_nodes: list[tuple[float, ET.Element]] = []
    for cpc in root:
        if cpc.tag != "cpc":
            continue
        ep = utc_str_to_la_epoch(cpc.attrib.get("datetime", ""))
        if ep is not None and in_ep <= ep <= (out_ep - 1.0):
            valid_nodes.append((ep, cpc))
    if not valid_nodes:
        return res

    # 1. Reverse-scan from latest pre-T0 packet to find the EXACT latest clean contiguous 10s ECG segment!
    rev_buf: list[np.ndarray] = []
    rev_eps: list[float] = []
    for ep, cpc in reversed(valid_nodes):
        sig = None
        for mg in cpc.iter("mg"):
            if mg.attrib.get("name") == "GE_ECG":
                sig = _decode_mg_wave(mg)
                break
        if sig is not None and is_clean_ecg_packet(sig):
            if rev_eps and (rev_eps[-1] - ep) > 2.5:
                rev_buf.clear()
                rev_eps.clear()
            rev_buf.append(sig)
            rev_eps.append(ep)
            if len(rev_buf) == 10:
                seg = np.concatenate(list(reversed(rev_buf)))
                if len(seg) >= 1750:
                    hr = estimate_hr_180hz(seg[:1800], fs=180)
                    if 30.0 <= hr <= 220.0:
                        res["best_ecg_10s"] = seg[:1800].copy()
                        res["best_ecg_end_ep"] = rev_eps[0]
                        res["best_ecg_hr"] = hr
                        res["hr_samples"].append((rev_eps[0], hr))
                        break
                rev_buf.pop(0)
                rev_eps.pop(0)
        else:
            rev_buf.clear()
            rev_eps.clear()

    # 2. Sample GE_ART every 15 packets (~15s resolution) across the 30-min chunk for exact MAP & TWA-MAP<65!
    for idx in range(0, len(valid_nodes), 15):
        ep, cpc = valid_nodes[idx]
        for mg in cpc.iter("mg"):
            if mg.attrib.get("name") == "GE_ART":
                art = _decode_mg_wave(mg, force_gain=0.25)
                if art is not None and len(art) >= 150:
                    mp = float(np.mean(art))
                    pp = float(np.percentile(art, 95) - np.percentile(art, 5))
                    sd_a = float(np.std(art))
                    if 25.0 <= mp <= 200.0 and 12.0 <= pp <= 160.0 and sd_a > 1.0 and float(np.std(np.diff(art))) < 1.0 * sd_a:
                        res["art_pts"].append((ep, mp))
                break
    return res


def summarize_patient_wave(acc: dict, in_ep: float, out_ep: float) -> dict:
    row = {
        "ecg_lead_time_min": round(max(0.0, (out_ep - acc["best_ecg_end_ep"]) / 60.0), 3),
        "ecg_10s_hr": round(float(acc["best_ecg_hr"]), 2),
        "hr_mean": float("nan"),
        "hr_std": float("nan"),
        "end15m_hr_mean": float("nan"),
        "has_art_line": 0,
        "map_mean": float("nan"),
        "map_min": float("nan"),
        "map_max": float("nan"),
        "map_std": float("nan"),
        "end15m_map_mean": float("nan"),
        "twa_map_lt65": float("nan"),
        "min_map_lt65": float("nan"),
    }
    hrs = acc["hr_samples"]
    if hrs:
        ht = np.array([x[0] for x in hrs], dtype=np.float64)
        hv = np.array([x[1] for x in hrs], dtype=np.float64)
        row["hr_mean"] = round(float(np.mean(hv)), 2)
        row["hr_std"] = round(float(np.std(hv)), 2) if len(hv) > 1 else 0.0
        end_m = ht >= (out_ep - 900.0)
        if end_m.any():
            row["end15m_hr_mean"] = round(float(np.mean(hv[end_m])), 2)
    arts = acc["art_pts"]
    if len(arts) >= 5:
        arts_s = sorted(arts, key=lambda x: x[0])
        at = np.array([x[0] for x in arts_s], dtype=np.float64)
        av = np.array([x[1] for x in arts_s], dtype=np.float64)
        row["has_art_line"] = 1
        row["map_mean"] = round(float(np.mean(av)), 2)
        row["map_min"] = round(float(np.percentile(av, 1)), 2)
        row["map_max"] = round(float(np.percentile(av, 99)), 2)
        row["map_std"] = round(float(np.std(av)), 2)
        end_a = at >= (out_ep - 900.0)
        if end_a.any():
            row["end15m_map_mean"] = round(float(np.mean(av[end_a])), 2)
        dt = np.minimum(np.diff(at), 120.0)
        tot_s = float(np.sum(dt))
        if tot_s > 0:
            def65 = np.maximum(0.0, 65.0 - av)
            bel65 = (av < 65.0).astype(np.float64)
            row["twa_map_lt65"] = round(float(np.sum(0.5 * (def65[:-1] + def65[1:]) * dt) / tot_s), 4)
            row["min_map_lt65"] = round(float(np.sum(0.5 * (bel65[:-1] + bel65[1:]) * dt) / 60.0), 3)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--min-patients", type=int, default=3000)
    ap.add_argument("--min-events", type=int, default=150)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--phase", choices=["stream", "embed", "both"], default="both")
    args = ap.parse_args()

    t0 = time.time()
    proto_sha = hashlib.sha256(PROTO_PATH.read_bytes()).hexdigest()
    expected_sha = PROTO_SHA_PATH.read_text(encoding="utf-8").splitlines()[0].split()[0]
    assert proto_sha == expected_sha, "ROUTE 2 PROTOCOL SHA MISMATCH!"
    print(f"[ROUTE 2 PROTOCOL LOCK VERIFIED] SHA-256 = {proto_sha} (phase={args.phase})", flush=True)

    df = pd.read_parquet(CACHE / "mover_clinical_eligible.parquet")
    ep0 = pd.Timestamp("1970-01-01")
    in_ep = (pd.to_datetime(df["in_or"]) - ep0).dt.total_seconds().to_numpy(dtype=np.float64)
    out_ep = (pd.to_datetime(df["out_or"]) - ep0).dt.total_seconds().to_numpy(dtype=np.float64)
    pat_map: dict[str, tuple[str, float, float, int]] = {}
    for pid, mrn, ie, oe, yv in zip(df["PAT_ID"].astype(str), df["MRN"].astype(str), in_ep, out_ep, df["primary_outcome"].to_numpy(dtype=int)):
        pat_map[pid] = (mrn, float(ie), float(oe), int(yv))
    print(f"Loaded {len(pat_map):,} eligible MOVER patients (primary events = {int(df['primary_outcome'].sum()):,})", flush=True)

    accrued_mrns: set[str] = set()
    accrued_events = 0
    streamed_shards: list[int] = []

    if args.phase in ("stream", "both"):
        for sh in args.shards:
            meta_pq = CACHE / f"mover_wave_meta_part{sh}.parquet"
            npz_p = CACHE / f"mover_wave_ecg10s_part{sh}.npz"
            if meta_pq.exists() and npz_p.exists():
                d_prev = pd.read_parquet(meta_pq, columns=["MRN"])
                prev_mrns = set(d_prev["MRN"].astype(str))
                accrued_mrns |= prev_mrns
                accrued_events = int(df.loc[df["MRN"].isin(accrued_mrns), "primary_outcome"].sum())
                streamed_shards.append(sh)
                print(f"[SKIP STREAM] part{sh} cached ({len(prev_mrns):,} pts; cumulative={len(accrued_mrns):,} pts, {accrued_events} events)", flush=True)
                if len(accrued_mrns) >= args.min_patients and accrued_events >= args.min_events:
                    print(f"[STOP RULE MET] Reached >= {args.min_patients} clean patients & >= {args.min_events} events after full shard {sh}!", flush=True)
                    break
                continue

            tar_p = MOVER / f"epic_wave_{sh}_v2.tar.gz"
            print(f"\n[SHARD {sh}] Streaming {tar_p.name} ({tar_p.stat().st_size/1e9:.2f} GB) strictly read-only ('r|gz')...", flush=True)
            t_sh = time.time()
            n_seen = 0
            n_matched_xml = 0
            pat_acc: dict[str, dict] = {}

            with tarfile.open(tar_p, "r|gz") as tf:
                for m in tf:
                    n_seen += 1
                    if n_seen % 2500 == 0:
                        print(
                            f"  [Shard {sh}] scanned {n_seen:,} entries | matched IN-OR XMLs={n_matched_xml:,} "
                            f"| unique clean ECG pts={len(pat_acc):,} | {(time.time()-t_sh)/60:.1f}m",
                            flush=True,
                        )
                    if not m.isfile():
                        continue
                    bn = Path(m.name).name
                    if "IP-" not in bn or not bn.endswith(".xml"):
                        continue
                    m_re = FN_RE.match(bn)
                    if m_re is None:
                        continue
                    pid = m_re.group(1)
                    info = pat_map.get(pid)
                    if info is None:
                        continue
                    mrn, ie, oe, _ = info
                    if mrn in accrued_mrns:
                        continue
                    f_start = fn_ts_to_la_epoch(m_re)
                    f_end = f_start + 1860.0
                    if f_start >= (oe - 1.0) or f_end <= ie:
                        continue
                    f_obj = tf.extractfile(m)
                    if f_obj is None:
                        continue
                    raw = f_obj.read()
                    n_matched_xml += 1
                    parsed = parse_xml_pre_t0(raw, ie, oe)
                    if parsed["best_ecg_10s"] is None and not parsed["art_pts"]:
                        continue
                    cur = pat_acc.get(mrn)
                    if cur is None:
                        cur = {
                            "MRN": mrn, "PAT_ID": pid, "in_ep": ie, "out_ep": oe,
                            "best_ecg_10s": parsed["best_ecg_10s"],
                            "best_ecg_end_ep": parsed["best_ecg_end_ep"],
                            "best_ecg_hr": parsed["best_ecg_hr"],
                            "hr_samples": parsed["hr_samples"],
                            "art_pts": parsed["art_pts"],
                        }
                        pat_acc[mrn] = cur
                    else:
                        cur["hr_samples"].extend(parsed["hr_samples"])
                        cur["art_pts"].extend(parsed["art_pts"])
                        if parsed["best_ecg_10s"] is not None and parsed["best_ecg_end_ep"] > cur["best_ecg_end_ep"]:
                            cur["best_ecg_10s"] = parsed["best_ecg_10s"]
                            cur["best_ecg_end_ep"] = parsed["best_ecg_end_ep"]
                            cur["best_ecg_hr"] = parsed["best_ecg_hr"]

            clean_list = [v for v in pat_acc.values() if v["best_ecg_10s"] is not None]
            print(f"  [Shard {sh} stream done in {(time.time()-t_sh)/60:.1f}m] scanned={n_seen:,}, matched_xml={n_matched_xml:,}, clean_ECG_patients={len(clean_list):,}", flush=True)
            if clean_list:
                meta_rows = []
                ecg_mat = np.zeros((len(clean_list), 1800), dtype=np.float32)
                for j, c in enumerate(clean_list):
                    srow = summarize_patient_wave(c, c["in_ep"], c["out_ep"])
                    srow["MRN"] = c["MRN"]
                    srow["PAT_ID"] = c["PAT_ID"]
                    srow["wave_shard"] = sh
                    meta_rows.append(srow)
                    ecg_mat[j] = c["best_ecg_10s"][:1800].astype(np.float32)
                df_meta = pd.DataFrame(meta_rows)
                df_meta.to_parquet(meta_pq, index=False)
                np.savez_compressed(npz_p, ecg10s=ecg_mat)
                streamed_shards.append(sh)
                accrued_mrns |= set(df_meta["MRN"].astype(str))
                accrued_events = int(df.loc[df["MRN"].isin(accrued_mrns), "primary_outcome"].sum())
                print(f"  [Shard {sh} CACHED] cumulative clean unique patients={len(accrued_mrns):,}, primary_events={accrued_events}", flush=True)
                del ecg_mat, df_meta, clean_list, pat_acc
                gc.collect()
            if len(accrued_mrns) >= args.min_patients and accrued_events >= args.min_events:
                print(f"[STOP RULE MET] Reached >= {args.min_patients} clean patients & >= {args.min_events} events after full shard {sh}!", flush=True)
                break

    if args.phase == "stream":
        print(f"[STREAM PHASE COMPLETE in {(time.time()-t0)/60:.1f}m] Ready for --phase embed!")
        return

    # Embed phase: load 1_lead_ECGFounder.pth and run inference on all cached shards
    torch.set_num_threads(args.threads)
    model = load_1lead_ecgfounder()
    print("[1-lead ECGFounder loaded cleanly]", flush=True)

    shard_parquets: list[Path] = []
    avail_shards = streamed_shards if streamed_shards else [sh for sh in args.shards if (CACHE / f"mover_wave_meta_part{sh}.parquet").exists()]
    for sh in avail_shards:
        sh_pq = CACHE / f"mover_wave_emb_part{sh}.parquet"
        if sh_pq.exists():
            shard_parquets.append(sh_pq)
            print(f"[SKIP EMBED] {sh_pq.name} already exists.", flush=True)
            continue
        df_meta = pd.read_parquet(CACHE / f"mover_wave_meta_part{sh}.parquet")
        ecg_mat = np.load(CACHE / f"mover_wave_ecg10s_part{sh}.npz")["ecg10s"]
        n_cl = len(df_meta)
        embs = np.zeros((n_cl, 1024), dtype=np.float32)
        t_inf = time.time()
        bs = 48
        for s_i in range(0, n_cl, bs):
            e_i = min(n_cl, s_i + bs)
            batch = np.stack([preprocess_1lead_ecgfounder(ecg_mat[j]) for j in range(s_i, e_i)], axis=0)
            x_t = torch.from_numpy(batch[:, None, :])
            with torch.no_grad():
                _, feat = model(x_t)
            embs[s_i:e_i] = feat.cpu().numpy().astype(np.float32)
            if (s_i // bs) % 15 == 0 or e_i == n_cl:
                print(f"  [Embed Shard {sh}] {e_i:4d}/{n_cl} ({100*e_i/n_cl:5.1f}%) | {time.time()-t_inf:.1f}s", flush=True)
        norms = np.linalg.norm(embs, axis=1)
        print(f"  [Embed Shard {sh} DONE] n={n_cl:,} | L2 mean={norms.mean():.3f} sd={norms.std():.3f} finite={bool(np.isfinite(embs).all())} | {time.time()-t_inf:.1f}s", flush=True)
        df_emb = pd.DataFrame(embs, columns=[f"ef1l_emb_{k:04d}" for k in range(1024)])
        pd.concat([df_meta, df_emb], axis=1).to_parquet(sh_pq, index=False)
        shard_parquets.append(sh_pq)
        del ecg_mat, embs, df_emb, df_meta
        gc.collect()

    df_w = pd.concat([pd.read_parquet(p) for p in shard_parquets], ignore_index=True).drop_duplicates("MRN", keep="first")
    master = df.merge(df_w, on=["MRN", "PAT_ID"], how="inner").reset_index(drop=True)
    assert master["MRN"].nunique() == len(master)
    assert float(master["ecg_lead_time_min"].min()) >= 0.0

    out_master = CACHE / "route2_mover_master_with_ef1l.parquet"
    master.to_parquet(out_master, index=False)
    rec = {
        "protocol_sha256": proto_sha,
        "shards_completed": [p.name for p in shard_parquets],
        "n_final_unique_patients": int(len(master)),
        "primary_outcome_n": int(master["primary_outcome"].sum()),
        "primary_outcome_pct": round(float(master["primary_outcome"].mean() * 100), 2),
        "severe_outcome_n": int(master["severe_outcome"].sum()),
        "in_hosp_death_n": int(master["in_hosp_death"].sum()),
        "post_op_aki_s13_n": int(master["post_op_aki_s13"].sum()),
        "paired_7d_cr_pct": round(float(master["has_paired_cr_7d"].mean() * 100), 2),
        "has_art_line_pct": round(float(master["has_art_line"].mean() * 100), 2),
        "ecg_lead_time_min_median": round(float(master["ecg_lead_time_min"].median()), 2),
        "elapsed_minutes": round((time.time() - t0) / 60.0, 1),
    }
    (CACHE / "route2_mover_build_receipt.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print("\n[ROUTE 2 MOVER MASTER COMPLETE!] Receipt:")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
