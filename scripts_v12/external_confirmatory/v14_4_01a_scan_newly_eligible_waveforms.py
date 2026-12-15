#!/usr/bin/env python3
# Archived V14.4 (v4.4.1) read-only 3-shard waveform recovery script for the 72 newly eligible blood-only MOVER patients (15 matched).
"""
v14_4_01a_scan_72_newly_eligible_waveforms.py

Strictly READ-ONLY parallel 3-shard streaming waveform scanner for the exact patients
newly eligible after removing non-blood (urine / body fluid) creatinine LOINCs:
  - 72 patients newly eligible under Rule A (Serum/Plasma 2160-0 + Whole Blood 38483-4)
  - Plus 32 additional patients newly eligible under Rule B (Strict Serum 2160-0 only) -> 104 total PAT_IDs
Uses the EXACT XML parsing, physical ECG QC, GE_ART MAP extraction, and 1-Lead ECGFounder
embedding pipeline from 04_stream_mover_waveforms_and_embed.py verbatim!
"""
from __future__ import annotations

import base64
import concurrent.futures
import gc
import json
import os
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

warnings.filterwarnings("ignore")

MOVER = Path(os.environ.get("STUDY43_MOVER_RAW_DIR", "data/mover"))
MODELS_DIR = Path(os.environ.get("STUDY43_ECG_ENCODERS_DIR", "models/ecg_encoders"))
OUT_DIR = Path(os.environ.get("STUDY43_V14_4_MOVER_DIR", "work/v14_4_blood_only_mover"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR = Path(os.environ.get("STUDY43_AUDIT_DIR", "work/v14_4_audit"))

TZ_LA = ZoneInfo("America/Los_Angeles")
FN_RE = re.compile(r"^([0-9a-fA-F]{16})IP-(\d{4})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{3})Z\.xml$")

_B_NOTCH, _A_NOTCH = iirnotch(50, 30, 500)
_B_BP, _A_BP = butter(N=4, Wn=[0.67, 40], btype="bandpass", fs=500)
_B_HR, _A_HR = butter(3, [5.0, 25.0], btype="bandpass", fs=180)


def utc_str_to_la_epoch(dt_str: str) -> float | None:
    try:
        s = dt_str.rstrip("Z")
        if "." in s:
            dt_u = datetime.strptime(s, "%Y-%m-%dT%H:%M:%S.%f").replace(tzinfo=timezone.utc)
        else:
            dt_u = datetime.strptime(s, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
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
    if diff_sd >= 1.2 * sd:
        return False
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
    valid_nodes = []
    for cpc in root:
        if cpc.tag != "cpc":
            continue
        ep = utc_str_to_la_epoch(cpc.attrib.get("datetime", ""))
        if ep is not None and in_ep <= ep <= (out_ep - 1.0):
            valid_nodes.append((ep, cpc))
    if not valid_nodes:
        return res

    rev_buf, rev_eps = [], []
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


def preprocess_1lead_ecgfounder(sig_180hz: np.ndarray) -> np.ndarray:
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


def scan_one_shard(sh: int, pat_map: dict[str, tuple[str, float, float]]) -> dict:
    t_sh = time.time()
    tar_p = MOVER / f"epic_wave_{sh}_v2.tar.gz"
    n_seen = 0
    n_pat_xml_any = 0
    n_inor_xml = 0
    pat_any_mrns: set[str] = set()
    pat_inor_mrns: set[str] = set()
    pat_acc: dict[str, dict] = {}

    with tarfile.open(tar_p, "r|gz", bufsize=4 * 1024 * 1024) as tf:
        for m in tf:
            n_seen += 1
            if n_seen % 5000 == 0:
                print(
                    f"  [Shard {sh}] scanned {n_seen:,} entries | any_xml={n_pat_xml_any} | inOR_xml={n_inor_xml} "
                    f"| clean_pts={len(pat_acc)} | {(time.time()-t_sh)/60:.1f}m",
                    flush=True,
                )
            if not m.isfile():
                continue
            bn = Path(m.name).name
            m_re = FN_RE.match(bn)
            if m_re is None:
                continue
            pid = m_re.group(1)
            info = pat_map.get(pid)
            if info is None:
                continue
            mrn, ie, oe = info
            n_pat_xml_any += 1
            pat_any_mrns.add(mrn)
            f_ep = fn_ts_to_la_epoch(m_re)
            # Keep exact +/- 2100s window matching 04_stream_mover_waveforms_and_embed.py
            if (f_ep + 2100.0) < ie or f_ep > (oe + 300.0):
                continue
            f_obj = tf.extractfile(m)
            if f_obj is None:
                continue
            raw = f_obj.read()
            n_inor_xml += 1
            pat_inor_mrns.add(mrn)
            parsed = parse_xml_pre_t0(raw, ie, oe)
            if parsed["best_ecg_10s"] is None and not parsed["art_pts"]:
                continue
            cur = pat_acc.get(mrn)
            if cur is None:
                pat_acc[mrn] = {
                    "MRN": mrn, "PAT_ID": pid, "in_ep": ie, "out_ep": oe,
                    "best_ecg_10s": parsed["best_ecg_10s"],
                    "best_ecg_end_ep": parsed["best_ecg_end_ep"],
                    "best_ecg_hr": parsed["best_ecg_hr"],
                    "hr_samples": parsed["hr_samples"],
                    "art_pts": parsed["art_pts"],
                }
            else:
                cur["hr_samples"].extend(parsed["hr_samples"])
                cur["art_pts"].extend(parsed["art_pts"])
                if parsed["best_ecg_10s"] is not None and parsed["best_ecg_end_ep"] > cur["best_ecg_end_ep"]:
                    cur["best_ecg_10s"] = parsed["best_ecg_10s"]
                    cur["best_ecg_end_ep"] = parsed["best_ecg_end_ep"]
                    cur["best_ecg_hr"] = parsed["best_ecg_hr"]

    clean_list = [v for v in pat_acc.values() if v["best_ecg_10s"] is not None]
    meta_rows = []
    ecg_list = []
    for c in clean_list:
        srow = summarize_patient_wave(c, c["in_ep"], c["out_ep"])
        srow["MRN"] = c["MRN"]
        srow["PAT_ID"] = c["PAT_ID"]
        srow["wave_shard"] = sh
        meta_rows.append(srow)
        ecg_list.append(c["best_ecg_10s"][:1800].astype(np.float32))

    if meta_rows:
        pd.DataFrame(meta_rows).to_parquet(OUT_DIR / f"newly_elig_wave_meta_part{sh}.parquet", index=False)
        np.savez_compressed(OUT_DIR / f"newly_elig_wave_ecg10s_part{sh}.npz", ecg10s=np.stack(ecg_list, axis=0))

    elapsed_m = round((time.time() - t_sh) / 60.0, 2)
    print(
        f"[SHARD {sh} DONE in {elapsed_m}m] entries={n_seen:,} | pat_any_mrns={len(pat_any_mrns)} "
        f"| pat_inOR_mrns={len(pat_inor_mrns)} | clean_ECG_pts={len(clean_list)}",
        flush=True,
    )
    return {
        "shard": sh,
        "entries_scanned": n_seen,
        "n_pat_xml_any": n_pat_xml_any,
        "n_inor_xml": n_inor_xml,
        "pat_any_mrns": sorted(pat_any_mrns),
        "pat_inor_mrns": sorted(pat_inor_mrns),
        "clean_mrns": [r["MRN"] for r in meta_rows],
        "elapsed_min": elapsed_m,
    }


def main() -> None:
    t0 = time.time()
    ne_a = pd.read_csv(AUDIT_DIR / "mover_newly_eligible_ruleA.csv")
    ne_a["MRN"] = ne_a["MRN"].astype(str)
    ne_a["PAT_ID"] = ne_a["PAT_ID"].astype(str)
    ep0 = pd.Timestamp("1970-01-01")
    in_ep = (pd.to_datetime(ne_a["in_or"]) - ep0).dt.total_seconds().to_numpy(dtype=np.float64)
    out_ep = (pd.to_datetime(ne_a["out_or"]) - ep0).dt.total_seconds().to_numpy(dtype=np.float64)
    pat_map = {
        pid: (mrn, float(ie), float(oe))
        for pid, mrn, ie, oe in zip(ne_a["PAT_ID"], ne_a["MRN"], in_ep, out_ep)
    }
    print(f"=== SCANNING ALL 3 MOVER WAVEFORM SHARDS FOR {len(pat_map)} RULE-A NEWLY ELIGIBLE PAT_IDs ===", flush=True)

    # Run all 3 shards concurrently across 3 worker processes on the USB SSD!
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(scan_one_shard, sh, pat_map): sh for sh in (1, 2, 3)}
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda x: x["shard"])

    # Combine matched clean patients across shards (same dedup order: shard 1 -> 2 -> 3)
    meta_parts, ecg_parts = [], []
    for sh in (1, 2, 3):
        mp = OUT_DIR / f"newly_elig_wave_meta_part{sh}.parquet"
        ep = OUT_DIR / f"newly_elig_wave_ecg10s_part{sh}.npz"
        if mp.exists() and ep.exists():
            dm = pd.read_parquet(mp)
            em = np.load(ep)["ecg10s"]
            meta_parts.append(dm)
            ecg_parts.append(em)

    n_matched_clean = 0
    if meta_parts:
        df_m = pd.concat(meta_parts, ignore_index=True)
        ecg_all = np.concatenate(ecg_parts, axis=0)
        keep_mask = ~df_m["MRN"].duplicated(keep="first")
        df_m = df_m.loc[keep_mask].reset_index(drop=True)
        ecg_all = ecg_all[keep_mask.to_numpy()]
        n_matched_clean = len(df_m)
        print(f"\n[EMBED] Embedding {n_matched_clean} newly eligible clean ECGs with official 1_lead_ECGFounder.pth...", flush=True)
        import torch
        torch.set_num_threads(2)
        sys.path.insert(0, str(MODELS_DIR / "src"))
        from net1d import Net1D
        model = Net1D(
            in_channels=1, base_filters=64, ratio=1,
            filter_list=[64, 160, 160, 400, 400, 1024, 1024],
            m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
            kernel_size=16, stride=2, groups_width=16,
            verbose=False, use_bn=False, use_do=False, return_features=True, n_classes=150,
        )
        ckpt = torch.load(MODELS_DIR / "ecgfounder" / "1_lead_ECGFounder.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt, strict=False)
        model.eval()
        batch = np.stack([preprocess_1lead_ecgfounder(ecg_all[j]) for j in range(n_matched_clean)], axis=0)
        with torch.no_grad():
            _, feat = model(torch.from_numpy(batch[:, None, :]))
        embs = feat.cpu().numpy().astype(np.float32)
        assert np.isfinite(embs).all(), "Non-finite embeddings!"
        df_emb = pd.DataFrame(embs, columns=[f"ef1l_emb_{k:04d}" for k in range(1024)])
        pd.concat([df_m, df_emb], axis=1).to_parquet(OUT_DIR / "newly_elig_wave_emb_all.parquet", index=False)
        np.savez_compressed(OUT_DIR / "newly_elig_wave_ecg10s_all.npz", ecg10s=ecg_all)
        print(f"  Saved {n_matched_clean} embedded newly eligible patients (L2 mean={np.linalg.norm(embs, axis=1).mean():.3f})!", flush=True)

    rec = {
        "n_target_newly_eligible_ruleA": len(pat_map),
        "n_unique_with_any_xml": len(set().union(*[set(r["pat_any_mrns"]) for r in results])),
        "n_unique_with_inor_xml": len(set().union(*[set(r["pat_inor_mrns"]) for r in results])),
        "n_unique_clean_ecg_matched": n_matched_clean,
        "shard_details": results,
        "total_elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (OUT_DIR / "newly_elig_72_waveform_scan_receipt.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"\n[DONE 72-PATIENT WAVEFORM SCAN in {rec['total_elapsed_min']}m] clean_matched={n_matched_clean}", flush=True)


if __name__ == "__main__":
    main()
