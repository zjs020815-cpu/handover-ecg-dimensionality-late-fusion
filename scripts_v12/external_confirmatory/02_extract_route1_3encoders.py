#!/usr/bin/env python3
"""
02_extract_route1_3encoders.py

Streams all untouched Route 1 MIMIC-IV non-CVICU 12-lead WFDB ECGs strictly read-only from
E:\01_Clinical_ICU_Perioperative\04_MIMIC_IV_ECG_v1.0\mimic-iv-ecg-1.0.zip, dynamically reorders
each .hea header to standard clinical 12-lead order (I, II, III, aVR, aVL, aVF, V1..V6), and
extracts frozen embeddings for all three pre-specified 12-lead foundation architectures:
  1. code   : CODE 12-Lead ResNet1d (640-d mean+std pooled + ECG-Age prediction, 0% MIMIC overlap)
  2. ef12   : Native 12-Lead ECGFounder (1D-RegNet, 1024-d, 0% MIMIC overlap)
  3. hubert : HuBERT-ECG-small (8-layer 12-lead SSL Transformer, 512-d, disclosed in-domain SSL)

Supports resumable checkpointing & exact per-cohort alignment. Runs low-RAM (<1.5 GB RSS).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, medfilt, resample_poly
import torch

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(r"./Study43_External_Confirmatory")
CACHE = ROOT / "01_ROUTE1_MIMIC_NONCVICU" / "cache"
ECG_ZIP = Path(r"E:\01_Clinical_ICU_Perioperative\04_MIMIC_IV_ECG_v1.0\mimic-iv-ecg-1.0.zip")
ZIP_PREFIX = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0/"
MODELS_DIR = Path(r"./models/ecg_encoders")
STD_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

_B_NOTCH, _A_NOTCH = iirnotch(50, 30, 500)
_B_BP, _A_BP = butter(N=4, Wn=[0.67, 40], btype="bandpass", fs=500)


def read_wfdb_12lead_from_zip(zf: zipfile.ZipFile, rel_path: str) -> tuple[np.ndarray, int]:
    hea_txt = zf.read(ZIP_PREFIX + rel_path + ".hea").decode("utf-8", errors="ignore")
    lines = [ln.strip() for ln in hea_txt.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    hdr = lines[0].split()
    n_sig = int(hdr[1])
    fs = int(round(float(hdr[2].split("/")[0])))
    n_samp = int(hdr[3])

    gains = np.zeros(n_sig, dtype=np.float32)
    baselines = np.zeros(n_sig, dtype=np.float32)
    lead_names: list[str] = []
    for i in range(n_sig):
        toks = lines[1 + i].split()
        g_tok = toks[2].split("/")[0]
        if "(" in g_tok:
            g_str, b_str = g_tok.split("(")
            g_val = float(g_str)
            b_val = float(b_str.rstrip(")"))
        else:
            g_val = float(g_tok) if float(g_tok) != 0 else 200.0
            b_val = 0.0
        adc_zero = float(toks[4]) if len(toks) > 4 else 0.0
        gains[i] = g_val if g_val != 0.0 else 200.0
        baselines[i] = b_val if "(" in g_tok else adc_zero
        lead_names.append(toks[-1].strip())

    raw_bytes = zf.read(ZIP_PREFIX + rel_path + ".dat")
    arr = np.frombuffer(raw_bytes, dtype="<i2").reshape(n_samp, n_sig)
    is_nan = arr == -32768
    sig = (arr.astype(np.float32) - baselines[None, :]) / gains[None, :]
    sig[is_nan] = 0.0
    sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)

    lead_map = {nm.upper(): idx for idx, nm in enumerate(lead_names)}
    out = np.zeros((12, n_samp), dtype=np.float32)
    for k_i, target in enumerate(STD_LEADS):
        src_i = lead_map.get(target.upper())
        if src_i is not None:
            out[k_i] = sig[:, src_i]
    return out, fs


def preprocess_code_resnet(sig_12x5000: np.ndarray, fs: int) -> np.ndarray:
    x = sig_12x5000.astype(np.float32)
    if fs != 400:
        x = resample_poly(x, 4, 5, axis=1).astype(np.float32) if fs == 500 else resample_poly(x, 400, fs, axis=1).astype(np.float32)
    t_len = x.shape[1]
    if t_len < 4096:
        pad_l = (4096 - t_len) // 2
        pad_r = 4096 - t_len - pad_l
        x = np.pad(x, ((0, 0), (pad_l, pad_r)))
    elif t_len > 4096:
        x = x[:, :4096]
    return x


def preprocess_ecgfounder_12lead(sig_12x5000: np.ndarray, fs: int) -> np.ndarray:
    x = sig_12x5000.astype(np.float64)
    if fs != 500:
        x = resample_poly(x, 500, fs, axis=1)
    if x.shape[1] < 5000:
        x = np.pad(x, ((0, 0), (0, 5000 - x.shape[1])))
    elif x.shape[1] > 5000:
        x = x[:, :5000]
    filt = np.zeros_like(x)
    for c in range(12):
        y = filtfilt(_B_NOTCH, _A_NOTCH, x[c])
        y = filtfilt(_B_BP, _A_BP, y)
        base = medfilt(y, kernel_size=201)
        filt[c] = y - base
    mu = float(np.mean(filt))
    sd = float(np.std(filt)) + 1e-8
    return ((filt - mu) / sd).astype(np.float32)


def preprocess_hubert_ecg(sig_12x5000: np.ndarray, fs: int) -> np.ndarray:
    x = sig_12x5000.astype(np.float64)
    b, a = butter(N=3, Wn=[0.05, 47.0], btype="bandpass", fs=fs)
    for c in range(12):
        x[c] = filtfilt(b, a, x[c])
    if fs != 100:
        x = resample_poly(x, 1, 5, axis=1) if fs == 500 else resample_poly(x, 100, fs, axis=1)
    mx = float(np.max(np.abs(x))) + 1e-8
    return np.clip(x / mx, -1.0, 1.0).astype(np.float32)


def run_code(df_p: pd.DataFrame, batch_size: int = 48) -> None:
    out_pq = CACHE / "route1_code_resnet_emb.parquet"
    if out_pq.exists():
        print(f"[SKIP] {out_pq.name} already exists.", flush=True)
        return
    sys.path.insert(0, str(MODELS_DIR / "src"))
    from code_resnet import ResNet1d

    m_dir = MODELS_DIR / "code_resnet" / "model"
    cfg = json.loads((m_dir / "config.json").read_text(encoding="utf-8"))
    model = ResNet1d(
        input_dim=(12, cfg["seq_length"]),
        blocks_dim=list(zip(cfg["net_filter_size"], cfg["net_seq_lengh"])),
        n_classes=1,
        kernel_size=cfg["kernel_size"],
        dropout_rate=cfg["dropout_rate"],
    )
    ckpt = torch.load(m_dir / "model.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    n = len(df_p)
    embs = np.zeros((n, 640), dtype=np.float32)
    ages = np.zeros(n, dtype=np.float32)
    t0 = time.time()
    with zipfile.ZipFile(ECG_ZIP, "r") as zf:
        for s_i in range(0, n, batch_size):
            e_i = min(n, s_i + batch_size)
            batch = [preprocess_code_resnet(*read_wfdb_12lead_from_zip(zf, p)) for p in df_p["path"].iloc[s_i:e_i]]
            x_t = torch.from_numpy(np.stack(batch, axis=0))
            with torch.no_grad():
                h = model.bn1(model.conv1(x_t))
                y = h
                for blk in model.res_blocks:
                    h, y = blk(h, y)
                emb = torch.cat([h.mean(dim=-1), h.std(dim=-1)], dim=-1)
                age_p = model.lin(h.reshape(h.size(0), -1)).squeeze(-1)
            embs[s_i:e_i] = emb.cpu().numpy().astype(np.float32)
            ages[s_i:e_i] = age_p.cpu().numpy().astype(np.float32)
            if (s_i // batch_size) % 25 == 0 or e_i == n:
                el = time.time() - t0
                eta = el * (n - e_i) / max(e_i, 1)
                print(f"  [CODE] {e_i:5d}/{n} ({100*e_i/n:5.1f}%) | {el:.1f}s | ETA ~{eta/60:.1f}m", flush=True)

    true_age = df_p["age_at_admit"].to_numpy(dtype=float)
    ok = np.isfinite(true_age) & np.isfinite(ages)
    r_age = float(np.corrcoef(true_age[ok], ages[ok])[0, 1])
    mae = float(np.mean(np.abs(ages[ok] - true_age[ok])))
    print(f"  [CODE DONE] n={n} | ECG-Age r={r_age:.4f}, MAE={mae:.2f}y | {time.time()-t0:.1f}s", flush=True)
    out_df = pd.DataFrame(embs, columns=[f"code_emb_{i:04d}" for i in range(640)])
    out_df.insert(0, "subject_id", df_p["subject_id"].to_numpy(dtype=np.int64))
    out_df.insert(1, "hadm_id", df_p["hadm_id"].to_numpy(dtype=np.int64))
    out_df.insert(2, "code_ecg_age_pred", ages)
    out_df.to_parquet(out_pq, index=False)
    del model, embs, out_df
    gc.collect()


def run_ef12(df_p: pd.DataFrame, batch_size: int = 32) -> None:
    out_pq = CACHE / "route1_ecgfounder_12lead_emb.parquet"
    if out_pq.exists():
        print(f"[SKIP] {out_pq.name} already exists.", flush=True)
        return
    sys.path.insert(0, str(MODELS_DIR / "src"))
    from net1d import Net1D

    pth = MODELS_DIR / "ecgfounder" / "12_lead_ECGFounder.pth"
    model = Net1D(
        in_channels=12, base_filters=64, ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16, stride=2, groups_width=16,
        verbose=False, use_bn=False, use_do=False, return_features=True, n_classes=150,
    )
    ckpt = torch.load(pth, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    model.load_state_dict(sd, strict=False)
    model.eval()

    n = len(df_p)
    embs = np.zeros((n, 1024), dtype=np.float32)
    t0 = time.time()
    with zipfile.ZipFile(ECG_ZIP, "r") as zf:
        for s_i in range(0, n, batch_size):
            e_i = min(n, s_i + batch_size)
            batch = [preprocess_ecgfounder_12lead(*read_wfdb_12lead_from_zip(zf, p)) for p in df_p["path"].iloc[s_i:e_i]]
            x_t = torch.from_numpy(np.stack(batch, axis=0))
            with torch.no_grad():
                _, feat = model(x_t)
            embs[s_i:e_i] = feat.cpu().numpy().astype(np.float32)
            if (s_i // batch_size) % 25 == 0 or e_i == n:
                el = time.time() - t0
                eta = el * (n - e_i) / max(e_i, 1)
                print(f"  [EF12] {e_i:5d}/{n} ({100*e_i/n:5.1f}%) | {el:.1f}s | ETA ~{eta/60:.1f}m", flush=True)

    norms = np.linalg.norm(embs, axis=1)
    print(f"  [EF12 DONE] n={n} | L2 mean={norms.mean():.3f} sd={norms.std():.3f} finite={np.isfinite(embs).all()} | {time.time()-t0:.1f}s", flush=True)
    out_df = pd.DataFrame(embs, columns=[f"ef12_emb_{i:04d}" for i in range(1024)])
    out_df.insert(0, "subject_id", df_p["subject_id"].to_numpy(dtype=np.int64))
    out_df.insert(1, "hadm_id", df_p["hadm_id"].to_numpy(dtype=np.int64))
    out_df.to_parquet(out_pq, index=False)
    del model, embs, out_df
    gc.collect()


def run_hubert(df_p: pd.DataFrame, batch_size: int = 24) -> None:
    out_pq = CACHE / "route1_hubert_ecg_small_emb.parquet"
    if out_pq.exists():
        print(f"[SKIP] {out_pq.name} already exists.", flush=True)
        return
    from transformers import AutoModel

    h_dir = MODELS_DIR / "hubert_ecg_small"
    model = AutoModel.from_pretrained(str(h_dir), trust_remote_code=True, local_files_only=True)
    model.eval()
    with torch.no_grad():
        out_test = model(torch.zeros((1, 6000), dtype=torch.float32))
        h_dim = int(out_test.last_hidden_state.shape[-1])

    n = len(df_p)
    embs = np.zeros((n, h_dim), dtype=np.float32)
    t0 = time.time()
    with zipfile.ZipFile(ECG_ZIP, "r") as zf:
        for s_i in range(0, n, batch_size):
            e_i = min(n, s_i + batch_size)
            batch = []
            for p in df_p["path"].iloc[s_i:e_i]:
                x100 = preprocess_hubert_ecg(*read_wfdb_12lead_from_zip(zf, p))
                x_h1 = x100[:, :500]
                x_h2 = x100[:, 500:1000] if x100.shape[1] >= 1000 else x100[:, :500]
                batch.append(x_h1.reshape(-1))
                batch.append(x_h2.reshape(-1))
            x_t = torch.from_numpy(np.stack(batch, axis=0))
            with torch.no_grad():
                hs = model(x_t).last_hidden_state.mean(dim=1).cpu().numpy().astype(np.float32)
            embs[s_i:e_i] = 0.5 * (hs[0::2] + hs[1::2])
            if (s_i // batch_size) % 25 == 0 or e_i == n:
                el = time.time() - t0
                eta = el * (n - e_i) / max(e_i, 1)
                print(f"  [HuBERT] {e_i:5d}/{n} ({100*e_i/n:5.1f}%) | {el:.1f}s | ETA ~{eta/60:.1f}m", flush=True)

    norms = np.linalg.norm(embs, axis=1)
    print(f"  [HuBERT DONE] n={n} | L2 mean={norms.mean():.3f} sd={norms.std():.3f} finite={np.isfinite(embs).all()} | {time.time()-t0:.1f}s", flush=True)
    out_df = pd.DataFrame(embs, columns=[f"hubert_emb_{i:04d}" for i in range(h_dim)])
    out_df.insert(0, "subject_id", df_p["subject_id"].to_numpy(dtype=np.int64))
    out_df.insert(1, "hadm_id", df_p["hadm_id"].to_numpy(dtype=np.int64))
    out_df.to_parquet(out_pq, index=False)
    del model, embs, out_df
    gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=["code", "ef12", "hubert"], choices=["code", "ef12", "hubert"])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    df_p = pd.read_parquet(CACHE / "route1_wfdb_paths.parquet")
    print(f"Loaded {len(df_p):,} untouched Route 1 WFDB ECG paths (threads={args.threads})", flush=True)
    for enc in args.encoders:
        if enc == "code":
            run_code(df_p)
        elif enc == "ef12":
            run_ef12(df_p)
        elif enc == "hubert":
            run_hubert(df_p)
    print("[ALL REQUESTED ROUTE 1 ENCODERS EXTRACTED CLEANLY]")
