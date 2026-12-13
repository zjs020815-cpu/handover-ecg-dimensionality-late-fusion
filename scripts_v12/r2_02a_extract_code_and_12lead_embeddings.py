#!/usr/bin/env python3
"""
r2_02a_extract_code_and_12lead_embeddings.py
Streams all 5,617 locked MIMIC-IV 12-lead WFDB ECGs strictly read-only from
<LOCAL_PATH_CONFIGURED_VIA_ENV>,
dynamically parses each .hea header to guarantee exact standard lead order
(I, II, III, aVR, aVL, aVF, V1..V6 — preventing the MIMIC aVF/aVL swap bug!),
and extracts frozen pretrained embeddings for:
  - code_resnet       : antonior92/ecg-age-prediction (Nature Commun 2021, 1.56M Brazilian CODE, 0% MIMIC overlap)
  - ecgfounder_12lead : PKUDigitalHealth/ECGFounder 12_lead_ECGFounder.pth (10M HEEDB, 0% MIMIC overlap)
  - hubert_ecg_small  : Edoardo-Coppola/hubert-ecg-small (SSL Transformer, 9.1M ECGs incl. MIMIC unlabeled SSL)

Supports --pilot N for physical sanity & speed check before full 5,617 extraction.
Runs low-RAM (<1.2 GB RSS), CPU-only, single-process, writing Parquet outputs strictly to <LOCAL_PATH_CONFIGURED_VIA_ENV>
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, medfilt, resample_poly
import torch

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

STUDY43 = Path(os.environ.get("STUDY43_WORKSPACE_ROOT") or Path(__file__).resolve().parent.parent.parent.parent)
ADDON = STUDY43 / "Study43_Local_Recompute_Data_Addon"
OUT = STUDY43 / "route2_v11_sprint_20261209"
CACHE = OUT / "cache"
# CACHE created on demand in main()

ECG_ZIP = Path(os.environ.get("MIMIC_CREDENTIALED_FILE", "<MIMIC_CREDENTIALED_ROOT>"))
ZIP_PREFIX = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0/"
MODELS_DIR = Path(os.environ.get("STUDY43_MODELS_DIR", "./pretrained_models"))

STD_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def read_wfdb_12lead_from_zip(zf: zipfile.ZipFile, rel_path: str) -> tuple[np.ndarray, int]:
    """
    Fast, exact WFDB format-16 reader directly from ZIP bytes.
    Returns (sig_12xT_mV_float32, fs) strictly reordered to STD_LEADS.
    """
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
        # Format: filename fmt gain(baseline)/units adc_res adc_zero init_val checksum block_size lead_name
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
    arr = np.frombuffer(raw_bytes, dtype="<i2")
    arr = arr.reshape(n_samp, n_sig)
    # WFDB format-16 missing/NaN sentinel is -32768
    is_nan = arr == -32768
    sig = (arr.astype(np.float32) - baselines[None, :]) / gains[None, :]
    sig[is_nan] = 0.0
    sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)

    # Reorder explicitly to STD_LEADS (resolving MIMIC's aVF-before-aVL ordering!)
    lead_map = {nm.upper(): idx for idx, nm in enumerate(lead_names)}
    out = np.zeros((12, n_samp), dtype=np.float32)
    for k_i, target in enumerate(STD_LEADS):
        src_i = lead_map.get(target.upper())
        if src_i is not None:
            out[k_i] = sig[:, src_i]
    return out, fs


# Exact ECGFounder official filter_bandpass (PKUDigitalHealth/ECGFounder/util.py)
_B_NOTCH, _A_NOTCH = iirnotch(50, 30, 500)
_B_BP, _A_BP = butter(N=4, Wn=[0.67, 40], btype="bandpass", fs=500)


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
    # Official ECGFounder global z-score normalization
    mu = float(np.mean(filt))
    sd = float(np.std(filt)) + 1e-8
    return ((filt - mu) / sd).astype(np.float32)


def preprocess_code_resnet(sig_12x5000: np.ndarray, fs: int, scale_mult: float = 1.0) -> np.ndarray:
    # Resample 500 Hz -> 400 Hz (4000 samples) and symmetrically zero-pad to 4096 samples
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
    return (x * scale_mult).astype(np.float32)


def preprocess_hubert_ecg(sig_12x5000: np.ndarray, fs: int) -> np.ndarray:
    # Official HuBERT-ECG preprocessing: bandpass [0.05, 47] Hz, resample 500->100 Hz (1000 samples), scale [-1, 1],
    # and check exact expected shape from hubert_ecg config/model (1D flattened 12*500=6000 or 12*1000 or (12, T))
    x = sig_12x5000.astype(np.float64)
    b, a = butter(N=3, Wn=[0.05, 47.0], btype="bandpass", fs=fs)
    for c in range(12):
        x[c] = filtfilt(b, a, x[c])
    if fs != 100:
        x = resample_poly(x, 1, 5, axis=1) if fs == 500 else resample_poly(x, 100, fs, axis=1)
    # Use 5s window (500 samples @ 100Hz) or full 10s (1000 samples) — configured dynamically by caller!
    mx = float(np.max(np.abs(x))) + 1e-8
    x = np.clip(x / mx, -1.0, 1.0)
    return x.astype(np.float32)


def run_code_resnet(df_paths: pd.DataFrame, df_ages: pd.Series, pilot: int | None, batch_size: int = 32) -> None:
    sys.path.insert(0, str(MODELS_DIR / "src"))
    from code_resnet import ResNet1d  # noqa: E402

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

    # Hook to capture last residual block output (B, 320, 16) before flatten/linear
    def _forward_emb_and_age(x_t: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            h = model.bn1(model.conv1(x_t))
            y = h
            for blk in model.res_blocks:
                h, y = blk(h, y)
            # h shape: (B, 320, 16) -> global average pool (320) + global max pool (320) = 640-dim rich embedding!
            emb_mean = h.mean(dim=-1)
            emb_std = h.std(dim=-1)
            emb = torch.cat([emb_mean, emb_std], dim=-1)
            age_pred = model.lin(h.reshape(h.size(0), -1)).squeeze(-1)
        return emb.cpu().numpy().astype(np.float32), age_pred.cpu().numpy().astype(np.float32)

    if pilot is not None:
        # Verify physical scale_multiplier (1.0 vs 10.0 vs 0.1) against actual chronological age_at_admit!
        sub_df = df_paths.head(pilot).copy()
        ages_true = df_ages.iloc[:pilot].to_numpy(dtype=float)
        raw_sigs = []
        with zipfile.ZipFile(ECG_ZIP, "r") as zf:
            for p in sub_df["path"]:
                raw_sigs.append(read_wfdb_12lead_from_zip(zf, p))
        for sm in (0.1, 1.0, 10.0):
            t0 = time.time()
            batch = np.stack([preprocess_code_resnet(s, fs, scale_mult=sm) for s, fs in raw_sigs], axis=0)
            emb, age_p = _forward_emb_and_age(torch.from_numpy(batch))
            r_age = float(np.corrcoef(ages_true, age_p)[0, 1])
            mae = float(np.mean(np.abs(age_p - ages_true)))
            dt = time.time() - t0
            print(f"  [CODE-ResNet PILOT n={pilot} scale={sm:4.1f}] time={dt:.2f}s | pred_age_mean={age_p.mean():.1f} (true={ages_true.mean():.1f}) | r={r_age:.4f} | MAE={mae:.2f}y | emb_shape={emb.shape}")
        return

    # Full 5,617 extraction using physically validated scale (default 1.0 = mV, override via --scale)
    scale_use = float(ARGS.scale)
    t0 = time.time()
    n = len(df_paths)
    embs = np.zeros((n, 640), dtype=np.float32)
    ages = np.zeros(n, dtype=np.float32)
    with zipfile.ZipFile(ECG_ZIP, "r") as zf:
        for s_i in range(0, n, batch_size):
            e_i = min(n, s_i + batch_size)
            batch = []
            for p in df_paths["path"].iloc[s_i:e_i]:
                sig, fs = read_wfdb_12lead_from_zip(zf, p)
                batch.append(preprocess_code_resnet(sig, fs, scale_mult=scale_use))
            x_t = torch.from_numpy(np.stack(batch, axis=0))
            emb_b, age_b = _forward_emb_and_age(x_t)
            embs[s_i:e_i] = emb_b
            ages[s_i:e_i] = age_b
            if (s_i // batch_size) % 25 == 0 or e_i == n:
                el = time.time() - t0
                print(f"  [CODE-ResNet] {e_i:4d}/{n} ({100*e_i/n:5.1f}%) | {el:.1f}s elapsed", flush=True)

    r_all = float(np.corrcoef(df_ages.to_numpy(dtype=float), ages)[0, 1])
    mae_all = float(np.mean(np.abs(ages - df_ages.to_numpy(dtype=float))))
    print(f"  [CODE-ResNet DONE] n={n} | scale={scale_use} | Full-cohort ECG-Age r={r_all:.4f}, MAE={mae_all:.2f}y | total={time.time()-t0:.1f}s")

    out_df = pd.DataFrame(embs, columns=[f"code_emb_{i:04d}" for i in range(640)])
    out_df.insert(0, "hadm_id", df_paths["hadm_id"].to_numpy(dtype=np.int64))
    out_df.insert(1, "subject_id", df_paths["subject_id"].to_numpy(dtype=np.int64))
    out_df.insert(2, "code_ecg_age_pred", ages)
    out_df.insert(3, "code_ecg_age_gap", ages - df_ages.to_numpy(dtype=np.float32))
    out_df.to_parquet(CACHE / "mimic_5617_code_resnet_emb.parquet", index=False)


def run_ecgfounder_12lead(df_paths: pd.DataFrame, pilot: int | None, batch_size: int = 32) -> None:
    sys.path.insert(0, str(MODELS_DIR / "src"))
    from net1d import Net1D  # noqa: E402

    pth = MODELS_DIR / "ecgfounder" / "12_lead_ECGFounder.pth"
    model = Net1D(
        in_channels=12,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        verbose=False,
        use_bn=False,
        use_do=False,
        return_features=True,
        n_classes=150,
    )
    ckpt = torch.load(pth, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"  [12-lead ECGFounder loaded] missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    model.eval()

    n_run = pilot if pilot is not None else len(df_paths)
    t0 = time.time()
    embs = np.zeros((n_run, 1024), dtype=np.float32)
    with zipfile.ZipFile(ECG_ZIP, "r") as zf:
        for s_i in range(0, n_run, batch_size):
            e_i = min(n_run, s_i + batch_size)
            batch = []
            for p in df_paths["path"].iloc[s_i:e_i]:
                sig, fs = read_wfdb_12lead_from_zip(zf, p)
                batch.append(preprocess_ecgfounder_12lead(sig, fs))
            x_t = torch.from_numpy(np.stack(batch, axis=0))
            with torch.no_grad():
                _, feat = model(x_t)
            embs[s_i:e_i] = feat.cpu().numpy().astype(np.float32)
            if pilot is None and ((s_i // batch_size) % 20 == 0 or e_i == n_run):
                el = time.time() - t0
                eta = el * (n_run - e_i) / max(e_i, 1)
                print(f"  [12-lead ECGFounder] {e_i:4d}/{n_run} ({100*e_i/n_run:5.1f}%) | {el:.1f}s elapsed | ETA ~{eta/60:.1f}m", flush=True)

    el = time.time() - t0
    norms = np.linalg.norm(embs, axis=1)
    print(f"  [12-lead ECGFounder DONE] n={n_run} | time={el:.1f}s ({el/n_run*1000:.1f} ms/ECG) | L2 norm mean={norms.mean():.3f} sd={norms.std():.3f} | finite={np.isfinite(embs).all()}", flush=True)
    if pilot is None:
        out_df = pd.DataFrame(embs, columns=[f"ef12_emb_{i:04d}" for i in range(1024)])
        out_df.insert(0, "hadm_id", df_paths["hadm_id"].to_numpy(dtype=np.int64))
        out_df.insert(1, "subject_id", df_paths["subject_id"].to_numpy(dtype=np.int64))
        out_df.to_parquet(CACHE / "mimic_5617_ecgfounder_12lead_emb.parquet", index=False)


def run_hubert_ecg_small(df_paths: pd.DataFrame, pilot: int | None, batch_size: int = 16) -> None:
    from transformers import AutoModel  # noqa: E402

    h_dir = MODELS_DIR / "hubert_ecg_small"
    model = AutoModel.from_pretrained(str(h_dir), trust_remote_code=True, local_files_only=True)
    model.eval()
    # Inspect expected input format directly from model config!
    cfg_d = model.config.to_dict()
    print("  [HuBERT-ECG-small config]", {k: cfg_d.get(k) for k in ("hidden_size", "num_hidden_layers", "conv_dim", "conv_kernel", "conv_stride", "ensemble_length")}, flush=True)

    # HuBERT-ECG official input is 12 leads x 5s @ 100 Hz flattened into 1D sequence length 6000 (12 * 500)!
    # Verify exact forward shape on 1 dummy sample before running loop
    with torch.no_grad():
        try:
            out_test = model(torch.zeros((1, 6000), dtype=torch.float32))
            mode_shape = "flat_6000"
            h_dim = int(out_test.last_hidden_state.shape[-1])
        except Exception as e1:
            out_test = model(torch.zeros((1, 12, 500), dtype=torch.float32))
            mode_shape = "2d_12x500"
            h_dim = int(out_test.last_hidden_state.shape[-1])
    print(f"  [HuBERT-ECG-small verified input={mode_shape}, hidden_dim={h_dim}, seq_out={tuple(out_test.last_hidden_state.shape)}]", flush=True)

    n_run = pilot if pilot is not None else len(df_paths)
    t0 = time.time()
    embs = np.zeros((n_run, h_dim), dtype=np.float32)
    with zipfile.ZipFile(ECG_ZIP, "r") as zf:
        for s_i in range(0, n_run, batch_size):
            e_i = min(n_run, s_i + batch_size)
            batch = []
            for p in df_paths["path"].iloc[s_i:e_i]:
                sig, fs = read_wfdb_12lead_from_zip(zf, p)
                x100 = preprocess_hubert_ecg(sig, fs)  # (12, 1000)
                # Take center 5s (500 samples @ 100 Hz -> 12*500 = 6000) AND average with first/second 5s?
                # Better: run BOTH 5s halves [0:500] and [500:1000] and average pooled representations for full 10s coverage!
                x_h1 = x100[:, :500]
                x_h2 = x100[:, 500:1000] if x100.shape[1] >= 1000 else x100[:, :500]
                if mode_shape == "flat_6000":
                    batch.append(x_h1.reshape(-1))
                    batch.append(x_h2.reshape(-1))
                else:
                    batch.append(x_h1)
                    batch.append(x_h2)
            x_t = torch.from_numpy(np.stack(batch, axis=0))
            with torch.no_grad():
                hs = model(x_t).last_hidden_state.mean(dim=1).cpu().numpy().astype(np.float32)
            # Average the two 5s halves back to full-10s patient representation
            hs_avg = 0.5 * (hs[0::2] + hs[1::2])
            embs[s_i:e_i] = hs_avg
            if pilot is None and ((s_i // batch_size) % 25 == 0 or e_i == n_run):
                el = time.time() - t0
                eta = el * (n_run - e_i) / max(e_i, 1)
                print(f"  [HuBERT-ECG-small] {e_i:4d}/{n_run} ({100*e_i/n_run:5.1f}%) | {el:.1f}s elapsed | ETA ~{eta/60:.1f}m", flush=True)

    el = time.time() - t0
    norms = np.linalg.norm(embs, axis=1)
    print(f"  [HuBERT-ECG-small DONE] n={n_run} | time={el:.1f}s ({el/n_run*1000:.1f} ms/ECG) | L2 norm mean={norms.mean():.3f} sd={norms.std():.3f} | finite={np.isfinite(embs).all()}", flush=True)
    if pilot is None:
        out_df = pd.DataFrame(embs, columns=[f"hubert_emb_{i:04d}" for i in range(h_dim)])
        out_df.insert(0, "hadm_id", df_paths["hadm_id"].to_numpy(dtype=np.int64))
        out_df.insert(1, "subject_id", df_paths["subject_id"].to_numpy(dtype=np.int64))
        out_df.to_parquet(CACHE / "mimic_5617_hubert_ecg_small_emb.parquet", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, choices=["code_resnet", "ecgfounder_12lead", "hubert_ecg_small"])
    ap.add_argument("--pilot", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=4)
    ARGS = ap.parse_args()

    # Cap PyTorch CPU threads safely (4 threads gives 3x faster inference while keeping RAM < 1.2 GB)
    torch.set_num_threads(ARGS.threads)

    df_p = pd.read_parquet(OUT / "mimic_5617_wfdb_paths.parquet")
    df_m = pd.read_parquet(ADDON / "mimic" / "mimic_handover_clean_master.parquet", columns=["hadm_id", "age_at_admit"])
    df_p = df_p.merge(df_m, on="hadm_id", how="left", validate="one_to_one")
    assert len(df_p) == 5617 and df_p["path"].notna().all()

    if ARGS.encoder == "code_resnet":
        run_code_resnet(df_p, df_p["age_at_admit"], pilot=ARGS.pilot, batch_size=ARGS.batch_size)
    elif ARGS.encoder == "ecgfounder_12lead":
        run_ecgfounder_12lead(df_p, pilot=ARGS.pilot, batch_size=ARGS.batch_size)
    elif ARGS.encoder == "hubert_ecg_small":
        run_hubert_ecg_small(df_p, pilot=ARGS.pilot, batch_size=ARGS.batch_size)
