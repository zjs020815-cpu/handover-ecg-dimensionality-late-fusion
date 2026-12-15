#!/usr/bin/env python3
"""
v14_2_01_cardiac_positive_control_lvef.py

High-ECG-Signal Cardiac Positive-Control Benchmark (MIMIC-IV Linked Echo Subset, n = 2,930):
  Tests the exact pre-specified Study43 dimensionality & late-fusion rules (FROZEN_EXTERNAL_PROTOCOL.json)
  on a concurrent high-ECG-signal cardiac endpoint (reduced left ventricular ejection fraction, LVEF <= 40%,
  419 events [14.3%]; plus sensitivities: without prior CHF diagnosis, LVEF < 50%, and 30-day proximal echo)
  using the identical patient-isolated splits, 72 clinical handover features, and 4 frozen ECG encoders:
    1. Native 12-Lead ECGFounder (1,024-dim, 0% MIMIC overlap — primary)
    2. CODE 12-Lead ResNet1d (640-dim, 0% MIMIC overlap — co-primary)
    3. 1-Lead Lead-II ECGFounder (1,024-dim, 0% MIMIC overlap)
    4. HuBERT-ECG-small (512-dim, disclosed in-domain unlabeled SSL)

Evaluates:
  Part A: Locked MIMIC-IV split (train n=1,744 [264 ev], cal n=564 [76 ev], test n=622 [79 ev]),
          full pre-specified rule suite (R1, R1b, R1c, R2a, R2b, R3a, R3a_forced_C0.001, R3b, R3c_w0.01,
          64-PC Gated LF, Full-D Ridge Gated LF) vs Tabular k=0 and Naive k=64 comparators,
          with 2,000 paired bootstraps (seed=42) & exact inner-CV hyperparameter traces (gamma*, beta_w, C_ecg, w_ecg).
  Part B: 10-split repeated patient-isolated stratified 60/20/20 stability audit (seeds 101..110)
          on primary zero-overlap encoders (ECGFounder_12Lead, CODE_12Lead_ResNet1d) for tight mean+-SD
          and win-rate estimation.
  Part C: Sensitivity checks on ECGFounder_12Lead:
            - Sens_NoCHF: 71 tabular features (excluding prior CHF ICD code)
            - Sens_LVEF_lt50: LVEF < 50% (735 events [25.1%], locked test 158 events)
            - Sens_Echo30d: 30-day proximal echocardiogram LVEF <= 40% (n=2,279, 359 events)
  Part D: Dimension-sweep curve k in {0, 4, 8, 16, 32, 64, 128, 256} (+ Full-D Ridge LF) on locked split
          for ECGFounder_12Lead & CODE_12Lead_ResNet1d (Direct Concat Fixed 70/30, Direct Concat Iso-LR,
          BlockReg LR, and Calibration-Gated Late Fusion).

Outputs strictly aggregate JSON/CSV tables (0 patient-level rows!).
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

STUDY43 = Path(os.environ.get("STUDY43_ROOT", str(Path(__file__).resolve().parents[2])))
R1_DIR = STUDY43 / "route1_v11_experiments_20261209"
R2_DIR = STUDY43 / "route2_v11_sprint_20261209"
R2_CACHE = R2_DIR / "cache"
OUT = STUDY43 / "work_v14_2_positive_control"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(R1_DIR))
from r1_01_equal_budget_dim_tuning import load_cohort  # noqa: E402

CLIP_EPS = 1e-6
XGB_GRID = [
    {"name": "v10_default", "max_depth": 3, "min_child_weight": 5, "reg_lambda": 3.0, "reg_alpha": 0.5, "colsample_bytree": 0.80, "learning_rate": 0.035, "n_estimators": 260},
    {"name": "d2_l10_c50", "max_depth": 2, "min_child_weight": 10, "reg_lambda": 10.0, "reg_alpha": 1.0, "colsample_bytree": 0.50, "learning_rate": 0.035, "n_estimators": 260},
    {"name": "d2_l20_c30", "max_depth": 2, "min_child_weight": 15, "reg_lambda": 20.0, "reg_alpha": 1.5, "colsample_bytree": 0.30, "learning_rate": 0.035, "n_estimators": 260},
    {"name": "d3_l10_c40", "max_depth": 3, "min_child_weight": 10, "reg_lambda": 10.0, "reg_alpha": 1.0, "colsample_bytree": 0.40, "learning_rate": 0.035, "n_estimators": 260},
    {"name": "d3_l25_c25", "max_depth": 3, "min_child_weight": 15, "reg_lambda": 25.0, "reg_alpha": 2.0, "colsample_bytree": 0.25, "learning_rate": 0.035, "n_estimators": 260},
    {"name": "d4_l10_c50", "max_depth": 4, "min_child_weight": 10, "reg_lambda": 10.0, "reg_alpha": 1.0, "colsample_bytree": 0.50, "learning_rate": 0.030, "n_estimators": 260},
    {"name": "d2_l5_c80", "max_depth": 2, "min_child_weight": 5, "reg_lambda": 5.0, "reg_alpha": 0.5, "colsample_bytree": 0.80, "learning_rate": 0.035, "n_estimators": 220},
    {"name": "d3_l50_c20", "max_depth": 3, "min_child_weight": 20, "reg_lambda": 50.0, "reg_alpha": 3.0, "colsample_bytree": 0.20, "learning_rate": 0.030, "n_estimators": 220},
]
LR_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.25, 0.75, 2.0]
C_ECG_GRID_8 = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.25]
W_ECG_GRID = [1.0, 0.5, 0.25, 0.10, 0.05, 0.01]
GAMMA_GRID = [0.0, 0.15, 0.30, 0.50, 0.75, 1.0, 1.25]
BLEND_W_GRID = [0.0, 0.3, 0.5, 0.7, 1.0]
K_SWEEP = [0, 4, 8, 16, 32, 64, 128, 256]


def clip_prob(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), CLIP_EPS, 1.0 - CLIP_EPS)


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(clip_prob(p))


def platt_cal(oof_raw: np.ndarray, y_tr: np.ndarray, ca_raw: np.ndarray, te_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    clf.fit(safe_logit(oof_raw).reshape(-1, 1), y_tr)
    return (
        clip_prob(clf.predict_proba(safe_logit(oof_raw).reshape(-1, 1))[:, 1]),
        clip_prob(clf.predict_proba(safe_logit(ca_raw).reshape(-1, 1))[:, 1]),
        clip_prob(clf.predict_proba(safe_logit(te_raw).reshape(-1, 1))[:, 1]),
    )


def make_xgb(cfg: dict[str, Any], seed: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=cfg["n_estimators"],
        max_depth=cfg["max_depth"],
        learning_rate=cfg["learning_rate"],
        subsample=0.8,
        colsample_bytree=cfg["colsample_bytree"],
        reg_lambda=cfg["reg_lambda"],
        reg_alpha=cfg["reg_alpha"],
        min_child_weight=cfg["min_child_weight"],
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=seed,
        n_jobs=1,
    )


def fit_block_lr(X_tr: np.ndarray, y_tr: np.ndarray, n_tab: int, c_tab: float, c_ecg: float) -> tuple[np.ndarray, float]:
    n_p = X_tr.shape[1]
    lams = np.empty(n_p, dtype=np.float64)
    lams[:n_tab] = 1.0 / float(c_tab)
    lams[n_tab:] = 1.0 / float(c_ecg)
    X64 = np.asarray(X_tr, dtype=np.float64)
    y64 = np.asarray(y_tr, dtype=np.float64)

    def _obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
        b = theta[0]
        w = theta[1:]
        z = np.clip(b + X64 @ w, -35.0, 35.0)
        p = expit(z)
        nll = float(np.sum(np.logaddexp(0.0, z) - y64 * z))
        pen = 0.5 * float(np.sum(lams * (w * w)))
        diff = p - y64
        g = np.empty_like(theta)
        g[0] = float(np.sum(diff))
        g[1:] = X64.T @ diff + lams * w
        return nll + pen, g

    init = np.zeros(n_p + 1, dtype=np.float64)
    p0 = float(np.clip(y64.mean(), 1e-4, 1.0 - 1e-4))
    init[0] = math.log(p0 / (1.0 - p0))
    res = minimize(_obj, init, method="L-BFGS-B", jac=True, options={"maxiter": 400, "ftol": 1e-10})
    return res.x[1:].copy(), float(res.x[0])


def predict_block_lr(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return clip_prob(expit(np.clip(b + np.asarray(X, dtype=np.float64) @ w, -35.0, 35.0)))


def fit_stage3_stacking(
    z2_tr: np.ndarray, sw_tr: np.ndarray, y_tr: np.ndarray,
    z2_ca: np.ndarray, sw_ca: np.ndarray, y_ca: np.ndarray,
    z2_te: np.ndarray, sw_te: np.ndarray,
) -> dict[str, Any]:
    """Exact Study43 Stage 3 L2-penalized stacking (0.02*beta_w^2 on mean NLL) + calibration gamma gating."""
    y64 = np.asarray(y_tr, dtype=np.float64)
    n = len(y64)

    def _obj(th: np.ndarray) -> tuple[float, np.ndarray]:
        a, b2, bw = th
        z = np.clip(a + b2 * z2_tr + bw * sw_tr, -30.0, 30.0)
        p = expit(z)
        loss = float(np.mean(np.logaddexp(0.0, z) - y64 * z)) + 0.02 * (bw * bw)
        d = (p - y64) / n
        g = np.array([np.sum(d), np.sum(d * z2_tr), np.sum(d * sw_tr) + 0.04 * bw], dtype=np.float64)
        return loss, g

    res = minimize(_obj, np.array([0.0, 1.0, 0.0]), method="BFGS", jac=True)
    a, b2, bw = [float(x) for x in res.x]
    if bw <= 0.0:
        return {
            "gamma_star": 0.0,
            "beta_w": bw,
            "p_gated_ca": clip_prob(expit(z2_ca)),
            "p_gated_te": clip_prob(expit(z2_te)),
            "p_fixed_g1_te": clip_prob(expit(z2_te)),
        }

    p_fixed_g1_te = clip_prob(expit(a + b2 * z2_te + 1.0 * bw * sw_te))
    best_g = 0.0
    best_ll = log_loss(y_ca, clip_prob(expit(z2_ca)))
    for g in GAMMA_GRID:
        p_c = clip_prob(expit(z2_ca)) if g == 0.0 else clip_prob(expit(a + b2 * z2_ca + g * bw * sw_ca))
        ll = float(log_loss(y_ca, p_c))
        if ll < best_ll - 1e-12:
            best_ll = ll
            best_g = g
    if best_g == 0.0:
        p_g_ca = clip_prob(expit(z2_ca))
        p_g_te = clip_prob(expit(z2_te))
    else:
        p_g_ca = clip_prob(expit(a + b2 * z2_ca + best_g * bw * sw_ca))
        p_g_te = clip_prob(expit(a + b2 * z2_te + best_g * bw * sw_te))
    return {
        "gamma_star": best_g,
        "beta_w": bw,
        "p_gated_ca": p_g_ca,
        "p_gated_te": p_g_te,
        "p_fixed_g1_te": p_fixed_g1_te,
    }


def adaptive_k(n_events_train: int) -> int:
    return int(max(4, min(16, n_events_train // 20)))


def preprocess_fold(
    X_tab_tr: np.ndarray, E_tr: np.ndarray,
    X_tab_va: np.ndarray, E_va: np.ndarray,
    X_tab_ca: np.ndarray, E_ca: np.ndarray,
    X_tab_te: np.ndarray, E_te: np.ndarray,
    k_max: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    imp = SimpleImputer(strategy="median")
    sc_t = StandardScaler()
    Xt_tr = np.clip(sc_t.fit_transform(imp.fit_transform(X_tab_tr)), -8.0, 8.0).astype(np.float32)
    Xt_va = np.clip(sc_t.transform(imp.transform(X_tab_va)), -8.0, 8.0).astype(np.float32)
    Xt_ca = np.clip(sc_t.transform(imp.transform(X_tab_ca)), -8.0, 8.0).astype(np.float32)
    Xt_te = np.clip(sc_t.transform(imp.transform(X_tab_te)), -8.0, 8.0).astype(np.float32)

    sc_e = StandardScaler()
    Es_tr = np.clip(sc_e.fit_transform(np.nan_to_num(E_tr, nan=0.0)), -8.0, 8.0).astype(np.float32)
    Es_va = np.clip(sc_e.transform(np.nan_to_num(E_va, nan=0.0)), -8.0, 8.0).astype(np.float32)
    Es_ca = np.clip(sc_e.transform(np.nan_to_num(E_ca, nan=0.0)), -8.0, 8.0).astype(np.float32)
    Es_te = np.clip(sc_e.transform(np.nan_to_num(E_te, nan=0.0)), -8.0, 8.0).astype(np.float32)

    k_fit = min(k_max, Es_tr.shape[0] - 1, Es_tr.shape[1])
    pca = PCA(n_components=k_fit, svd_solver="full")
    Z_tr_raw = pca.fit_transform(Es_tr)
    sc_z = StandardScaler()
    Z_tr = np.clip(sc_z.fit_transform(Z_tr_raw), -8.0, 8.0).astype(np.float32)
    Z_va = np.clip(sc_z.transform(pca.transform(Es_va)), -8.0, 8.0).astype(np.float32)
    Z_ca = np.clip(sc_z.transform(pca.transform(Es_ca)), -8.0, 8.0).astype(np.float32)
    Z_te = np.clip(sc_z.transform(pca.transform(Es_te)), -8.0, 8.0).astype(np.float32)
    return Xt_tr, Z_tr, Es_tr, Xt_va, Z_va, Es_va, Xt_ca, Z_ca, Es_ca, Xt_te, Z_te, Es_te


def paired_boot(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Paired bootstrap for delta = metric(A) - metric(B): positive delta_auroc = A better; negative delta_ll = A better."""
    rng = np.random.default_rng(seed)
    n = len(y)
    pa = clip_prob(p_a)
    pb = clip_prob(p_b)
    est_auc = float(roc_auc_score(y, pa) - roc_auc_score(y, pb))
    est_ll = float(log_loss(y, pa) - log_loss(y, pb))
    da = np.empty(n_boot, dtype=np.float64)
    dl = np.empty(n_boot, dtype=np.float64)
    valid = 0
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        da[valid] = roc_auc_score(yb, pa[idx]) - roc_auc_score(yb, pb[idx])
        dl[valid] = log_loss(yb, pa[idx]) - log_loss(yb, pb[idx])
        valid += 1
    da = da[:valid]
    dl = dl[:valid]
    # Two-sided bootstrap p-value around 0
    p_auc = float(min(1.0, 2.0 * min(np.mean(da <= 0.0), np.mean(da >= 0.0))))
    p_ll = float(min(1.0, 2.0 * min(np.mean(dl <= 0.0), np.mean(dl >= 0.0))))
    return {
        "delta_auroc": round(est_auc, 5),
        "auroc_ci_lo": round(float(np.percentile(da, 2.5)), 5),
        "auroc_ci_hi": round(float(np.percentile(da, 97.5)), 5),
        "auroc_p": round(p_auc, 4),
        "delta_logloss": round(est_ll, 5),
        "logloss_ci_lo": round(float(np.percentile(dl, 2.5)), 5),
        "logloss_ci_hi": round(float(np.percentile(dl, 97.5)), 5),
        "logloss_p": round(p_ll, 4),
    }


def eval_single_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    pc = clip_prob(p)
    return {
        "auroc": round(float(roc_auc_score(y, pc)), 5),
        "auprc": round(float(average_precision_score(y, pc)), 5),
        "log_loss": round(float(log_loss(y, pc)), 5),
        "brier": round(float(brier_score_loss(y, pc)), 5),
    }


def run_positive_control_split(
    X_tab: np.ndarray, E: np.ndarray, y: np.ndarray,
    tr_idx: np.ndarray, ca_idx: np.ndarray, te_idx: np.ndarray,
    full_tuning: bool = True,
    xgb_seeds: tuple[int, ...] = (42, 43, 44),
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    X_tr_raw, E_tr_raw, y_tr = X_tab[tr_idx], E[tr_idx], y[tr_idx]
    X_ca_raw, E_ca_raw, y_ca = X_tab[ca_idx], E[ca_idx], y[ca_idx]
    X_te_raw, E_te_raw, y_te = X_tab[te_idx], E[te_idx], y[te_idx]

    n_ev_tr = int(y_tr.sum())
    k_adapt = adaptive_k(n_ev_tr)
    n_tab = X_tab.shape[1]
    n_tr, n_ca, n_te = len(tr_idx), len(ca_idx), len(te_idx)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(X_tr_raw, y_tr))

    keys_direct = [
        "tab_fixed70_30", "naive_fixed64", "r1c_8pc_concat", "r2b_adapt_concat",
        "iso_lr_k0", "naive_iso_lr64", "r3a_blockreg_lr_8cfg", "r3a_forced_heavy_c001",
        "probe_8pc", "probe_adapt", "probe_64pc", "probe_fulld",
    ]
    if full_tuning:
        keys_direct += [
            "tuned_xgb_k0", "naive_tuned_xgb64", "r3b_blockweight_xgb", "r3c_strongdownwt_xgb",
        ]
    else:
        keys_direct += ["fixed_xgb_k0", "fixed_xgb64", "r3c_strongdownwt_xgb"]

    oof = {k: np.zeros(n_tr, dtype=np.float64) for k in keys_direct}
    ca_p = {k: np.zeros(n_ca, dtype=np.float64) for k in keys_direct}
    te_p = {k: np.zeros(n_te, dtype=np.float64) for k in keys_direct}
    meta: dict[str, Any] = {
        "n_train": n_tr, "events_train": n_ev_tr, "n_cal": n_ca, "events_cal": int(y_ca.sum()),
        "n_test": n_te, "events_test": int(y_te.sum()), "k_adapt": k_adapt,
        "blockreg_c_ecg_folds": [], "blockweight_w_ecg_folds": [],
    }

    for fi, (f_tr, f_va) in enumerate(folds):
        Xt_tr, Z_tr, Es_tr, Xt_va, Z_va, Es_va, Xt_ca, Z_ca, Es_ca, Xt_te, Z_te, Es_te = preprocess_fold(
            X_tr_raw[f_tr], E_tr_raw[f_tr],
            X_tr_raw[f_va], E_tr_raw[f_va],
            X_ca_raw, E_ca_raw,
            X_te_raw, E_te_raw,
            k_max=64,
        )
        yf_tr = y_tr[f_tr]
        inner_cv = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + fi).split(Xt_tr, yf_tr))

        def _cat(k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            if k == 0:
                return Xt_tr, Xt_va, Xt_ca, Xt_te
            return (
                np.hstack([Xt_tr, Z_tr[:, :k]]),
                np.hstack([Xt_va, Z_va[:, :k]]),
                np.hstack([Xt_ca, Z_ca[:, :k]]),
                np.hstack([Xt_te, Z_te[:, :k]]),
            )

        # 1. Fixed 70/30 ensemble at k=0, k=8, k=k_adapt, k=64
        for mname, kk in [("tab_fixed70_30", 0), ("r1c_8pc_concat", 8), ("r2b_adapt_concat", k_adapt), ("naive_fixed64", 64)]:
            X1, Xv, Xc, Xe = _cat(kk)
            px_v = np.zeros(len(f_va)); px_c = np.zeros(n_ca); px_e = np.zeros(n_te)
            for sd in xgb_seeds:
                mdl = make_xgb(XGB_GRID[0], sd + 10 * fi)
                mdl.fit(X1, yf_tr)
                px_v += mdl.predict_proba(Xv)[:, 1] / len(xgb_seeds)
                px_c += mdl.predict_proba(Xc)[:, 1] / len(xgb_seeds)
                px_e += mdl.predict_proba(Xe)[:, 1] / len(xgb_seeds)
            lr = LogisticRegression(C=0.25, solver="lbfgs", max_iter=1000).fit(X1, yf_tr)
            pl_v = lr.predict_proba(Xv)[:, 1]
            pl_c = lr.predict_proba(Xc)[:, 1]
            pl_e = lr.predict_proba(Xe)[:, 1]
            oof[mname][f_va] = 0.7 * px_v + 0.3 * pl_v
            ca_p[mname] += (0.7 * px_c + 0.3 * pl_c) / 5.0
            te_p[mname] += (0.7 * px_e + 0.3 * pl_e) / 5.0
            if not full_tuning and kk == 0:
                oof["fixed_xgb_k0"][f_va] = px_v; ca_p["fixed_xgb_k0"] += px_c / 5.0; te_p["fixed_xgb_k0"] += px_e / 5.0
            if not full_tuning and kk == 64:
                oof["fixed_xgb64"][f_va] = px_v; ca_p["fixed_xgb64"] += px_c / 5.0; te_p["fixed_xgb64"] += px_e / 5.0

        # 2. Inner-CV Tuned Isotropic LR at k=0 and k=64 + R3a BlockReg LR + Forced C_ecg=0.001
        best_c_k0 = 0.25
        for mname, kk in [("iso_lr_k0", 0), ("naive_iso_lr64", 64)]:
            X1, Xv, Xc, Xe = _cat(kk)
            best_c, best_ll = LR_GRID[0], 1e9
            for c_val in LR_GRID:
                lls = [log_loss(yf_tr[iva], clip_prob(LogisticRegression(C=c_val, solver="lbfgs", max_iter=800).fit(X1[itr], yf_tr[itr]).predict_proba(X1[iva])[:, 1])) for itr, iva in inner_cv]
                if float(np.mean(lls)) < best_ll:
                    best_ll = float(np.mean(lls)); best_c = c_val
            if kk == 0:
                best_c_k0 = best_c
            m = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1000).fit(X1, yf_tr)
            oof[mname][f_va] = m.predict_proba(Xv)[:, 1]
            ca_p[mname] += m.predict_proba(Xc)[:, 1] / 5.0
            te_p[mname] += m.predict_proba(Xe)[:, 1] / 5.0

        X1_64, Xv_64, Xc_64, Xe_64 = _cat(64)
        best_ce, best_ll = C_ECG_GRID_8[0], 1e9
        for ce in C_ECG_GRID_8:
            lls = []
            for itr, iva in inner_cv:
                w_b, b_b = fit_block_lr(X1_64[itr], yf_tr[itr], n_tab, best_c_k0, ce)
                lls.append(log_loss(yf_tr[iva], predict_block_lr(X1_64[iva], w_b, b_b)))
            if float(np.mean(lls)) < best_ll:
                best_ll = float(np.mean(lls)); best_ce = ce
        meta["blockreg_c_ecg_folds"].append({"fold": fi, "c_tab": best_c_k0, "c_ecg": best_ce})
        for mname, ce_use in [("r3a_blockreg_lr_8cfg", best_ce), ("r3a_forced_heavy_c001", 0.001)]:
            w_f, b_f = fit_block_lr(X1_64, yf_tr, n_tab, best_c_k0, ce_use)
            oof[mname][f_va] = predict_block_lr(Xv_64, w_f, b_f)
            ca_p[mname] += predict_block_lr(Xc_64, w_f, b_f) / 5.0
            te_p[mname] += predict_block_lr(Xe_64, w_f, b_f) / 5.0

        # 3. Standalone ECG probes: 8-PC, adaptive k*, 64-PC, and Full-D Ridge
        for pname, kk in [("probe_8pc", 8), ("probe_adapt", k_adapt), ("probe_64pc", 64)]:
            Z1, Zv, Zc, Ze = Z_tr[:, :kk], Z_va[:, :kk], Z_ca[:, :kk], Z_te[:, :kk]
            c_grid = [0.003, 0.01, 0.05, 0.25, 1.0] if kk >= 64 else [0.01, 0.05, 0.25, 1.0]
            best_c, best_ll = 0.05, 1e9
            for c_val in c_grid:
                lls = [log_loss(yf_tr[iva], clip_prob(LogisticRegression(C=c_val, solver="lbfgs", max_iter=800).fit(Z1[itr], yf_tr[itr]).predict_proba(Z1[iva])[:, 1])) for itr, iva in inner_cv]
                if float(np.mean(lls)) < best_ll:
                    best_ll = float(np.mean(lls)); best_c = c_val
            m = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1000).fit(Z1, yf_tr)
            oof[pname][f_va] = m.predict_proba(Zv)[:, 1]
            ca_p[pname] += m.predict_proba(Zc)[:, 1] / 5.0
            te_p[pname] += m.predict_proba(Ze)[:, 1] / 5.0

        # Full-D Ridge probe (zero PCA truncation)
        best_cf, best_ll = 1e-3, 1e9
        for cv in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1):
            lls = [log_loss(yf_tr[iva], clip_prob(LogisticRegression(C=cv, solver="lbfgs", max_iter=800).fit(Es_tr[itr], yf_tr[itr]).predict_proba(Es_tr[iva])[:, 1])) for itr, iva in inner_cv]
            if float(np.mean(lls)) < best_ll:
                best_ll = float(np.mean(lls)); best_cf = cv
        mf = LogisticRegression(C=best_cf, solver="lbfgs", max_iter=1000).fit(Es_tr, yf_tr)
        oof["probe_fulld"][f_va] = mf.predict_proba(Es_va)[:, 1]
        ca_p["probe_fulld"] += mf.predict_proba(Es_ca)[:, 1] / 5.0
        te_p["probe_fulld"] += mf.predict_proba(Es_te)[:, 1] / 5.0

        # 4. Tuned XGB (k=0, k=64) & R3b BlockWeight XGB / R3c StrongDownwt XGB
        if full_tuning:
            best_cfg_64 = XGB_GRID[0]
            for mname, kk in [("tuned_xgb_k0", 0), ("naive_tuned_xgb64", 64)]:
                X1, Xv, Xc, Xe = _cat(kk)
                best_cfg, best_ll = XGB_GRID[0], 1e9
                for cfg in XGB_GRID:
                    lls = [log_loss(yf_tr[iva], clip_prob(make_xgb(cfg, 42 + fi).fit(X1[itr], yf_tr[itr]).predict_proba(X1[iva])[:, 1])) for itr, iva in inner_cv]
                    if float(np.mean(lls)) < best_ll:
                        best_ll = float(np.mean(lls)); best_cfg = cfg
                if kk == 64:
                    best_cfg_64 = best_cfg
                px_v = np.zeros(len(f_va)); px_c = np.zeros(n_ca); px_e = np.zeros(n_te)
                for sd in xgb_seeds:
                    m = make_xgb(best_cfg, sd + 10 * fi).fit(X1, yf_tr)
                    px_v += m.predict_proba(Xv)[:, 1] / len(xgb_seeds)
                    px_c += m.predict_proba(Xc)[:, 1] / len(xgb_seeds)
                    px_e += m.predict_proba(Xe)[:, 1] / len(xgb_seeds)
                oof[mname][f_va] = px_v
                ca_p[mname] += px_c / 5.0
                te_p[mname] += px_e / 5.0

            best_we, best_ll = 1.0, 1e9
            for we in W_ECG_GRID:
                fw = np.concatenate([np.ones(n_tab), np.full(X1_64.shape[1] - n_tab, we)])
                lls = [log_loss(yf_tr[iva], clip_prob(make_xgb(best_cfg_64, 42 + fi).fit(X1_64[itr], yf_tr[itr], feature_weights=fw).predict_proba(X1_64[iva])[:, 1])) for itr, iva in inner_cv]
                if float(np.mean(lls)) < best_ll:
                    best_ll = float(np.mean(lls)); best_we = we
            meta["blockweight_w_ecg_folds"].append({"fold": fi, "w_ecg": best_we})
            for mname, we_use in [("r3b_blockweight_xgb", best_we), ("r3c_strongdownwt_xgb", 0.01)]:
                fw = np.concatenate([np.ones(n_tab), np.full(X1_64.shape[1] - n_tab, we_use)])
                px_v = np.zeros(len(f_va)); px_c = np.zeros(n_ca); px_e = np.zeros(n_te)
                for sd in xgb_seeds:
                    m = make_xgb(best_cfg_64, sd + 10 * fi).fit(X1_64, yf_tr, feature_weights=fw)
                    px_v += m.predict_proba(Xv_64)[:, 1] / len(xgb_seeds)
                    px_c += m.predict_proba(Xc_64)[:, 1] / len(xgb_seeds)
                    px_e += m.predict_proba(Xe_64)[:, 1] / len(xgb_seeds)
                oof[mname][f_va] = px_v
                ca_p[mname] += px_c / 5.0
                te_p[mname] += px_e / 5.0
        else:
            fw = np.concatenate([np.ones(n_tab), np.full(X1_64.shape[1] - n_tab, 0.01)])
            px_v = np.zeros(len(f_va)); px_c = np.zeros(n_ca); px_e = np.zeros(n_te)
            for sd in xgb_seeds:
                m = make_xgb(XGB_GRID[0], sd + 10 * fi).fit(X1_64, yf_tr, feature_weights=fw)
                px_v += m.predict_proba(Xv_64)[:, 1] / len(xgb_seeds)
                px_c += m.predict_proba(Xc_64)[:, 1] / len(xgb_seeds)
                px_e += m.predict_proba(Xe_64)[:, 1] / len(xgb_seeds)
            oof["r3c_strongdownwt_xgb"][f_va] = px_v
            ca_p["r3c_strongdownwt_xgb"] += px_c / 5.0
            te_p["r3c_strongdownwt_xgb"] += px_e / 5.0

    # Platt-calibrate non-probe models
    cal_oof, cal_ca, cal_te = {}, {}, {}
    for k in keys_direct:
        if k.startswith("probe_"):
            cal_oof[k], cal_ca[k], cal_te[k] = clip_prob(oof[k]), clip_prob(ca_p[k]), clip_prob(te_p[k])
        else:
            cal_oof[k], cal_ca[k], cal_te[k] = platt_cal(oof[k], y_tr, ca_p[k], te_p[k])

    if full_tuning:
        for bname, xk, lk in [("tuned_optblend_k0", "tuned_xgb_k0", "iso_lr_k0"), ("naive_tuned_optblend64", "naive_tuned_xgb64", "naive_iso_lr64")]:
            best_w, best_ll = 0.7, 1e9
            for w in BLEND_W_GRID:
                ll = log_loss(y_tr, clip_prob(w * oof[xk] + (1.0 - w) * oof[lk]))
                if ll < best_ll:
                    best_ll = ll; best_w = w
            po = best_w * oof[xk] + (1.0 - best_w) * oof[lk]
            pc = best_w * ca_p[xk] + (1.0 - best_w) * ca_p[lk]
            pe = best_w * te_p[xk] + (1.0 - best_w) * te_p[lk]
            cal_oof[bname], cal_ca[bname], cal_te[bname] = platt_cal(po, y_tr, pc, pe)

    # Calibration-gated late fusion (Stage 3 stacking) across 8-PC, adaptive k*, 64-PC, and Full-D Ridge
    prior_logit = float(safe_logit(np.array([np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4)]))[0])
    z2_tr = safe_logit(cal_oof["tab_fixed70_30"])
    z2_ca = safe_logit(cal_ca["tab_fixed70_30"])
    z2_te = safe_logit(cal_te["tab_fixed70_30"])

    for label, pkey, out_g, out_f in [
        ("r1_8pc", "probe_8pc", "r1_8pc_gated_lf", "r1b_8pc_fixed_g1"),
        ("r2_adapt", "probe_adapt", "r2a_adapt_gated_lf", "r2c_adapt_fixed_g1"),
        ("k64_lf", "probe_64pc", "k64_gated_lf", "k64_fixed_g1"),
        ("fulld_lf", "probe_fulld", "fulld_gated_lf", "fulld_fixed_g1"),
    ]:
        s3 = fit_stage3_stacking(
            z2_tr, safe_logit(cal_oof[pkey]) - prior_logit, y_tr,
            z2_ca, safe_logit(cal_ca[pkey]) - prior_logit, y_ca,
            z2_te, safe_logit(cal_te[pkey]) - prior_logit,
        )
        cal_te[out_g] = s3["p_gated_te"]
        cal_te[out_f] = s3["p_fixed_g1_te"]
        meta[f"{label}_gamma_star"] = s3["gamma_star"]
        meta[f"{label}_beta_w"] = round(s3["beta_w"], 4)

    return cal_te, meta


def run_dim_sweep_positive_control(
    X_tab: np.ndarray, E: np.ndarray, y: np.ndarray,
    tr_idx: np.ndarray, ca_idx: np.ndarray, te_idx: np.ndarray,
    encoder_name: str,
) -> list[dict[str, Any]]:
    """k in {0, 4, 8, 16, 32, 64, 128, 256} sweep comparing Direct Concat (Fixed 70/30, Iso-LR), BlockReg LR, and Gated LF."""
    X_tr_raw, E_tr_raw, y_tr = X_tab[tr_idx], E[tr_idx], y[tr_idx]
    X_ca_raw, E_ca_raw, y_ca = X_tab[ca_idx], E[ca_idx], y[ca_idx]
    X_te_raw, E_te_raw, y_te = X_tab[te_idx], E[te_idx], y[te_idx]
    n_tab = X_tab.shape[1]
    n_tr, n_ca, n_te = len(tr_idx), len(ca_idx), len(te_idx)
    max_k = min(max(K_SWEEP), E_tr_raw.shape[1], int(len(tr_idx) * 0.75))
    k_list = [k for k in K_SWEEP if k <= max_k]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(X_tr_raw, y_tr))

    # Precompute fold matrices up to max_k
    fcache = []
    for fi, (f_tr, f_va) in enumerate(folds):
        Xt_tr, Z_tr, Es_tr, Xt_va, Z_va, Es_va, Xt_ca, Z_ca, Es_ca, Xt_te, Z_te, Es_te = preprocess_fold(
            X_tr_raw[f_tr], E_tr_raw[f_tr],
            X_tr_raw[f_va], E_tr_raw[f_va],
            X_ca_raw, E_ca_raw,
            X_te_raw, E_te_raw,
            k_max=max_k,
        )
        inner_cv = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + fi).split(Xt_tr, y_tr[f_tr]))
        # Precompute best_c_k0 for BlockReg
        best_c0, best_ll0 = LR_GRID[0], 1e9
        for cv in LR_GRID:
            lls = [log_loss(y_tr[f_tr][iva], clip_prob(LogisticRegression(C=cv, solver="lbfgs", max_iter=800).fit(Xt_tr[itr], y_tr[f_tr][itr]).predict_proba(Xt_tr[iva])[:, 1])) for itr, iva in inner_cv]
            if float(np.mean(lls)) < best_ll0:
                best_ll0 = float(np.mean(lls)); best_c0 = cv
        fcache.append({
            "fi": fi, "f_tr": f_tr, "f_va": f_va, "inner_cv": inner_cv, "best_c0": best_c0,
            "Xt_tr": Xt_tr, "Xt_va": Xt_va, "Xt_ca": Xt_ca, "Xt_te": Xt_te,
            "Z_tr": Z_tr, "Z_va": Z_va, "Z_ca": Z_ca, "Z_te": Z_te,
            "Es_tr": Es_tr, "Es_va": Es_va, "Es_ca": Es_ca, "Es_te": Es_te,
        })

    # Compute k=0 tabular baseline for late-fusion anchor
    oof_t0 = np.zeros(n_tr); ca_t0 = np.zeros(n_ca); te_t0 = np.zeros(n_te)
    for fc in fcache:
        yf = y_tr[fc["f_tr"]]
        px_v = np.zeros(len(fc["f_va"])); px_c = np.zeros(n_ca); px_e = np.zeros(n_te)
        for sd in (42, 43, 44):
            m = make_xgb(XGB_GRID[0], sd + 10 * fc["fi"]).fit(fc["Xt_tr"], yf)
            px_v += m.predict_proba(fc["Xt_va"])[:, 1] / 3.0
            px_c += m.predict_proba(fc["Xt_ca"])[:, 1] / 3.0
            px_e += m.predict_proba(fc["Xt_te"])[:, 1] / 3.0
        lr = LogisticRegression(C=0.25, solver="lbfgs", max_iter=1000).fit(fc["Xt_tr"], yf)
        oof_t0[fc["f_va"]] = 0.7 * px_v + 0.3 * lr.predict_proba(fc["Xt_va"])[:, 1]
        ca_t0 += (0.7 * px_c + 0.3 * lr.predict_proba(fc["Xt_ca"])[:, 1]) / 5.0
        te_t0 += (0.7 * px_e + 0.3 * lr.predict_proba(fc["Xt_te"])[:, 1]) / 5.0
    cal_oof_t0, cal_ca_t0, cal_te_t0 = platt_cal(oof_t0, y_tr, ca_t0, te_t0)
    z2_tr, z2_ca, z2_te = safe_logit(cal_oof_t0), safe_logit(cal_ca_t0), safe_logit(cal_te_t0)
    prior_l = float(safe_logit(np.array([np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4)]))[0])
    base_7030_auc = float(roc_auc_score(y_te, cal_te_t0))
    base_7030_ll = float(log_loss(y_te, cal_te_t0))

    rows = []
    base_iso_auc = None
    base_iso_ll = None
    for k in k_list:
        oof_70 = np.zeros(n_tr); ca_70 = np.zeros(n_ca); te_70 = np.zeros(n_te)
        oof_il = np.zeros(n_tr); ca_il = np.zeros(n_ca); te_il = np.zeros(n_te)
        oof_br = np.zeros(n_tr); ca_br = np.zeros(n_ca); te_br = np.zeros(n_te)
        oof_pr = np.zeros(n_tr); ca_pr = np.zeros(n_ca); te_pr = np.zeros(n_te)

        for fc in fcache:
            yf = y_tr[fc["f_tr"]]
            if k == 0:
                X1, Xv, Xc, Xe = fc["Xt_tr"], fc["Xt_va"], fc["Xt_ca"], fc["Xt_te"]
            else:
                X1 = np.hstack([fc["Xt_tr"], fc["Z_tr"][:, :k]])
                Xv = np.hstack([fc["Xt_va"], fc["Z_va"][:, :k]])
                Xc = np.hstack([fc["Xt_ca"], fc["Z_ca"][:, :k]])
                Xe = np.hstack([fc["Xt_te"], fc["Z_te"][:, :k]])

            # Fixed 70/30
            if k == 0:
                oof_70[fc["f_va"]] = oof_t0[fc["f_va"]]
                ca_70 = ca_t0.copy(); te_70 = te_t0.copy()
            else:
                px_v = np.zeros(len(fc["f_va"])); px_c = np.zeros(n_ca); px_e = np.zeros(n_te)
                for sd in (42, 43, 44):
                    m = make_xgb(XGB_GRID[0], sd + 10 * fc["fi"]).fit(X1, yf)
                    px_v += m.predict_proba(Xv)[:, 1] / 3.0
                    px_c += m.predict_proba(Xc)[:, 1] / 3.0
                    px_e += m.predict_proba(Xe)[:, 1] / 3.0
                lr = LogisticRegression(C=0.25, solver="lbfgs", max_iter=1000).fit(X1, yf)
                oof_70[fc["f_va"]] = 0.7 * px_v + 0.3 * lr.predict_proba(Xv)[:, 1]
                ca_70 += (0.7 * px_c + 0.3 * lr.predict_proba(Xc)[:, 1]) / 5.0
                te_70 += (0.7 * px_e + 0.3 * lr.predict_proba(Xe)[:, 1]) / 5.0

            # Iso LR
            best_c, best_ll = LR_GRID[0], 1e9
            for cv in LR_GRID:
                lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, solver="lbfgs", max_iter=800).fit(X1[itr], yf[itr]).predict_proba(X1[iva])[:, 1])) for itr, iva in fc["inner_cv"]]
                if float(np.mean(lls)) < best_ll:
                    best_ll = float(np.mean(lls)); best_c = cv
            mil = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1000).fit(X1, yf)
            oof_il[fc["f_va"]] = mil.predict_proba(Xv)[:, 1]
            ca_il += mil.predict_proba(Xc)[:, 1] / 5.0
            te_il += mil.predict_proba(Xe)[:, 1] / 5.0

            if k > 0:
                # BlockReg LR
                best_ce, best_ll = C_ECG_GRID_8[0], 1e9
                for ce in C_ECG_GRID_8:
                    lls = []
                    for itr, iva in fc["inner_cv"]:
                        wb, bb = fit_block_lr(X1[itr], yf[itr], n_tab, fc["best_c0"], ce)
                        lls.append(log_loss(yf[iva], predict_block_lr(X1[iva], wb, bb)))
                    if float(np.mean(lls)) < best_ll:
                        best_ll = float(np.mean(lls)); best_ce = ce
                wf, bf = fit_block_lr(X1, yf, n_tab, fc["best_c0"], best_ce)
                oof_br[fc["f_va"]] = predict_block_lr(Xv, wf, bf)
                ca_br += predict_block_lr(Xc, wf, bf) / 5.0
                te_br += predict_block_lr(Xe, wf, bf) / 5.0

                # Standalone k-PC probe for Gated LF
                Z1, Zv, Zc, Ze = fc["Z_tr"][:, :k], fc["Z_va"][:, :k], fc["Z_ca"][:, :k], fc["Z_te"][:, :k]
                best_cp, best_llp = 0.05, 1e9
                for cv in (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.25, 1.0):
                    lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, solver="lbfgs", max_iter=800).fit(Z1[itr], yf[itr]).predict_proba(Z1[iva])[:, 1])) for itr, iva in fc["inner_cv"]]
                    if float(np.mean(lls)) < best_llp:
                        best_llp = float(np.mean(lls)); best_cp = cv
                mp = LogisticRegression(C=best_cp, solver="lbfgs", max_iter=1000).fit(Z1, yf)
                oof_pr[fc["f_va"]] = mp.predict_proba(Zv)[:, 1]
                ca_pr += mp.predict_proba(Zc)[:, 1] / 5.0
                te_pr += mp.predict_proba(Ze)[:, 1] / 5.0

        _, _, pt_70 = (cal_oof_t0, cal_ca_t0, cal_te_t0) if k == 0 else platt_cal(oof_70, y_tr, ca_70, te_70)
        _, _, pt_il = platt_cal(oof_il, y_tr, ca_il, te_il)
        if k == 0:
            base_iso_auc = float(roc_auc_score(y_te, pt_il))
            base_iso_ll = float(log_loss(y_te, pt_il))
            pt_br = pt_il.copy()
            pt_glf = cal_te_t0.copy()
            probe_auc = float("nan")
            gamma_s = 0.0
        else:
            _, _, pt_br = platt_cal(oof_br, y_tr, ca_br, te_br)
            s3 = fit_stage3_stacking(
                z2_tr, safe_logit(oof_pr) - prior_l, y_tr,
                z2_ca, safe_logit(ca_pr) - prior_l, y_ca,
                z2_te, safe_logit(te_pr) - prior_l,
            )
            pt_glf = s3["p_gated_te"]
            probe_auc = float(roc_auc_score(y_te, clip_prob(te_pr)))
            gamma_s = float(s3["gamma_star"])

        for arm_label, pt, ref_auc, ref_ll in [
            ("DirectConcat_Fixed70_30", pt_70, base_7030_auc, base_7030_ll),
            ("DirectConcat_IsoLR", pt_il, base_iso_auc, base_iso_ll),
            ("BlockReg_LR", pt_br, base_iso_auc, base_iso_ll),
            ("Gated_LateFusion", pt_glf, base_7030_auc, base_7030_ll),
        ]:
            auc_v = float(roc_auc_score(y_te, pt))
            ll_v = float(log_loss(y_te, pt))
            rows.append({
                "encoder": encoder_name,
                "k_pca": k,
                "arm": arm_label,
                "test_auroc": round(auc_v, 5),
                "test_logloss": round(ll_v, 5),
                "delta_auroc_vs_k0": round(auc_v - ref_auc, 5),
                "delta_logloss_vs_k0": round(ll_v - ref_ll, 5),
                "probe_test_auroc": round(probe_auc, 5) if not math.isnan(probe_auc) else None,
                "gamma_star": gamma_s if arm_label == "Gated_LateFusion" else None,
            })

    # Add Full-D Ridge Gated LF row (k = E.shape[1])
    oof_pf = np.zeros(n_tr); ca_pf = np.zeros(n_ca); te_pf = np.zeros(n_te)
    for fc in fcache:
        yf = y_tr[fc["f_tr"]]
        best_cf, best_ll = 1e-3, 1e9
        for cv in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1):
            lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, solver="lbfgs", max_iter=800).fit(fc["Es_tr"][itr], yf[itr]).predict_proba(fc["Es_tr"][iva])[:, 1])) for itr, iva in fc["inner_cv"]]
            if float(np.mean(lls)) < best_ll:
                best_ll = float(np.mean(lls)); best_cf = cv
        mpf = LogisticRegression(C=best_cf, solver="lbfgs", max_iter=1000).fit(fc["Es_tr"], yf)
        oof_pf[fc["f_va"]] = mpf.predict_proba(fc["Es_va"])[:, 1]
        ca_pf += mpf.predict_proba(fc["Es_ca"])[:, 1] / 5.0
        te_pf += mpf.predict_proba(fc["Es_te"])[:, 1] / 5.0
    s3f = fit_stage3_stacking(
        z2_tr, safe_logit(oof_pf) - prior_l, y_tr,
        z2_ca, safe_logit(ca_pf) - prior_l, y_ca,
        z2_te, safe_logit(te_pf) - prior_l,
    )
    auc_f = float(roc_auc_score(y_te, s3f["p_gated_te"]))
    ll_f = float(log_loss(y_te, s3f["p_gated_te"]))
    rows.append({
        "encoder": encoder_name,
        "k_pca": int(E.shape[1]),
        "arm": "FullD_Ridge_Gated_LF",
        "test_auroc": round(auc_f, 5),
        "test_logloss": round(ll_f, 5),
        "delta_auroc_vs_k0": round(auc_f - base_7030_auc, 5),
        "delta_logloss_vs_k0": round(ll_f - base_7030_ll, 5),
        "probe_test_auroc": round(float(roc_auc_score(y_te, clip_prob(te_pf))), 5),
        "gamma_star": float(s3f["gamma_star"]),
    })
    return rows


def main() -> None:
    t0 = time.time()
    print("=== V14.2 HIGH-ECG-SIGNAL CARDIAC POSITIVE-CONTROL BENCHMARK (LVEF <= 40%, MIMIC-IV) ===")
    df, E_1lead, _, num_cols, cat_cols, pid_col, id_col, _ = load_cohort("mimic")
    ef = pd.read_parquet(R2_DIR / "mimic_5617_clean_echo_lvef.parquet")
    df_all = df.merge(ef, on="subject_id", how="left", validate="one_to_one")

    # Align all 4 encoders to the 5,617 master order first
    emb_all: dict[str, np.ndarray] = {"ECGFounder_1Lead_LeadII": E_1lead.astype(np.float32)}
    d12 = pd.read_parquet(R2_CACHE / "mimic_5617_ecgfounder_12lead_emb.parquet").set_index("hadm_id").loc[df_all["hadm_id"]]
    emb_all["ECGFounder_12Lead"] = d12[[c for c in d12.columns if c.startswith("ef12_emb_")]].to_numpy(dtype=np.float32)
    dc = pd.read_parquet(R2_CACHE / "mimic_5617_code_resnet_emb.parquet").set_index("hadm_id").loc[df_all["hadm_id"]]
    emb_all["CODE_12Lead_ResNet1d"] = dc[[c for c in dc.columns if c.startswith("code_emb_")]].to_numpy(dtype=np.float32)
    dh = pd.read_parquet(R2_CACHE / "mimic_5617_hubert_ecg_small_emb.parquet").set_index("hadm_id").loc[df_all["hadm_id"]]
    emb_all["HuBERT_ECG_Small_12Lead"] = dh[[c for c in dh.columns if c.startswith("hubert_emb_")]].to_numpy(dtype=np.float32)

    # Filter to ECHO-linked subset (n = 2,930 unique subjects)
    mask_ef = df_all["lvef_pct"].notna().to_numpy()
    df_ef = df_all.loc[mask_ef].reset_index(drop=True)
    emb_ef = {k: v[mask_ef] for k, v in emb_all.items()}
    assert df_ef["subject_id"].nunique() == len(df_ef) == 2930

    X_tab72 = df_ef[num_cols].to_numpy(dtype=np.float64)
    cols_nochf = [c for c in num_cols if c != "chf"]
    X_tab71 = df_ef[cols_nochf].to_numpy(dtype=np.float64)
    y_ef40 = (df_ef["lvef_pct"].to_numpy() <= 40.0).astype(int)
    y_ef50 = (df_ef["lvef_pct"].to_numpy() < 50.0).astype(int)

    tr_idx = np.where(df_ef["outer_split"].to_numpy() == "train")[0]
    ca_idx = np.where(df_ef["outer_split"].to_numpy() == "cal")[0]
    te_idx = np.where(df_ef["outer_split"].to_numpy() == "test")[0]

    summary: dict[str, Any] = {
        "benchmark_id": "STUDY43_V14_2_CARDIAC_POSITIVE_CONTROL_LVEF",
        "cohort_summary": {
            "n_total": int(len(df_ef)),
            "unique_patients": int(df_ef["subject_id"].nunique()),
            "n_train": int(len(tr_idx)), "events_train_le40": int(y_ef40[tr_idx].sum()),
            "n_cal": int(len(ca_idx)), "events_cal_le40": int(y_ef40[ca_idx].sum()),
            "n_test": int(len(te_idx)), "events_test_le40": int(y_ef40[te_idx].sum()),
            "prevalence_le40_pct": round(100.0 * float(y_ef40.mean()), 2),
            "events_total_lt50": int(y_ef50.sum()),
            "events_test_lt50": int(y_ef50[te_idx].sum()),
            "median_echo_hrs_before_t0": round(float(df_ef["hrs_before_t0"].median()), 2),
            "iqr_echo_hrs_before_t0": [round(float(df_ef["hrs_before_t0"].quantile(0.25)), 2), round(float(df_ef["hrs_before_t0"].quantile(0.75)), 2)],
        },
        "part_a_locked_4encoders": {},
        "part_b_10split_stability": {},
        "part_c_sensitivities": {},
    }

    # --- PART A: Locked split across ALL 4 encoders (LVEF <= 40%, exact 72 tabular features) ---
    locked_rows = []
    contrast_rows = []
    enc_order = ["ECGFounder_12Lead", "CODE_12Lead_ResNet1d", "ECGFounder_1Lead_LeadII", "HuBERT_ECG_Small_12Lead"]
    for enc in enc_order:
        te0 = time.time()
        print(f"\n[Part A] Locked split LVEF<=40% | {enc} ({emb_ef[enc].shape[1]}-dim)...")
        preds, meta = run_positive_control_split(X_tab72, emb_ef[enc], y_ef40, tr_idx, ca_idx, te_idx, full_tuning=True)
        y_te = y_ef40[te_idx]
        metrics = {m: eval_single_metrics(y_te, p) for m, p in preds.items()}

        # Key paired bootstrap contrasts (seed=42, B=2,000)
        contrast_specs = [
            ("R1_8PC_GatedLF_vs_Tab0", "r1_8pc_gated_lf", "tab_fixed70_30"),
            ("R2a_AdaptK_GatedLF_vs_Tab0", "r2a_adapt_gated_lf", "tab_fixed70_30"),
            ("K64_GatedLF_vs_Tab0", "k64_gated_lf", "tab_fixed70_30"),
            ("FullD_GatedLF_vs_Tab0", "fulld_gated_lf", "tab_fixed70_30"),
            ("Naive_Fixed64_vs_Tab0", "naive_fixed64", "tab_fixed70_30"),
            ("Naive_TunedOptBlend64_vs_Tab0", "naive_tuned_optblend64", "tuned_optblend_k0"),
            ("R1_8PC_GatedLF_vs_Naive_Fixed64", "r1_8pc_gated_lf", "naive_fixed64"),
            ("R1_8PC_GatedLF_vs_Naive_TunedOptBlend64", "r1_8pc_gated_lf", "naive_tuned_optblend64"),
            ("FullD_GatedLF_vs_R1_8PC_GatedLF", "fulld_gated_lf", "r1_8pc_gated_lf"),
            ("FullD_GatedLF_vs_Naive_Fixed64", "fulld_gated_lf", "naive_fixed64"),
            ("FullD_GatedLF_vs_Naive_TunedOptBlend64", "fulld_gated_lf", "naive_tuned_optblend64"),
            ("R3a_BlockRegLR_vs_IsoLR64", "r3a_blockreg_lr_8cfg", "naive_iso_lr64"),
            ("R3a_BlockRegLR_vs_IsoLR0", "r3a_blockreg_lr_8cfg", "iso_lr_k0"),
            ("R3a_BlockRegLR_vs_ForcedC001", "r3a_blockreg_lr_8cfg", "r3a_forced_heavy_c001"),
            ("R3b_BlockWeightXGB_vs_TunedXGB64", "r3b_blockweight_xgb", "naive_tuned_xgb64"),
            ("R3b_BlockWeightXGB_vs_StrongDownwt001", "r3b_blockweight_xgb", "r3c_strongdownwt_xgb"),
            ("R3b_BlockWeightXGB_vs_TunedXGB0", "r3b_blockweight_xgb", "tuned_xgb_k0"),
            ("R3c_StrongDownwt001_vs_TunedXGB0", "r3c_strongdownwt_xgb", "tuned_xgb_k0"),
        ]
        contrasts = {cname: paired_boot(y_te, preds[ma], preds[mb], n_boot=2000, seed=42) for cname, ma, mb in contrast_specs}

        summary["part_a_locked_4encoders"][enc] = {
            "meta": meta,
            "metrics": metrics,
            "contrasts": contrasts,
            "elapsed_sec": round(time.time() - te0, 1),
        }
        for m, mv in metrics.items():
            locked_rows.append({"encoder": enc, "model": m, **mv})
        for cname, cv in contrasts.items():
            contrast_rows.append({"encoder": enc, "contrast": cname, **cv})

        c_ecgs = [x["c_ecg"] for x in meta["blockreg_c_ecg_folds"]]
        w_ecgs = [x["w_ecg"] for x in meta["blockweight_w_ecg_folds"]]
        print(
            f"  Tab0={metrics['tab_fixed70_30']['auroc']:.4f} | Probe8={metrics['probe_8pc']['auroc']:.4f} "
            f"| ProbeFullD={metrics['probe_fulld']['auroc']:.4f} | R1(8PC_GLF)={metrics['r1_8pc_gated_lf']['auroc']:.4f} (g={meta['r1_8pc_gamma_star']}) "
            f"| FullD_GLF={metrics['fulld_gated_lf']['auroc']:.4f} (g={meta['fulld_lf_gamma_star']}) "
            f"| NaiveFix64={metrics['naive_fixed64']['auroc']:.4f} | NaiveTuned64={metrics['naive_tuned_optblend64']['auroc']:.4f}"
        )
        print(
            f"  IsoLR0={metrics['iso_lr_k0']['auroc']:.4f} | IsoLR64={metrics['naive_iso_lr64']['auroc']:.4f} "
            f"| R3a_BlockReg={metrics['r3a_blockreg_lr_8cfg']['auroc']:.4f} (C_ecg={c_ecgs}) | ForcedC001={metrics['r3a_forced_heavy_c001']['auroc']:.4f}"
        )
        print(
            f"  XGB0={metrics['tuned_xgb_k0']['auroc']:.4f} | XGB64={metrics['naive_tuned_xgb64']['auroc']:.4f} "
            f"| R3b_BW={metrics['r3b_blockweight_xgb']['auroc']:.4f} (w_ecg={w_ecgs}) | R3c_w001={metrics['r3c_strongdownwt_xgb']['auroc']:.4f}"
        )

    pd.DataFrame(locked_rows).to_csv(OUT / "v14_2_posctrl_locked_4encoders_metrics.csv", index=False)
    pd.DataFrame(contrast_rows).to_csv(OUT / "v14_2_posctrl_locked_4encoders_contrasts.csv", index=False)

    # --- PART B: 10-split repeated stability (seeds 101..110) on primary zero-overlap 12-lead encoders ---
    stab_rows = []
    for enc in ["ECGFounder_12Lead", "CODE_12Lead_ResNet1d"]:
        tb0 = time.time()
        print(f"\n[Part B] 10-split patient-isolated stability (seeds 101..110) | {enc}...")
        split_recs = []
        for sd in range(101, 111):
            sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=sd)
            tr_s, tmp_s = next(sss1.split(X_tab72, y_ef40))
            sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=sd + 1000)
            ca_rel, te_rel = next(sss2.split(X_tab72[tmp_s], y_ef40[tmp_s]))
            ca_s, te_s = tmp_s[ca_rel], tmp_s[te_rel]
            preds_s, meta_s = run_positive_control_split(X_tab72, emb_ef[enc], y_ef40, tr_s, ca_s, te_s, full_tuning=False, xgb_seeds=(42,))
            ys = y_ef40[te_s]
            rec = {
                "encoder": enc, "seed": sd,
                "r1_gamma": meta_s["r1_8pc_gamma_star"],
                "fulld_gamma": meta_s["fulld_lf_gamma_star"],
                "c_ecg_median": float(np.median([x["c_ecg"] for x in meta_s["blockreg_c_ecg_folds"]])),
            }
            for mk in [
                "tab_fixed70_30", "probe_8pc", "probe_fulld",
                "r1_8pc_gated_lf", "r2a_adapt_gated_lf", "k64_gated_lf", "fulld_gated_lf",
                "r1c_8pc_concat", "naive_fixed64",
                "iso_lr_k0", "naive_iso_lr64", "r3a_blockreg_lr_8cfg", "r3a_forced_heavy_c001",
                "fixed_xgb_k0", "fixed_xgb64", "r3c_strongdownwt_xgb",
            ]:
                rec[f"{mk}_auc"] = float(roc_auc_score(ys, clip_prob(preds_s[mk])))
                rec[f"{mk}_ll"] = float(log_loss(ys, clip_prob(preds_s[mk])))
            split_recs.append(rec)
            stab_rows.append(rec)

        sdf = pd.DataFrame(split_recs)
        def _agg(col_a: str, col_b: str) -> dict[str, Any]:
            da = sdf[f"{col_a}_auc"] - sdf[f"{col_b}_auc"]
            dl = sdf[f"{col_a}_ll"] - sdf[f"{col_b}_ll"]
            return {
                "delta_auc_mean": round(float(da.mean()), 5),
                "delta_auc_sd": round(float(da.std(ddof=1)), 5),
                "auc_win_rate": round(float((da > 0).mean()), 3),
                "delta_ll_mean": round(float(dl.mean()), 5),
                "delta_ll_sd": round(float(dl.std(ddof=1)), 5),
                "ll_win_rate": round(float((dl < 0).mean()), 3),
            }

        summary["part_b_10split_stability"][enc] = {
            "n_splits": 10,
            "elapsed_sec": round(time.time() - tb0, 1),
            "r1_gamma_nonzero_frac": round(float((sdf["r1_gamma"] > 0).mean()), 3),
            "r1_gamma_median": float(sdf["r1_gamma"].median()),
            "fulld_gamma_nonzero_frac": round(float((sdf["fulld_gamma"] > 0).mean()), 3),
            "fulld_gamma_median": float(sdf["fulld_gamma"].median()),
            "c_ecg_median_across_splits": float(sdf["c_ecg_median"].median()),
            "mean_aurocs": {
                mk: round(float(sdf[f"{mk}_auc"].mean()), 5)
                for mk in [
                    "tab_fixed70_30", "probe_8pc", "probe_fulld",
                    "r1_8pc_gated_lf", "r2a_adapt_gated_lf", "k64_gated_lf", "fulld_gated_lf",
                    "r1c_8pc_concat", "naive_fixed64",
                    "iso_lr_k0", "naive_iso_lr64", "r3a_blockreg_lr_8cfg", "r3a_forced_heavy_c001",
                    "fixed_xgb_k0", "fixed_xgb64", "r3c_strongdownwt_xgb",
                ]
            },
            "contrasts_10split": {
                "R1_8PC_GatedLF_vs_Tab0": _agg("r1_8pc_gated_lf", "tab_fixed70_30"),
                "R2a_AdaptK_GatedLF_vs_Tab0": _agg("r2a_adapt_gated_lf", "tab_fixed70_30"),
                "K64_GatedLF_vs_Tab0": _agg("k64_gated_lf", "tab_fixed70_30"),
                "FullD_GatedLF_vs_Tab0": _agg("fulld_gated_lf", "tab_fixed70_30"),
                "Naive_Fixed64_vs_Tab0": _agg("naive_fixed64", "tab_fixed70_30"),
                "R1_8PC_GatedLF_vs_Naive_Fixed64": _agg("r1_8pc_gated_lf", "naive_fixed64"),
                "FullD_GatedLF_vs_R1_8PC_GatedLF": _agg("fulld_gated_lf", "r1_8pc_gated_lf"),
                "FullD_GatedLF_vs_Naive_Fixed64": _agg("fulld_gated_lf", "naive_fixed64"),
                "R3a_BlockRegLR_vs_IsoLR64": _agg("r3a_blockreg_lr_8cfg", "naive_iso_lr64"),
                "R3a_BlockRegLR_vs_IsoLR0": _agg("r3a_blockreg_lr_8cfg", "iso_lr_k0"),
                "R3a_BlockRegLR_vs_ForcedC001": _agg("r3a_blockreg_lr_8cfg", "r3a_forced_heavy_c001"),
                "FixedXGB64_vs_StrongDownwt001": _agg("fixed_xgb64", "r3c_strongdownwt_xgb"),
                "StrongDownwt001_vs_FixedXGB0": _agg("r3c_strongdownwt_xgb", "fixed_xgb_k0"),
            },
        }
        print("  10-split mean AUROCs:", summary["part_b_10split_stability"][enc]["mean_aurocs"])
        print("  10-split R1 vs Tab0:", summary["part_b_10split_stability"][enc]["contrasts_10split"]["R1_8PC_GatedLF_vs_Tab0"])
        print("  10-split FullD vs Tab0:", summary["part_b_10split_stability"][enc]["contrasts_10split"]["FullD_GatedLF_vs_Tab0"])
        print("  10-split R1 vs Naive64:", summary["part_b_10split_stability"][enc]["contrasts_10split"]["R1_8PC_GatedLF_vs_Naive_Fixed64"])
        print("  10-split FullD vs R1:", summary["part_b_10split_stability"][enc]["contrasts_10split"]["FullD_GatedLF_vs_R1_8PC_GatedLF"])

    pd.DataFrame(stab_rows).to_csv(OUT / "v14_2_posctrl_10split_stability.csv", index=False)

    # --- PART C: 3 Sensitivity Benchmarks on primary ECGFounder_12Lead ---
    print("\n[Part C] Sensitivity checks on ECGFounder_12Lead...")
    mask_30d = df_ef["lvef_30d_pct"].notna().to_numpy()
    df_30d = df_ef.loc[mask_30d].reset_index(drop=True)
    X_30d = df_30d[num_cols].to_numpy(dtype=np.float64)
    E_30d = emb_ef["ECGFounder_12Lead"][mask_30d]
    y_30d = (df_30d["lvef_30d_pct"].to_numpy() <= 40.0).astype(int)
    tr_30 = np.where(df_30d["outer_split"].to_numpy() == "train")[0]
    ca_30 = np.where(df_30d["outer_split"].to_numpy() == "cal")[0]
    te_30 = np.where(df_30d["outer_split"].to_numpy() == "test")[0]

    sens_specs = [
        ("Sens_NoCHF_LVEF_le40", X_tab71, emb_ef["ECGFounder_12Lead"], y_ef40, tr_idx, ca_idx, te_idx),
        ("Sens_LVEF_lt50", X_tab72, emb_ef["ECGFounder_12Lead"], y_ef50, tr_idx, ca_idx, te_idx),
        ("Sens_Echo30d_LVEF_le40", X_30d, E_30d, y_30d, tr_30, ca_30, te_30),
    ]
    for sname, Xs, Es, ys_all, itr, ica, ite in sens_specs:
        ps, ms = run_positive_control_split(Xs, Es, ys_all, itr, ica, ite, full_tuning=True)
        yte = ys_all[ite]
        met = {m: eval_single_metrics(yte, p) for m, p in ps.items()}
        con = {
            "R1_vs_Tab0": paired_boot(yte, ps["r1_8pc_gated_lf"], ps["tab_fixed70_30"]),
            "FullD_vs_Tab0": paired_boot(yte, ps["fulld_gated_lf"], ps["tab_fixed70_30"]),
            "R1_vs_NaiveFix64": paired_boot(yte, ps["r1_8pc_gated_lf"], ps["naive_fixed64"]),
            "FullD_vs_R1": paired_boot(yte, ps["fulld_gated_lf"], ps["r1_8pc_gated_lf"]),
            "R3a_vs_IsoLR64": paired_boot(yte, ps["r3a_blockreg_lr_8cfg"], ps["naive_iso_lr64"]),
            "R3b_vs_StrongDownwt": paired_boot(yte, ps["r3b_blockweight_xgb"], ps["r3c_strongdownwt_xgb"]),
        }
        summary["part_c_sensitivities"][sname] = {"meta": ms, "metrics": met, "contrasts": con}
        print(
            f"  {sname}: Tab0={met['tab_fixed70_30']['auroc']:.4f}, ProbeFullD={met['probe_fulld']['auroc']:.4f}, "
            f"R1={met['r1_8pc_gated_lf']['auroc']:.4f} (g={ms['r1_8pc_gamma_star']}), "
            f"FullD_GLF={met['fulld_gated_lf']['auroc']:.4f} (g={ms['fulld_lf_gamma_star']}), "
            f"NaiveFix64={met['naive_fixed64']['auroc']:.4f}, R3a={met['r3a_blockreg_lr_8cfg']['auroc']:.4f}"
        )

    # --- PART D: Dimension sweep k in {0, 4, 8, 16, 32, 64, 128, 256} (+ Full-D LF) ---
    print("\n[Part D] Dimension sweep on LVEF <= 40% (ECGFounder_12Lead & CODE_12Lead_ResNet1d)...")
    sweep_rows = []
    for enc in ["ECGFounder_12Lead", "CODE_12Lead_ResNet1d"]:
        sweep_rows.extend(run_dim_sweep_positive_control(X_tab72, emb_ef[enc], y_ef40, tr_idx, ca_idx, te_idx, enc))
    pd.DataFrame(sweep_rows).to_csv(OUT / "v14_2_posctrl_dim_sweep.csv", index=False)

    summary["total_elapsed_sec"] = round(time.time() - t0, 1)
    (OUT / "v14_2_posctrl_lvef_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE! Total elapsed: {summary['total_elapsed_sec']}s -> {OUT / 'v14_2_posctrl_lvef_summary.json'}")


if __name__ == "__main__":
    main()
