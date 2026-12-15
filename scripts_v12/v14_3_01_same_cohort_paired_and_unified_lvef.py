#!/usr/bin/env python3
"""
v14_3_01_same_cohort_paired_and_unified_lvef.py

Study43 V14.3 (v4.3.0) Unified-Grid Cardiac Positive Control & Same-Cohort Paired Reversal Audit:
  1. Audits exact ECG-vs-Echo timing (hours between resting echo and handover ECG) and resting LVEF source types
     across all n = 2,930 MIMIC-IV discovery patients with linked pre-handover echocardiography.
  2. Fixes ALL grid & preprocessing parity issues identified in forensic review:
       - Unifies the exact same 9-point Ridge C grid [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.25, 1.0]
         and 4-fold inner CV across 8-PC, adaptive k*, 64-PC, and Full-D ECG probes (and all k-sweep probes).
       - Removes pre-PCA +-8 clipping on raw standardized embeddings (fitting full-SVD PCA on raw z-scored
         embeddings, then applying post-PCA z-standardization clipped to +-8, matching discovery & external).
  3. Same-Cohort Paired Within-Patient Reversal (n = 2,930, identical 1,744 / 564 / 622 split, 72 features,
     all 4 frozen encoders):
       - Evaluates identical fixed 70/30 direct concatenation (k = 0, 8, 64), unified-grid gated late fusion
         (8-PC, 64-PC, Full-D), and adaptive Block-Reg LR on BOTH (a) 30-day MAKE/AKI and (b) prior LVEF <= 40%.
       - Computes 2,000 paired patient bootstraps for Delta(8 - 64) on each task AND the paired within-patient
         difference-of-differences: DiD = Delta(8 - 64)_AKI - Delta(8 - 64)_LVEF, plus 4-encoder Holm P values.
  4. 10-split patient-isolated stability (seeds 101..110) under unified grid on ECGFounder_12Lead & CODE_12Lead.
  5. Unified-grid 3 sensitivities (No-CHF, LVEF < 50%, 30-day Echo) & k = 0..256 + Full-D dimension sweep.

Distributes strictly non-patient aggregate CSVs/JSON (0 patient rows).
"""
from __future__ import annotations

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

STUDY43 = Path(os.environ.get("STUDY43_ROOT", os.environ.get("STUDY43_ROOT", ".")))
ADDON = STUDY43 / "Study43_Local_Recompute_Data_Addon"
R1_DIR = STUDY43 / "route1_v11_experiments_20261209"
R2_DIR = STUDY43 / "route2_v11_sprint_20261209"
R2_CACHE = R2_DIR / "cache"
OUT = STUDY43 / "work_v14_3_forensic_recompute"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(R1_DIR))
from r1_01_equal_budget_dim_tuning import load_cohort  # noqa: E402

CLIP_EPS = 1e-6
UNIFIED_PROBE_C_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.25, 1.0]
LR_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.25, 0.75, 2.0]
C_ECG_GRID_8 = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.25]
W_ECG_GRID = [1.0, 0.5, 0.25, 0.10, 0.05, 0.01]
GAMMA_GRID = [0.0, 0.15, 0.30, 0.50, 0.75, 1.0, 1.25]
BLEND_W_GRID = [0.0, 0.3, 0.5, 0.7, 1.0]
K_SWEEP = [0, 4, 8, 16, 32, 64, 128, 256]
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


def clip_prob(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), CLIP_EPS, 1.0 - CLIP_EPS)


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(clip_prob(p))


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * pvals[idx]))
        adj[idx] = val
        prev = val
    return [round(float(x), 4) for x in adj]


def platt_cal(oof_raw: np.ndarray, y_tr: np.ndarray, ca_raw: np.ndarray, te_raw: np.ndarray):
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


def fit_block_lr(X_tr: np.ndarray, y_tr: np.ndarray, n_tab: int, c_tab: float, c_ecg: float):
    n_p = X_tr.shape[1]
    lams = np.empty(n_p, dtype=np.float64)
    lams[:n_tab] = 1.0 / float(c_tab)
    lams[n_tab:] = 1.0 / float(c_ecg)
    X64 = np.asarray(X_tr, dtype=np.float64)
    y64 = np.asarray(y_tr, dtype=np.float64)

    def _obj(theta):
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


def fit_stage3_stacking(z2_tr, sw_tr, y_tr, z2_ca, sw_ca, y_ca, z2_te, sw_te) -> dict[str, Any]:
    y64 = np.asarray(y_tr, dtype=np.float64)
    n = len(y64)

    def _obj(th):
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
            "gamma_star": 0.0, "beta_w": bw,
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
    p_g_te = clip_prob(expit(z2_te)) if best_g == 0.0 else clip_prob(expit(a + b2 * z2_te + best_g * bw * sw_te))
    return {"gamma_star": best_g, "beta_w": bw, "p_gated_te": p_g_te, "p_fixed_g1_te": p_fixed_g1_te}


def preprocess_fold_exact(X_tab_tr, E_tr, X_tab_va, E_va, X_tab_ca, E_ca, X_tab_te, E_te, k_max: int = 64):
    """Exact discovery/external parity: NO pre-PCA clipping on Es; post-PCA z-score clipped to +-8."""
    imp = SimpleImputer(strategy="median")
    sc_t = StandardScaler()
    Xt_tr = np.clip(sc_t.fit_transform(imp.fit_transform(X_tab_tr)), -8.0, 8.0).astype(np.float32)
    Xt_va = np.clip(sc_t.transform(imp.transform(X_tab_va)), -8.0, 8.0).astype(np.float32)
    Xt_ca = np.clip(sc_t.transform(imp.transform(X_tab_ca)), -8.0, 8.0).astype(np.float32)
    Xt_te = np.clip(sc_t.transform(imp.transform(X_tab_te)), -8.0, 8.0).astype(np.float32)

    sc_e = StandardScaler()
    Es_tr_raw = sc_e.fit_transform(np.nan_to_num(E_tr, nan=0.0))
    Es_va_raw = sc_e.transform(np.nan_to_num(E_va, nan=0.0))
    Es_ca_raw = sc_e.transform(np.nan_to_num(E_ca, nan=0.0))
    Es_te_raw = sc_e.transform(np.nan_to_num(E_te, nan=0.0))

    k_fit = min(k_max, Es_tr_raw.shape[0] - 1, Es_tr_raw.shape[1])
    pca = PCA(n_components=k_fit, svd_solver="full")
    Z_tr_raw = pca.fit_transform(Es_tr_raw)
    sc_z = StandardScaler()
    Z_tr = np.clip(sc_z.fit_transform(Z_tr_raw), -8.0, 8.0).astype(np.float32)
    Z_va = np.clip(sc_z.transform(pca.transform(Es_va_raw)), -8.0, 8.0).astype(np.float32)
    Z_ca = np.clip(sc_z.transform(pca.transform(Es_ca_raw)), -8.0, 8.0).astype(np.float32)
    Z_te = np.clip(sc_z.transform(pca.transform(Es_te_raw)), -8.0, 8.0).astype(np.float32)

    # For full-D Ridge probe (unit variance, clipped +-8 identically to Z_tr)
    Es_tr = np.clip(Es_tr_raw, -8.0, 8.0).astype(np.float32)
    Es_va = np.clip(Es_va_raw, -8.0, 8.0).astype(np.float32)
    Es_ca = np.clip(Es_ca_raw, -8.0, 8.0).astype(np.float32)
    Es_te = np.clip(Es_te_raw, -8.0, 8.0).astype(np.float32)
    return Xt_tr, Z_tr, Es_tr, Xt_va, Z_va, Es_va, Xt_ca, Z_ca, Es_ca, Xt_te, Z_te, Es_te


def fit_unified_ridge_probe(F_tr, yf, F_va, F_ca, F_te, probe_cv):
    best_c, best_ll = UNIFIED_PROBE_C_GRID[0], 1e9
    for cv in UNIFIED_PROBE_C_GRID:
        lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, solver="lbfgs", max_iter=800).fit(F_tr[itr], yf[itr]).predict_proba(F_tr[iva])[:, 1])) for itr, iva in probe_cv]
        mll = float(np.mean(lls))
        if mll < best_ll:
            best_ll = mll; best_c = cv
    mdl = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1000).fit(F_tr, yf)
    return mdl.predict_proba(F_va)[:, 1], mdl.predict_proba(F_ca)[:, 1], mdl.predict_proba(F_te)[:, 1], best_c


def paired_boot(y, p_a, p_b, n_boot=2000, seed=42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y)
    pa, pb = clip_prob(p_a), clip_prob(p_b)
    est_auc = float(roc_auc_score(y, pa) - roc_auc_score(y, pb))
    est_ll = float(log_loss(y, pa) - log_loss(y, pb))
    da = np.empty(n_boot, dtype=np.float64)
    dl = np.empty(n_boot, dtype=np.float64)
    v = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        da[v] = roc_auc_score(yb, pa[idx]) - roc_auc_score(yb, pb[idx])
        dl[v] = log_loss(yb, pa[idx]) - log_loss(yb, pb[idx])
        v += 1
    da, dl = da[:v], dl[:v]
    p_auc = float(min(1.0, 2.0 * min(np.mean(da <= 0.0), np.mean(da >= 0.0))))
    p_ll = float(min(1.0, 2.0 * min(np.mean(dl <= 0.0), np.mean(dl >= 0.0))))
    return {
        "delta_auroc": round(est_auc, 5), "auroc_ci_lo": round(float(np.percentile(da, 2.5)), 5),
        "auroc_ci_hi": round(float(np.percentile(da, 97.5)), 5), "auroc_p": round(p_auc, 4),
        "delta_logloss": round(est_ll, 5), "logloss_ci_lo": round(float(np.percentile(dl, 2.5)), 5),
        "logloss_ci_hi": round(float(np.percentile(dl, 97.5)), 5), "logloss_p": round(p_ll, 4),
    }


def paired_within_patient_did(y1, p1_a, p1_b, y2, p2_a, p2_b, n_boot=2000, seed=42) -> dict[str, Any]:
    """Paired within-patient bootstrap for DiD = Delta(A-B)_Task1 - Delta(A-B)_Task2 on identical patient indices."""
    rng = np.random.default_rng(seed)
    n = len(y1)
    assert len(y2) == n
    p1a, p1b, p2a, p2b = clip_prob(p1_a), clip_prob(p1_b), clip_prob(p2_a), clip_prob(p2_b)
    d1_auc = float(roc_auc_score(y1, p1a) - roc_auc_score(y1, p1b))
    d2_auc = float(roc_auc_score(y2, p2a) - roc_auc_score(y2, p2b))
    d1_ll = float(log_loss(y1, p1a) - log_loss(y1, p1b))
    d2_ll = float(log_loss(y2, p2a) - log_loss(y2, p2b))
    est_did_auc = d1_auc - d2_auc
    est_did_ll = d1_ll - d2_ll
    arr_auc = np.empty(n_boot, dtype=np.float64)
    arr_ll = np.empty(n_boot, dtype=np.float64)
    v = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y1b, y2b = y1[idx], y2[idx]
        if y1b.min() == y1b.max() or y2b.min() == y2b.max():
            continue
        b1_a = roc_auc_score(y1b, p1a[idx]) - roc_auc_score(y1b, p1b[idx])
        b2_a = roc_auc_score(y2b, p2a[idx]) - roc_auc_score(y2b, p2b[idx])
        b1_l = log_loss(y1b, p1a[idx]) - log_loss(y1b, p1b[idx])
        b2_l = log_loss(y2b, p2a[idx]) - log_loss(y2b, p2b[idx])
        arr_auc[v] = b1_a - b2_a
        arr_ll[v] = b1_l - b2_l
        v += 1
    arr_auc, arr_ll = arr_auc[:v], arr_ll[:v]
    p_auc = float(min(1.0, 2.0 * min(np.mean(arr_auc <= 0.0), np.mean(arr_auc >= 0.0))))
    p_ll = float(min(1.0, 2.0 * min(np.mean(arr_ll <= 0.0), np.mean(arr_ll >= 0.0))))
    return {
        "task1_delta_auroc": round(d1_auc, 5), "task2_delta_auroc": round(d2_auc, 5),
        "did_auroc": round(est_did_auc, 5),
        "did_auroc_ci_lo": round(float(np.percentile(arr_auc, 2.5)), 5),
        "did_auroc_ci_hi": round(float(np.percentile(arr_auc, 97.5)), 5),
        "did_auroc_p": round(p_auc, 4),
        "task1_delta_ll": round(d1_ll, 5), "task2_delta_ll": round(d2_ll, 5),
        "did_ll": round(est_did_ll, 5),
        "did_ll_ci_lo": round(float(np.percentile(arr_ll, 2.5)), 5),
        "did_ll_ci_hi": round(float(np.percentile(arr_ll, 97.5)), 5),
        "did_ll_p": round(p_ll, 4),
    }


def eval_single(y, p) -> dict[str, float]:
    pc = clip_prob(p)
    return {
        "auroc": round(float(roc_auc_score(y, pc)), 5),
        "auprc": round(float(average_precision_score(y, pc)), 5),
        "log_loss": round(float(log_loss(y, pc)), 5),
        "brier": round(float(brier_score_loss(y, pc)), 5),
    }


def run_unified_suite_split(X_tab, E, y, tr_idx, ca_idx, te_idx, full_tuning=True, xgb_seeds=(42, 43, 44)):
    X_tr, E_tr, y_tr = X_tab[tr_idx], E[tr_idx], y[tr_idx]
    X_ca, E_ca, y_ca = X_tab[ca_idx], E[ca_idx], y[ca_idx]
    X_te, E_te, y_te = X_tab[te_idx], E[te_idx], y[te_idx]
    n_tab = X_tab.shape[1]
    n_tr, n_ca, n_te = len(tr_idx), len(ca_idx), len(te_idx)
    k_adapt = int(max(4, min(16, int(y_tr.sum()) // 20)))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(X_tr, y_tr))

    keys = [
        "tab_fixed70_30", "r1c_8pc_concat", "r2b_adapt_concat", "naive_fixed64",
        "iso_lr_k0", "naive_iso_lr64", "r3a_blockreg_lr_8cfg", "r3a_forced_heavy_c001",
        "probe_8pc", "probe_adapt", "probe_64pc", "probe_fulld",
    ]
    if full_tuning:
        keys += ["tuned_xgb_k0", "naive_tuned_xgb64", "r3b_blockweight_xgb", "r3c_strongdownwt_xgb"]
    else:
        keys += ["fixed_xgb_k0", "fixed_xgb64", "r3c_strongdownwt_xgb"]

    oof = {k: np.zeros(n_tr, dtype=np.float64) for k in keys}
    ca_p = {k: np.zeros(n_ca, dtype=np.float64) for k in keys}
    te_p = {k: np.zeros(n_te, dtype=np.float64) for k in keys}
    meta = {
        "n_train": n_tr, "events_train": int(y_tr.sum()), "n_cal": n_ca, "events_cal": int(y_ca.sum()),
        "n_test": n_te, "events_test": int(y_te.sum()), "k_adapt": k_adapt,
        "blockreg_c_ecg_folds": [], "blockweight_w_ecg_folds": [],
    }

    for fi, (f_tr, f_va) in enumerate(folds):
        Xt_tr, Z_tr, Es_tr, Xt_va, Z_va, Es_va, Xt_ca, Z_ca, Es_ca, Xt_te, Z_te, Es_te = preprocess_fold_exact(
            X_tr[f_tr], E_tr[f_tr], X_tr[f_va], E_tr[f_va], X_ca, E_ca, X_te, E_te, k_max=64,
        )
        yf = y_tr[f_tr]
        inner_cv = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + fi).split(Xt_tr, yf))
        probe_cv = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=100 + fi).split(Xt_tr, yf))

        def _cat(k: int):
            if k == 0:
                return Xt_tr, Xt_va, Xt_ca, Xt_te
            return (
                np.hstack([Xt_tr, Z_tr[:, :k]]),
                np.hstack([Xt_va, Z_va[:, :k]]),
                np.hstack([Xt_ca, Z_ca[:, :k]]),
                np.hstack([Xt_te, Z_te[:, :k]]),
            )

        # 1. Fixed 70/30 ensemble at k=0, 8, k_adapt, 64
        for mname, kk in [("tab_fixed70_30", 0), ("r1c_8pc_concat", 8), ("r2b_adapt_concat", k_adapt), ("naive_fixed64", 64)]:
            X1, Xv, Xc, Xe = _cat(kk)
            px_v = np.zeros(len(f_va)); px_c = np.zeros(n_ca); px_e = np.zeros(n_te)
            for sd in xgb_seeds:
                mdl = make_xgb(XGB_GRID[0], sd + 10 * fi).fit(X1, yf)
                px_v += mdl.predict_proba(Xv)[:, 1] / len(xgb_seeds)
                px_c += mdl.predict_proba(Xc)[:, 1] / len(xgb_seeds)
                px_e += mdl.predict_proba(Xe)[:, 1] / len(xgb_seeds)
            lr = LogisticRegression(C=0.25, solver="lbfgs", max_iter=1000).fit(X1, yf)
            oof[mname][f_va] = 0.7 * px_v + 0.3 * lr.predict_proba(Xv)[:, 1]
            ca_p[mname] += (0.7 * px_c + 0.3 * lr.predict_proba(Xc)[:, 1]) / 5.0
            te_p[mname] += (0.7 * px_e + 0.3 * lr.predict_proba(Xe)[:, 1]) / 5.0
            if not full_tuning and kk == 0:
                oof["fixed_xgb_k0"][f_va] = px_v; ca_p["fixed_xgb_k0"] += px_c / 5.0; te_p["fixed_xgb_k0"] += px_e / 5.0
            if not full_tuning and kk == 64:
                oof["fixed_xgb64"][f_va] = px_v; ca_p["fixed_xgb64"] += px_c / 5.0; te_p["fixed_xgb64"] += px_e / 5.0

        # 2. Isotropic LR (k=0, 64) + R3a BlockReg LR + Forced C=0.001
        best_c_k0 = 0.25
        for mname, kk in [("iso_lr_k0", 0), ("naive_iso_lr64", 64)]:
            X1, Xv, Xc, Xe = _cat(kk)
            best_c, best_ll = LR_GRID[0], 1e9
            for cv in LR_GRID:
                lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, solver="lbfgs", max_iter=800).fit(X1[itr], yf[itr]).predict_proba(X1[iva])[:, 1])) for itr, iva in inner_cv]
                if float(np.mean(lls)) < best_ll:
                    best_ll = float(np.mean(lls)); best_c = cv
            if kk == 0:
                best_c_k0 = best_c
            m = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1000).fit(X1, yf)
            oof[mname][f_va] = m.predict_proba(Xv)[:, 1]
            ca_p[mname] += m.predict_proba(Xc)[:, 1] / 5.0
            te_p[mname] += m.predict_proba(Xe)[:, 1] / 5.0

        X1_64, Xv_64, Xc_64, Xe_64 = _cat(64)
        best_ce, best_ll = C_ECG_GRID_8[0], 1e9
        for ce in C_ECG_GRID_8:
            lls = [log_loss(yf[iva], predict_block_lr(X1_64[iva], *fit_block_lr(X1_64[itr], yf[itr], n_tab, best_c_k0, ce))) for itr, iva in inner_cv]
            if float(np.mean(lls)) < best_ll:
                best_ll = float(np.mean(lls)); best_ce = ce
        meta["blockreg_c_ecg_folds"].append({"fold": fi, "c_tab": best_c_k0, "c_ecg": best_ce})
        for mname, ce_u in [("r3a_blockreg_lr_8cfg", best_ce), ("r3a_forced_heavy_c001", 0.001)]:
            wf, bf = fit_block_lr(X1_64, yf, n_tab, best_c_k0, ce_u)
            oof[mname][f_va] = predict_block_lr(Xv_64, wf, bf)
            ca_p[mname] += predict_block_lr(Xc_64, wf, bf) / 5.0
            te_p[mname] += predict_block_lr(Xe_64, wf, bf) / 5.0

        # 3. IDENTICAL 9-point Ridge C grid & 4-fold probe_cv across ALL 4 probes (8-PC, adapt, 64-PC, Full-D)!
        for pname, F1, Fv, Fc, Fe in [
            ("probe_8pc", Z_tr[:, :8], Z_va[:, :8], Z_ca[:, :8], Z_te[:, :8]),
            ("probe_adapt", Z_tr[:, :k_adapt], Z_va[:, :k_adapt], Z_ca[:, :k_adapt], Z_te[:, :k_adapt]),
            ("probe_64pc", Z_tr[:, :64], Z_va[:, :64], Z_ca[:, :64], Z_te[:, :64]),
            ("probe_fulld", Es_tr, Es_va, Es_ca, Es_te),
        ]:
            pv, pc_v, pt_v, _ = fit_unified_ridge_probe(F1, yf, Fv, Fc, Fe, probe_cv)
            oof[pname][f_va] = pv; ca_p[pname] += pc_v / 5.0; te_p[pname] += pt_v / 5.0

        # 4. XGBoost tuning / downweighting
        if full_tuning:
            best_cfg_64 = XGB_GRID[0]
            for mname, kk in [("tuned_xgb_k0", 0), ("naive_tuned_xgb64", 64)]:
                X1, Xv, Xc, Xe = _cat(kk)
                best_cfg, best_ll = XGB_GRID[0], 1e9
                for cfg in XGB_GRID:
                    lls = [log_loss(yf[iva], clip_prob(make_xgb(cfg, 42 + fi).fit(X1[itr], yf[itr]).predict_proba(X1[iva])[:, 1])) for itr, iva in inner_cv]
                    if float(np.mean(lls)) < best_ll:
                        best_ll = float(np.mean(lls)); best_cfg = cfg
                if kk == 64:
                    best_cfg_64 = best_cfg
                px_v = np.zeros(len(f_va)); px_c = np.zeros(n_ca); px_e = np.zeros(n_te)
                for sd in xgb_seeds:
                    m = make_xgb(best_cfg, sd + 10 * fi).fit(X1, yf)
                    px_v += m.predict_proba(Xv)[:, 1] / len(xgb_seeds)
                    px_c += m.predict_proba(Xc)[:, 1] / len(xgb_seeds)
                    px_e += m.predict_proba(Xe)[:, 1] / len(xgb_seeds)
                oof[mname][f_va] = px_v; ca_p[mname] += px_c / 5.0; te_p[mname] += px_e / 5.0

            best_we, best_ll = 1.0, 1e9
            for we in W_ECG_GRID:
                fw = np.concatenate([np.ones(n_tab), np.full(X1_64.shape[1] - n_tab, we)])
                lls = [log_loss(yf[iva], clip_prob(make_xgb(best_cfg_64, 42 + fi).fit(X1_64[itr], yf[itr], feature_weights=fw).predict_proba(X1_64[iva])[:, 1])) for itr, iva in inner_cv]
                if float(np.mean(lls)) < best_ll:
                    best_ll = float(np.mean(lls)); best_we = we
            meta["blockweight_w_ecg_folds"].append({"fold": fi, "w_ecg": best_we})
            for mname, we_u in [("r3b_blockweight_xgb", best_we), ("r3c_strongdownwt_xgb", 0.01)]:
                fw = np.concatenate([np.ones(n_tab), np.full(X1_64.shape[1] - n_tab, we_u)])
                px_v = np.zeros(len(f_va)); px_c = np.zeros(n_ca); px_e = np.zeros(n_te)
                for sd in xgb_seeds:
                    m = make_xgb(best_cfg_64, sd + 10 * fi).fit(X1_64, yf, feature_weights=fw)
                    px_v += m.predict_proba(Xv_64)[:, 1] / len(xgb_seeds)
                    px_c += m.predict_proba(Xc_64)[:, 1] / len(xgb_seeds)
                    px_e += m.predict_proba(Xe_64)[:, 1] / len(xgb_seeds)
                oof[mname][f_va] = px_v; ca_p[mname] += px_c / 5.0; te_p[mname] += px_e / 5.0
        else:
            fw = np.concatenate([np.ones(n_tab), np.full(X1_64.shape[1] - n_tab, 0.01)])
            px_v = np.zeros(len(f_va)); px_c = np.zeros(n_ca); px_e = np.zeros(n_te)
            for sd in xgb_seeds:
                m = make_xgb(XGB_GRID[0], sd + 10 * fi).fit(X1_64, yf, feature_weights=fw)
                px_v += m.predict_proba(Xv_64)[:, 1] / len(xgb_seeds)
                px_c += m.predict_proba(Xc_64)[:, 1] / len(xgb_seeds)
                px_e += m.predict_proba(Xe_64)[:, 1] / len(xgb_seeds)
            oof["r3c_strongdownwt_xgb"][f_va] = px_v; ca_p["r3c_strongdownwt_xgb"] += px_c / 5.0; te_p["r3c_strongdownwt_xgb"] += px_e / 5.0

    cal_oof, cal_ca, cal_te = {}, {}, {}
    for k in keys:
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
            cal_oof[bname], cal_ca[bname], cal_te[bname] = platt_cal(
                best_w * oof[xk] + (1.0 - best_w) * oof[lk], y_tr,
                best_w * ca_p[xk] + (1.0 - best_w) * ca_p[lk],
                best_w * te_p[xk] + (1.0 - best_w) * te_p[lk],
            )

    prior_l = float(safe_logit(np.array([np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4)]))[0])
    z2_tr, z2_ca, z2_te = safe_logit(cal_oof["tab_fixed70_30"]), safe_logit(cal_ca["tab_fixed70_30"]), safe_logit(cal_te["tab_fixed70_30"])
    for label, pkey, out_g, out_f in [
        ("r1_8pc", "probe_8pc", "r1_8pc_gated_lf", "r1b_8pc_fixed_g1"),
        ("r2_adapt", "probe_adapt", "r2a_adapt_gated_lf", "r2c_adapt_fixed_g1"),
        ("k64_lf", "probe_64pc", "k64_gated_lf", "k64_fixed_g1"),
        ("fulld_lf", "probe_fulld", "fulld_gated_lf", "fulld_fixed_g1"),
    ]:
        s3 = fit_stage3_stacking(
            z2_tr, safe_logit(cal_oof[pkey]) - prior_l, y_tr,
            z2_ca, safe_logit(cal_ca[pkey]) - prior_l, y_ca,
            z2_te, safe_logit(cal_te[pkey]) - prior_l,
        )
        cal_te[out_g] = s3["p_gated_te"]
        cal_te[out_f] = s3["p_fixed_g1_te"]
        meta[f"{label}_gamma_star"] = s3["gamma_star"]
        meta[f"{label}_beta_w"] = round(s3["beta_w"], 4)
    return cal_te, meta


def run_unified_dim_sweep(X_tab, E, y, tr_idx, ca_idx, te_idx, encoder_name: str):
    X_tr, E_tr, y_tr = X_tab[tr_idx], E[tr_idx], y[tr_idx]
    X_ca, E_ca, y_ca = X_tab[ca_idx], E[ca_idx], y[ca_idx]
    X_te, E_te, y_te = X_tab[te_idx], E[te_idx], y[te_idx]
    n_tab, n_tr, n_ca, n_te = X_tab.shape[1], len(tr_idx), len(ca_idx), len(te_idx)
    max_k = min(max(K_SWEEP), E_tr.shape[1], int(n_tr * 0.75))
    k_list = [k for k in K_SWEEP if k <= max_k]
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X_tr, y_tr))

    fcache = []
    for fi, (f_tr, f_va) in enumerate(folds):
        Xt_tr, Z_tr, Es_tr, Xt_va, Z_va, Es_va, Xt_ca, Z_ca, Es_ca, Xt_te, Z_te, Es_te = preprocess_fold_exact(
            X_tr[f_tr], E_tr[f_tr], X_tr[f_va], E_tr[f_va], X_ca, E_ca, X_te, E_te, k_max=max_k,
        )
        inner_cv = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + fi).split(Xt_tr, y_tr[f_tr]))
        probe_cv = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=100 + fi).split(Xt_tr, y_tr[f_tr]))
        best_c0, best_ll0 = LR_GRID[0], 1e9
        for cv in LR_GRID:
            lls = [log_loss(y_tr[f_tr][iva], clip_prob(LogisticRegression(C=cv, solver="lbfgs", max_iter=800).fit(Xt_tr[itr], y_tr[f_tr][itr]).predict_proba(Xt_tr[iva])[:, 1])) for itr, iva in inner_cv]
            if float(np.mean(lls)) < best_ll0:
                best_ll0 = float(np.mean(lls)); best_c0 = cv
        fcache.append({
            "fi": fi, "f_tr": f_tr, "f_va": f_va, "inner_cv": inner_cv, "probe_cv": probe_cv, "best_c0": best_c0,
            "Xt_tr": Xt_tr, "Xt_va": Xt_va, "Xt_ca": Xt_ca, "Xt_te": Xt_te,
            "Z_tr": Z_tr, "Z_va": Z_va, "Z_ca": Z_ca, "Z_te": Z_te,
            "Es_tr": Es_tr, "Es_va": Es_va, "Es_ca": Es_ca, "Es_te": Es_te,
        })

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
    base_70_auc, base_70_ll = float(roc_auc_score(y_te, cal_te_t0)), float(log_loss(y_te, cal_te_t0))

    rows, base_iso_auc, base_iso_ll = [], None, None
    for k in k_list:
        oof_70 = np.zeros(n_tr); ca_70 = np.zeros(n_ca); te_70 = np.zeros(n_te)
        oof_il = np.zeros(n_tr); ca_il = np.zeros(n_ca); te_il = np.zeros(n_te)
        oof_br = np.zeros(n_tr); ca_br = np.zeros(n_ca); te_br = np.zeros(n_te)
        oof_pr = np.zeros(n_tr); ca_pr = np.zeros(n_ca); te_pr = np.zeros(n_te)

        for fc in fcache:
            yf = y_tr[fc["f_tr"]]
            if k == 0:
                X1, Xv, Xc, Xe = fc["Xt_tr"], fc["Xt_va"], fc["Xt_ca"], fc["Xt_te"]
                oof_70[fc["f_va"]] = oof_t0[fc["f_va"]]
                ca_70 = ca_t0.copy(); te_70 = te_t0.copy()
            else:
                X1 = np.hstack([fc["Xt_tr"], fc["Z_tr"][:, :k]])
                Xv = np.hstack([fc["Xt_va"], fc["Z_va"][:, :k]])
                Xc = np.hstack([fc["Xt_ca"], fc["Z_ca"][:, :k]])
                Xe = np.hstack([fc["Xt_te"], fc["Z_te"][:, :k]])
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

            best_c, best_ll = LR_GRID[0], 1e9
            for cv in LR_GRID:
                lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, solver="lbfgs", max_iter=800).fit(X1[itr], yf[itr]).predict_proba(X1[iva])[:, 1])) for itr, iva in fc["inner_cv"]]
                if float(np.mean(lls)) < best_ll:
                    best_ll = float(np.mean(lls)); best_c = cv
            mil = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1000).fit(X1, yf)
            oof_il[fc["f_va"]] = mil.predict_proba(Xv)[:, 1]; ca_il += mil.predict_proba(Xc)[:, 1] / 5.0; te_il += mil.predict_proba(Xe)[:, 1] / 5.0

            if k > 0:
                best_ce, best_ll = C_ECG_GRID_8[0], 1e9
                for ce in C_ECG_GRID_8:
                    lls = [log_loss(yf[iva], predict_block_lr(X1[iva], *fit_block_lr(X1[itr], yf[itr], n_tab, fc["best_c0"], ce))) for itr, iva in fc["inner_cv"]]
                    if float(np.mean(lls)) < best_ll:
                        best_ll = float(np.mean(lls)); best_ce = ce
                wf, bf = fit_block_lr(X1, yf, n_tab, fc["best_c0"], best_ce)
                oof_br[fc["f_va"]] = predict_block_lr(Xv, wf, bf); ca_br += predict_block_lr(Xc, wf, bf) / 5.0; te_br += predict_block_lr(Xe, wf, bf) / 5.0
                pv, pcv, ptv, _ = fit_unified_ridge_probe(fc["Z_tr"][:, :k], yf, fc["Z_va"][:, :k], fc["Z_ca"][:, :k], fc["Z_te"][:, :k], fc["probe_cv"])
                oof_pr[fc["f_va"]] = pv; ca_pr += pcv / 5.0; te_pr += ptv / 5.0

        _, _, pt_70 = (cal_oof_t0, cal_ca_t0, cal_te_t0) if k == 0 else platt_cal(oof_70, y_tr, ca_70, te_70)
        _, _, pt_il = platt_cal(oof_il, y_tr, ca_il, te_il)
        if k == 0:
            base_iso_auc, base_iso_ll = float(roc_auc_score(y_te, pt_il)), float(log_loss(y_te, pt_il))
            pt_br, pt_glf, probe_auc, gamma_s = pt_il.copy(), cal_te_t0.copy(), float("nan"), 0.0
        else:
            _, _, pt_br = platt_cal(oof_br, y_tr, ca_br, te_br)
            s3 = fit_stage3_stacking(z2_tr, safe_logit(oof_pr) - prior_l, y_tr, z2_ca, safe_logit(ca_pr) - prior_l, y_ca, z2_te, safe_logit(te_pr) - prior_l)
            pt_glf, probe_auc, gamma_s = s3["p_gated_te"], float(roc_auc_score(y_te, clip_prob(te_pr))), float(s3["gamma_star"])

        for arm_lbl, pt, r_auc, r_ll in [
            ("DirectConcat_Fixed70_30", pt_70, base_70_auc, base_70_ll),
            ("DirectConcat_IsoLR", pt_il, base_iso_auc, base_iso_ll),
            ("BlockReg_LR", pt_br, base_iso_auc, base_iso_ll),
            ("Gated_LateFusion", pt_glf, base_70_auc, base_70_ll),
        ]:
            a_v, l_v = float(roc_auc_score(y_te, pt)), float(log_loss(y_te, pt))
            rows.append({
                "encoder": encoder_name, "k_pca": k, "arm": arm_lbl,
                "test_auroc": round(a_v, 5), "test_logloss": round(l_v, 5),
                "delta_auroc_vs_k0": round(a_v - r_auc, 5), "delta_logloss_vs_k0": round(l_v - r_ll, 5),
                "probe_test_auroc": round(probe_auc, 5) if not math.isnan(probe_auc) else None,
                "gamma_star": gamma_s if arm_lbl == "Gated_LateFusion" else None,
            })

    oof_pf = np.zeros(n_tr); ca_pf = np.zeros(n_ca); te_pf = np.zeros(n_te)
    for fc in fcache:
        pv, pcv, ptv, _ = fit_unified_ridge_probe(fc["Es_tr"], y_tr[fc["f_tr"]], fc["Es_va"], fc["Es_ca"], fc["Es_te"], fc["probe_cv"])
        oof_pf[fc["f_va"]] = pv; ca_pf += pcv / 5.0; te_pf += ptv / 5.0
    s3f = fit_stage3_stacking(z2_tr, safe_logit(oof_pf) - prior_l, y_tr, z2_ca, safe_logit(ca_pf) - prior_l, y_ca, z2_te, safe_logit(te_pf) - prior_l)
    a_f, l_f = float(roc_auc_score(y_te, s3f["p_gated_te"])), float(log_loss(y_te, s3f["p_gated_te"]))
    rows.append({
        "encoder": encoder_name, "k_pca": int(E.shape[1]), "arm": "FullD_Ridge_Gated_LF",
        "test_auroc": round(a_f, 5), "test_logloss": round(l_f, 5),
        "delta_auroc_vs_k0": round(a_f - base_70_auc, 5), "delta_logloss_vs_k0": round(l_f - base_70_ll, 5),
        "probe_test_auroc": round(float(roc_auc_score(y_te, clip_prob(te_pf))), 5), "gamma_star": float(s3f["gamma_star"]),
    })
    return rows


def main() -> None:
    t0 = time.time()
    print("=== V14.3 PART 1: SAME-COHORT PAIRED AKI-vs-LVEF REVERSAL & UNIFIED-GRID POSITIVE CONTROL ===")
    df, E_1lead, _, num_cols, _, _, _, y_aki_col = load_cohort("mimic")
    df_time = pd.read_parquet(ADDON / "mimic" / "mimic_handover_clean_master.parquet", columns=["hadm_id", "ecg_time", "t0"])
    df = df.merge(df_time, on="hadm_id", how="left", validate="one_to_one")
    ef = pd.read_parquet(R2_DIR / "mimic_5617_clean_echo_lvef.parquet")
    df_all = df.merge(ef, on="subject_id", how="left", validate="one_to_one")

    emb_all = {"ECGFounder_1Lead_LeadII": E_1lead.astype(np.float32)}
    d12 = pd.read_parquet(R2_CACHE / "mimic_5617_ecgfounder_12lead_emb.parquet").set_index("hadm_id").loc[df_all["hadm_id"]]
    emb_all["ECGFounder_12Lead"] = d12[[c for c in d12.columns if c.startswith("ef12_emb_")]].to_numpy(dtype=np.float32)
    dc = pd.read_parquet(R2_CACHE / "mimic_5617_code_resnet_emb.parquet").set_index("hadm_id").loc[df_all["hadm_id"]]
    emb_all["CODE_12Lead_ResNet1d"] = dc[[c for c in dc.columns if c.startswith("code_emb_")]].to_numpy(dtype=np.float32)
    dh = pd.read_parquet(R2_CACHE / "mimic_5617_hubert_ecg_small_emb.parquet").set_index("hadm_id").loc[df_all["hadm_id"]]
    emb_all["HuBERT_ECG_Small_12Lead"] = dh[[c for c in dh.columns if c.startswith("hubert_emb_")]].to_numpy(dtype=np.float32)

    mask_ef = df_all["lvef_pct"].notna().to_numpy()
    df_ef = df_all.loc[mask_ef].reset_index(drop=True)
    emb_ef = {k: v[mask_ef] for k, v in emb_all.items()}
    assert len(df_ef) == 2930

    # 1. Exact ECG-vs-Echo timing & LVEF source breakdown
    ecg_dt = pd.to_datetime(df_ef["ecg_time"])
    echo_dt = pd.to_datetime(df_ef["echo_dt"])
    hrs_ecg_minus_echo = (ecg_dt - echo_dt).dt.total_seconds() / 3600.0
    echo_before_ecg = int((hrs_ecg_minus_echo > 0).sum())
    echo_after_ecg = int((hrs_ecg_minus_echo < 0).sum())
    echo_same_ecg = int((hrs_ecg_minus_echo == 0).sum())
    src_counts = {str(k): int(v) for k, v in df_ef["lvef_src"].fillna("missing").value_counts().items()}
    print(f"[Timing Audit] n=2,930: echo BEFORE ECG={echo_before_ecg} ({100*echo_before_ecg/2930:.2f}%), AFTER ECG={echo_after_ecg} ({100*echo_after_ecg/2930:.2f}%), SAME={echo_same_ecg}")
    print(f"  ECG-Echo diff (hrs): median={hrs_ecg_minus_echo.median():.2f}, IQR=[{hrs_ecg_minus_echo.quantile(0.25):.2f}, {hrs_ecg_minus_echo.quantile(0.75):.2f}]")
    print(f"  LVEF source counts: {src_counts}")

    X_tab72 = df_ef[num_cols].to_numpy(dtype=np.float64)
    X_tab71 = df_ef[[c for c in num_cols if c != "chf"]].to_numpy(dtype=np.float64)
    y_ef40 = (df_ef["lvef_pct"].to_numpy() <= 40.0).astype(int)
    y_ef50 = (df_ef["lvef_pct"].to_numpy() < 50.0).astype(int)
    y_aki = df_ef[y_aki_col].to_numpy(dtype=int)

    tr_idx = np.where(df_ef["outer_split"].to_numpy() == "train")[0]
    ca_idx = np.where(df_ef["outer_split"].to_numpy() == "cal")[0]
    te_idx = np.where(df_ef["outer_split"].to_numpy() == "test")[0]
    print(f"[Events in n=2,930] AKI/MAKE: train={y_aki[tr_idx].sum()}/{len(tr_idx)}, cal={y_aki[ca_idx].sum()}/{len(ca_idx)}, test={y_aki[te_idx].sum()}/{len(te_idx)} (total={y_aki.sum()})")
    print(f"[Events in n=2,930] LVEF<=40: train={y_ef40[tr_idx].sum()}/{len(tr_idx)}, cal={y_ef40[ca_idx].sum()}/{len(ca_idx)}, test={y_ef40[te_idx].sum()}/{len(te_idx)} (total={y_ef40.sum()})")

    summary: dict[str, Any] = {
        "benchmark_id": "STUDY43_V14_3_UNIFIED_GRID_LVEF_AND_SAME_COHORT_DID",
        "probe_c_grid": UNIFIED_PROBE_C_GRID,
        "probe_inner_folds": 4,
        "pre_pca_clipping": False,
        "timing_and_source_audit": {
            "n_total": 2930,
            "echo_before_ecg_n": echo_before_ecg, "echo_before_ecg_pct": round(100.0 * echo_before_ecg / 2930.0, 2),
            "echo_after_ecg_n": echo_after_ecg, "echo_after_ecg_pct": round(100.0 * echo_after_ecg / 2930.0, 2),
            "echo_within_24h_pre_t0_n": int((df_ef["hrs_before_t0"] <= 24.0).sum()),
            "ecg_minus_echo_hrs_median": round(float(hrs_ecg_minus_echo.median()), 2),
            "ecg_minus_echo_hrs_iqr": [round(float(hrs_ecg_minus_echo.quantile(0.25)), 2), round(float(hrs_ecg_minus_echo.quantile(0.75)), 2)],
            "lvef_src_counts": src_counts,
            "aki_events_train": int(y_aki[tr_idx].sum()), "aki_events_cal": int(y_aki[ca_idx].sum()), "aki_events_test": int(y_aki[te_idx].sum()), "aki_events_total": int(y_aki.sum()),
            "lvef40_events_train": int(y_ef40[tr_idx].sum()), "lvef40_events_cal": int(y_ef40[ca_idx].sum()), "lvef40_events_test": int(y_ef40[te_idx].sum()), "lvef40_events_total": int(y_ef40.sum()),
        },
        "part_a_lvef_4encoders": {},
        "part_b_same_cohort_aki_vs_lvef_did": {},
        "part_c_10split_stability": {},
        "part_d_sensitivities": {},
    }

    enc_order = ["ECGFounder_12Lead", "CODE_12Lead_ResNet1d", "ECGFounder_1Lead_LeadII", "HuBERT_ECG_Small_12Lead"]
    locked_rows, contrast_rows, did_rows = [], [], []
    y_ef_te, y_aki_te = y_ef40[te_idx], y_aki[te_idx]

    for enc in enc_order:
        print(f"\n[Part A+B] Unified-grid LVEF<=40 & Same-Cohort AKI on n=2,930 | {enc}...")
        preds_ef, meta_ef = run_unified_suite_split(X_tab72, emb_ef[enc], y_ef40, tr_idx, ca_idx, te_idx, full_tuning=True)
        preds_ak, meta_ak = run_unified_suite_split(X_tab72, emb_ef[enc], y_aki, tr_idx, ca_idx, te_idx, full_tuning=False)

        met_ef = {m: eval_single(y_ef_te, p) for m, p in preds_ef.items()}
        met_ak = {m: eval_single(y_aki_te, p) for m, p in preds_ak.items()}

        cspecs = [
            ("Direct_8PC_vs_64PC", "r1c_8pc_concat", "naive_fixed64"),
            ("R1_8PC_GatedLF_vs_Tab0", "r1_8pc_gated_lf", "tab_fixed70_30"),
            ("K64_GatedLF_vs_Tab0", "k64_gated_lf", "tab_fixed70_30"),
            ("FullD_GatedLF_vs_Tab0", "fulld_gated_lf", "tab_fixed70_30"),
            ("FullD_GatedLF_vs_R1_8PC_GatedLF", "fulld_gated_lf", "r1_8pc_gated_lf"),
            ("FullD_GatedLF_vs_K64_GatedLF", "fulld_gated_lf", "k64_gated_lf"),
            ("FullD_GatedLF_vs_Naive_Fixed64", "fulld_gated_lf", "naive_fixed64"),
            ("FullD_GatedLF_vs_Naive_TunedOptBlend64", "fulld_gated_lf", "naive_tuned_optblend64"),
            ("R1_8PC_GatedLF_vs_Naive_Fixed64", "r1_8pc_gated_lf", "naive_fixed64"),
            ("R3a_BlockRegLR_vs_IsoLR64", "r3a_blockreg_lr_8cfg", "naive_iso_lr64"),
            ("R3a_BlockRegLR_vs_IsoLR0", "r3a_blockreg_lr_8cfg", "iso_lr_k0"),
            ("R3a_BlockRegLR_vs_ForcedC001", "r3a_blockreg_lr_8cfg", "r3a_forced_heavy_c001"),
            ("R3b_BlockWeightXGB_vs_TunedXGB64", "r3b_blockweight_xgb", "naive_tuned_xgb64"),
            ("R3b_BlockWeightXGB_vs_StrongDownwt001", "r3b_blockweight_xgb", "r3c_strongdownwt_xgb"),
        ]
        con_ef = {cn: paired_boot(y_ef_te, preds_ef[ma], preds_ef[mb], n_boot=2000, seed=42) for cn, ma, mb in cspecs}
        con_ak = {
            "Direct_8PC_vs_64PC": paired_boot(y_aki_te, preds_ak["r1c_8pc_concat"], preds_ak["naive_fixed64"], n_boot=2000, seed=42),
            "R1_8PC_GatedLF_vs_Naive_Fixed64": paired_boot(y_aki_te, preds_ak["r1_8pc_gated_lf"], preds_ak["naive_fixed64"], n_boot=2000, seed=42),
            "R1_8PC_GatedLF_vs_Tab0": paired_boot(y_aki_te, preds_ak["r1_8pc_gated_lf"], preds_ak["tab_fixed70_30"], n_boot=2000, seed=42),
            "FullD_GatedLF_vs_Tab0": paired_boot(y_aki_te, preds_ak["fulld_gated_lf"], preds_ak["tab_fixed70_30"], n_boot=2000, seed=42),
            "R3a_BlockRegLR_vs_IsoLR64": paired_boot(y_aki_te, preds_ak["r3a_blockreg_lr_8cfg"], preds_ak["naive_iso_lr64"], n_boot=2000, seed=42),
        }

        did_direct = paired_within_patient_did(
            y_aki_te, preds_ak["r1c_8pc_concat"], preds_ak["naive_fixed64"],
            y_ef_te, preds_ef["r1c_8pc_concat"], preds_ef["naive_fixed64"],
            n_boot=2000, seed=42,
        )
        did_gated = paired_within_patient_did(
            y_aki_te, preds_ak["r1_8pc_gated_lf"], preds_ak["naive_fixed64"],
            y_ef_te, preds_ef["r1_8pc_gated_lf"], preds_ef["naive_fixed64"],
            n_boot=2000, seed=42,
        )

        summary["part_a_lvef_4encoders"][enc] = {"meta": meta_ef, "metrics": met_ef, "contrasts": con_ef}
        summary["part_b_same_cohort_aki_vs_lvef_did"][enc] = {
            "aki_metrics_subset2930": met_ak,
            "aki_contrasts_subset2930": con_ak,
            "did_direct_8_minus_64_aki_minus_lvef": did_direct,
            "did_gated8_minus_fix64_aki_minus_lvef": did_gated,
        }
        for m, mv in met_ef.items():
            locked_rows.append({"encoder": enc, "model": m, **mv})
        for cn, cv in con_ef.items():
            contrast_rows.append({"encoder": enc, "contrast": cn, **cv})
        did_rows.append({
            "encoder": enc, "arm": "Fixed_70_30_Direct_8_vs_64",
            "aki_8pc_auroc": met_ak["r1c_8pc_concat"]["auroc"], "aki_64pc_auroc": met_ak["naive_fixed64"]["auroc"],
            "lvef_8pc_auroc": met_ef["r1c_8pc_concat"]["auroc"], "lvef_64pc_auroc": met_ef["naive_fixed64"]["auroc"],
            **did_direct,
        })
        did_rows.append({
            "encoder": enc, "arm": "Gated_8PC_LF_vs_Fixed_64",
            "aki_8pc_auroc": met_ak["r1_8pc_gated_lf"]["auroc"], "aki_64pc_auroc": met_ak["naive_fixed64"]["auroc"],
            "lvef_8pc_auroc": met_ef["r1_8pc_gated_lf"]["auroc"], "lvef_64pc_auroc": met_ef["naive_fixed64"]["auroc"],
            **did_gated,
        })
        print(f"  LVEF Direct 8 vs 64: {met_ef['r1c_8pc_concat']['auroc']:.4f} vs {met_ef['naive_fixed64']['auroc']:.4f} (d={con_ef['Direct_8PC_vs_64PC']['delta_auroc']:+.4f}, P={con_ef['Direct_8PC_vs_64PC']['auroc_p']:.4f})")
        print(f"  AKI(2930) Direct 8 vs 64: {met_ak['r1c_8pc_concat']['auroc']:.4f} vs {met_ak['naive_fixed64']['auroc']:.4f} (d={con_ak['Direct_8PC_vs_64PC']['delta_auroc']:+.4f}, P={con_ak['Direct_8PC_vs_64PC']['auroc_p']:.4f})")
        print(f"  PAIRED DiD (AKI - LVEF, Direct 8-64): {did_direct['did_auroc']:+.4f} [{did_direct['did_auroc_ci_lo']:+.4f}, {did_direct['did_auroc_ci_hi']:+.4f}] P={did_direct['did_auroc_p']:.4f}")
        print(f"  LVEF Unified Probes: 8PC={met_ef['probe_8pc']['auroc']:.4f}, 64PC={met_ef['probe_64pc']['auroc']:.4f}, FullD={met_ef['probe_fulld']['auroc']:.4f} | GatedLF: 8PC={met_ef['r1_8pc_gated_lf']['auroc']:.4f}, 64PC={met_ef['k64_gated_lf']['auroc']:.4f}, FullD={met_ef['fulld_gated_lf']['auroc']:.4f}")
        print(f"  LVEF R3a vs Iso64: d={con_ef['R3a_BlockRegLR_vs_IsoLR64']['delta_auroc']:+.4f} (P={con_ef['R3a_BlockRegLR_vs_IsoLR64']['auroc_p']:.4f}) | C_ecg={[x['c_ecg'] for x in meta_ef['blockreg_c_ecg_folds']]}")

    # 4-encoder Holm-adjusted P values for key families
    for fam in ("Direct_8PC_vs_64PC", "R3a_BlockRegLR_vs_IsoLR64", "FullD_GatedLF_vs_R1_8PC_GatedLF", "FullD_GatedLF_vs_K64_GatedLF", "R3a_BlockRegLR_vs_ForcedC001"):
        raw_ps = [summary["part_a_lvef_4encoders"][e]["contrasts"][fam]["auroc_p"] for e in enc_order]
        holm_ps = holm_adjust(raw_ps)
        for e, hp in zip(enc_order, holm_ps):
            summary["part_a_lvef_4encoders"][e]["contrasts"][fam]["auroc_p_holm4"] = hp
        print(f"[Holm-4 {fam}] raw={raw_ps} -> holm={holm_ps}")

    pd.DataFrame(locked_rows).to_csv(OUT / "v14_3_posctrl_unified_locked_metrics.csv", index=False)
    pd.DataFrame(contrast_rows).to_csv(OUT / "v14_3_posctrl_unified_locked_contrasts.csv", index=False)
    pd.DataFrame(did_rows).to_csv(OUT / "v14_3_same_cohort_2930_aki_vs_lvef_did.csv", index=False)

    # Part C: Unified-grid 10-split stability on ECGFounder_12Lead & CODE_12Lead
    stab_rows = []
    for enc in ("ECGFounder_12Lead", "CODE_12Lead_ResNet1d"):
        print(f"\n[Part C] Unified-grid 10-split stability | {enc}...")
        srecs = []
        for sd in range(101, 111):
            sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=sd)
            tr_s, tmp_s = next(sss1.split(X_tab72, y_ef40))
            sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=sd + 1000)
            ca_r, te_r = next(sss2.split(X_tab72[tmp_s], y_ef40[tmp_s]))
            ca_s, te_s = tmp_s[ca_r], tmp_s[te_r]
            ps, ms = run_unified_suite_split(X_tab72, emb_ef[enc], y_ef40, tr_s, ca_s, te_s, full_tuning=False, xgb_seeds=(42,))
            ys = y_ef40[te_s]
            rec = {
                "encoder": enc, "seed": sd,
                "r1_gamma": ms["r1_8pc_gamma_star"], "k64_gamma": ms["k64_lf_gamma_star"], "fulld_gamma": ms["fulld_lf_gamma_star"],
                "c_ecg_median": float(np.median([x["c_ecg"] for x in ms["blockreg_c_ecg_folds"]])),
            }
            for mk in ["tab_fixed70_30", "probe_8pc", "probe_64pc", "probe_fulld", "r1_8pc_gated_lf", "k64_gated_lf", "fulld_gated_lf", "r1c_8pc_concat", "naive_fixed64", "iso_lr_k0", "naive_iso_lr64", "r3a_blockreg_lr_8cfg", "r3a_forced_heavy_c001"]:
                rec[f"{mk}_auc"] = float(roc_auc_score(ys, clip_prob(ps[mk])))
                rec[f"{mk}_ll"] = float(log_loss(ys, clip_prob(ps[mk])))
            srecs.append(rec); stab_rows.append(rec)
        sdf = pd.DataFrame(srecs)
        def _agg(ca, cb):
            da, dl = sdf[f"{ca}_auc"] - sdf[f"{cb}_auc"], sdf[f"{ca}_ll"] - sdf[f"{cb}_ll"]
            return {
                "delta_auc_mean": round(float(da.mean()), 5), "delta_auc_sd": round(float(da.std(ddof=1)), 5), "auc_win_rate": round(float((da > 0).mean()), 3),
                "delta_ll_mean": round(float(dl.mean()), 5), "delta_ll_sd": round(float(dl.std(ddof=1)), 5), "ll_win_rate": round(float((dl < 0).mean()), 3),
            }
        summary["part_c_10split_stability"][enc] = {
            "n_splits": 10,
            "c_ecg_median_across_splits": float(sdf["c_ecg_median"].median()),
            "contrasts_10split": {
                "Direct_8PC_vs_64PC": _agg("r1c_8pc_concat", "naive_fixed64"),
                "R1_8PC_GatedLF_vs_Tab0": _agg("r1_8pc_gated_lf", "tab_fixed70_30"),
                "K64_GatedLF_vs_Tab0": _agg("k64_gated_lf", "tab_fixed70_30"),
                "FullD_GatedLF_vs_Tab0": _agg("fulld_gated_lf", "tab_fixed70_30"),
                "FullD_GatedLF_vs_R1_8PC_GatedLF": _agg("fulld_gated_lf", "r1_8pc_gated_lf"),
                "FullD_GatedLF_vs_K64_GatedLF": _agg("fulld_gated_lf", "k64_gated_lf"),
                "FullD_GatedLF_vs_Naive_Fixed64": _agg("fulld_gated_lf", "naive_fixed64"),
                "R3a_BlockRegLR_vs_IsoLR64": _agg("r3a_blockreg_lr_8cfg", "naive_iso_lr64"),
                "R3a_BlockRegLR_vs_ForcedC001": _agg("r3a_blockreg_lr_8cfg", "r3a_forced_heavy_c001"),
            },
        }
        print(f"  10-split Direct 8 vs 64: {summary['part_c_10split_stability'][enc]['contrasts_10split']['Direct_8PC_vs_64PC']}")
        print(f"  10-split FullD vs 64-PC GLF: {summary['part_c_10split_stability'][enc]['contrasts_10split']['FullD_GatedLF_vs_K64_GatedLF']}")
        print(f"  10-split FullD vs Naive64: {summary['part_c_10split_stability'][enc]['contrasts_10split']['FullD_GatedLF_vs_Naive_Fixed64']}")
    pd.DataFrame(stab_rows).to_csv(OUT / "v14_3_posctrl_unified_10split_stability.csv", index=False)

    # Part D: Unified-grid 3 sensitivities & dimension sweep
    mask_30 = df_ef["lvef_30d_pct"].notna().to_numpy()
    df_30 = df_ef.loc[mask_30].reset_index(drop=True)
    X_30, E_30 = df_30[num_cols].to_numpy(dtype=np.float64), emb_ef["ECGFounder_12Lead"][mask_30]
    y_30 = (df_30["lvef_30d_pct"].to_numpy() <= 40.0).astype(int)
    tr30 = np.where(df_30["outer_split"].to_numpy() == "train")[0]
    ca30 = np.where(df_30["outer_split"].to_numpy() == "cal")[0]
    te30 = np.where(df_30["outer_split"].to_numpy() == "test")[0]

    for sn, Xs, Es, ys_a, itr, ica, ite in [
        ("Sens_NoCHF_LVEF_le40", X_tab71, emb_ef["ECGFounder_12Lead"], y_ef40, tr_idx, ca_idx, te_idx),
        ("Sens_LVEF_lt50", X_tab72, emb_ef["ECGFounder_12Lead"], y_ef50, tr_idx, ca_idx, te_idx),
        ("Sens_Echo30d_LVEF_le40", X_30, E_30, y_30, tr30, ca30, te30),
    ]:
        ps, ms = run_unified_suite_split(Xs, Es, ys_a, itr, ica, ite, full_tuning=True)
        yte = ys_a[ite]
        met = {m: eval_single(yte, p) for m, p in ps.items()}
        con = {
            "Direct_8PC_vs_64PC": paired_boot(yte, ps["r1c_8pc_concat"], ps["naive_fixed64"]),
            "R1_vs_Tab0": paired_boot(yte, ps["r1_8pc_gated_lf"], ps["tab_fixed70_30"]),
            "FullD_vs_Tab0": paired_boot(yte, ps["fulld_gated_lf"], ps["tab_fixed70_30"]),
            "FullD_vs_K64_GLF": paired_boot(yte, ps["fulld_gated_lf"], ps["k64_gated_lf"]),
            "R3a_vs_IsoLR64": paired_boot(yte, ps["r3a_blockreg_lr_8cfg"], ps["naive_iso_lr64"]),
            "R3b_vs_StrongDownwt": paired_boot(yte, ps["r3b_blockweight_xgb"], ps["r3c_strongdownwt_xgb"]),
        }
        summary["part_d_sensitivities"][sn] = {"meta": ms, "metrics": met, "contrasts": con}
        print(f"  [{sn}] Tab0={met['tab_fixed70_30']['auroc']:.4f}, 8C={met['r1c_8pc_concat']['auroc']:.4f}, 64C={met['naive_fixed64']['auroc']:.4f}, FullD_GLF={met['fulld_gated_lf']['auroc']:.4f}")

    sw_rows = []
    for enc in ("ECGFounder_12Lead", "CODE_12Lead_ResNet1d"):
        sw_rows.extend(run_unified_dim_sweep(X_tab72, emb_ef[enc], y_ef40, tr_idx, ca_idx, te_idx, enc))
    pd.DataFrame(sw_rows).to_csv(OUT / "v14_3_posctrl_unified_dim_sweep.csv", index=False)

    summary["total_elapsed_sec"] = round(time.time() - t0, 1)
    (OUT / "v14_3_part1_same_cohort_and_lvef_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE Part 1 in {summary['total_elapsed_sec']}s!")


if __name__ == "__main__":
    main()
