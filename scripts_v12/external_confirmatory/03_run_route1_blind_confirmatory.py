#!/usr/bin/env python3
"""
03_run_route1_blind_confirmatory.py

Executes the SHA-256 hash-locked FROZEN_EXTERNAL_PROTOCOL.json blind confirmatory
validation across 4 completely untouched, zero-patient-overlap MIMIC-IV non-CVICU
cohorts (E1 Non-Cardiac Surgical ICU, E2 MICU/SICU, E3 MICU, E4 CCU) x 3 frozen
12-lead ECG foundation encoders (Native 12-Lead ECGFounder, CODE 12-Lead ResNet1d,
HuBERT-ECG-small):
  - Part A: Locked 60/20/20 test confirmatory contrasts (2,000 paired bootstraps,
            4-cohort Holm correction, DerSimonian-Laird random-effects Meta-Analysis)
  - Part B: 10-split repeated patient-isolated stability audit in BOTH:
              * Regime A: Natural cohort event counts (seeds 101..110)
              * Regime B: Pre-specified low-event surgical-handover regime
                          (N_events_train = 175, seeds 201..210)
  - Part C: Unmodified handover_dim_audit v1.1.0 five-gate automated decision audit.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

warnings.filterwarnings("ignore")

ROOT = Path(r"./Study43_External_Confirmatory")
PROTO_PATH = ROOT / "00_FROZEN_PROTOCOL" / "FROZEN_EXTERNAL_PROTOCOL.json"
PROTO_SHA_PATH = ROOT / "00_FROZEN_PROTOCOL" / "FROZEN_EXTERNAL_PROTOCOL.json.sha256"
CACHE = ROOT / "01_ROUTE1_MIMIC_NONCVICU" / "cache"
OUT = ROOT / "01_ROUTE1_MIMIC_NONCVICU" / "results"
OUT.mkdir(parents=True, exist_ok=True)

TOOLKIT_DIR = Path(r"./Software_Toolkit_handover_dim_audit")

CLIP_EPS = 1e-6
XGB_GRID = [
    {"name": "v10_default",  "max_depth": 3, "min_child_weight": 5,  "reg_lambda": 3.0,  "reg_alpha": 0.5, "colsample_bytree": 0.80, "learning_rate": 0.035, "n_estimators": 260},
    {"name": "d2_l10_c50",   "max_depth": 2, "min_child_weight": 10, "reg_lambda": 10.0, "reg_alpha": 1.0, "colsample_bytree": 0.50, "learning_rate": 0.035, "n_estimators": 260},
    {"name": "d2_l20_c30",   "max_depth": 2, "min_child_weight": 15, "reg_lambda": 20.0, "reg_alpha": 1.5, "colsample_bytree": 0.30, "learning_rate": 0.035, "n_estimators": 260},
    {"name": "d3_l10_c40",   "max_depth": 3, "min_child_weight": 10, "reg_lambda": 10.0, "reg_alpha": 1.0, "colsample_bytree": 0.40, "learning_rate": 0.035, "n_estimators": 260},
    {"name": "d3_l25_c25",   "max_depth": 3, "min_child_weight": 15, "reg_lambda": 25.0, "reg_alpha": 2.0, "colsample_bytree": 0.25, "learning_rate": 0.035, "n_estimators": 260},
    {"name": "d4_l10_c50",   "max_depth": 4, "min_child_weight": 10, "reg_lambda": 10.0, "reg_alpha": 1.0, "colsample_bytree": 0.50, "learning_rate": 0.030, "n_estimators": 260},
    {"name": "d2_l5_c80",    "max_depth": 2, "min_child_weight": 5,  "reg_lambda": 5.0,  "reg_alpha": 0.5, "colsample_bytree": 0.80, "learning_rate": 0.035, "n_estimators": 220},
    {"name": "d3_l50_c20",   "max_depth": 3, "min_child_weight": 20, "reg_lambda": 50.0, "reg_alpha": 3.0, "colsample_bytree": 0.20, "learning_rate": 0.030, "n_estimators": 220},
]
LR_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.25, 0.75, 2.0]
C_ECG_GRID_8 = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.25]
W_ECG_GRID = [1.0, 0.5, 0.25, 0.10, 0.05, 0.01]
GAMMA_GRID = [0.0, 0.15, 0.30, 0.50, 0.75, 1.0, 1.25]
BLEND_W_GRID = [0.0, 0.3, 0.5, 0.7, 1.0]

TABULAR_COLS = [
    "age_at_admit", "sex_male", "race_white", "race_black", "race_asian", "race_hispanic",
    "has_prior_adm", "htn", "dm", "ckd", "copd", "pad", "prior_mi", "prior_cabg_pci",
    "chf", "dyslipidemia", "smoking", "prior_af",
    "hr_min", "hr_max", "hr_mean", "hr_std", "hr_n",
    "sbp_min", "sbp_max", "sbp_mean", "sbp_std", "sbp_n",
    "dbp_min", "dbp_max", "dbp_mean", "dbp_std", "dbp_n",
    "map_min", "map_max", "map_mean", "map_std", "map_n",
    "spo2_min", "spo2_max", "spo2_mean", "spo2_std", "spo2_n",
    "rr_min", "rr_max", "rr_mean", "rr_std", "rr_n",
    "temp_min", "temp_max", "temp_mean", "temp_std", "temp_n",
    "end6h_hr_mean", "end6h_map_mean", "end6h_sbp_mean", "end6h_dbp_mean",
    "twa_map_lt65", "hours_map_lt65", "end6h_shock_index", "end6h_pulse_pressure",
    "lactate_min", "lactate_max", "lactate_mean", "lactate_last",
    "hemoglobin_min", "hemoglobin_max", "hemoglobin_mean",
    "wbc_min", "wbc_max", "wbc_mean",
    "platelets_min", "platelets_max", "platelets_mean",
    "bun_min", "bun_max", "bun_mean",
    "creatinine_min", "creatinine_max", "creatinine_mean", "creatinine_last",
    "glucose_min", "glucose_max", "glucose_mean",
    "ph_min", "ph_max", "ph_mean",
    "bicarb_min", "bicarb_max", "bicarb_mean",
    "potassium_min", "potassium_max", "potassium_mean",
    "sodium_min", "sodium_max", "sodium_mean",
    "pre_t0_base_cr", "t0_peak_cr", "already_aki_stage1_at_t0", "already_aki_stage2_at_t0",
    "ecg_lead_time_hr",
]

COHORT_ORDER = [
    "E1_NonCardiac_Surgical_ICU",
    "E2_Mixed_MedSurg_ICU",
    "E3_Medical_ICU",
    "E4_Coronary_Care_Unit",
]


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
        # Exact bit-for-bit fallback to Stage 2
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
    """Pre-specified FROZEN_EXTERNAL_PROTOCOL Rule R2: k* = clip(floor(N_events_train / 20), 4, 16)."""
    return int(max(4, min(16, n_events_train // 20)))


def preprocess_fold(
    X_tab_tr: np.ndarray, E_tr: np.ndarray,
    X_tab_va: np.ndarray, E_va: np.ndarray,
    X_tab_ca: np.ndarray, E_ca: np.ndarray,
    X_tab_te: np.ndarray, E_te: np.ndarray,
    k_max: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    imp = SimpleImputer(strategy="median")
    sc_t = StandardScaler()
    Xt_tr = sc_t.fit_transform(imp.fit_transform(X_tab_tr)).astype(np.float32)
    Xt_va = sc_t.transform(imp.transform(X_tab_va)).astype(np.float32)
    Xt_ca = sc_t.transform(imp.transform(X_tab_ca)).astype(np.float32)
    Xt_te = sc_t.transform(imp.transform(X_tab_te)).astype(np.float32)

    sc_e = StandardScaler()
    Es_tr = sc_e.fit_transform(np.nan_to_num(E_tr, nan=0.0))
    Es_va = sc_e.transform(np.nan_to_num(E_va, nan=0.0))
    Es_ca = sc_e.transform(np.nan_to_num(E_ca, nan=0.0))
    Es_te = sc_e.transform(np.nan_to_num(E_te, nan=0.0))

    k_fit = min(k_max, Es_tr.shape[0] - 1, Es_tr.shape[1])
    pca = PCA(n_components=k_fit, svd_solver="full")
    Z_tr = pca.fit_transform(Es_tr).astype(np.float32)
    Z_va = pca.transform(Es_va).astype(np.float32)
    Z_ca = pca.transform(Es_ca).astype(np.float32)
    Z_te = pca.transform(Es_te).astype(np.float32)
    return Xt_tr, Z_tr, Xt_va, Z_va, Xt_ca, Z_ca, Xt_te, Z_te


def run_locked_suite_single_split(
    X_tab: np.ndarray, E: np.ndarray, y: np.ndarray,
    tr_idx: np.ndarray, ca_idx: np.ndarray, te_idx: np.ndarray,
    full_tuning: bool = True,
    xgb_seeds: tuple[int, ...] = (42, 43, 44),
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """
    Runs all pre-specified locked rules & naive high-dim comparators strictly leak-free
    on a single (train, cal, test) patient-isolated split.
    """
    X_tr_raw, E_tr_raw, y_tr = X_tab[tr_idx], E[tr_idx], y[tr_idx]
    X_ca_raw, E_ca_raw, y_ca = X_tab[ca_idx], E[ca_idx], y[ca_idx]
    X_te_raw, E_te_raw, y_te = X_tab[te_idx], E[te_idx], y[te_idx]

    n_ev_tr = int(y_tr.sum())
    k_adapt = adaptive_k(n_ev_tr)
    n_tab = X_tab.shape[1]
    n_tr, n_ca, n_te = len(tr_idx), len(ca_idx), len(te_idx)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(X_tr_raw, y_tr))

    # Containers for 5-fold OOF/cal/test raw probabilities
    keys_direct = [
        "tab_fixed70_30", "naive_fixed64", "r1c_8pc_concat", "r2b_adapt_concat",
        "iso_lr_k0", "naive_iso_lr64", "r3a_blockreg_lr_8cfg",
        "probe_8pc", "probe_adapt",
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
    meta_info: dict[str, Any] = {"n_train": n_tr, "events_train": n_ev_tr, "k_adapt": k_adapt, "blockreg_c_ecg_folds": []}

    for fi, (f_tr, f_va) in enumerate(folds):
        Xt_tr, Z_tr, Xt_va, Z_va, Xt_ca, Z_ca, Xt_te, Z_te = preprocess_fold(
            X_tr_raw[f_tr], E_tr_raw[f_tr],
            X_tr_raw[f_va], E_tr_raw[f_va],
            X_ca_raw, E_ca_raw,
            X_te_raw, E_te_raw,
            k_max=64,
        )
        yf_tr = y_tr[f_tr]
        inner_cv = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + fi).split(Xt_tr, yf_tr))

        # Helper to build concatenated matrices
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
            lr = LogisticRegression(C=0.25, solver="lbfgs", max_iter=1000)
            lr.fit(X1, yf_tr)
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

        # 2. Inner-3-fold Tuned Isotropic LR at k=0 and k=64 + Deduplicated BlockReg_LR_8cfg at k=64
        best_c_k0 = 0.25
        for mname, kk in [("iso_lr_k0", 0), ("naive_iso_lr64", 64)]:
            X1, Xv, Xc, Xe = _cat(kk)
            best_c, best_ll = LR_GRID[0], 1e9
            for c_val in LR_GRID:
                lls = []
                for itr, iva in inner_cv:
                    m = LogisticRegression(C=c_val, solver="lbfgs", max_iter=1000)
                    m.fit(X1[itr], yf_tr[itr])
                    lls.append(log_loss(yf_tr[iva], clip_prob(m.predict_proba(X1[iva])[:, 1])))
                if float(np.mean(lls)) < best_ll:
                    best_ll = float(np.mean(lls)); best_c = c_val
            if kk == 0:
                best_c_k0 = best_c
            m = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1000)
            m.fit(X1, yf_tr)
            oof[mname][f_va] = m.predict_proba(Xv)[:, 1]
            ca_p[mname] += m.predict_proba(Xc)[:, 1] / 5.0
            te_p[mname] += m.predict_proba(Xe)[:, 1] / 5.0

        # R3a: Deduplicated 8-distinct-candidate BlockReg_LR_8cfg at k=64 (C_tab locked at best_c_k0)
        X1_64, Xv_64, Xc_64, Xe_64 = _cat(64)
        best_ce, best_ll = C_ECG_GRID_8[0], 1e9
        for ce in C_ECG_GRID_8:
            lls = []
            for itr, iva in inner_cv:
                w_b, b_b = fit_block_lr(X1_64[itr], yf_tr[itr], n_tab, best_c_k0, ce)
                lls.append(log_loss(yf_tr[iva], predict_block_lr(X1_64[iva], w_b, b_b)))
            if float(np.mean(lls)) < best_ll:
                best_ll = float(np.mean(lls)); best_ce = ce
        meta_info["blockreg_c_ecg_folds"].append({"fold": fi, "c_tab": best_c_k0, "c_ecg": best_ce})
        w_f, b_f = fit_block_lr(X1_64, yf_tr, n_tab, best_c_k0, best_ce)
        oof["r3a_blockreg_lr_8cfg"][f_va] = predict_block_lr(Xv_64, w_f, b_f)
        ca_p["r3a_blockreg_lr_8cfg"] += predict_block_lr(Xc_64, w_f, b_f) / 5.0
        te_p["r3a_blockreg_lr_8cfg"] += predict_block_lr(Xe_64, w_f, b_f) / 5.0

        # 3. Standalone ECG probes (8-PC and adaptive k*)
        for pname, kk in [("probe_8pc", 8), ("probe_adapt", k_adapt)]:
            Z1, Zv, Zc, Ze = Z_tr[:, :kk], Z_va[:, :kk], Z_ca[:, :kk], Z_te[:, :kk]
            best_c, best_ll = 0.25, 1e9
            for c_val in [0.01, 0.05, 0.25, 1.0]:
                lls = []
                for itr, iva in inner_cv:
                    m = LogisticRegression(C=c_val, solver="lbfgs", max_iter=1000)
                    m.fit(Z1[itr], yf_tr[itr])
                    lls.append(log_loss(yf_tr[iva], clip_prob(m.predict_proba(Z1[iva])[:, 1])))
                if float(np.mean(lls)) < best_ll:
                    best_ll = float(np.mean(lls)); best_c = c_val
            m = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1000)
            m.fit(Z1, yf_tr)
            oof[pname][f_va] = m.predict_proba(Zv)[:, 1]
            ca_p[pname] += m.predict_proba(Zc)[:, 1] / 5.0
            te_p[pname] += m.predict_proba(Ze)[:, 1] / 5.0

        # 4. Equal-budget Tuned XGB (k=0, k=64) & BlockWeight_XGB / StrongDownwt_XGB (k=64)
        if full_tuning:
            best_cfg_64 = XGB_GRID[0]
            for mname, kk in [("tuned_xgb_k0", 0), ("naive_tuned_xgb64", 64)]:
                X1, Xv, Xc, Xe = _cat(kk)
                best_cfg, best_ll = XGB_GRID[0], 1e9
                for cfg in XGB_GRID:
                    lls = []
                    for itr, iva in inner_cv:
                        m = make_xgb(cfg, 42 + fi)
                        m.fit(X1[itr], yf_tr[itr])
                        lls.append(log_loss(yf_tr[iva], clip_prob(m.predict_proba(X1[iva])[:, 1])))
                    if float(np.mean(lls)) < best_ll:
                        best_ll = float(np.mean(lls)); best_cfg = cfg
                if kk == 64:
                    best_cfg_64 = best_cfg
                px_v = np.zeros(len(f_va)); px_c = np.zeros(n_ca); px_e = np.zeros(n_te)
                for sd in xgb_seeds:
                    m = make_xgb(best_cfg, sd + 10 * fi)
                    m.fit(X1, yf_tr)
                    px_v += m.predict_proba(Xv)[:, 1] / len(xgb_seeds)
                    px_c += m.predict_proba(Xc)[:, 1] / len(xgb_seeds)
                    px_e += m.predict_proba(Xe)[:, 1] / len(xgb_seeds)
                oof[mname][f_va] = px_v
                ca_p[mname] += px_c / 5.0
                te_p[mname] += px_e / 5.0

            # R3b: BlockWeight_XGB (inner-CV w_ecg on best_cfg_64)
            best_we, best_ll = 1.0, 1e9
            for we in W_ECG_GRID:
                fw = np.concatenate([np.ones(n_tab), np.full(X1_64.shape[1] - n_tab, we)])
                lls = []
                for itr, iva in inner_cv:
                    m = make_xgb(best_cfg_64, 42 + fi)
                    m.fit(X1_64[itr], yf_tr[itr], feature_weights=fw)
                    lls.append(log_loss(yf_tr[iva], clip_prob(m.predict_proba(X1_64[iva])[:, 1])))
                if float(np.mean(lls)) < best_ll:
                    best_ll = float(np.mean(lls)); best_we = we
            for mname, we_use in [("r3b_blockweight_xgb", best_we), ("r3c_strongdownwt_xgb", 0.01)]:
                fw = np.concatenate([np.ones(n_tab), np.full(X1_64.shape[1] - n_tab, we_use)])
                px_v = np.zeros(len(f_va)); px_c = np.zeros(n_ca); px_e = np.zeros(n_te)
                for sd in xgb_seeds:
                    m = make_xgb(best_cfg_64, sd + 10 * fi)
                    m.fit(X1_64, yf_tr, feature_weights=fw)
                    px_v += m.predict_proba(Xv_64)[:, 1] / len(xgb_seeds)
                    px_c += m.predict_proba(Xc_64)[:, 1] / len(xgb_seeds)
                    px_e += m.predict_proba(Xe_64)[:, 1] / len(xgb_seeds)
                oof[mname][f_va] = px_v
                ca_p[mname] += px_c / 5.0
                te_p[mname] += px_e / 5.0
        else:
            # Fast stability mode: fixed v10_default XGB with w_ecg=0.01 (matches fixed_xgb64!)
            fw = np.concatenate([np.ones(n_tab), np.full(X1_64.shape[1] - n_tab, 0.01)])
            px_v = np.zeros(len(f_va)); px_c = np.zeros(n_ca); px_e = np.zeros(n_te)
            for sd in xgb_seeds:
                m = make_xgb(XGB_GRID[0], sd + 10 * fi)
                m.fit(X1_64, yf_tr, feature_weights=fw)
                px_v += m.predict_proba(Xv_64)[:, 1] / len(xgb_seeds)
                px_c += m.predict_proba(Xc_64)[:, 1] / len(xgb_seeds)
                px_e += m.predict_proba(Xe_64)[:, 1] / len(xgb_seeds)
            oof["r3c_strongdownwt_xgb"][f_va] = px_v
            ca_p["r3c_strongdownwt_xgb"] += px_c / 5.0
            te_p["r3c_strongdownwt_xgb"] += px_e / 5.0

    # Platt-calibrate all models strictly on outer-training OOF
    cal_oof, cal_ca, cal_te = {}, {}, {}
    for k in keys_direct:
        if k.startswith("probe_"):
            cal_oof[k], cal_ca[k], cal_te[k] = clip_prob(oof[k]), clip_prob(ca_p[k]), clip_prob(te_p[k])
        else:
            cal_oof[k], cal_ca[k], cal_te[k] = platt_cal(oof[k], y_tr, ca_p[k], te_p[k])

    # Equal-budget OptBlend (w* selected on outer-training OOF) when full_tuning=True
    if full_tuning:
        for bname, xk, lk in [("tuned_optblend_k0", "tuned_xgb_k0", "iso_lr_k0"), ("naive_tuned_optblend64", "naive_tuned_xgb64", "naive_iso_lr64")]:
            best_w, best_ll = 0.7, 1e9
            for w in BLEND_W_GRID:
                po = w * oof[xk] + (1.0 - w) * oof[lk]
                ll = log_loss(y_tr, clip_prob(po))
                if ll < best_ll:
                    best_ll = ll; best_w = w
            po = best_w * oof[xk] + (1.0 - best_w) * oof[lk]
            pc = best_w * ca_p[xk] + (1.0 - best_w) * ca_p[lk]
            pe = best_w * te_p[xk] + (1.0 - best_w) * te_p[lk]
            cal_oof[bname], cal_ca[bname], cal_te[bname] = platt_cal(po, y_tr, pc, pe)

    # Stage 3 gated late fusion (R1: 8-PC; R2a: Adaptive k*)
    prior_logit = float(safe_logit(np.array([np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4)]))[0])
    z2_tr = safe_logit(cal_oof["tab_fixed70_30"])
    z2_ca = safe_logit(cal_ca["tab_fixed70_30"])
    z2_te = safe_logit(cal_te["tab_fixed70_30"])

    s3_8 = fit_stage3_stacking(
        z2_tr, safe_logit(cal_oof["probe_8pc"]) - prior_logit, y_tr,
        z2_ca, safe_logit(cal_ca["probe_8pc"]) - prior_logit, y_ca,
        z2_te, safe_logit(cal_te["probe_8pc"]) - prior_logit,
    )
    cal_te["r1_8pc_gated_lf"] = s3_8["p_gated_te"]
    cal_te["r1b_8pc_fixed_g1"] = s3_8["p_fixed_g1_te"]
    meta_info["r1_gamma_star"] = s3_8["gamma_star"]

    s3_ad = fit_stage3_stacking(
        z2_tr, safe_logit(cal_oof["probe_adapt"]) - prior_logit, y_tr,
        z2_ca, safe_logit(cal_ca["probe_adapt"]) - prior_logit, y_ca,
        z2_te, safe_logit(cal_te["probe_adapt"]) - prior_logit,
    )
    cal_te["r2a_adapt_gated_lf"] = s3_ad["p_gated_te"]
    meta_info["r2_gamma_star"] = s3_ad["gamma_star"]

    p_base_all = np.zeros(len(y), dtype=np.float64)
    p_base_all[tr_idx] = cal_oof["tab_fixed70_30"]
    p_base_all[ca_idx] = cal_ca["tab_fixed70_30"]
    p_base_all[te_idx] = cal_te["tab_fixed70_30"]
    meta_info["p_base_all"] = p_base_all

    return cal_te, meta_info


def paired_bootstrap_delta(y: np.ndarray, p_new: np.ndarray, p_ref: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Computes paired bootstrap for ΔAUROC = New − Ref (+ better) and ΔLogLoss = New − Ref (− better)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    p1, p0 = clip_prob(p_new), clip_prob(p_ref)
    pt_auc = float(roc_auc_score(y, p1) - roc_auc_score(y, p0))
    pt_ll = float(log_loss(y, p1) - log_loss(y, p0))  # negative = New better!
    d_auc, d_ll = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() < 3 or yb.sum() == n:
            continue
        d_auc.append(roc_auc_score(yb, p1[idx]) - roc_auc_score(yb, p0[idx]))
        d_ll.append(log_loss(yb, p1[idx]) - log_loss(yb, p0[idx]))
    a_auc = np.asarray(d_auc, dtype=float)
    a_ll = np.asarray(d_ll, dtype=float)

    def _s(arr: np.ndarray, pt: float) -> dict[str, float]:
        se = float(np.std(arr, ddof=1))
        lo, hi = float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))
        p = min(1.0, 2.0 * min(float(np.mean(arr <= 0.0)), float(np.mean(arr >= 0.0))))
        return {"est": round(pt, 5), "se": round(se, 5), "ci_lo": round(lo, 5), "ci_hi": round(hi, 5), "p_raw": round(p, 5)}

    return {"delta_auroc": _s(a_auc, pt_auc), "delta_logloss": _s(a_ll, pt_ll)}


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * pvals[idx]))
        adj[idx] = val
        prev = val
    return [round(float(x), 5) for x in adj]


def dersimonian_laird_meta(ests: list[float], ses: list[float]) -> dict[str, float]:
    """DerSimonian-Laird random-effects meta-analysis across independent cohorts."""
    y = np.asarray(ests, dtype=float)
    v = np.maximum(np.asarray(ses, dtype=float) ** 2, 1e-12)
    k = len(y)
    w_fe = 1.0 / v
    mu_fe = float(np.sum(w_fe * y) / np.sum(w_fe))
    Q = float(np.sum(w_fe * ((y - mu_fe) ** 2)))
    df = max(k - 1, 1)
    C = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    I2 = max(0.0, (Q - df) / Q * 100.0) if Q > 0 else 0.0
    w_re = 1.0 / (v + tau2)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = math.sqrt(1.0 / float(np.sum(w_re)))
    z = mu_re / se_re if se_re > 0 else 0.0
    p_re = float(2.0 * norm.sf(abs(z)))
    # 95% prediction interval (t-approx with k-2 df if k>=3, else z)
    t_crit = 4.303 if k == 4 else 1.96
    pi_half = t_crit * math.sqrt(tau2 + se_re ** 2)
    return {
        "k_cohorts": k,
        "pooled_est": round(mu_re, 5),
        "se": round(se_re, 5),
        "ci_lo": round(mu_re - 1.96 * se_re, 5),
        "ci_hi": round(mu_re + 1.96 * se_re, 5),
        "p_value": round(p_re, 5),
        "I2_pct": round(I2, 1),
        "tau2": round(tau2, 7),
        "pi_lo": round(mu_re - pi_half, 5),
        "pi_hi": round(mu_re + pi_half, 5),
    }


def make_low_event_subsample(tr_idx: np.ndarray, y: np.ndarray, target_events: int, seed: int) -> np.ndarray:
    """Deterministic stratified training subsample targeting exact N_events_train = target_events."""
    y_tr = y[tr_idx]
    n_ev = int(y_tr.sum())
    if n_ev <= target_events:
        return tr_idx
    rng = np.random.default_rng(seed)
    pos = tr_idx[y_tr == 1]
    neg = tr_idx[y_tr == 0]
    frac = target_events / float(n_ev)
    n_neg_keep = max(target_events, int(round(len(neg) * frac)))
    sel_pos = rng.choice(pos, size=target_events, replace=False)
    sel_neg = rng.choice(neg, size=min(len(neg), n_neg_keep), replace=False)
    return np.sort(np.concatenate([sel_pos, sel_neg]))


def run_toolkit_gate_audit(df_c: pd.DataFrame, E_c: np.ndarray, p_base_all: np.ndarray, cohort_id: str) -> dict[str, Any]:
    sys.path.insert(0, str(TOOLKIT_DIR))
    from handover_dim_audit import run_full_five_gate_audit

    X_tab = df_c[TABULAR_COLS].to_numpy(dtype=np.float64)
    df_meta = pd.DataFrame({
        "split": df_c["outer_split"].astype(str).to_numpy(),
        "y": df_c["post_t0_major_adverse_30d"].to_numpy(dtype=int),
        "group_id": df_c["subject_id"].to_numpy(dtype=np.int64),
        "modality_qc": np.ones(len(df_c), dtype=int),
        "feature_time": pd.to_datetime(df_c["ecg_time"]).to_numpy(),
        "index_time": pd.to_datetime(df_c["t0"]).to_numpy(),
        "era": df_c["anchor_year_group"].fillna("UNK").astype(str).to_numpy(),
        "sex": np.where(df_c["sex_male"] == 1, "Male", "Female"),
        "age_group": np.where(df_c["age_at_admit"] >= 65.0, "Age>=65", "Age<65"),
    })
    rep = run_full_five_gate_audit(
        df_meta=df_meta, X_tab=X_tab, E_mod=E_c.astype(np.float64), p_base=p_base_all,
        k_grid=(0, 8, 64), n_pcs=8, subgroup_cols=("sex", "age_group"),
        strata_col="era", shuffle_seeds=(101, 102, 103),
    )
    curve = {int(r["k"]): r for r in rep["Gate2"]["curve"]}
    return {
        "cohort": cohort_id,
        "overall_status": rep.get("overall_status"),
        "gate1_status": rep["Gate1"]["status"],
        "gate2_status": rep["Gate2"]["status"],
        "gate2_k0_test_auroc": round(float(curve[0]["tuned_test_auroc"]), 4),
        "gate2_k8_test_auroc": round(float(curve[8]["tuned_test_auroc"]), 4),
        "gate2_k64_test_auroc": round(float(curve[64]["tuned_test_auroc"]), 4),
        "gate3_status": rep["Gate3"]["status"],
        "gate3_cal_activated": bool(rep["Gate3"]["cal_gate_activated"]),
        "gate4_status": rep["Gate4"]["status"],
        "gate5_status": rep["Gate5"]["status"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=["ef12", "code", "hubert"])
    ap.add_argument("--n-stability-splits", type=int, default=10)
    args = ap.parse_args()

    t0_wall = time.time()
    # Hard SHA-256 verification of pre-specified protocol
    proto_sha = hashlib.sha256(PROTO_PATH.read_bytes()).hexdigest()
    expected_sha = PROTO_SHA_PATH.read_text(encoding="utf-8").splitlines()[0].split()[0]
    assert proto_sha == expected_sha, f"PROTOCOL TAMPERED: {proto_sha} != {expected_sha}"
    print(f"[PROTOCOL LOCK VERIFIED] SHA-256 = {proto_sha}", flush=True)

    df = pd.read_parquet(CACHE / "route1_noncvicu_master.parquet")
    print(f"Loaded untouched Route 1 master: N = {len(df):,} across {df['cohort_id'].nunique()} cohorts", flush=True)

    enc_files = {
        "ef12": (CACHE / "route1_ecgfounder_12lead_emb.parquet", "ef12_emb_"),
        "code": (CACHE / "route1_code_resnet_emb.parquet", "code_emb_"),
        "hubert": (CACHE / "route1_hubert_ecg_small_emb.parquet", "hubert_emb_"),
    }

    locked_rows = []
    meta_summary: dict[str, Any] = {}
    stability_rows = []
    toolkit_rows = []

    CONTRASTS = [
        ("R1_8PC_Gated_LF_vs_Naive_Fixed64",        "r1_8pc_gated_lf",        "naive_fixed64"),
        ("R1_8PC_Gated_LF_vs_Naive_TunedOptBlend64","r1_8pc_gated_lf",        "naive_tuned_optblend64"),
        ("R1_8PC_Gated_LF_vs_Tabular_k0",           "r1_8pc_gated_lf",        "tab_fixed70_30"),
        ("R1_8PC_Gated_LF_vs_8PC_Fixed_g1",         "r1_8pc_gated_lf",        "r1b_8pc_fixed_g1"),
        ("R1_8PC_Gated_LF_vs_8PC_DirectConcat",     "r1_8pc_gated_lf",        "r1c_8pc_concat"),
        ("R2a_Adapt_Gated_LF_vs_Naive_Fixed64",     "r2a_adapt_gated_lf",     "naive_fixed64"),
        ("R2b_Adapt_Concat_vs_Naive_Fixed64",       "r2b_adapt_concat",       "naive_fixed64"),
        ("R3a_BlockReg_LR8_vs_Naive_IsoLR64",       "r3a_blockreg_lr_8cfg",   "naive_iso_lr64"),
        ("R3a_BlockReg_LR8_vs_Tuned_LR_k0",         "r3a_blockreg_lr_8cfg",   "iso_lr_k0"),
        ("R3b_BlockWeight_XGB_vs_Naive_TunedXGB64", "r3b_blockweight_xgb",    "naive_tuned_xgb64"),
        ("R3c_StrongDownwt_XGB_vs_Naive_TunedXGB64","r3c_strongdownwt_xgb",   "naive_tuned_xgb64"),
    ]

    for enc in args.encoders:
        pq_path, pref = enc_files[enc]
        e_df = pd.read_parquet(pq_path)
        assert (e_df["subject_id"].to_numpy() == df["subject_id"].to_numpy()).all(), f"Row alignment mismatch for {enc}!"
        ecols = [c for c in e_df.columns if c.startswith(pref)]
        E_all = e_df[ecols].to_numpy(dtype=np.float32)
        del e_df
        gc.collect()
        print(f"\n================ ENCODER: {enc} (dim={E_all.shape[1]}) ================", flush=True)

        # Part A: Locked 60/20/20 confirmatory evaluation across 4 cohorts
        enc_contrasts_by_name: dict[str, list[dict[str, Any]]] = {cn: [] for cn, _, _ in CONTRASTS}

        for cid in COHORT_ORDER:
            mask = (df["cohort_id"] == cid).to_numpy()
            df_c = df.loc[mask].reset_index(drop=True)
            E_c = E_all[mask]
            X_c = df_c[TABULAR_COLS].to_numpy(dtype=np.float32)
            y_c = df_c["post_t0_major_adverse_30d"].to_numpy(dtype=int)
            sp = df_c["outer_split"].astype(str).to_numpy()
            tr_i = np.where(sp == "train")[0]
            ca_i = np.where(sp == "cal")[0]
            te_i = np.where(sp == "test")[0]

            t_c = time.time()
            preds_te, minfo = run_locked_suite_single_split(X_c, E_c, y_c, tr_i, ca_i, te_i, full_tuning=True, xgb_seeds=(42, 43, 44))
            y_te = y_c[te_i]

            m_aucs = {k: round(float(roc_auc_score(y_te, preds_te[k])), 5) for k in preds_te}
            m_lls = {k: round(float(log_loss(y_te, preds_te[k])), 5) for k in preds_te}
            print(
                f"  [{enc} | {cid}] N={len(df_c)} (ev_tr={minfo['events_train']}, k*={minfo['k_adapt']}, ev_te={int(y_te.sum())}) "
                f"| Tab={m_aucs['tab_fixed70_30']:.4f} | Fix64={m_aucs['naive_fixed64']:.4f} | TunOpt64={m_aucs['naive_tuned_optblend64']:.4f} "
                f"| R1_8LF={m_aucs['r1_8pc_gated_lf']:.4f} | R2a_AdLF={m_aucs['r2a_adapt_gated_lf']:.4f} "
                f"| IsoLR64={m_aucs['naive_iso_lr64']:.4f} -> BlkLR8={m_aucs['r3a_blockreg_lr_8cfg']:.4f} "
                f"| TunXGB64={m_aucs['naive_tuned_xgb64']:.4f} -> BlkXGB={m_aucs['r3b_blockweight_xgb']:.4f} ({time.time()-t_c:.1f}s)",
                flush=True,
            )

            for cname, k_new, k_ref in CONTRASTS:
                res_b = paired_bootstrap_delta(y_te, preds_te[k_new], preds_te[k_ref], n_boot=2000, seed=42)
                row = {
                    "encoder": enc,
                    "cohort": cid,
                    "contrast": cname,
                    "n_test": int(len(y_te)),
                    "events_train": minfo["events_train"],
                    "events_test": int(y_te.sum()),
                    "k_adapt": minfo["k_adapt"],
                    "auroc_new": m_aucs[k_new],
                    "auroc_ref": m_aucs[k_ref],
                    "d_auroc": res_b["delta_auroc"]["est"],
                    "d_auroc_se": res_b["delta_auroc"]["se"],
                    "d_auroc_lo": res_b["delta_auroc"]["ci_lo"],
                    "d_auroc_hi": res_b["delta_auroc"]["ci_hi"],
                    "d_auroc_p_raw": res_b["delta_auroc"]["p_raw"],
                    "ll_new": m_lls[k_new],
                    "ll_ref": m_lls[k_ref],
                    "d_ll": res_b["delta_logloss"]["est"],
                    "d_ll_se": res_b["delta_logloss"]["se"],
                    "d_ll_lo": res_b["delta_logloss"]["ci_lo"],
                    "d_ll_hi": res_b["delta_logloss"]["ci_hi"],
                    "d_ll_p_raw": res_b["delta_logloss"]["p_raw"],
                    "r1_gamma_star": minfo["r1_gamma_star"],
                    "r2_gamma_star": minfo["r2_gamma_star"],
                }
                enc_contrasts_by_name[cname].append(row)

            # Part C: Toolkit audit on primary zero-overlap encoder ef12
            if enc == "ef12":
                tk_res = run_toolkit_gate_audit(df_c, E_c, minfo["p_base_all"], cid)
                toolkit_rows.append(tk_res)
                print(f"    [Toolkit v1.1.0 | {cid}] overall={tk_res['overall_status']} | G1={tk_res['gate1_status']} | G2={tk_res['gate2_status']} (k0={tk_res['gate2_k0_test_auroc']}, k8={tk_res['gate2_k8_test_auroc']}, k64={tk_res['gate2_k64_test_auroc']}) | G3_act={tk_res['gate3_cal_activated']} | G4={tk_res['gate4_status']} | G5={tk_res['gate5_status']}", flush=True)

            # Part B: 10-Split Repeated Patient-Isolated Stability Audit (Regime A Natural + Regime B Matched Low-Event N_ev=175)
            for regime_name, target_ev, seed_base in [
                ("Regime_A_Natural", None, 101),
                ("Regime_B_LowEvent_175", 175, 201),
            ]:
                split_metrics: dict[str, list[float]] = {
                    "R1_8LF_vs_Fix64_dAUC": [], "R1_8LF_vs_Fix64_dLL": [],
                    "R1_8LF_vs_Tab0_dAUC": [], "R1_8LF_vs_Tab0_dLL": [],
                    "R1_8LF_vs_8g1_dAUC": [], "R1_8LF_vs_8Concat_dAUC": [],
                    "R2a_AdLF_vs_Fix64_dAUC": [], "R2a_AdLF_vs_Fix64_dLL": [],
                    "R2b_AdConcat_vs_Fix64_dAUC": [], "R2b_AdConcat_vs_Fix64_dLL": [],
                    "R3a_BlkLR8_vs_IsoLR64_dAUC": [], "R3a_BlkLR8_vs_IsoLR64_dLL": [],
                    "R3c_DownwtXGB_vs_FixXGB64_dAUC": [], "R3c_DownwtXGB_vs_FixXGB64_dLL": [],
                }
                for si in range(args.n_stability_splits):
                    sd = seed_base + si
                    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=sd)
                    dev_i, te_s = next(sss1.split(X_c, y_c))
                    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=sd)
                    tr_r, ca_r = next(sss2.split(X_c[dev_i], y_c[dev_i]))
                    tr_s, ca_s = dev_i[tr_r], dev_i[ca_r]
                    if target_ev is not None:
                        tr_s = make_low_event_subsample(tr_s, y_c, target_ev, seed=sd + 1000)
                    pt_s, _ = run_locked_suite_single_split(X_c, E_c, y_c, tr_s, ca_s, te_s, full_tuning=False, xgb_seeds=(42,))
                    ys = y_c[te_s]
                    au = {k: float(roc_auc_score(ys, pt_s[k])) for k in pt_s}
                    ll = {k: float(log_loss(ys, pt_s[k])) for k in pt_s}
                    split_metrics["R1_8LF_vs_Fix64_dAUC"].append(au["r1_8pc_gated_lf"] - au["naive_fixed64"])
                    split_metrics["R1_8LF_vs_Fix64_dLL"].append(ll["r1_8pc_gated_lf"] - ll["naive_fixed64"])
                    split_metrics["R1_8LF_vs_Tab0_dAUC"].append(au["r1_8pc_gated_lf"] - au["tab_fixed70_30"])
                    split_metrics["R1_8LF_vs_Tab0_dLL"].append(ll["r1_8pc_gated_lf"] - ll["tab_fixed70_30"])
                    split_metrics["R1_8LF_vs_8g1_dAUC"].append(au["r1_8pc_gated_lf"] - au["r1b_8pc_fixed_g1"])
                    split_metrics["R1_8LF_vs_8Concat_dAUC"].append(au["r1_8pc_gated_lf"] - au["r1c_8pc_concat"])
                    split_metrics["R2a_AdLF_vs_Fix64_dAUC"].append(au["r2a_adapt_gated_lf"] - au["naive_fixed64"])
                    split_metrics["R2a_AdLF_vs_Fix64_dLL"].append(ll["r2a_adapt_gated_lf"] - ll["naive_fixed64"])
                    split_metrics["R2b_AdConcat_vs_Fix64_dAUC"].append(au["r2b_adapt_concat"] - au["naive_fixed64"])
                    split_metrics["R2b_AdConcat_vs_Fix64_dLL"].append(ll["r2b_adapt_concat"] - ll["naive_fixed64"])
                    split_metrics["R3a_BlkLR8_vs_IsoLR64_dAUC"].append(au["r3a_blockreg_lr_8cfg"] - au["naive_iso_lr64"])
                    split_metrics["R3a_BlkLR8_vs_IsoLR64_dLL"].append(ll["r3a_blockreg_lr_8cfg"] - ll["naive_iso_lr64"])
                    split_metrics["R3c_DownwtXGB_vs_FixXGB64_dAUC"].append(au["r3c_strongdownwt_xgb"] - au["fixed_xgb64"])
                    split_metrics["R3c_DownwtXGB_vs_FixXGB64_dLL"].append(ll["r3c_strongdownwt_xgb"] - ll["fixed_xgb64"])

                for mkey, vals in split_metrics.items():
                    arr = np.asarray(vals, dtype=float)
                    is_ll = mkey.endswith("_dLL")
                    wins = int(np.sum(arr < 0.0)) if is_ll else int(np.sum(arr > 0.0))
                    worst_q = float(np.quantile(arr, 0.95)) if is_ll else float(np.quantile(arr, 0.05))
                    stability_rows.append({
                        "encoder": enc,
                        "cohort": cid,
                        "regime": regime_name,
                        "contrast_metric": mkey,
                        "n_splits": len(arr),
                        "wins": wins,
                        "win_rate_pct": round(100.0 * wins / len(arr), 1),
                        "mean": round(float(np.mean(arr)), 5),
                        "sd": round(float(np.std(arr, ddof=1)), 5),
                        "median": round(float(np.median(arr)), 5),
                        "worst_5pct_or_95pct": round(worst_q, 5),
                        "min": round(float(np.min(arr)), 5),
                        "max": round(float(np.max(arr)), 5),
                    })
                print(
                    f"    [Stability {regime_name} | {enc} | {cid}] "
                    f"R1>Fix64 AUC {int(np.sum(np.array(split_metrics['R1_8LF_vs_Fix64_dAUC'])>0))}/10 ({np.mean(split_metrics['R1_8LF_vs_Fix64_dAUC']):+.4f}) "
                    f"LL {int(np.sum(np.array(split_metrics['R1_8LF_vs_Fix64_dLL'])<0))}/10 ({np.mean(split_metrics['R1_8LF_vs_Fix64_dLL']):+.4f}) | "
                    f"BlkLR8>IsoLR64 AUC {int(np.sum(np.array(split_metrics['R3a_BlkLR8_vs_IsoLR64_dAUC'])>0))}/10 ({np.mean(split_metrics['R3a_BlkLR8_vs_IsoLR64_dAUC']):+.4f}) | "
                    f"DownwtXGB>FixXGB64 AUC {int(np.sum(np.array(split_metrics['R3c_DownwtXGB_vs_FixXGB64_dAUC'])>0))}/10 ({np.mean(split_metrics['R3c_DownwtXGB_vs_FixXGB64_dAUC']):+.4f})",
                    flush=True,
                )

        # Holm adjustment across 4 cohorts + DerSimonian-Laird random-effects Meta-Analysis per contrast
        meta_summary[enc] = {}
        for cname, rows_c in enc_contrasts_by_name.items():
            p_auc_holm = holm_adjust([r["d_auroc_p_raw"] for r in rows_c])
            p_ll_holm = holm_adjust([r["d_ll_p_raw"] for r in rows_c])
            for r, pa, pl in zip(rows_c, p_auc_holm, p_ll_holm):
                r["d_auroc_p_holm"] = pa
                r["d_ll_p_holm"] = pl
                locked_rows.append(r)
            meta_summary[enc][cname] = {
                "meta_delta_auroc": dersimonian_laird_meta([r["d_auroc"] for r in rows_c], [r["d_auroc_se"] for r in rows_c]),
                "meta_delta_logloss": dersimonian_laird_meta([r["d_ll"] for r in rows_c], [r["d_ll_se"] for r in rows_c]),
            }

        del E_all
        gc.collect()

    df_locked = pd.DataFrame(locked_rows)
    df_stab = pd.DataFrame(stability_rows)
    df_tk = pd.DataFrame(toolkit_rows)
    df_locked.to_csv(OUT / "route1_locked_test_confirmatory_contrasts.csv", index=False)
    df_stab.to_csv(OUT / "route1_10split_stability_summary.csv", index=False)
    df_tk.to_csv(OUT / "route1_toolkit_v110_five_gate_summary.csv", index=False)

    # Pooled stability across all 40 cohort-splits per encoder x regime x contrast
    pooled_stab = (
        df_stab.groupby(["encoder", "regime", "contrast_metric"], as_index=False)
        .agg(
            total_splits=("n_splits", "sum"),
            total_wins=("wins", "sum"),
            mean_across_cohorts=("mean", "mean"),
            min_cohort_mean=("mean", "min"),
            max_cohort_mean=("mean", "max"),
        )
    )
    pooled_stab["pooled_win_rate_pct"] = (100.0 * pooled_stab["total_wins"] / pooled_stab["total_splits"]).round(1)
    pooled_stab.to_csv(OUT / "route1_pooled_40split_stability_summary.csv", index=False)

    summary_json = {
        "protocol_sha256": proto_sha,
        "encoders": args.encoders,
        "cohorts": COHORT_ORDER,
        "n_stability_splits_per_cohort": args.n_stability_splits,
        "elapsed_seconds": round(time.time() - t0_wall, 1),
        "meta_analysis_4cohorts": meta_summary,
        "toolkit_v110_summary": toolkit_rows,
    }
    (OUT / "route1_confirmatory_summary.json").write_text(json.dumps(summary_json, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ROUTE 1 CONFIRMATORY COMPLETE in {time.time()-t0_wall:.1f}s] Saved all CSVs & JSON to {OUT}")


if __name__ == "__main__":
    main()
