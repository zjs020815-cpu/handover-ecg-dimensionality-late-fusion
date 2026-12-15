#!/usr/bin/env python3
"""
v14_3_02_external_fulld_and_singlefactor_scaling.py

Study43 V14.3 (v4.3.0) External Validation Closure across ALL 5 Clean External Cohorts (E1-E4, N=12,899; E5, N=6,987):
  Part A: Evaluates Untruncated Full-D Ridge Calibration-Gated Late Fusion alongside 8-PC Gated LF,
          64-PC Gated LF, Direct 8-PC Concat, Fixed 64-PC Concat, Isotropic LR (k=0, 64), and Block-Reg LR
          across E1-E4 (ef12, code, hubert) and Clean E5 (ef1l) using the IDENTICAL unified 9-point probe C grid
          and 4-fold inner CV, with EXACT UNROUNDED paired-bootstrap SEs and explicit identical-prediction flagging!
  Part B: Pure Single-Factor Post-PCA z-Standardization Isolation (holding tabular +-8 clipping, 4-fold inner CV,
          and 9-point probe grid 100% IDENTICAL across both arms; toggling ONLY post-PCA z-standardization ON vs OFF!)
          across all 4 encoders (E1-E4 ef12/code/hubert + E5 ef1l) to isolate true single-factor PCA scaling!
  Part C: Unrounded-SE 5-cohort DerSimonian-Laird + Modified Knapp-Hartung (df=4) + t-PI (df=3) + LOO synthesis
          (including Full-D Gated LF vs Tab0 / Fix64 / 8-PC LF AND Block-Reg LR vs Tabular LR k=0!).
  Part D: 10-split patient-isolated stability (50 unique ECGFounder splits across E1-E5, Regime A Natural &
          Regime B 175-event) for Full-D Ridge Gated LF vs Fixed 64-PC & Tab0.

Distributes strictly aggregate non-patient CSVs/JSON (0 patient rows).
"""
from __future__ import annotations

import gc
import importlib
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
from scipy.stats import norm, t as student_t
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

STUDY43 = Path(os.environ.get("STUDY43_ROOT", "."))
V13_ROOT = STUDY43 / "Study43_External_Confirmatory_V13"
R1_DIR = V13_ROOT / "01_ROUTE1_MIMIC_NONCVICU"
R1_CACHE = R1_DIR / "cache"
R2_CACHE = V13_ROOT / "02_ROUTE2_UCI_MOVER_PROBE" / "cache"
V14_REAUDIT = V13_ROOT / "04_V14_FORENSIC_REAUDIT"
OUT = STUDY43 / "work_v14_3_forensic_recompute"

_EXT_CONF_DIR = Path(__file__).resolve().parent / "external_confirmatory"
for _p in (_EXT_CONF_DIR, R1_DIR, V14_REAUDIT):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
r1m = importlib.import_module("03_run_route1_blind_confirmatory")
try:
    v14m = importlib.import_module("v14_02_test_unified_scaling_and_clean_e5")
except ModuleNotFoundError:
    v14m = importlib.import_module("02_test_unified_scaling_and_clean_e5")

UNIFIED_PROBE_C_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.25, 1.0]


def clip_prob(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(clip_prob(p))


def prep_fold_single_factor(
    X_fit, E_fit, X_val, E_val, X_ca, E_ca, X_te, E_te,
    k_max: int, post_pca_zscore: bool,
):
    """Holds tabular +-8 clipping IDENTICAL in both arms; toggles ONLY post-PCA z-standardization."""
    imp = SimpleImputer(strategy="median")
    sc_t = StandardScaler()
    Xf = np.clip(sc_t.fit_transform(imp.fit_transform(X_fit)), -8.0, 8.0).astype(np.float32)
    Xv = np.clip(sc_t.transform(imp.transform(X_val)), -8.0, 8.0).astype(np.float32)
    Xc = np.clip(sc_t.transform(imp.transform(X_ca)), -8.0, 8.0).astype(np.float32)
    Xt = np.clip(sc_t.transform(imp.transform(X_te)), -8.0, 8.0).astype(np.float32)

    sc_e = StandardScaler()
    Es_f_raw = sc_e.fit_transform(np.nan_to_num(E_fit, nan=0.0))
    Es_v_raw = sc_e.transform(np.nan_to_num(E_val, nan=0.0))
    Es_c_raw = sc_e.transform(np.nan_to_num(E_ca, nan=0.0))
    Es_t_raw = sc_e.transform(np.nan_to_num(E_te, nan=0.0))

    k_eff = min(k_max, Es_f_raw.shape[0] - 1, Es_f_raw.shape[1])
    pca = PCA(n_components=k_eff, svd_solver="full")
    Zf = pca.fit_transform(Es_f_raw).astype(np.float32)
    Zv = pca.transform(Es_v_raw).astype(np.float32)
    Zc = pca.transform(Es_c_raw).astype(np.float32)
    Zt = pca.transform(Es_t_raw).astype(np.float32)

    if post_pca_zscore:
        sc_z = StandardScaler()
        Zf = np.clip(sc_z.fit_transform(Zf), -8.0, 8.0).astype(np.float32)
        Zv = np.clip(sc_z.transform(Zv), -8.0, 8.0).astype(np.float32)
        Zc = np.clip(sc_z.transform(Zc), -8.0, 8.0).astype(np.float32)
        Zt = np.clip(sc_z.transform(Zt), -8.0, 8.0).astype(np.float32)

    Es_f = np.clip(Es_f_raw, -8.0, 8.0).astype(np.float32)
    Es_v = np.clip(Es_v_raw, -8.0, 8.0).astype(np.float32)
    Es_c = np.clip(Es_c_raw, -8.0, 8.0).astype(np.float32)
    Es_t = np.clip(Es_t_raw, -8.0, 8.0).astype(np.float32)
    return Xf, Xv, Xc, Xt, Zf, Zv, Zc, Zt, Es_f, Es_v, Es_c, Es_t


def fit_probe_unified(F_tr, yf, F_va, F_ca, F_te, probe_cv):
    best_c, best_ll = UNIFIED_PROBE_C_GRID[0], 1e9
    for cv in UNIFIED_PROBE_C_GRID:
        lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, solver="lbfgs", max_iter=800).fit(F_tr[itr], yf[itr]).predict_proba(F_tr[iva])[:, 1])) for itr, iva in probe_cv]
        mll = float(np.mean(lls))
        if mll < best_ll:
            best_ll = mll; best_c = cv
    mdl = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1000).fit(F_tr, yf)
    return mdl.predict_proba(F_va)[:, 1], mdl.predict_proba(F_ca)[:, 1], mdl.predict_proba(F_te)[:, 1]


def paired_boot_unrounded(y, p_new, p_ref, n_boot=2000, seed=42) -> dict[str, Any]:
    """Returns exact unrounded SEs and explicitly detects identical predictions (max_abs_diff < 1e-12)."""
    pn, pr = clip_prob(p_new), clip_prob(p_ref)
    max_diff = float(np.max(np.abs(pn - pr)))
    if max_diff < 1e-12:
        return {
            "identical_preds": True,
            "d_auroc": 0.0, "d_auroc_se": 0.0, "d_auroc_lo": 0.0, "d_auroc_hi": 0.0, "d_auroc_p": 1.0,
            "d_ll": 0.0, "d_ll_se": 0.0, "d_ll_lo": 0.0, "d_ll_hi": 0.0, "d_ll_p": 1.0,
        }
    rng = np.random.default_rng(seed)
    n = len(y)
    est_a = float(roc_auc_score(y, pn) - roc_auc_score(y, pr))
    est_l = float(log_loss(y, pn) - log_loss(y, pr))
    da = np.empty(n_boot, dtype=np.float64)
    dl = np.empty(n_boot, dtype=np.float64)
    v = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        da[v] = roc_auc_score(yb, pn[idx]) - roc_auc_score(yb, pr[idx])
        dl[v] = log_loss(yb, pn[idx]) - log_loss(yb, pr[idx])
        v += 1
    da, dl = da[:v], dl[:v]
    return {
        "identical_preds": False,
        "d_auroc": est_a, "d_auroc_se": float(np.std(da, ddof=1)),
        "d_auroc_lo": float(np.percentile(da, 2.5)), "d_auroc_hi": float(np.percentile(da, 97.5)),
        "d_auroc_p": float(min(1.0, 2.0 * min(np.mean(da <= 0.0), np.mean(da >= 0.0)))),
        "d_ll": est_l, "d_ll_se": float(np.std(dl, ddof=1)),
        "d_ll_lo": float(np.percentile(dl, 2.5)), "d_ll_hi": float(np.percentile(dl, 97.5)),
        "d_ll_p": float(min(1.0, 2.0 * min(np.mean(dl <= 0.0), np.mean(dl >= 0.0)))),
    }


def meta_dl_kh_unrounded(ests: list[float], ses: list[float], identical_flags: list[bool]) -> dict[str, Any]:
    """Exact unrounded DerSimonian-Laird + Modified Knapp-Hartung + t-PI. Handles SE==0 explicitly."""
    n_ident = int(sum(identical_flags))
    y = np.asarray(ests, dtype=np.float64)
    s_raw = np.asarray(ses, dtype=np.float64)
    if np.all(s_raw <= 1e-12):
        return {
            "k": len(y), "n_identical_zero_se": n_ident, "all_zero_se": True,
            "pooled_est": 0.0, "dl_p": 1.0, "kh_ci_lo": 0.0, "kh_ci_hi": 0.0, "kh_p": 1.0,
            "I2_pct": 0.0, "t_pi_lo": 0.0, "t_pi_hi": 0.0,
        }
    # If some cohorts have identical fallback predictions (SE=0) and others do not, pool strictly over non-zero-SE cohorts
    # AND also report the full k-cohort count / n_identical_zero_se transparently!
    nz = s_raw > 1e-12
    y_u, s_u = y[nz], s_raw[nz]
    k = len(y_u)
    if k < 2:
        return {
            "k": k, "n_identical_zero_se": n_ident, "all_zero_se": False,
            "pooled_est": float(y_u[0]), "dl_p": float("nan"), "kh_ci_lo": float("nan"), "kh_ci_hi": float("nan"), "kh_p": float("nan"),
            "I2_pct": 0.0, "t_pi_lo": float("nan"), "t_pi_hi": float("nan"),
        }
    w_fe = 1.0 / (s_u ** 2)
    mu_fe = float(np.sum(w_fe * y_u) / np.sum(w_fe))
    q_stat = float(np.sum(w_fe * ((y_u - mu_fe) ** 2)))
    df = k - 1
    c_den = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (q_stat - df) / c_den) if (df > 0 and c_den > 0) else 0.0
    i2 = max(0.0, (q_stat - df) / q_stat * 100.0) if (q_stat > 0 and df > 0) else 0.0
    w_re = 1.0 / (s_u ** 2 + tau2)
    mu_re = float(np.sum(w_re * y_u) / np.sum(w_re))
    se_dl = math.sqrt(1.0 / float(np.sum(w_re)))
    p_dl = float(2.0 * norm.sf(abs(mu_re / se_dl)))
    q_kh = float(np.sum(w_re * ((y_u - mu_re) ** 2)) / df)
    se_kh = se_dl * math.sqrt(max(1.0, q_kh))
    t_kh = float(student_t.ppf(0.975, df=df))
    p_kh = float(2.0 * student_t.sf(abs(mu_re / se_kh), df=df))
    if k >= 3:
        t_pi = float(student_t.ppf(0.975, df=k - 2))
        pi_half = t_pi * math.sqrt(tau2 + se_dl ** 2)
        pi_lo, pi_hi = mu_re - pi_half, mu_re + pi_half
    else:
        pi_lo, pi_hi = float("nan"), float("nan")
    return {
        "k": k, "n_identical_zero_se": n_ident, "all_zero_se": False,
        "pooled_est": mu_re, "dl_p": p_dl,
        "kh_ci_lo": mu_re - t_kh * se_kh, "kh_ci_hi": mu_re + t_kh * se_kh, "kh_p": p_kh,
        "I2_pct": i2, "t_pi_lo": pi_lo, "t_pi_hi": pi_hi,
    }


def run_ext_single_split(
    X_all, E_all, y_all, tr_i, ca_i, te_i,
    post_pca_zscore: bool = True,
    include_fulld: bool = True,
    include_lr_block: bool = True,
    include_k64_probe: bool = True,
    xgb_seeds=(42, 43, 44),
    tab_k0_cache: dict[str, Any] | None = None,
):
    X_tr, E_tr, y_tr = X_all[tr_i], E_all[tr_i], y_all[tr_i]
    X_ca, E_ca, y_ca = X_all[ca_i], E_all[ca_i], y_all[ca_i]
    X_te, E_te, y_te = X_all[te_i], E_all[te_i], y_all[te_i]
    n_tab, n_tr, n_ca, n_te = X_all.shape[1], len(tr_i), len(ca_i), len(te_i)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    keys = ["tab_fixed70_30", "naive_fixed64", "probe_8pc"]
    if include_lr_block:
        keys.extend(["r1c_8pc_concat", "iso_lr_k0", "naive_iso_lr64", "r3a_blockreg_lr_8cfg"])
    if include_k64_probe:
        keys.append("probe_64pc")
    if include_fulld:
        keys.append("probe_fulld")

    oof = {k: np.zeros(n_tr, dtype=np.float64) for k in keys}
    ca_p = {k: np.zeros(n_ca, dtype=np.float64) for k in keys}
    te_p = {k: np.zeros(n_te, dtype=np.float64) for k in keys}
    fold_logs = []

    has_cache = tab_k0_cache is not None and "oof" in tab_k0_cache
    if tab_k0_cache is not None and not has_cache:
        tab_k0_cache["oof"] = {}; tab_k0_cache["ca_p"] = {}; tab_k0_cache["te_p"] = {}; tab_k0_cache["c_tab_folds"] = []

    for fi, (f_tr, f_va) in enumerate(skf.split(X_tr, y_tr)):
        yf = y_tr[f_tr]
        Xf, Xv, Xc, Xt, Zf, Zv, Zc, Zt, Es_f, Es_v, Es_c, Es_t = prep_fold_single_factor(
            X_tr[f_tr], E_tr[f_tr], X_tr[f_va], E_tr[f_va], X_ca, E_ca, X_te, E_te,
            k_max=64, post_pca_zscore=post_pca_zscore,
        )
        inner_cv = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + fi).split(Xf, yf))
        probe_cv = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=100 + fi).split(Xf, yf))

        def _cat(k: int):
            if k == 0:
                return Xf, Xv, Xc, Xt
            return np.hstack([Xf, Zf[:, :k]]), np.hstack([Xv, Zv[:, :k]]), np.hstack([Xc, Zc[:, :k]]), np.hstack([Xt, Zt[:, :k]])

        # Fixed 70/30 at k=0, (8 if include_lr_block), 64
        fix_specs = [("tab_fixed70_30", 0), ("r1c_8pc_concat", 8), ("naive_fixed64", 64)] if include_lr_block else [("tab_fixed70_30", 0), ("naive_fixed64", 64)]
        for mname, kk in fix_specs:
            if kk == 0 and has_cache:
                continue
            X1, X2, X3, X4 = _cat(kk)
            px_v = np.zeros(len(f_va)); px_c = np.zeros(n_ca); px_e = np.zeros(n_te)
            for sd in xgb_seeds:
                m = r1m.make_xgb(r1m.XGB_GRID[0], sd + 10 * fi).fit(X1, yf)
                px_v += m.predict_proba(X2)[:, 1] / len(xgb_seeds)
                px_c += m.predict_proba(X3)[:, 1] / len(xgb_seeds)
                px_e += m.predict_proba(X4)[:, 1] / len(xgb_seeds)
            lr = LogisticRegression(C=0.25, solver="lbfgs", max_iter=1000).fit(X1, yf)
            oof[mname][f_va] = 0.7 * px_v + 0.3 * lr.predict_proba(X2)[:, 1]
            ca_p[mname] += (0.7 * px_c + 0.3 * lr.predict_proba(X3)[:, 1]) / 5.0
            te_p[mname] += (0.7 * px_e + 0.3 * lr.predict_proba(X4)[:, 1]) / 5.0

        # Iso LR k=0 & k=64 + Block-Reg LR
        if include_lr_block:
            if has_cache:
                c_tab = tab_k0_cache["c_tab_folds"][fi]
            else:
                best_c, best_ll = r1m.LR_GRID[0], 1e9
                for cv in r1m.LR_GRID:
                    lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, solver="lbfgs", max_iter=800).fit(Xf[itr], yf[itr]).predict_proba(Xf[iva])[:, 1])) for itr, iva in inner_cv]
                    if float(np.mean(lls)) < best_ll:
                        best_ll = float(np.mean(lls)); best_c = cv
                c_tab = best_c
                if tab_k0_cache is not None:
                    tab_k0_cache["c_tab_folds"].append(c_tab)
                m0 = LogisticRegression(C=c_tab, solver="lbfgs", max_iter=1000).fit(Xf, yf)
                oof["iso_lr_k0"][f_va] = m0.predict_proba(Xv)[:, 1]
                ca_p["iso_lr_k0"] += m0.predict_proba(Xc)[:, 1] / 5.0
                te_p["iso_lr_k0"] += m0.predict_proba(Xt)[:, 1] / 5.0

            X1_64, X2_64, X3_64, X4_64 = _cat(64)
            c_iso64, best_ll = r1m.LR_GRID[0], 1e9
            for cv in r1m.LR_GRID:
                lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, solver="lbfgs", max_iter=800).fit(X1_64[itr], yf[itr]).predict_proba(X1_64[iva])[:, 1])) for itr, iva in inner_cv]
                if float(np.mean(lls)) < best_ll:
                    best_ll = float(np.mean(lls)); c_iso64 = cv
            m64 = LogisticRegression(C=c_iso64, solver="lbfgs", max_iter=1000).fit(X1_64, yf)
            oof["naive_iso_lr64"][f_va] = m64.predict_proba(X2_64)[:, 1]
            ca_p["naive_iso_lr64"] += m64.predict_proba(X3_64)[:, 1] / 5.0
            te_p["naive_iso_lr64"] += m64.predict_proba(X4_64)[:, 1] / 5.0

            c_ecg, best_ll = r1m.C_ECG_GRID_8[0], 1e9
            for ce in r1m.C_ECG_GRID_8:
                lls = [log_loss(yf[iva], r1m.predict_block_lr(X1_64[iva], *r1m.fit_block_lr(X1_64[itr], yf[itr], n_tab, c_tab, ce))) for itr, iva in inner_cv]
                if float(np.mean(lls)) < best_ll:
                    best_ll = float(np.mean(lls)); c_ecg = ce
            wf, bf = r1m.fit_block_lr(X1_64, yf, n_tab, c_tab, c_ecg)
            oof["r3a_blockreg_lr_8cfg"][f_va] = r1m.predict_block_lr(X2_64, wf, bf)
            ca_p["r3a_blockreg_lr_8cfg"] += r1m.predict_block_lr(X3_64, wf, bf) / 5.0
            te_p["r3a_blockreg_lr_8cfg"] += r1m.predict_block_lr(X4_64, wf, bf) / 5.0
            fold_logs.append({"fold": fi, "c_tab": c_tab, "c_iso64": c_iso64, "c_ecg_block": c_ecg})

        # Unified 9-point Ridge probes (8-PC, 64-PC, Full-D)
        p_specs = [("probe_8pc", Zf[:, :8], Zv[:, :8], Zc[:, :8], Zt[:, :8])]
        if include_k64_probe:
            p_specs.append(("probe_64pc", Zf[:, :64], Zv[:, :64], Zc[:, :64], Zt[:, :64]))
        if include_fulld:
            p_specs.append(("probe_fulld", Es_f, Es_v, Es_c, Es_t))
        for pk, F1, Fv, Fc, Fe in p_specs:
            pv, pcv, ptv = fit_probe_unified(F1, yf, Fv, Fc, Fe, probe_cv)
            oof[pk][f_va] = pv; ca_p[pk] += pcv / 5.0; te_p[pk] += ptv / 5.0

    if tab_k0_cache is not None:
        if has_cache:
            for k0 in ("tab_fixed70_30", "iso_lr_k0"):
                oof[k0] = tab_k0_cache["oof"][k0].copy()
                ca_p[k0] = tab_k0_cache["ca_p"][k0].copy()
                te_p[k0] = tab_k0_cache["te_p"][k0].copy()
        else:
            for k0 in ("tab_fixed70_30", "iso_lr_k0"):
                tab_k0_cache["oof"][k0] = oof[k0].copy()
                tab_k0_cache["ca_p"][k0] = ca_p[k0].copy()
                tab_k0_cache["te_p"][k0] = te_p[k0].copy()

    cal_oof, cal_ca, cal_te = {}, {}, {}
    for k in keys:
        if k.startswith("probe_"):
            cal_oof[k], cal_ca[k], cal_te[k] = clip_prob(oof[k]), clip_prob(ca_p[k]), clip_prob(te_p[k])
        else:
            cal_oof[k], cal_ca[k], cal_te[k] = r1m.platt_cal(oof[k], y_tr, ca_p[k], te_p[k])

    prior_l = float(safe_logit(np.array([np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4)]))[0])
    z2_tr, z2_ca, z2_te = safe_logit(cal_oof["tab_fixed70_30"]), safe_logit(cal_ca["tab_fixed70_30"]), safe_logit(cal_te["tab_fixed70_30"])
    gammas = {}
    lf_list = [("r1_8pc_gated_lf", "probe_8pc")]
    if include_k64_probe:
        lf_list.append(("k64_gated_lf", "probe_64pc"))
    if include_fulld:
        lf_list.append(("fulld_gated_lf", "probe_fulld"))
    for out_k, p_k in lf_list:
        s3 = r1m.fit_stage3_stacking(
            z2_tr, safe_logit(cal_oof[p_k]) - prior_l, y_tr,
            z2_ca, safe_logit(cal_ca[p_k]) - prior_l, y_ca,
            z2_te, safe_logit(cal_te[p_k]) - prior_l,
        )
        cal_te[out_k] = s3["p_gated_te"]
        gammas[out_k] = s3["gamma_star"]
    return cal_te, {"fold_logs": fold_logs, "gammas": gammas}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("=== V14.3 PART 2: EXTERNAL E1-E5 FULL-D RIDGE GATED LF & PURE SINGLE-FACTOR POST-PCA SCALING ===")
    df_r1, enc_mats = v14m.load_clean_e14()
    df_e5 = pd.read_parquet(R2_CACHE / "route2_mover_master_with_ef1l.parquet")
    e5_ecols = [f"ef1l_emb_{k:04d}" for k in range(1024)]
    E5_all = df_e5[e5_ecols].to_numpy(dtype=np.float32)

    CONTRASTS_EXT = [
        ("FullD_GatedLF_vs_Tab0", "fulld_gated_lf", "tab_fixed70_30"),
        ("FullD_GatedLF_vs_Naive_Fixed64", "fulld_gated_lf", "naive_fixed64"),
        ("FullD_GatedLF_vs_R1_8PC_GatedLF", "fulld_gated_lf", "r1_8pc_gated_lf"),
        ("FullD_GatedLF_vs_K64_GatedLF", "fulld_gated_lf", "k64_gated_lf"),
        ("K64_GatedLF_vs_Tab0", "k64_gated_lf", "tab_fixed70_30"),
        ("R1_8PC_GatedLF_vs_Tab0", "r1_8pc_gated_lf", "tab_fixed70_30"),
        ("R1_8PC_GatedLF_vs_Naive_Fixed64", "r1_8pc_gated_lf", "naive_fixed64"),
        ("Direct_8PC_Concat_vs_64PC_Concat", "r1c_8pc_concat", "naive_fixed64"),
        ("R3a_BlockReg_LR8_vs_Naive_IsoLR64", "r3a_blockreg_lr_8cfg", "naive_iso_lr64"),
        ("R3a_BlockReg_LR8_vs_Tab_IsoLR0", "r3a_blockreg_lr_8cfg", "iso_lr_k0"),
    ]

    ext_rows, scale_logs = [], []
    # Run BOTH post_pca_zscore=True (with Full-D LF!) and post_pca_zscore=False (pure single-factor scaling isolation!)
    for pp_flag, mode_tag in [(True, "singlefactor_postpca_ON"), (False, "singlefactor_postpca_OFF")]:
        print(f"\n>>> MODE = {mode_tag} (tabular +-8 clip ON, 9-pt C grid, 4-fold probe CV in BOTH) <<<", flush=True)
        for cid in r1m.COHORT_ORDER:
            m = (df_r1["cohort_id"] == cid).to_numpy()
            sub = df_r1.loc[m].reset_index(drop=True)
            X_c = sub[r1m.TABULAR_COLS].to_numpy(dtype=np.float32)
            y_c = sub["post_t0_major_adverse_30d"].to_numpy(dtype=int)
            tr_i = np.where(sub["outer_split"] == "train")[0]
            ca_i = np.where(sub["outer_split"] == "cal")[0]
            te_i = np.where(sub["outer_split"] == "test")[0]
            k0c: dict[str, Any] = {}
            for eid in ("ef12", "code", "hubert"):
                preds_te, info = run_ext_single_split(
                    X_c, enc_mats[eid][m], y_c, tr_i, ca_i, te_i,
                    post_pca_zscore=pp_flag, include_fulld=pp_flag, tab_k0_cache=k0c,
                )
                y_te = y_c[te_i]
                for fl in info["fold_logs"]:
                    scale_logs.append({"mode": mode_tag, "encoder": eid, "cohort": cid, **fl})
                for cn, ka, kb in CONTRASTS_EXT:
                    if (not pp_flag) and ("FullD" in cn):
                        continue
                    bt = paired_boot_unrounded(y_te, preds_te[ka], preds_te[kb], n_boot=2000, seed=42)
                    ext_rows.append({
                        "mode": mode_tag, "encoder": eid, "cohort": cid,
                        "contrast": cn, "auroc_new": float(roc_auc_score(y_te, clip_prob(preds_te[ka]))),
                        "auroc_ref": float(roc_auc_score(y_te, clip_prob(preds_te[kb]))),
                        "gamma_fulld": info["gammas"].get("fulld_gated_lf", np.nan),
                        "gamma_8pc": info["gammas"].get("r1_8pc_gated_lf", np.nan),
                        **bt,
                    })
                if pp_flag:
                    print(
                        f"  [{eid:6s}|{cid[:12]}] Tab={roc_auc_score(y_te, preds_te['tab_fixed70_30']):.4f} "
                        f"| 8LF={roc_auc_score(y_te, preds_te['r1_8pc_gated_lf']):.4f} (g={info['gammas']['r1_8pc_gated_lf']}) "
                        f"| 64LF={roc_auc_score(y_te, preds_te['k64_gated_lf']):.4f} "
                        f"| FullD_LF={roc_auc_score(y_te, preds_te['fulld_gated_lf']):.4f} (g={info['gammas']['fulld_gated_lf']}) "
                        f"| Fix64={roc_auc_score(y_te, preds_te['naive_fixed64']):.4f} "
                        f"| BlkLR={roc_auc_score(y_te, preds_te['r3a_blockreg_lr_8cfg']):.4f} vs Iso64={roc_auc_score(y_te, preds_te['naive_iso_lr64']):.4f}",
                        flush=True,
                    )
        # Clean E5 UCI MOVER
        X_e5 = df_e5[v14m.MOVER_CLEAN_NOHIST_COLS].to_numpy(dtype=np.float32)
        y_e5 = df_e5["primary_outcome"].to_numpy(dtype=int)
        tr_5, ca_5, te_5 = v14m.make_split_e5(df_e5, "primary_outcome", seed=42)
        preds_5, info_5 = run_ext_single_split(
            X_e5, E5_all, y_e5, tr_5, ca_5, te_5,
            post_pca_zscore=pp_flag, include_fulld=pp_flag,
        )
        y_te5 = y_e5[te_5]
        for fl in info_5["fold_logs"]:
            scale_logs.append({"mode": mode_tag, "encoder": "ef1l", "cohort": "E5_Clean_NoUndatedHist", **fl})
        for cn, ka, kb in CONTRASTS_EXT:
            if (not pp_flag) and ("FullD" in cn):
                continue
            bt = paired_boot_unrounded(y_te5, preds_5[ka], preds_5[kb], n_boot=2000, seed=42)
            ext_rows.append({
                "mode": mode_tag, "encoder": "ef1l", "cohort": "E5_Clean_NoUndatedHist",
                "contrast": cn, "auroc_new": float(roc_auc_score(y_te5, clip_prob(preds_5[ka]))),
                "auroc_ref": float(roc_auc_score(y_te5, clip_prob(preds_5[kb]))),
                "gamma_fulld": info_5["gammas"].get("fulld_gated_lf", np.nan),
                "gamma_8pc": info_5["gammas"].get("r1_8pc_gated_lf", np.nan),
                **bt,
            })
        if pp_flag:
            print(
                f"  [ef1l  |E5_Clean_MOV] Tab={roc_auc_score(y_te5, preds_5['tab_fixed70_30']):.4f} "
                f"| 8LF={roc_auc_score(y_te5, preds_5['r1_8pc_gated_lf']):.4f} (g={info_5['gammas']['r1_8pc_gated_lf']}) "
                f"| 64LF={roc_auc_score(y_te5, preds_5['k64_gated_lf']):.4f} "
                f"| FullD_LF={roc_auc_score(y_te5, preds_5['fulld_gated_lf']):.4f} (g={info_5['gammas']['fulld_gated_lf']}) "
                f"| Fix64={roc_auc_score(y_te5, preds_5['naive_fixed64']):.4f} "
                f"| BlkLR={roc_auc_score(y_te5, preds_5['r3a_blockreg_lr_8cfg']):.4f} vs Iso64={roc_auc_score(y_te5, preds_5['naive_iso_lr64']):.4f}",
                flush=True,
            )

    df_ext = pd.DataFrame(ext_rows)
    df_scl = pd.DataFrame(scale_logs)
    df_ext.to_csv(OUT / "v14_3_ext_fulld_and_singlefactor_contrasts.csv", index=False)
    df_scl.to_csv(OUT / "v14_3_singlefactor_scaling_fold_logs.csv", index=False)

    # Part C: Unrounded-SE 5-cohort Meta-Analysis (E1-E4 ef12 + E5 ef1l) & 4-cohort Tier1 (ef12, code, hubert)
    meta_rows = []
    for mode_tag in ("singlefactor_postpca_ON", "singlefactor_postpca_OFF"):
        sub_m = df_ext[(df_ext["mode"] == mode_tag) & (df_ext["encoder"].isin(["ef12", "ef1l"]))]
        for cn in sub_m["contrast"].unique():
            g = sub_m[sub_m["contrast"] == cn]
            if len(g) != 5:
                continue
            for met_name, ce, cs in [("delta_auroc", "d_auroc", "d_auroc_se"), ("delta_logloss", "d_ll", "d_ll_se")]:
                mr = meta_dl_kh_unrounded(g[ce].tolist(), g[cs].tolist(), g["identical_preds"].tolist())
                meta_rows.append({"pool": "5Cohort_Primary_EF", "mode": mode_tag, "contrast": cn, "metric": met_name, **mr})
        # Also 4-cohort E1-E4 per encoder for Block-Reg LR single-factor scaling comparison!
        for eid in ("ef12", "code", "hubert"):
            sub_4 = df_ext[(df_ext["mode"] == mode_tag) & (df_ext["encoder"] == eid)]
            for cn in ("R3a_BlockReg_LR8_vs_Naive_IsoLR64", "FullD_GatedLF_vs_Naive_Fixed64", "FullD_GatedLF_vs_Tab0", "FullD_GatedLF_vs_R1_8PC_GatedLF"):
                g4 = sub_4[sub_4["contrast"] == cn]
                if len(g4) != 4:
                    continue
                for met_name, ce, cs in [("delta_auroc", "d_auroc", "d_auroc_se"), ("delta_logloss", "d_ll", "d_ll_se")]:
                    mr = meta_dl_kh_unrounded(g4[ce].tolist(), g4[cs].tolist(), g4["identical_preds"].tolist())
                    meta_rows.append({"pool": f"4Cohort_E14_{eid}", "mode": mode_tag, "contrast": cn, "metric": met_name, **mr})

    df_meta = pd.DataFrame(meta_rows)
    df_meta.to_csv(OUT / "v14_3_ext_fulld_and_singlefactor_meta.csv", index=False)

    print("\n=== 5-COHORT UNROUNDED-SE META SUMMARY (POST-PCA ON) ===")
    p5_on = df_meta[(df_meta["pool"] == "5Cohort_Primary_EF") & (df_meta["mode"] == "singlefactor_postpca_ON")]
    for _, r in p5_on.iterrows():
        print(f"  {r['contrast']:36s} | {r['metric']:13s} | k={int(r['k'])} (ident={int(r['n_identical_zero_se'])}) | est={r['pooled_est']:+.5f} KH=[{r['kh_ci_lo']:+.5f}, {r['kh_ci_hi']:+.5f}] KH_P={r['kh_p']:.4f} DL_P={r['dl_p']:.4f} I2={r['I2_pct']:.1f}%")

    print("\n=== SINGLE-FACTOR POST-PCA ON vs OFF (BlockReg LR vs IsoLR64, E1-E4 & 5-Cohort) ===")
    sf_br = df_meta[(df_meta["contrast"] == "R3a_BlockReg_LR8_vs_Naive_IsoLR64") & (df_meta["metric"] == "delta_auroc")]
    for _, r in sf_br.iterrows():
        print(f"  {r['pool']:20s} | {r['mode']:25s} | est={r['pooled_est']:+.5f} KH_P={r['kh_p']:.4f} DL_P={r['dl_p']:.4f}")
    for mtag, g in df_scl.groupby("mode"):
        floor_pct = 100.0 * float((g["c_ecg_block"] <= 0.000101).mean())
        lt_pct = 100.0 * float((g["c_ecg_block"] < g["c_tab"]).mean())
        print(f"  Fold logs [{mtag}]: n={len(g)}, med_C_tab={g['c_tab'].median():.4f}, med_C_ecg={g['c_ecg_block'].median():.4f}, floor_0.0001={floor_pct:.1f}%, C_ecg<C_tab={lt_pct:.1f}%")

    # Part D: 10-split stability for Full-D Gated LF across E1-E5 (50 unique ECGFounder splits, Regime A & B)
    print("\n=== PART D: 50-UNIQUE-SPLIT STABILITY FOR FULL-D RIDGE GATED LF (E1-E5, ECGFounder) ===", flush=True)
    fd_stab = []
    for reg_name, target_ev, seed_base in [("Regime_A_Natural", None, 101), ("Regime_B_LowEvent_175", 175, 201)]:
        for cid in r1m.COHORT_ORDER:
            m = (df_r1["cohort_id"] == cid).to_numpy()
            sub = df_r1.loc[m].reset_index(drop=True)
            X_c = sub[r1m.TABULAR_COLS].to_numpy(dtype=np.float32)
            E_c = enc_mats["ef12"][m]
            y_c = sub["post_t0_major_adverse_30d"].to_numpy(dtype=int)
            for si in range(10):
                sd = seed_base + si
                di, te_i = next(StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=sd).split(X_c, y_c))
                trr, car = next(StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=sd).split(X_c[di], y_c[di]))
                tr_i, ca_i = di[trr], di[car]
                if target_ev is not None:
                    tr_i = r1m.make_low_event_subsample(tr_i, y_c, target_ev, seed=sd)
                p_te, inf = run_ext_single_split(
                    X_c, E_c, y_c, tr_i, ca_i, te_i,
                    post_pca_zscore=True, include_fulld=True, include_lr_block=False, include_k64_probe=False, xgb_seeds=(42,),
                )
                yt = y_c[te_i]
                fd_stab.append({
                    "regime": reg_name, "cohort": cid, "seed": sd, "gamma_fulld": inf["gammas"]["fulld_gated_lf"],
                    "fulld_vs_fix64_dauc": float(roc_auc_score(yt, p_te["fulld_gated_lf"]) - roc_auc_score(yt, p_te["naive_fixed64"])),
                    "fulld_vs_fix64_dll": float(log_loss(yt, clip_prob(p_te["fulld_gated_lf"])) - log_loss(yt, clip_prob(p_te["naive_fixed64"]))),
                    "fulld_vs_tab0_dauc": float(roc_auc_score(yt, p_te["fulld_gated_lf"]) - roc_auc_score(yt, p_te["tab_fixed70_30"])),
                    "fulld_vs_tab0_dll": float(log_loss(yt, clip_prob(p_te["fulld_gated_lf"])) - log_loss(yt, clip_prob(p_te["tab_fixed70_30"]))),
                    "fulld_vs_8lf_dauc": float(roc_auc_score(yt, p_te["fulld_gated_lf"]) - roc_auc_score(yt, p_te["r1_8pc_gated_lf"])),
                })
        # E5 Clean MOVER 10 splits
        X_e5 = df_e5[v14m.MOVER_CLEAN_NOHIST_COLS].to_numpy(dtype=np.float32)
        y_e5 = df_e5["primary_outcome"].to_numpy(dtype=int)
        for si in range(10):
            sd = seed_base + si
            tr_5, ca_5, te_5 = v14m.make_split_e5(df_e5, "primary_outcome", seed=sd)
            if target_ev is not None:
                tr_5 = r1m.make_low_event_subsample(tr_5, y_e5, target_ev, seed=sd)
            p_te, inf = run_ext_single_split(
                X_e5, E5_all, y_e5, tr_5, ca_5, te_5,
                post_pca_zscore=True, include_fulld=True, include_lr_block=False, include_k64_probe=False, xgb_seeds=(42,),
            )
            yt = y_e5[te_5]
            fd_stab.append({
                "regime": reg_name, "cohort": "E5_Clean_NoUndatedHist", "seed": sd, "gamma_fulld": inf["gammas"]["fulld_gated_lf"],
                "fulld_vs_fix64_dauc": float(roc_auc_score(yt, p_te["fulld_gated_lf"]) - roc_auc_score(yt, p_te["naive_fixed64"])),
                "fulld_vs_fix64_dll": float(log_loss(yt, clip_prob(p_te["fulld_gated_lf"])) - log_loss(yt, clip_prob(p_te["naive_fixed64"]))),
                "fulld_vs_tab0_dauc": float(roc_auc_score(yt, p_te["fulld_gated_lf"]) - roc_auc_score(yt, p_te["tab_fixed70_30"])),
                "fulld_vs_tab0_dll": float(log_loss(yt, clip_prob(p_te["fulld_gated_lf"])) - log_loss(yt, clip_prob(p_te["tab_fixed70_30"]))),
                "fulld_vs_8lf_dauc": float(roc_auc_score(yt, p_te["fulld_gated_lf"]) - roc_auc_score(yt, p_te["r1_8pc_gated_lf"])),
            })

    df_fds = pd.DataFrame(fd_stab)
    df_fds.to_csv(OUT / "v14_3_ext_fulld_50split_stability.csv", index=False)
    for reg, g in df_fds.groupby("regime"):
        print(
            f"  [{reg}] 50 splits: FullD vs Fix64 AUROC wins={(g['fulld_vs_fix64_dauc']>0).sum()}/50 ({100*(g['fulld_vs_fix64_dauc']>0).mean():.1f}%, mean={g['fulld_vs_fix64_dauc'].mean():+.4f}) "
            f"| LL wins={(g['fulld_vs_fix64_dll']<0).sum()}/50 ({100*(g['fulld_vs_fix64_dll']<0).mean():.1f}%) "
            f"| FullD vs Tab0 mean={g['fulld_vs_tab0_dauc'].mean():+.5f} | gamma=0 in {(g['gamma_fulld']==0).sum()}/50",
            flush=True,
        )

    print(f"\nDONE Part 2 in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
