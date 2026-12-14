#!/usr/bin/env python3
"""
02_test_unified_scaling_and_clean_e5.py  (Sharded, Low-RAM, Fast Parallel Execution)

Shards:
  --shard e14_postpca : E1-E4 (ef12, code, hubert) under post_pca_zscore_clip8 (clean no-30500 smoking)
  --shard e14_rawpca  : E1-E4 (ef12, code, hubert) under raw_pca_scores (clean no-30500 smoking)
  --shard e5_both     : ALL 6 clean time-verifiable UCI MOVER E5 specs under BOTH scaling modes:
                          1) E5_Clean_NoUndatedHist (N=6,987, 445 ev) + Paired7dSCr locked-test subset
                          2) E5_Clean_NoHist_NoECGHR (N=6,987, 445 ev; pure non-ECG tabular baseline)
                          3) E5_Clean_NoHist_PreInORLabs (N=6,987, 445 ev; strictly pre-IN_OR labs!)
                          4) E5_Clean_NoHist_KnownBaseCr (N=2,472, 294 ev; verified baseline SCr < 4.0)
                          5) E5_Clean_NoHist_Paired7dSCr (N=1,907, 294 ev; verified paired 7d SCr)
                          6) E5_Clean_NoHist_SevereOutcome (N=6,987, 85 severe S2-3 AKI/death events)
  --shard e5_stab     : 10-split stability (Regime A Natural + Regime B LowEvent-175) on
                        E5_Clean_NoUndatedHist & E5_Clean_NoHist_KnownBaseCr under post_pca_zscore_clip8
  --shard merge       : Merges all shards, computes 4-cohort Holm P + DL/Modified-Knapp-Hartung/t-PI
                        across Tier 1 (E1-E4), Tier 2 (E5), Tier 3 (5-cohort), and prints full report.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(r".\Study43_External_Confirmatory_V13")
R1_CACHE = ROOT / "01_ROUTE1_MIMIC_NONCVICU" / "cache"
R2_CACHE = ROOT / "02_ROUTE2_UCI_MOVER_PROBE" / "cache"
OUT_DIR = ROOT / "04_V14_FORENSIC_REAUDIT"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "01_ROUTE1_MIMIC_NONCVICU"))
r1m = importlib.import_module("03_run_route1_blind_confirmatory")

DISC_PROBE_C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]

MOVER_CLEAN_NOHIST_COLS = [
    "age", "sex_male", "height_cm", "weight_kg", "bmi", "asa", "is_inpatient", "or_duration_min",
    "pre_creatinine", "pre_bun", "pre_hemoglobin", "pre_sodium", "pre_potassium", "pre_glucose",
    "pre_bicarb", "pre_chloride", "pre_anion_gap", "pre_calcium", "pre_bilirubin", "pre_t0_base_cr",
    "ecg_lead_time_min", "ecg_10s_hr", "hr_mean", "hr_std", "end15m_hr_mean",
    "has_art_line", "map_mean", "map_min", "map_max", "map_std", "end15m_map_mean",
    "twa_map_lt65", "min_map_lt65",
]
MOVER_CLEAN_NOHIST_NOECGHR_COLS = [
    c for c in MOVER_CLEAN_NOHIST_COLS
    if c not in ("ecg_lead_time_min", "ecg_10s_hr", "hr_mean", "hr_std", "end15m_hr_mean")
]
MOVER_CLEAN_PREINOR_COLS = [
    "age", "sex_male", "height_cm", "weight_kg", "bmi", "asa", "is_inpatient", "or_duration_min",
    "preinor_creatinine", "preinor_bun", "preinor_hemoglobin", "preinor_sodium", "preinor_potassium",
    "preinor_glucose", "preinor_bicarb", "preinor_chloride", "preinor_anion_gap", "preinor_calcium",
    "preinor_bilirubin", "preinor_base_cr",
    "ecg_lead_time_min", "ecg_10s_hr", "hr_mean", "hr_std", "end15m_hr_mean",
    "has_art_line", "map_mean", "map_min", "map_max", "map_std", "end15m_map_mean",
    "twa_map_lt65", "min_map_lt65",
]

CONTRASTS = [
    ("Direct_8PC_Concat_vs_64PC_Concat",         "r1c_8pc_concat",         "naive_fixed64"),
    ("R1_8PC_Gated_LF_vs_Naive_TunedOptBlend64", "r1_8pc_gated_lf",        "naive_tuned_optblend64"),
    ("R1_8PC_Gated_LF_vs_Naive_Fixed64",         "r1_8pc_gated_lf",        "naive_fixed64"),
    ("R2a_Adapt_Gated_LF_vs_Naive_Fixed64",      "r2a_adapt_gated_lf",     "naive_fixed64"),
    ("R2b_Adapt_Concat_vs_Naive_Fixed64",        "r2b_adapt_concat",       "naive_fixed64"),
    ("R2a_Adapt_LF_vs_R1_8PC_LF",                "r2a_adapt_gated_lf",     "r1_8pc_gated_lf"),
    ("R3a_BlockReg_LR8_vs_Naive_IsoLR64",        "r3a_blockreg_lr_8cfg",   "naive_iso_lr64"),
    ("R3a_BlockReg_LR8_vs_Tuned_LR_k0",          "r3a_blockreg_lr_8cfg",   "iso_lr_k0"),
    ("R3b_BlockWeight_XGB_vs_Naive_TunedXGB64",  "r3b_blockweight_xgb",    "naive_tuned_xgb64"),
    ("R3c_StrongDownwt_XGB_vs_Naive_TunedXGB64", "r3c_strongdownwt_xgb",   "naive_tuned_xgb64"),
    ("R1_8PC_Gated_LF_vs_Tabular_k0",            "r1_8pc_gated_lf",        "tab_fixed70_30"),
    ("R1_8PC_Gated_LF_vs_8PC_Fixed_g1",          "r1_8pc_gated_lf",        "r1b_8pc_fixed_g1"),
    ("R1_8PC_Gated_LF_vs_8PC_DirectConcat",      "r1_8pc_gated_lf",        "r1c_8pc_concat"),
]


def prep_fold_unified(
    X_fit: np.ndarray, E_fit: np.ndarray,
    X_val: np.ndarray, E_val: np.ndarray,
    X_ca: np.ndarray, E_ca: np.ndarray,
    X_te: np.ndarray, E_te: np.ndarray,
    k_max: int,
    scaling_mode: str,
):
    imp = SimpleImputer(strategy="median")
    sc_t = StandardScaler()
    Xf = sc_t.fit_transform(imp.fit_transform(X_fit)).astype(np.float32)
    Xv = sc_t.transform(imp.transform(X_val)).astype(np.float32)
    Xc = sc_t.transform(imp.transform(X_ca)).astype(np.float32)
    Xt = sc_t.transform(imp.transform(X_te)).astype(np.float32)

    sc_e = StandardScaler()
    Ef_s = sc_e.fit_transform(np.nan_to_num(E_fit, nan=0.0))
    Ev_s = sc_e.transform(np.nan_to_num(E_val, nan=0.0))
    Ec_s = sc_e.transform(np.nan_to_num(E_ca, nan=0.0))
    Et_s = sc_e.transform(np.nan_to_num(E_te, nan=0.0))

    k_eff = min(k_max, Ef_s.shape[0] - 1, Ef_s.shape[1])
    pca = PCA(n_components=k_eff, svd_solver="full")
    Zf = pca.fit_transform(Ef_s).astype(np.float32)
    Zv = pca.transform(Ev_s).astype(np.float32)
    Zc = pca.transform(Ec_s).astype(np.float32)
    Zt = pca.transform(Et_s).astype(np.float32)

    if scaling_mode == "post_pca_zscore_clip8":
        Xf = np.clip(Xf, -8.0, 8.0)
        Xv = np.clip(Xv, -8.0, 8.0)
        Xc = np.clip(Xc, -8.0, 8.0)
        Xt = np.clip(Xt, -8.0, 8.0)
        sc_z = StandardScaler()
        Zf = np.clip(sc_z.fit_transform(Zf), -8.0, 8.0).astype(np.float32)
        Zv = np.clip(sc_z.transform(Zv), -8.0, 8.0).astype(np.float32)
        Zc = np.clip(sc_z.transform(Zc), -8.0, 8.0).astype(np.float32)
        Zt = np.clip(sc_z.transform(Zt), -8.0, 8.0).astype(np.float32)
    elif scaling_mode != "raw_pca_scores":
        raise ValueError(f"Unknown scaling_mode: {scaling_mode}")

    return Xf, Xv, Xc, Xt, Zf, Zv, Zc, Zt


def fit_xgb_seeds(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, X_ca: np.ndarray, X_te: np.ndarray,
    cfg: dict[str, Any], fi: int,
    xgb_seeds: tuple[int, ...] = (42, 43, 44),
    feature_weights: np.ndarray | None = None,
):
    pv = np.zeros(len(X_va), dtype=np.float64)
    pc = np.zeros(len(X_ca), dtype=np.float64)
    pt = np.zeros(len(X_te), dtype=np.float64)
    for sd in xgb_seeds:
        m = r1m.make_xgb(cfg, sd + 10 * fi)
        if feature_weights is None:
            m.fit(X_tr, y_tr)
        else:
            m.fit(X_tr, y_tr, feature_weights=feature_weights)
        pv += m.predict_proba(X_va)[:, 1] / len(xgb_seeds)
        pc += m.predict_proba(X_ca)[:, 1] / len(xgb_seeds)
        pt += m.predict_proba(X_te)[:, 1] / len(xgb_seeds)
    return pv, pc, pt


def run_suite_unified(
    X_all: np.ndarray, E_all: np.ndarray, y_all: np.ndarray,
    tr_i: np.ndarray, ca_i: np.ndarray, te_i: np.ndarray,
    scaling_mode: str,
    full_tuning: bool = True,
    xgb_seeds: tuple[int, ...] = (42, 43, 44),
    tab_k0_cache: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    X_tr, E_tr, y_tr = X_all[tr_i], E_all[tr_i], y_all[tr_i]
    X_ca, E_ca, y_ca = X_all[ca_i], E_all[ca_i], y_all[ca_i]
    X_te, E_te = X_all[te_i], E_all[te_i]
    n_tr, n_ca, n_te = len(tr_i), len(ca_i), len(te_i)
    ev_tr = int(y_tr.sum())
    k_adapt = r1m.adaptive_k(ev_tr)
    p_tab = X_all.shape[1]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    keys = [
        "tab_fixed70_30", "naive_fixed64", "r1c_8pc_concat", "r2b_adapt_concat",
        "iso_lr_k0", "naive_iso_lr64", "r3a_blockreg_lr_8cfg",
        "probe_8pc", "probe_adapt",
    ]
    if full_tuning:
        keys += ["tuned_xgb_k0", "naive_tuned_xgb64", "r3b_blockweight_xgb", "r3c_strongdownwt_xgb"]
    else:
        keys += ["fixed_xgb_k0", "fixed_xgb64", "r3c_strongdownwt_xgb"]

    oof = {k: np.zeros(n_tr, dtype=np.float64) for k in keys}
    ca_p = {k: np.zeros(n_ca, dtype=np.float64) for k in keys}
    te_p = {k: np.zeros(n_te, dtype=np.float64) for k in keys}

    fold_c_logs = []
    probe_c_grid = DISC_PROBE_C_GRID if scaling_mode == "post_pca_zscore_clip8" else [0.01, 0.05, 0.25, 1.0]
    probe_inner_k = 4 if scaling_mode == "post_pca_zscore_clip8" else 3

    has_cache = tab_k0_cache is not None and "oof" in tab_k0_cache
    if tab_k0_cache is not None and not has_cache:
        tab_k0_cache["oof"] = {}
        tab_k0_cache["ca_p"] = {}
        tab_k0_cache["te_p"] = {}
        tab_k0_cache["c_tab_folds"] = []

    for fi, (f_tr, f_va) in enumerate(skf.split(X_tr, y_tr)):
        yf = y_tr[f_tr]
        Xf, Xv, Xc, Xt, Zf, Zv, Zc, Zt = prep_fold_unified(
            X_tr[f_tr], E_tr[f_tr], X_tr[f_va], E_tr[f_va], X_ca, E_ca, X_te, E_te,
            k_max=64, scaling_mode=scaling_mode,
        )
        inner_cv = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + fi).split(Xf, yf))
        probe_cv = list(StratifiedKFold(n_splits=probe_inner_k, shuffle=True, random_state=100 + fi).split(Xf, yf))

        def _cat(k: int):
            if k == 0:
                return Xf, Xv, Xc, Xt
            return (
                np.hstack([Xf, Zf[:, :k]]),
                np.hstack([Xv, Zv[:, :k]]),
                np.hstack([Xc, Zc[:, :k]]),
                np.hstack([Xt, Zt[:, :k]]),
            )

        # 1. Fixed 70/30 ensemble at k=0, 8, k_adapt, 64
        k_list = [("r1c_8pc_concat", 8), ("r2b_adapt_concat", k_adapt), ("naive_fixed64", 64)]
        if not has_cache:
            k_list = [("tab_fixed70_30", 0)] + k_list
        for mname, kk in k_list:
            a1, av, ac, at = _cat(kk)
            px_v, px_c, px_t = fit_xgb_seeds(a1, yf, av, ac, at, r1m.XGB_GRID[0], fi, xgb_seeds=xgb_seeds)
            lr = LogisticRegression(C=0.25, solver="lbfgs", max_iter=1000)
            lr.fit(a1, yf)
            oof[mname][f_va] = 0.7 * px_v + 0.3 * lr.predict_proba(av)[:, 1]
            ca_p[mname] += (0.7 * px_c + 0.3 * lr.predict_proba(ac)[:, 1]) / 5.0
            te_p[mname] += (0.7 * px_t + 0.3 * lr.predict_proba(at)[:, 1]) / 5.0
            if not full_tuning and kk == 0:
                oof["fixed_xgb_k0"][f_va] = px_v; ca_p["fixed_xgb_k0"] += px_c / 5.0; te_p["fixed_xgb_k0"] += px_t / 5.0
            if not full_tuning and kk == 64:
                oof["fixed_xgb64"][f_va] = px_v; ca_p["fixed_xgb64"] += px_c / 5.0; te_p["fixed_xgb64"] += px_t / 5.0

        # 2. Inner-3-fold Tuned Isotropic LR at k=0 and k=64 + BlockReg_LR_8cfg at k=64
        if has_cache:
            best_c_k0 = tab_k0_cache["c_tab_folds"][fi]
        else:
            best_c_k0, best_ll = r1m.LR_GRID[0], 1e9
            for c_val in r1m.LR_GRID:
                lls = []
                for itr, iva in inner_cv:
                    m = LogisticRegression(C=c_val, solver="lbfgs", max_iter=1000)
                    m.fit(Xf[itr], yf[itr])
                    lls.append(log_loss(yf[iva], r1m.clip_prob(m.predict_proba(Xf[iva])[:, 1])))
                if float(np.mean(lls)) < best_ll:
                    best_ll, best_c_k0 = float(np.mean(lls)), c_val
            m0 = LogisticRegression(C=best_c_k0, solver="lbfgs", max_iter=1000)
            m0.fit(Xf, yf)
            oof["iso_lr_k0"][f_va] = m0.predict_proba(Xv)[:, 1]
            ca_p["iso_lr_k0"] += m0.predict_proba(Xc)[:, 1] / 5.0
            te_p["iso_lr_k0"] += m0.predict_proba(Xt)[:, 1] / 5.0
            if tab_k0_cache is not None:
                tab_k0_cache["c_tab_folds"].append(best_c_k0)

        X1_64, Xv_64, Xc_64, Xt_64 = _cat(64)
        best_c_iso64, best_ll = r1m.LR_GRID[0], 1e9
        for c_val in r1m.LR_GRID:
            lls = []
            for itr, iva in inner_cv:
                m = LogisticRegression(C=c_val, solver="lbfgs", max_iter=1000)
                m.fit(X1_64[itr], yf[itr])
                lls.append(log_loss(yf[iva], r1m.clip_prob(m.predict_proba(X1_64[iva])[:, 1])))
            if float(np.mean(lls)) < best_ll:
                best_ll, best_c_iso64 = float(np.mean(lls)), c_val
        m64 = LogisticRegression(C=best_c_iso64, solver="lbfgs", max_iter=1000)
        m64.fit(X1_64, yf)
        oof["naive_iso_lr64"][f_va] = m64.predict_proba(Xv_64)[:, 1]
        ca_p["naive_iso_lr64"] += m64.predict_proba(Xc_64)[:, 1] / 5.0
        te_p["naive_iso_lr64"] += m64.predict_proba(Xt_64)[:, 1] / 5.0

        best_ce, best_ll = r1m.C_ECG_GRID_8[0], 1e9
        for ce in r1m.C_ECG_GRID_8:
            lls = []
            for itr, iva in inner_cv:
                w_b, b_b = r1m.fit_block_lr(X1_64[itr], yf[itr], p_tab, best_c_k0, ce)
                lls.append(log_loss(yf[iva], r1m.predict_block_lr(X1_64[iva], w_b, b_b)))
            if float(np.mean(lls)) < best_ll:
                best_ll, best_ce = float(np.mean(lls)), ce
        fold_c_logs.append({"fold": fi, "c_tab": best_c_k0, "c_iso64": best_c_iso64, "c_ecg_block": best_ce})
        w_f, b_f = r1m.fit_block_lr(X1_64, yf, p_tab, best_c_k0, best_ce)
        oof["r3a_blockreg_lr_8cfg"][f_va] = r1m.predict_block_lr(Xv_64, w_f, b_f)
        ca_p["r3a_blockreg_lr_8cfg"] += r1m.predict_block_lr(Xc_64, w_f, b_f) / 5.0
        te_p["r3a_blockreg_lr_8cfg"] += r1m.predict_block_lr(Xt_64, w_f, b_f) / 5.0

        # 3. Standalone ECG probes
        for pname, kk in [("probe_8pc", 8), ("probe_adapt", k_adapt)]:
            z1, zv, zc, zt = Zf[:, :kk], Zv[:, :kk], Zc[:, :kk], Zt[:, :kk]
            best_c, best_ll = probe_c_grid[0], 1e9
            for c_val in probe_c_grid:
                lls = []
                for itr, iva in probe_cv:
                    m = LogisticRegression(C=c_val, solver="lbfgs", max_iter=1000)
                    m.fit(z1[itr], yf[itr])
                    lls.append(log_loss(yf[iva], r1m.clip_prob(m.predict_proba(z1[iva])[:, 1])))
                if float(np.mean(lls)) < best_ll:
                    best_ll, best_c = float(np.mean(lls)), c_val
            mp = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1000)
            mp.fit(z1, yf)
            oof[pname][f_va] = mp.predict_proba(zv)[:, 1]
            ca_p[pname] += mp.predict_proba(zc)[:, 1] / 5.0
            te_p[pname] += mp.predict_proba(zt)[:, 1] / 5.0

        # 4. Tuned XGB & BlockWeight_XGB / StrongDownwt_XGB
        if full_tuning:
            if not has_cache:
                best_cfg0, best_ll = r1m.XGB_GRID[0], 1e9
                for cfg in r1m.XGB_GRID:
                    lls = []
                    for itr, iva in inner_cv:
                        m = r1m.make_xgb(cfg, 42 + fi)
                        m.fit(Xf[itr], yf[itr])
                        lls.append(log_loss(yf[iva], r1m.clip_prob(m.predict_proba(Xf[iva])[:, 1])))
                    if float(np.mean(lls)) < best_ll:
                        best_ll, best_cfg0 = float(np.mean(lls)), cfg
                px_v, px_c, px_t = fit_xgb_seeds(Xf, yf, Xv, Xc, Xt, best_cfg0, fi, xgb_seeds=xgb_seeds)
                oof["tuned_xgb_k0"][f_va] = px_v
                ca_p["tuned_xgb_k0"] += px_c / 5.0
                te_p["tuned_xgb_k0"] += px_t / 5.0

            best_cfg_64, best_ll = r1m.XGB_GRID[0], 1e9
            for cfg in r1m.XGB_GRID:
                lls = []
                for itr, iva in inner_cv:
                    m = r1m.make_xgb(cfg, 42 + fi)
                    m.fit(X1_64[itr], yf[itr])
                    lls.append(log_loss(yf[iva], r1m.clip_prob(m.predict_proba(X1_64[iva])[:, 1])))
                if float(np.mean(lls)) < best_ll:
                    best_ll, best_cfg_64 = float(np.mean(lls)), cfg
            px_v, px_c, px_t = fit_xgb_seeds(X1_64, yf, Xv_64, Xc_64, Xt_64, best_cfg_64, fi, xgb_seeds=xgb_seeds)
            oof["naive_tuned_xgb64"][f_va] = px_v
            ca_p["naive_tuned_xgb64"] += px_c / 5.0
            te_p["naive_tuned_xgb64"] += px_t / 5.0

            best_we, best_ll = 1.0, 1e9
            for we in r1m.W_ECG_GRID:
                fw = np.concatenate([np.ones(p_tab), np.full(X1_64.shape[1] - p_tab, we)])
                lls = []
                for itr, iva in inner_cv:
                    m = r1m.make_xgb(best_cfg_64, 42 + fi)
                    m.fit(X1_64[itr], yf[itr], feature_weights=fw)
                    lls.append(log_loss(yf[iva], r1m.clip_prob(m.predict_proba(X1_64[iva])[:, 1])))
                if float(np.mean(lls)) < best_ll:
                    best_ll, best_we = float(np.mean(lls)), we
            for mname, we_use in [("r3b_blockweight_xgb", best_we), ("r3c_strongdownwt_xgb", 0.01)]:
                fw = np.concatenate([np.ones(p_tab), np.full(X1_64.shape[1] - p_tab, we_use)])
                px_v, px_c, px_t = fit_xgb_seeds(X1_64, yf, Xv_64, Xc_64, Xt_64, best_cfg_64, fi, xgb_seeds=xgb_seeds, feature_weights=fw)
                oof[mname][f_va] = px_v
                ca_p[mname] += px_c / 5.0
                te_p[mname] += px_t / 5.0
        else:
            fw = np.concatenate([np.ones(p_tab), np.full(X1_64.shape[1] - p_tab, 0.01)])
            px_v, px_c, px_t = fit_xgb_seeds(X1_64, yf, Xv_64, Xc_64, Xt_64, r1m.XGB_GRID[0], fi, xgb_seeds=xgb_seeds, feature_weights=fw)
            oof["r3c_strongdownwt_xgb"][f_va] = px_v
            ca_p["r3c_strongdownwt_xgb"] += px_c / 5.0
            te_p["r3c_strongdownwt_xgb"] += px_t / 5.0

    # Save or restore k=0 cache across encoders on the same cohort!
    k0_keys = ["tab_fixed70_30", "iso_lr_k0"] + (["tuned_xgb_k0"] if full_tuning else ["fixed_xgb_k0"])
    if tab_k0_cache is not None:
        if has_cache:
            for kk in k0_keys:
                oof[kk], ca_p[kk], te_p[kk] = tab_k0_cache["oof"][kk], tab_k0_cache["ca_p"][kk], tab_k0_cache["te_p"][kk]
        else:
            for kk in k0_keys:
                tab_k0_cache["oof"][kk], tab_k0_cache["ca_p"][kk], tab_k0_cache["te_p"][kk] = oof[kk].copy(), ca_p[kk].copy(), te_p[kk].copy()

    cal_oof, cal_ca, cal_te = {}, {}, {}
    for k in keys:
        if k.startswith("probe_"):
            cal_oof[k], cal_ca[k], cal_te[k] = r1m.clip_prob(oof[k]), r1m.clip_prob(ca_p[k]), r1m.clip_prob(te_p[k])
        else:
            cal_oof[k], cal_ca[k], cal_te[k] = r1m.platt_cal(oof[k], y_tr, ca_p[k], te_p[k])

    if full_tuning:
        for bname, xk, lk in [("tuned_optblend_k0", "tuned_xgb_k0", "iso_lr_k0"), ("naive_tuned_optblend64", "naive_tuned_xgb64", "naive_iso_lr64")]:
            best_w, best_ll = 0.7, 1e9
            for w in r1m.BLEND_W_GRID:
                po = w * oof[xk] + (1.0 - w) * oof[lk]
                ll = log_loss(y_tr, r1m.clip_prob(po))
                if ll < best_ll:
                    best_ll, best_w = ll, w
            po = best_w * oof[xk] + (1.0 - best_w) * oof[lk]
            pc = best_w * ca_p[xk] + (1.0 - best_w) * ca_p[lk]
            pe = best_w * te_p[xk] + (1.0 - best_w) * te_p[lk]
            cal_oof[bname], cal_ca[bname], cal_te[bname] = r1m.platt_cal(po, y_tr, pc, pe)

    prior_logit = float(r1m.safe_logit(np.array([np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4)]))[0])
    z2_tr = r1m.safe_logit(cal_oof["tab_fixed70_30"])
    z2_ca = r1m.safe_logit(cal_ca["tab_fixed70_30"])
    z2_te = r1m.safe_logit(cal_te["tab_fixed70_30"])

    s3_8 = r1m.fit_stage3_stacking(
        z2_tr, r1m.safe_logit(cal_oof["probe_8pc"]) - prior_logit, y_tr,
        z2_ca, r1m.safe_logit(cal_ca["probe_8pc"]) - prior_logit, y_ca,
        z2_te, r1m.safe_logit(cal_te["probe_8pc"]) - prior_logit,
    )
    cal_te["r1_8pc_gated_lf"] = s3_8["p_gated_te"]
    cal_te["r1b_8pc_fixed_g1"] = s3_8["p_fixed_g1_te"]

    s3_ad = r1m.fit_stage3_stacking(
        z2_tr, r1m.safe_logit(cal_oof["probe_adapt"]) - prior_logit, y_tr,
        z2_ca, r1m.safe_logit(cal_ca["probe_adapt"]) - prior_logit, y_ca,
        z2_te, r1m.safe_logit(cal_te["probe_adapt"]) - prior_logit,
    )
    cal_te["r2a_adapt_gated_lf"] = s3_ad["p_gated_te"]

    return cal_te, {
        "events_train": ev_tr,
        "k_adapt": k_adapt,
        "r1_gamma_star": s3_8["gamma_star"],
        "r2_gamma_star": s3_ad["gamma_star"],
        "fold_c_logs": fold_c_logs,
    }


def make_contrast_row(
    scaling_mode: str, encoder: str, cohort: str, subset_tag: str,
    cname: str, knew: str, kref: str,
    y_te: np.ndarray, preds_te: dict[str, np.ndarray], info: dict[str, Any],
) -> dict[str, Any]:
    p_new, p_ref = preds_te[knew], preds_te[kref]
    rb = r1m.paired_bootstrap_delta(y_te, p_new, p_ref, n_boot=2000, seed=42)
    return {
        "scaling_mode": scaling_mode, "encoder": encoder, "cohort": cohort, "subset_tag": subset_tag,
        "contrast": cname, "n_test": int(len(y_te)), "events_train": int(info["events_train"]),
        "events_test": int(y_te.sum()), "k_adapt": int(info["k_adapt"]),
        "auroc_new": round(float(roc_auc_score(y_te, p_new)), 5),
        "auroc_ref": round(float(roc_auc_score(y_te, p_ref)), 5),
        "d_auroc": rb["delta_auroc"]["est"], "d_auroc_se": rb["delta_auroc"]["se"],
        "d_auroc_lo": rb["delta_auroc"]["ci_lo"], "d_auroc_hi": rb["delta_auroc"]["ci_hi"],
        "d_auroc_p_raw": rb["delta_auroc"]["p_raw"],
        "ll_new": round(float(log_loss(y_te, r1m.clip_prob(p_new))), 5),
        "ll_ref": round(float(log_loss(y_te, r1m.clip_prob(p_ref))), 5),
        "d_ll": rb["delta_logloss"]["est"], "d_ll_se": rb["delta_logloss"]["se"],
        "d_ll_lo": rb["delta_logloss"]["ci_lo"], "d_ll_hi": rb["delta_logloss"]["ci_hi"],
        "d_ll_p_raw": rb["delta_logloss"]["p_raw"],
        "r1_gamma_star": info["r1_gamma_star"], "r2_gamma_star": info["r2_gamma_star"],
    }


def load_clean_e14() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    df_r1 = pd.read_parquet(R1_CACHE / "route1_noncvicu_master.parquet")
    diag_p = Path(r"E:\01_Clinical_ICU_Perioperative\03_MIMIC_IV_v3.1\hosp\diagnoses_icd.csv.gz")
    adm_p = diag_p.parent / "admissions.csv.gz"
    r1_sids = set(df_r1["subject_id"].unique())
    diag = pd.read_csv(
        diag_p, usecols=["subject_id", "hadm_id", "icd_code", "icd_version"],
        dtype={"subject_id": "int64", "hadm_id": "int64", "icd_code": "string", "icd_version": "int8"},
    )
    diag = diag[diag["subject_id"].isin(r1_sids)].copy()
    diag["clean_code"] = diag["icd_code"].fillna("").str.upper().str.replace(".", "", regex=False)
    adm = pd.read_csv(adm_p, usecols=["subject_id", "hadm_id", "admittime"], parse_dates=["admittime"])
    adm = adm[adm["subject_id"].isin(r1_sids)].copy()
    diag = diag.merge(adm.rename(columns={"admittime": "dx_admit"}), on=["subject_id", "hadm_id"], how="left")
    prior = diag.merge(
        df_r1[["subject_id", "hadm_id", "admittime"]].rename(columns={"hadm_id": "index_hadm", "admittime": "index_admit"}),
        on="subject_id", how="inner",
    )
    prior = prior[prior["dx_admit"] < prior["index_admit"]].copy()
    m_clean = ((prior["icd_version"] == 9) & prior["clean_code"].str.startswith(("3051", "V1582"))) | (
        (prior["icd_version"] == 10) & prior["clean_code"].str.startswith(("F17", "Z720"))
    )
    clean_hadms = set(prior.loc[m_clean, "index_hadm"].unique())
    old_n = int(df_r1["smoking"].sum())
    df_r1["smoking"] = df_r1["hadm_id"].isin(clean_hadms).astype(int)
    print(f"[E1-E4 clean smoking] {old_n} -> {int(df_r1['smoking'].sum())} (removed {old_n - int(df_r1['smoking'].sum())} 30500-only)", flush=True)
    del diag, adm, prior; gc.collect()

    enc_files = {
        "ef12":   (R1_CACHE / "route1_ecgfounder_12lead_emb.parquet", "ef12_emb_"),
        "code":   (R1_CACHE / "route1_code_resnet_emb.parquet",       "code_emb_"),
        "hubert": (R1_CACHE / "route1_hubert_ecg_small_emb.parquet",  "hubert_emb_"),
    }
    enc_mats = {}
    for eid, (ep, pref) in enc_files.items():
        edf = pd.read_parquet(ep)
        ecols = [c for c in edf.columns if c.startswith(pref)]
        merged = df_r1[["subject_id"]].merge(edf[["subject_id"] + ecols], on="subject_id", how="left")
        enc_mats[eid] = merged[ecols].to_numpy(dtype=np.float32)
    return df_r1, enc_mats


def run_e14_shard(smode: str) -> None:
    t0 = time.time()
    df_r1, enc_mats = load_clean_e14()
    rows, clogs = [], []
    for cid in r1m.COHORT_ORDER:
        mask = (df_r1["cohort_id"] == cid).to_numpy()
        sub = df_r1.loc[mask].reset_index(drop=True)
        X_c = sub[r1m.TABULAR_COLS].to_numpy(dtype=np.float32)
        y_c = sub["post_t0_major_adverse_30d"].to_numpy(dtype=int)
        tr_i = np.where(sub["outer_split"] == "train")[0]
        ca_i = np.where(sub["outer_split"] == "cal")[0]
        te_i = np.where(sub["outer_split"] == "test")[0]
        k0_cache: dict[str, Any] = {}
        for eid in ("ef12", "code", "hubert"):
            E_c = enc_mats[eid][mask]
            preds_te, info = run_suite_unified(X_c, E_c, y_c, tr_i, ca_i, te_i, scaling_mode=smode, full_tuning=True, tab_k0_cache=k0_cache)
            y_te = y_c[te_i]
            for fl in info["fold_c_logs"]:
                clogs.append({"scaling_mode": smode, "encoder": eid, "cohort": cid, **fl})
            for cname, knew, kref in CONTRASTS:
                rows.append(make_contrast_row(smode, eid, cid, "Full_LockedTest", cname, knew, kref, y_te, preds_te, info))
            print(
                f"  [{smode[:8]}|{eid:6s}|{cid[:12]}] Tab={roc_auc_score(y_te, preds_te['tab_fixed70_30']):.4f} "
                f"| Fix64={roc_auc_score(y_te, preds_te['naive_fixed64']):.4f} | 8C={roc_auc_score(y_te, preds_te['r1c_8pc_concat']):.4f} "
                f"| R1={roc_auc_score(y_te, preds_te['r1_8pc_gated_lf']):.4f} | TunOpt64={roc_auc_score(y_te, preds_te['naive_tuned_optblend64']):.4f} "
                f"| IsoLR64={roc_auc_score(y_te, preds_te['naive_iso_lr64']):.4f} -> BlkLR8={roc_auc_score(y_te, preds_te['r3a_blockreg_lr_8cfg']):.4f} "
                f"| TunXGB64={roc_auc_score(y_te, preds_te['naive_tuned_xgb64']):.4f} -> BlkXGB={roc_auc_score(y_te, preds_te['r3b_blockweight_xgb']):.4f}",
                flush=True,
            )
    tag = "postpca" if smode == "post_pca_zscore_clip8" else "rawpca"
    pd.DataFrame(rows).to_csv(OUT_DIR / f"shard_e14_{tag}_contrasts.csv", index=False)
    pd.DataFrame(clogs).to_csv(OUT_DIR / f"shard_e14_{tag}_clogs.csv", index=False)
    print(f"[DONE e14_{tag} in {time.time()-t0:.1f}s]", flush=True)


def make_split_e5(sub_df: pd.DataFrame, y_col: str, seed: int = 42):
    strat = sub_df["asa"].fillna(3).astype(int).astype(str) + "_" + sub_df[y_col].astype(str)
    if (strat.value_counts() < 5).any():
        strat = sub_df[y_col].astype(str)
    dev_i, te_i = next(StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed).split(np.zeros(len(sub_df)), strat))
    tr_r, ca_r = next(StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(np.zeros(len(dev_i)), strat.iloc[dev_i]))
    return dev_i[tr_r], dev_i[ca_r], te_i


def run_e5_both_shard() -> None:
    t0 = time.time()
    df_e5 = pd.read_parquet(R2_CACHE / "route2_mover_master_with_ef1l.parquet")
    preinor = pd.read_parquet(OUT_DIR / "e5_pre_inor_labs.parquet")
    df_e5 = df_e5.merge(preinor, on="MRN", how="left")
    e5_ecols = [f"ef1l_emb_{k:04d}" for k in range(1024)]
    E5_all = df_e5[e5_ecols].to_numpy(dtype=np.float32)

    e5_specs = [
        ("E5_Clean_NoUndatedHist",        np.ones(len(df_e5), dtype=bool),                   MOVER_CLEAN_NOHIST_COLS,         "primary_outcome"),
        ("E5_Clean_NoHist_NoECGHR",       np.ones(len(df_e5), dtype=bool),                   MOVER_CLEAN_NOHIST_NOECGHR_COLS, "primary_outcome"),
        ("E5_Clean_NoHist_PreInORLabs",   np.ones(len(df_e5), dtype=bool),                   MOVER_CLEAN_PREINOR_COLS,        "primary_outcome"),
        ("E5_Clean_NoHist_KnownBaseCr",   df_e5["pre_t0_base_cr"].notna().to_numpy(),        MOVER_CLEAN_NOHIST_COLS,         "primary_outcome"),
        ("E5_Clean_NoHist_Paired7dSCr",   df_e5["has_paired_cr_7d"].astype(bool).to_numpy(), MOVER_CLEAN_NOHIST_COLS,         "primary_outcome"),
        ("E5_Clean_NoHist_SevereOutcome", np.ones(len(df_e5), dtype=bool),                   MOVER_CLEAN_NOHIST_COLS,         "severe_outcome"),
    ]
    rows, clogs = [], []
    for smode in ("post_pca_zscore_clip8", "raw_pca_scores"):
        print(f"\n>>> E5 CLEAN VARIANTS UNDER SCALING = {smode} <<<", flush=True)
        for sp_name, mask_s, cols_s, ycol in e5_specs:
            sub = df_e5.loc[mask_s].reset_index(drop=True)
            X_s = sub[cols_s].to_numpy(dtype=np.float32)
            E_s = E5_all[mask_s]
            y_s = sub[ycol].to_numpy(dtype=int)
            tr_i, ca_i, te_i = make_split_e5(sub, ycol, seed=42)
            preds_te, info = run_suite_unified(X_s, E_s, y_s, tr_i, ca_i, te_i, scaling_mode=smode, full_tuning=True)
            y_te = y_s[te_i]
            for fl in info["fold_c_logs"]:
                clogs.append({"scaling_mode": smode, "encoder": "ef1l", "cohort": sp_name, **fl})
            for cname, knew, kref in CONTRASTS:
                rows.append(make_contrast_row(smode, "ef1l", sp_name, "Full_LockedTest", cname, knew, kref, y_te, preds_te, info))
            if sp_name == "E5_Clean_NoUndatedHist":
                for sub_tag, sub_m in [
                    ("Paired7dSCr_TestSubset", sub["has_paired_cr_7d"].to_numpy()[te_i] == 1),
                    ("KnownBaseCr_TestSubset", sub["pre_t0_base_cr"].notna().to_numpy()[te_i]),
                ]:
                    pp = {k: v[sub_m] for k, v in preds_te.items()}
                    for cname, knew, kref in CONTRASTS:
                        rows.append(make_contrast_row(smode, "ef1l", sp_name, sub_tag, cname, knew, kref, y_te[sub_m], pp, info))
            print(
                f"  [{smode[:8]}|{sp_name:29s}] N={len(sub):4d} (ev_te={int(y_te.sum()):2d}) "
                f"| Tab={roc_auc_score(y_te, preds_te['tab_fixed70_30']):.4f} | Fix64={roc_auc_score(y_te, preds_te['naive_fixed64']):.4f} "
                f"| 8C={roc_auc_score(y_te, preds_te['r1c_8pc_concat']):.4f} | R1={roc_auc_score(y_te, preds_te['r1_8pc_gated_lf']):.4f} "
                f"| TunOpt64={roc_auc_score(y_te, preds_te['naive_tuned_optblend64']):.4f} "
                f"| IsoLR64={roc_auc_score(y_te, preds_te['naive_iso_lr64']):.4f} -> BlkLR8={roc_auc_score(y_te, preds_te['r3a_blockreg_lr_8cfg']):.4f} "
                f"| TunXGB64={roc_auc_score(y_te, preds_te['naive_tuned_xgb64']):.4f} -> BlkXGB={roc_auc_score(y_te, preds_te['r3b_blockweight_xgb']):.4f}",
                flush=True,
            )
    pd.DataFrame(rows).to_csv(OUT_DIR / "shard_e5_both_contrasts.csv", index=False)
    pd.DataFrame(clogs).to_csv(OUT_DIR / "shard_e5_both_clogs.csv", index=False)
    print(f"[DONE e5_both in {time.time()-t0:.1f}s]", flush=True)


def run_e5_stab_shard() -> None:
    t0 = time.time()
    df_e5 = pd.read_parquet(R2_CACHE / "route2_mover_master_with_ef1l.parquet")
    e5_ecols = [f"ef1l_emb_{k:04d}" for k in range(1024)]
    E5_all = df_e5[e5_ecols].to_numpy(dtype=np.float32)

    stab_rows = []
    for sp_name, mask_s in [
        ("E5_Clean_NoUndatedHist", np.ones(len(df_e5), dtype=bool)),
        ("E5_Clean_NoHist_KnownBaseCr", df_e5["pre_t0_base_cr"].notna().to_numpy()),
    ]:
        sub = df_e5.loc[mask_s].reset_index(drop=True)
        X_s = sub[MOVER_CLEAN_NOHIST_COLS].to_numpy(dtype=np.float32)
        E_s = E5_all[mask_s]
        y_s = sub["primary_outcome"].to_numpy(dtype=int)
        regimes = [("Regime_A_Natural", None, 101)]
        if int(y_s.sum() * 0.6) > 175:
            regimes.append(("Regime_B_LowEvent_175", 175, 201))
        for reg_name, target_ev, seed_base in regimes:
            metrics: dict[str, list[float]] = {
                "Direct_8C_vs_Fix64_dAUC": [], "Direct_8C_vs_Fix64_dLL": [],
                "R1_8LF_vs_Fix64_dAUC": [], "R1_8LF_vs_Fix64_dLL": [],
                "R1_8LF_vs_Tab0_dAUC": [], "R1_8LF_vs_Tab0_dLL": [],
                "R2a_AdLF_vs_Fix64_dAUC": [], "R2a_AdLF_vs_Fix64_dLL": [],
                "R3a_BlkLR8_vs_IsoLR64_dAUC": [], "R3a_BlkLR8_vs_IsoLR64_dLL": [],
                "R3c_DownwtXGB_vs_FixXGB64_dAUC": [], "R3c_DownwtXGB_vs_FixXGB64_dLL": [],
            }
            for si in range(10):
                sd = seed_base + si
                tr_i, ca_i, te_i = make_split_e5(sub, "primary_outcome", seed=sd)
                if target_ev is not None:
                    tr_i = r1m.make_low_event_subsample(tr_i, y_s, target_ev, seed=sd)
                p_te, _ = run_suite_unified(X_s, E_s, y_s, tr_i, ca_i, te_i, scaling_mode="post_pca_zscore_clip8", full_tuning=False, xgb_seeds=(42,))
                yt = y_s[te_i]
                def _da(a, b): return float(roc_auc_score(yt, p_te[a]) - roc_auc_score(yt, p_te[b]))
                def _dl(a, b): return float(log_loss(yt, r1m.clip_prob(p_te[a])) - log_loss(yt, r1m.clip_prob(p_te[b])))
                metrics["Direct_8C_vs_Fix64_dAUC"].append(_da("r1c_8pc_concat", "naive_fixed64"))
                metrics["Direct_8C_vs_Fix64_dLL"].append(_dl("r1c_8pc_concat", "naive_fixed64"))
                metrics["R1_8LF_vs_Fix64_dAUC"].append(_da("r1_8pc_gated_lf", "naive_fixed64"))
                metrics["R1_8LF_vs_Fix64_dLL"].append(_dl("r1_8pc_gated_lf", "naive_fixed64"))
                metrics["R1_8LF_vs_Tab0_dAUC"].append(_da("r1_8pc_gated_lf", "tab_fixed70_30"))
                metrics["R1_8LF_vs_Tab0_dLL"].append(_dl("r1_8pc_gated_lf", "tab_fixed70_30"))
                metrics["R2a_AdLF_vs_Fix64_dAUC"].append(_da("r2a_adapt_gated_lf", "naive_fixed64"))
                metrics["R2a_AdLF_vs_Fix64_dLL"].append(_dl("r2a_adapt_gated_lf", "naive_fixed64"))
                metrics["R3a_BlkLR8_vs_IsoLR64_dAUC"].append(_da("r3a_blockreg_lr_8cfg", "naive_iso_lr64"))
                metrics["R3a_BlkLR8_vs_IsoLR64_dLL"].append(_dl("r3a_blockreg_lr_8cfg", "naive_iso_lr64"))
                metrics["R3c_DownwtXGB_vs_FixXGB64_dAUC"].append(_da("r3c_strongdownwt_xgb", "fixed_xgb64"))
                metrics["R3c_DownwtXGB_vs_FixXGB64_dLL"].append(_dl("r3c_strongdownwt_xgb", "fixed_xgb64"))
            for mk, vals in metrics.items():
                arr = np.asarray(vals, dtype=float)
                is_ll = mk.endswith("_dLL")
                wins = int(np.sum(arr < 0.0)) if is_ll else int(np.sum(arr > 0.0))
                stab_rows.append({
                    "cohort": sp_name, "regime": reg_name, "contrast_metric": mk,
                    "n_splits": len(arr), "wins": wins, "win_rate_pct": round(100.0 * wins / len(arr), 1),
                    "mean": round(float(np.mean(arr)), 5), "median": round(float(np.median(arr)), 5),
                    "min": round(float(np.min(arr)), 5), "max": round(float(np.max(arr)), 5),
                })
            print(f"  [E5 10-split | {sp_name} | {reg_name}] done", flush=True)
    df_st = pd.DataFrame(stab_rows)
    df_st.to_csv(OUT_DIR / "v14_clean_e5_10split_stability_postpca.csv", index=False)
    print(df_st.to_string(index=False), flush=True)
    print(f"[DONE e5_stab in {time.time()-t0:.1f}s]", flush=True)


def dl_and_kh_meta(ests: list[float], ses: list[float], names: list[str]) -> dict[str, Any]:
    y = np.asarray(ests, dtype=float)
    s = np.maximum(np.asarray(ses, dtype=float), 1e-8)
    k = len(y)
    w_fe = 1.0 / (s ** 2)
    mu_fe = float(np.sum(w_fe * y) / np.sum(w_fe))
    q_stat = float(np.sum(w_fe * ((y - mu_fe) ** 2)))
    df = k - 1
    c_denom = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (q_stat - df) / c_denom) if (df > 0 and c_denom > 0) else 0.0
    i2 = max(0.0, (q_stat - df) / q_stat * 100.0) if (q_stat > 0 and df > 0) else 0.0
    w_re = 1.0 / (s ** 2 + tau2)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_dl = float(math.sqrt(1.0 / np.sum(w_re)))
    p_dl = float(2.0 * norm.sf(abs(mu_re / se_dl))) if se_dl > 0 else 1.0
    q_kh = float(np.sum(w_re * ((y - mu_re) ** 2)) / df) if df > 0 else 1.0
    q_star = max(1.0, q_kh)
    se_kh = se_dl * math.sqrt(q_star)
    t_crit_kh = float(student_t.ppf(0.975, df=df))
    kh_lo, kh_hi = mu_re - t_crit_kh * se_kh, mu_re + t_crit_kh * se_kh
    p_kh = float(2.0 * student_t.sf(abs(mu_re / se_kh), df=df)) if se_kh > 0 else 1.0
    if k >= 3:
        t_pi = float(student_t.ppf(0.975, df=k - 2))
        pi_half = t_pi * math.sqrt(tau2 + se_dl ** 2)
        pi_lo, pi_hi = mu_re - pi_half, mu_re + pi_half
    else:
        pi_lo, pi_hi = kh_lo, kh_hi
    return {
        "k_cohorts": k, "pooled_est": round(mu_re, 5), "se_dl": round(se_dl, 5),
        "dl_ci_lo": round(mu_re - 1.959964 * se_dl, 5), "dl_ci_hi": round(mu_re + 1.959964 * se_dl, 5),
        "dl_p": round(p_dl, 6), "kh_q_star": round(q_star, 4), "se_kh": round(se_kh, 5),
        "kh_ci_lo": round(kh_lo, 5), "kh_ci_hi": round(kh_hi, 5), "kh_p": round(p_kh, 6),
        "I2_pct": round(i2, 1), "tau2": round(tau2, 7),
        "t_pi_lo": round(pi_lo, 5), "t_pi_hi": round(pi_hi, 5),
        "weights_pct": json.dumps({nm: round(float(100.0 * wr / np.sum(w_re)), 1) for nm, wr in zip(names, w_re)}),
    }


def run_merge() -> None:
    df_all = pd.concat([
        pd.read_csv(OUT_DIR / "shard_e14_postpca_contrasts.csv"),
        pd.read_csv(OUT_DIR / "shard_e14_rawpca_contrasts.csv"),
        pd.read_csv(OUT_DIR / "shard_e5_both_contrasts.csv"),
    ], ignore_index=True)
    df_c = pd.concat([
        pd.read_csv(OUT_DIR / "shard_e14_postpca_clogs.csv"),
        pd.read_csv(OUT_DIR / "shard_e14_rawpca_clogs.csv"),
        pd.read_csv(OUT_DIR / "shard_e5_both_clogs.csv"),
    ], ignore_index=True)

    df_all["d_auroc_p_holm4"] = np.nan
    df_all["d_ll_p_holm4"] = np.nan
    for smode in ("post_pca_zscore_clip8", "raw_pca_scores"):
        for eid in ("ef12", "code", "hubert"):
            for cname, _, _ in CONTRASTS:
                idx = df_all[
                    (df_all["scaling_mode"] == smode) & (df_all["encoder"] == eid)
                    & (df_all["cohort"].isin(r1m.COHORT_ORDER)) & (df_all["contrast"] == cname)
                ].index
                if len(idx) == 4:
                    df_all.loc[idx, "d_auroc_p_holm4"] = r1m.holm_adjust(df_all.loc[idx, "d_auroc_p_raw"].tolist())
                    df_all.loc[idx, "d_ll_p_holm4"] = r1m.holm_adjust(df_all.loc[idx, "d_ll_p_raw"].tolist())

    df_all.to_csv(OUT_DIR / "v14_unified_scaling_and_clean_e5_contrasts.csv", index=False)
    df_c.to_csv(OUT_DIR / "v14_blockreg_c_logs_by_scaling.csv", index=False)

    meta_rows = []
    for smode in ("post_pca_zscore_clip8", "raw_pca_scores"):
        for eid in ("ef12", "code", "hubert"):
            sub_e = df_all[
                (df_all["scaling_mode"] == smode) & (df_all["encoder"] == eid)
                & (df_all["cohort"].isin(r1m.COHORT_ORDER)) & (df_all["subset_tag"] == "Full_LockedTest")
            ]
            for cname, _, _ in CONTRASTS:
                sc = sub_e[sub_e["contrast"] == cname].set_index("cohort").loc[r1m.COHORT_ORDER].reset_index()
                nh_auc = int((sc["d_auroc_p_holm4"] < 0.05).sum())
                nh_ll = int((sc["d_ll_p_holm4"] < 0.05).sum())
                for met, ce, cs, nh in [("delta_auroc", "d_auroc", "d_auroc_se", nh_auc), ("delta_logloss", "d_ll", "d_ll_se", nh_ll)]:
                    m4 = dl_and_kh_meta(sc[ce].tolist(), sc[cs].tolist(), r1m.COHORT_ORDER)
                    meta_rows.append({"tier": "Tier1_E1_E4_4Cohort", "scaling_mode": smode, "encoder_or_e5": eid, "contrast": cname, "metric": met, "n_cohorts_holm_lt05": nh, **m4})

        for e5_var in ("E5_Clean_NoUndatedHist", "E5_Clean_NoHist_NoECGHR", "E5_Clean_NoHist_PreInORLabs", "E5_Clean_NoHist_KnownBaseCr"):
            sub_4 = df_all[(df_all["scaling_mode"] == smode) & (df_all["encoder"] == "ef12") & (df_all["cohort"].isin(r1m.COHORT_ORDER)) & (df_all["subset_tag"] == "Full_LockedTest")]
            sub_5 = df_all[(df_all["scaling_mode"] == smode) & (df_all["cohort"] == e5_var) & (df_all["subset_tag"] == "Full_LockedTest")]
            comb = pd.concat([sub_4, sub_5], ignore_index=True)
            names5 = r1m.COHORT_ORDER + [e5_var]
            for cname, _, _ in CONTRASTS:
                sc = comb[comb["contrast"] == cname].set_index("cohort").loc[names5].reset_index()
                for met, ce, cs in [("delta_auroc", "d_auroc", "d_auroc_se"), ("delta_logloss", "d_ll", "d_ll_se")]:
                    m5 = dl_and_kh_meta(sc[ce].tolist(), sc[cs].tolist(), names5)
                    meta_rows.append({"tier": "Tier3_5Cohort_Exploratory", "scaling_mode": smode, "encoder_or_e5": f"ef12+{e5_var}", "contrast": cname, "metric": met, "n_cohorts_holm_lt05": np.nan, **m5})

    df_meta = pd.DataFrame(meta_rows)
    df_meta.to_csv(OUT_DIR / "v14_unified_knapp_hartung_meta.csv", index=False)

    key_ctrs = [
        "Direct_8PC_Concat_vs_64PC_Concat",
        "R1_8PC_Gated_LF_vs_Naive_TunedOptBlend64",
        "R1_8PC_Gated_LF_vs_Naive_Fixed64",
        "R2a_Adapt_Gated_LF_vs_Naive_Fixed64",
        "R3a_BlockReg_LR8_vs_Naive_IsoLR64",
        "R3b_BlockWeight_XGB_vs_Naive_TunedXGB64",
        "R3c_StrongDownwt_XGB_vs_Naive_TunedXGB64",
        "R1_8PC_Gated_LF_vs_Tabular_k0",
    ]
    for e5_tag in ("ef12+E5_Clean_NoUndatedHist", "ef12+E5_Clean_NoHist_PreInORLabs", "ef12+E5_Clean_NoHist_KnownBaseCr"):
        print(f"\n=== TIER 3 (5-COHORT {e5_tag}) [AUROC] ===")
        for smode in ("post_pca_zscore_clip8", "raw_pca_scores"):
            print(f"  Scaling = {smode}:")
            sub = df_meta[(df_meta["tier"] == "Tier3_5Cohort_Exploratory") & (df_meta["scaling_mode"] == smode) & (df_meta["encoder_or_e5"] == e5_tag) & (df_meta["metric"] == "delta_auroc")]
            for c in key_ctrs:
                r = sub[sub["contrast"] == c].iloc[0]
                print(f"    {c:42s} | est={r['pooled_est']:+.5f} | DL_P={r['dl_p']:.5f} | KH_CI=[{r['kh_ci_lo']:+.5f},{r['kh_ci_hi']:+.5f}] KH_P={r['kh_p']:.5f} | tPI=[{r['t_pi_lo']:+.5f},{r['t_pi_hi']:+.5f}] | I2={r['I2_pct']:.1f}%")

    print("\n=== TIER 1 (E1-E4 4-COHORT) UNDER BOTH SCALING MODES [AUROC] ===")
    for smode in ("post_pca_zscore_clip8", "raw_pca_scores"):
        for eid in ("ef12", "code", "hubert"):
            print(f"  [{smode[:8]} | {eid}]:")
            sub = df_meta[(df_meta["tier"] == "Tier1_E1_E4_4Cohort") & (df_meta["scaling_mode"] == smode) & (df_meta["encoder_or_e5"] == eid) & (df_meta["metric"] == "delta_auroc")]
            for c in key_ctrs[:6]:
                r = sub[sub["contrast"] == c].iloc[0]
                print(f"    {c:42s} | est={r['pooled_est']:+.5f} | DL_P={r['dl_p']:.5f} | KH_P={r['kh_p']:.5f} | Holm<0.05={int(r['n_cohorts_holm_lt05'])}/4 | I2={r['I2_pct']:.1f}%")

    print("\n=== TIER 2 (CLEAN E5 UCI MOVER STANDALONE) UNDER UNIFIED POST-PCA Z-SCORE [AUROC] ===")
    for sp_name in ("E5_Clean_NoUndatedHist", "E5_Clean_NoHist_NoECGHR", "E5_Clean_NoHist_PreInORLabs", "E5_Clean_NoHist_KnownBaseCr", "E5_Clean_NoHist_Paired7dSCr", "E5_Clean_NoHist_SevereOutcome"):
        sub = df_all[(df_all["scaling_mode"] == "post_pca_zscore_clip8") & (df_all["cohort"] == sp_name) & (df_all["subset_tag"] == "Full_LockedTest")]
        print(f"  [{sp_name}] (n_te={int(sub.iloc[0]['n_test'])}, ev_te={int(sub.iloc[0]['events_test'])}):")
        for c in key_ctrs[:6] + ["R1_8PC_Gated_LF_vs_Tabular_k0"]:
            r = sub[sub["contrast"] == c].iloc[0]
            print(f"    {c:42s} | {r['auroc_new']:.4f} vs {r['auroc_ref']:.4f} | dAUC={r['d_auroc']:+.4f} [{r['d_auroc_lo']:+.4f},{r['d_auroc_hi']:+.4f}] P={r['d_auroc_p_raw']:.4f} | dLL={r['d_ll']:+.4f}")

    print("\n=== BLOCKREG_LR PER-FOLD C_TAB vs C_ISO64 vs C_ECG_BLOCK SUMMARY ===")
    for smode in ("post_pca_zscore_clip8", "raw_pca_scores"):
        sc = df_c[df_c["scaling_mode"] == smode]
        print(
            f"  {smode:22s}: med C_tab={sc['c_tab'].median():.4f} | med C_iso64={sc['c_iso64'].median():.4f} "
            f"| med C_ecg_blk={sc['c_ecg_block'].median():.4f} | C_ecg<C_tab={100*(sc['c_ecg_block']<sc['c_tab']).mean():.1f}% "
            f"| C_ecg==1e-4={100*(sc['c_ecg_block']<=0.00011).mean():.1f}%"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True, choices=["e14_postpca", "e14_rawpca", "e5_both", "e5_stab", "merge"])
    args = ap.parse_args()
    if args.shard == "e14_postpca":
        run_e14_shard("post_pca_zscore_clip8")
    elif args.shard == "e14_rawpca":
        run_e14_shard("raw_pca_scores")
    elif args.shard == "e5_both":
        run_e5_both_shard()
    elif args.shard == "e5_stab":
        run_e5_stab_shard()
    elif args.shard == "merge":
        run_merge()


if __name__ == "__main__":
    main()
