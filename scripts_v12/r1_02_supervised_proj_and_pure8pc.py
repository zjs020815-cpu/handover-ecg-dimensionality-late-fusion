#!/usr/bin/env python3
"""
r1_02_supervised_proj_and_pure8pc.py
Route 1 Module 1B:
  1. Strictly nested Supervised Projection (PLS-2, PLS-4, PLS-8) + Full 1,024-dim Regularized
     Probes (Ridge Logistic, ElasticNet Logistic) evaluated BOTH as:
       (a) Late fusion over Stage 2 logit (ungated & calibration-gated), and
       (b) Joint refitted concatenation with Stage 2 tabular features.
  2. Additional Modern Learner Families across k in {0, 8, 64, 256}:
       - LightGBM (fixed & equal-budget per-k tuned)
       - Regularized 1-hidden-layer MLP (early-stopped, L2 alpha tuned)
  3. MIMIC-IV Strict Pure 8-PC Homogenized Sensitivity (dropping embedding_l2_norm &
     ecg_lead_i_fallback so both cohorts use 100% identical 8-PC-only probe inputs),
     evaluated on BOTH whole-cohort locked test AND out-of-training normotensive Firth aOR.

Runs single-threaded, one cohort per invocation (--cohort mimic|vitaldb), low RAM (<400 MB RSS).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

STUDY43 = Path(os.environ.get("STUDY43_WORKSPACE_ROOT") or Path(__file__).resolve().parent.parent.parent.parent)
V10_SCRIPTS = STUDY43 / "Study43_V10_CMPB_Submission_20261206" / "06_CODE_AND_WINDOWS_SCRIPTS" / "scripts_v10"
V10_PREDS = STUDY43 / "Study43_V10_CMPB_Submission_20261206" / "05_LOCKED_TABLES_AND_RESULTS" / "v10_predictions_local"
OUT = STUDY43 / "route1_v11_experiments_20261209"
OUT_PREDS = OUT / "preds"
# OUT_PREDS created on demand when executed as __main__

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(V10_SCRIPTS))
from r1_01_equal_budget_dim_tuning import (  # noqa: E402
    calc_metrics,
    clip_prob,
    load_cohort,
    paired_boot_contrasts,
    platt_calibrate,
    prep_tabular,
    safe_logit,
)
from v12_stats_helpers import build_joint_design, fit_firth_logit  # noqa: E402

SEEDS = (42, 43, 44)
LGB_GRID = [
    {"name": "lgb_default",  "max_depth": 3, "num_leaves": 7,  "min_child_samples": 20, "reg_lambda": 3.0,  "colsample_bytree": 0.80, "learning_rate": 0.035, "n_estimators": 260},
    {"name": "lgb_d2_c50",   "max_depth": 2, "num_leaves": 4,  "min_child_samples": 30, "reg_lambda": 10.0, "colsample_bytree": 0.50, "learning_rate": 0.035, "n_estimators": 260},
    {"name": "lgb_d2_c30",   "max_depth": 2, "num_leaves": 4,  "min_child_samples": 40, "reg_lambda": 25.0, "colsample_bytree": 0.30, "learning_rate": 0.035, "n_estimators": 260},
    {"name": "lgb_d3_c40",   "max_depth": 3, "num_leaves": 7,  "min_child_samples": 30, "reg_lambda": 10.0, "colsample_bytree": 0.40, "learning_rate": 0.035, "n_estimators": 260},
    {"name": "lgb_d3_c25",   "max_depth": 3, "num_leaves": 7,  "min_child_samples": 40, "reg_lambda": 25.0, "colsample_bytree": 0.25, "learning_rate": 0.035, "n_estimators": 260},
    {"name": "lgb_d4_c50",   "max_depth": 4, "num_leaves": 12, "min_child_samples": 30, "reg_lambda": 10.0, "colsample_bytree": 0.50, "learning_rate": 0.030, "n_estimators": 260},
    {"name": "lgb_d2_c80",   "max_depth": 2, "num_leaves": 4,  "min_child_samples": 20, "reg_lambda": 5.0,  "colsample_bytree": 0.80, "learning_rate": 0.035, "n_estimators": 220},
    {"name": "lgb_d3_l50",   "max_depth": 3, "num_leaves": 7,  "min_child_samples": 50, "reg_lambda": 50.0, "colsample_bytree": 0.20, "learning_rate": 0.030, "n_estimators": 220},
]
MLP_ALPHAS = [0.01, 0.1, 1.0, 5.0]


def make_lgb(cfg: dict[str, Any], seed: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=cfg["n_estimators"],
        max_depth=cfg["max_depth"],
        num_leaves=cfg["num_leaves"],
        min_child_samples=cfg["min_child_samples"],
        learning_rate=cfg["learning_rate"],
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=cfg["colsample_bytree"],
        reg_lambda=cfg["reg_lambda"],
        reg_alpha=0.5,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )


def fit_offset_late_fusion(
    p_s2_tr: np.ndarray, s_tr: np.ndarray, y_tr: np.ndarray,
    p_s2_ca: np.ndarray, s_ca: np.ndarray, y_ca: np.ndarray,
    p_s2_te: np.ndarray, s_te: np.ndarray,
) -> dict[str, Any]:
    """
    Fits both:
      (1) Fixed-offset late fusion: logit(p) = logit(p_Stage2) + a + b_wave * s  (b_wave >= 0, L2 0.02*b^2)
      (2) Non-negative recalibrated late fusion (V10.4 formula): a + b1*logit(p_Stage2) + gamma*b_wave*s
          returning BOTH ungated (gamma=1.0) and cal-gated predictions.
    """
    lp_tr, lp_ca, lp_te = safe_logit(p_s2_tr), safe_logit(p_s2_ca), safe_logit(p_s2_te)

    # (1) Fixed offset (b1 == 1.0 locked!)
    def _nll_off(theta):
        b0, bw = theta
        pr = expit(np.clip(b0 + lp_tr + bw * s_tr, -30.0, 30.0))
        return float(-np.mean(y_tr * np.log(np.clip(pr, 1e-12, 1.0)) + (1.0 - y_tr) * np.log(np.clip(1.0 - pr, 1e-12, 1.0))) + 0.02 * (bw ** 2))

    r_off = minimize(_nll_off, x0=np.array([0.0, 0.1]), bounds=[(None, None), (0.0, 3.0)], method="L-BFGS-B")
    b0_o, bw_o = float(r_off.x[0]), float(r_off.x[1])
    p_off_te = clip_prob(expit(b0_o + lp_te + bw_o * s_te))

    # (2) V10.4 stacking (ungated & cal-gated)
    def _nll_st(theta):
        b0, bc, bw = theta
        pr = expit(np.clip(b0 + bc * lp_tr + bw * s_tr, -30.0, 30.0))
        return float(-np.mean(y_tr * np.log(np.clip(pr, 1e-12, 1.0)) + (1.0 - y_tr) * np.log(np.clip(1.0 - pr, 1e-12, 1.0))) + 0.02 * (bw ** 2))

    r_st = minimize(_nll_st, x0=np.array([0.0, 1.0, 0.1]), bounds=[(None, None), (0.2, 3.0), (0.0, 3.0)], method="L-BFGS-B")
    b0_s, bc_s, bw_s = float(r_st.x[0]), float(r_st.x[1]), float(r_st.x[2])
    p_ug_te = clip_prob(expit(b0_s + bc_s * lp_te + bw_s * s_te)) if bw_s > 1e-12 else p_s2_te.copy()

    best_ll = float(log_loss(y_ca, clip_prob(p_s2_ca)))
    best_g = 0.0
    p_cg_te = p_s2_te.copy()
    if bw_s > 1e-12:
        for g in (0.15, 0.30, 0.50, 0.75, 1.0, 1.25):
            pr_ca = clip_prob(expit(b0_s + bc_s * lp_ca + g * bw_s * s_ca))
            ll_ca = float(log_loss(y_ca, pr_ca))
            if ll_ca < best_ll - 1e-7:
                best_ll = ll_ca
                best_g = g
                p_cg_te = clip_prob(expit(b0_s + bc_s * lp_te + g * bw_s * s_te))
    return {
        "p_offset_te": p_off_te,
        "p_ungated_te": p_ug_te,
        "p_gated_te": p_cg_te,
        "offset_bw": round(bw_o, 5),
        "stack_bw": round(bw_s, 5),
        "stack_gamma": best_g,
    }


def fit_nested_pls_probe(E_tr, y_tr, g_tr, E_ca, E_te, outer_splits, n_comp: int):
    """Strictly nested PLSRegression inside BOTH outer 5-fold and inner 4-fold CV (zero target leakage!)."""
    Cs = np.logspace(-3.5, 0.0, 8)
    oof_s = np.zeros(len(y_tr), dtype=np.float64)
    ca_s_l, te_s_l = [], []
    prior_logit = float(safe_logit(np.array([np.mean(y_tr)]))[0])

    for tr_i, va_i in outer_splits:
        in_splits = list(GroupKFold(n_splits=4).split(E_tr[tr_i], y_tr[tr_i], g_tr[tr_i]))
        # Precompute inner PLS projections once per inner fold
        inner_proj = []
        for itr, iva in in_splits:
            sc_in = StandardScaler().fit(E_tr[tr_i][itr])
            pls_in = PLSRegression(n_components=n_comp, scale=False).fit(sc_in.transform(E_tr[tr_i][itr]), y_tr[tr_i][itr].astype(float))
            Z_itr = pls_in.transform(sc_in.transform(E_tr[tr_i][itr]))
            Z_iva = pls_in.transform(sc_in.transform(E_tr[tr_i][iva]))
            sc_z = StandardScaler().fit(Z_itr)
            inner_proj.append((sc_z.transform(Z_itr), y_tr[tr_i][itr], sc_z.transform(Z_iva), y_tr[tr_i][iva]))

        best_c, best_ll = float(Cs[0]), float("inf")
        for c_val in Cs:
            lls = []
            for ztr, yitr, zva, yiva in inner_proj:
                m = LogisticRegression(C=float(c_val), max_iter=1000).fit(ztr, yitr)
                lls.append(log_loss(yiva, clip_prob(m.predict_proba(zva)[:, 1])))
            m_ll = float(np.mean(lls))
            if m_ll < best_ll:
                best_ll = m_ll
                best_c = float(c_val)

        sc_f = StandardScaler().fit(E_tr[tr_i])
        pls_f = PLSRegression(n_components=n_comp, scale=False).fit(sc_f.transform(E_tr[tr_i]), y_tr[tr_i].astype(float))
        Z_tr = pls_f.transform(sc_f.transform(E_tr[tr_i]))
        sc_zf = StandardScaler().fit(Z_tr)
        Z_tr_s = sc_zf.transform(Z_tr)
        Z_va_s = sc_zf.transform(pls_f.transform(sc_f.transform(E_tr[va_i])))
        Z_ca_s = sc_zf.transform(pls_f.transform(sc_f.transform(E_ca)))
        Z_te_s = sc_zf.transform(pls_f.transform(sc_f.transform(E_te)))

        clf = LogisticRegression(C=best_c, max_iter=1000).fit(Z_tr_s, y_tr[tr_i])
        oof_s[va_i] = safe_logit(clf.predict_proba(Z_va_s)[:, 1]) - prior_logit
        ca_s_l.append(safe_logit(clf.predict_proba(Z_ca_s)[:, 1]) - prior_logit)
        te_s_l.append(safe_logit(clf.predict_proba(Z_te_s)[:, 1]) - prior_logit)

    return oof_s, np.mean(ca_s_l, axis=0), np.mean(te_s_l, axis=0)


def fit_nested_full1024_probe(E_tr, y_tr, g_tr, E_ca, E_te, outer_splits, penalty: str = "l2", l1_ratio: float | None = None):
    """Full 1,024-dim regularized logistic probe (zero PCA truncation!) with strictly nested inner CV."""
    Cs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1] if penalty == "l2" else [1e-3, 3e-3, 1e-2, 3e-2, 0.1]
    oof_s = np.zeros(len(y_tr), dtype=np.float64)
    ca_s_l, te_s_l = [], []
    prior_logit = float(safe_logit(np.array([np.mean(y_tr)]))[0])
    chosen_cs = []

    for tr_i, va_i in outer_splits:
        in_splits = list(GroupKFold(n_splits=3).split(E_tr[tr_i], y_tr[tr_i], g_tr[tr_i]))
        sc_f = StandardScaler().fit(E_tr[tr_i])
        Ef_tr = np.clip(sc_f.transform(E_tr[tr_i]), -8.0, 8.0).astype(np.float32)

        best_c, best_ll = float(Cs[0]), float("inf")
        for c_val in Cs:
            lls = []
            for itr, iva in in_splits:
                sc_in = StandardScaler().fit(E_tr[tr_i][itr])
                X_itr = np.clip(sc_in.transform(E_tr[tr_i][itr]), -8.0, 8.0).astype(np.float32)
                X_iva = np.clip(sc_in.transform(E_tr[tr_i][iva]), -8.0, 8.0).astype(np.float32)
                if penalty == "l2":
                    m = LogisticRegression(C=float(c_val), solver="lbfgs", max_iter=500).fit(X_itr, y_tr[tr_i][itr])
                else:
                    m = LogisticRegression(C=float(c_val), penalty="elasticnet", l1_ratio=l1_ratio, solver="saga", max_iter=400, tol=1e-3, random_state=42).fit(X_itr, y_tr[tr_i][itr])
                lls.append(log_loss(y_tr[tr_i][iva], clip_prob(m.predict_proba(X_iva)[:, 1])))
            m_ll = float(np.mean(lls))
            if m_ll < best_ll:
                best_ll = m_ll
                best_c = float(c_val)
        chosen_cs.append(best_c)

        Ef_va = np.clip(sc_f.transform(E_tr[va_i]), -8.0, 8.0).astype(np.float32)
        Ef_ca = np.clip(sc_f.transform(E_ca), -8.0, 8.0).astype(np.float32)
        Ef_te = np.clip(sc_f.transform(E_te), -8.0, 8.0).astype(np.float32)
        if penalty == "l2":
            clf = LogisticRegression(C=best_c, solver="lbfgs", max_iter=600).fit(Ef_tr, y_tr[tr_i])
        else:
            clf = LogisticRegression(C=best_c, penalty="elasticnet", l1_ratio=l1_ratio, solver="saga", max_iter=500, tol=1e-3, random_state=42).fit(Ef_tr, y_tr[tr_i])
        oof_s[va_i] = safe_logit(clf.predict_proba(Ef_va)[:, 1]) - prior_logit
        ca_s_l.append(safe_logit(clf.predict_proba(Ef_ca)[:, 1]) - prior_logit)
        te_s_l.append(safe_logit(clf.predict_proba(Ef_te)[:, 1]) - prior_logit)

    return oof_s, np.mean(ca_s_l, axis=0), np.mean(te_s_l, axis=0), chosen_cs


def fit_pure8pc_probe(E_tr, y_tr, g_tr, E_ca, E_te, outer_splits):
    """Exact V10.4 Pure 8-PC probe (zero L2 norm, zero fallback flag, zero HRV/drift)."""
    Cs = np.logspace(-3.5, -0.5, 10)
    oof_s = np.zeros(len(y_tr), dtype=np.float64)
    ca_s_l, te_s_l = [], []
    prior_logit = float(safe_logit(np.array([np.mean(y_tr)]))[0])

    for tr_i, va_i in outer_splits:
        sc = StandardScaler().fit(E_tr[tr_i])
        pca = PCA(n_components=8, random_state=42, svd_solver="full").fit(sc.transform(E_tr[tr_i]))
        Z_tr = pca.transform(sc.transform(E_tr[tr_i]))
        Z_va = pca.transform(sc.transform(E_tr[va_i]))
        Z_ca = pca.transform(sc.transform(E_ca))
        Z_te = pca.transform(sc.transform(E_te))

        in_splits = list(GroupKFold(n_splits=4).split(Z_tr, y_tr[tr_i], g_tr[tr_i]))
        best_c, best_ll = float(Cs[0]), float("inf")
        for c_val in Cs:
            lls = []
            for itr, iva in in_splits:
                m = LogisticRegression(C=float(c_val), max_iter=1000).fit(Z_tr[itr], y_tr[tr_i][itr])
                lls.append(log_loss(y_tr[tr_i][iva], clip_prob(m.predict_proba(Z_tr[iva])[:, 1])))
            if float(np.mean(lls)) < best_ll:
                best_ll = float(np.mean(lls))
                best_c = float(c_val)
        clf = LogisticRegression(C=best_c, max_iter=1000).fit(Z_tr, y_tr[tr_i])
        oof_s[va_i] = safe_logit(clf.predict_proba(Z_va)[:, 1]) - prior_logit
        ca_s_l.append(safe_logit(clf.predict_proba(Z_ca)[:, 1]) - prior_logit)
        te_s_l.append(safe_logit(clf.predict_proba(Z_te)[:, 1]) - prior_logit)

    return oof_s, np.mean(ca_s_l, axis=0), np.mean(te_s_l, axis=0)


def run_cohort(cohort: str) -> None:
    t0 = time.time()
    print(f"\n================ MODULE 1B: {cohort.upper()} ================")
    df, E_mat, valid_ecg, num_cols, cat_cols, pid_col, id_col, y_col = load_cohort(cohort)
    # Load locked V10.4 Stage 2 / Stage 3 predictions for exact reference!
    v10_p_path = V10_PREDS / ("mimic_v10_primary_predictions.parquet" if cohort == "mimic" else "vitaldb_v10_pure8pc_primary_predictions.parquet")
    df_v10p = pd.read_parquet(v10_p_path, columns=[id_col, "outer_split", "p_M1", "p_M2", "p_M3", "p_M_8pc_ungated", "s_waveform"])
    df = df.merge(df_v10p[[id_col, "p_M1", "p_M2", "p_M3", "p_M_8pc_ungated", "s_waveform"]], on=id_col, how="left", validate="one_to_one")

    tr_m = (df["outer_split"] == "train").to_numpy()
    ca_m = (df["outer_split"] == "cal").to_numpy()
    te_m = (df["outer_split"] == "test").to_numpy()

    df_tr = df.loc[tr_m].reset_index(drop=True)
    df_ca = df.loc[ca_m].reset_index(drop=True)
    df_te = df.loc[te_m].reset_index(drop=True)
    y_tr = df_tr[y_col].to_numpy(dtype=int)
    y_ca = df_ca[y_col].to_numpy(dtype=int)
    y_te = df_te[y_col].to_numpy(dtype=int)
    g_tr = df_tr[pid_col].astype(str).to_numpy()

    E_tr, E_ca, E_te = E_mat[tr_m], E_mat[ca_m], E_mat[te_m]
    p_s2_tr = df_tr["p_M2"].to_numpy(dtype=float)
    p_s2_ca = df_ca["p_M2"].to_numpy(dtype=float)
    p_s2_te = df_te["p_M2"].to_numpy(dtype=float)
    del E_mat
    gc.collect()

    outer_splits = list(GroupKFold(n_splits=5).split(df_tr, y_tr, g_tr))
    test_preds: dict[str, np.ndarray] = {
        "Stage2_V10_Ref": p_s2_te,
        "Stage3_V10_Ref": df_te["p_M3"].to_numpy(dtype=float),
        "Ungated8PC_V10_Ref": df_te["p_M_8pc_ungated"].to_numpy(dtype=float),
    }
    rows: list[dict[str, Any]] = []
    meta_details: dict[str, Any] = {}

    def _record(group: str, name: str, p_te: np.ndarray, extra: dict[str, Any] | None = None):
        test_preds[name] = p_te
        m = calc_metrics(y_te, p_te)
        r = {
            "cohort": cohort, "group": group, "model": name,
            "test_auroc": round(m["auroc"], 5), "test_auprc": round(m["auprc"], 5),
            "test_logloss": round(m["log_loss"], 5), "test_brier": round(m["brier"], 5),
            "test_citl": round(m["citl"], 4), "test_cal_slope": round(m["cal_slope"], 4),
        }
        if extra:
            r.update(extra)
        rows.append(r)
        print(f"  [{group:14s}] {name:30s} | AUROC={m['auroc']:.4f} | LogLoss={m['log_loss']:.4f} | Slope={m['cal_slope']:.2f}")

    _record("Ref", "Stage2_V10_Ref", p_s2_te)
    _record("Ref", "Stage3_V10_Ref", test_preds["Stage3_V10_Ref"])
    _record("Ref", "Ungated8PC_V10_Ref", test_preds["Ungated8PC_V10_Ref"])

    # 1. Supervised PLS-2, PLS-4, PLS-8 late fusion (fixed offset, ungated, cal-gated)
    for nc in (2, 4, 8):
        s_tr, s_ca, s_te = fit_nested_pls_probe(E_tr, y_tr, g_tr, E_ca, E_te, outer_splits, n_comp=nc)
        lf = fit_offset_late_fusion(p_s2_tr, s_tr, y_tr, p_s2_ca, s_ca, y_ca, p_s2_te, s_te)
        _record("Supervised_PLS", f"PLS{nc}_Offset_LateFusion", lf["p_offset_te"], {"probe_only_auroc": round(float(roc_auc_score(y_te, s_te)), 4), "bw": lf["offset_bw"]})
        _record("Supervised_PLS", f"PLS{nc}_Ungated_LateFusion", lf["p_ungated_te"], {"probe_only_auroc": round(float(roc_auc_score(y_te, s_te)), 4), "bw": lf["stack_bw"]})
        _record("Supervised_PLS", f"PLS{nc}_CalGated_LateFusion", lf["p_gated_te"], {"probe_only_auroc": round(float(roc_auc_score(y_te, s_te)), 4), "gamma": lf["stack_gamma"]})

    # 2. Full 1,024-dim Regularized Probes (Ridge L2 & ElasticNet l1_ratio=0.3) -> Late Fusion
    s_r_tr, s_r_ca, s_r_te, cs_r = fit_nested_full1024_probe(E_tr, y_tr, g_tr, E_ca, E_te, outer_splits, penalty="l2")
    lf_r = fit_offset_late_fusion(p_s2_tr, s_r_tr, y_tr, p_s2_ca, s_r_ca, y_ca, p_s2_te, s_r_te)
    _record("Full1024_Reg", "Full1024_Ridge_Offset", lf_r["p_offset_te"], {"probe_only_auroc": round(float(roc_auc_score(y_te, s_r_te)), 4), "bw": lf_r["offset_bw"]})
    _record("Full1024_Reg", "Full1024_Ridge_Ungated", lf_r["p_ungated_te"], {"probe_only_auroc": round(float(roc_auc_score(y_te, s_r_te)), 4), "bw": lf_r["stack_bw"]})
    _record("Full1024_Reg", "Full1024_Ridge_CalGated", lf_r["p_gated_te"], {"probe_only_auroc": round(float(roc_auc_score(y_te, s_r_te)), 4), "gamma": lf_r["stack_gamma"]})
    meta_details["full1024_ridge_C"] = cs_r

    s_e_tr, s_e_ca, s_e_te, cs_e = fit_nested_full1024_probe(E_tr, y_tr, g_tr, E_ca, E_te, outer_splits, penalty="elasticnet", l1_ratio=0.3)
    lf_e = fit_offset_late_fusion(p_s2_tr, s_e_tr, y_tr, p_s2_ca, s_e_ca, y_ca, p_s2_te, s_e_te)
    _record("Full1024_Reg", "Full1024_ENet_Offset", lf_e["p_offset_te"], {"probe_only_auroc": round(float(roc_auc_score(y_te, s_e_te)), 4), "bw": lf_e["offset_bw"]})
    _record("Full1024_Reg", "Full1024_ENet_Ungated", lf_e["p_ungated_te"], {"probe_only_auroc": round(float(roc_auc_score(y_te, s_e_te)), 4), "bw": lf_e["stack_bw"]})
    meta_details["full1024_enet_C"] = cs_e

    # 3. Joint Tabular + Full-1024 Ridge Logistic (direct end-to-end regularized concatenation, zero PCA!)
    oof_jr = np.zeros(len(y_tr)); ca_jr_l, te_jr_l = [], []
    oof_jr0 = np.zeros(len(y_tr)); ca_jr0_l, te_jr0_l = [], []
    Cs_j = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.25]
    fold_tab_pca = []
    for tr_i, va_i in outer_splits:
        Xt_tr, Xt_va, Xt_ca, Xt_te = prep_tabular(df_tr.iloc[tr_i], df_tr.iloc[va_i], df_ca, df_te, num_cols, cat_cols)
        sc_e = StandardScaler().fit(E_tr[tr_i])
        Ee_tr = np.clip(sc_e.transform(E_tr[tr_i]), -8.0, 8.0).astype(np.float32)
        Ee_va = np.clip(sc_e.transform(E_tr[va_i]), -8.0, 8.0).astype(np.float32)
        Ee_ca = np.clip(sc_e.transform(E_ca), -8.0, 8.0).astype(np.float32)
        Ee_te = np.clip(sc_e.transform(E_te), -8.0, 8.0).astype(np.float32)

        in_splits = list(GroupKFold(n_splits=3).split(Xt_tr, y_tr[tr_i], g_tr[tr_i]))
        # Joint Ridge on Tabular + 1024
        X_j_tr = np.hstack([np.clip(Xt_tr, -8.0, 8.0), Ee_tr])
        X_j_va = np.hstack([np.clip(Xt_va, -8.0, 8.0), Ee_va])
        X_j_ca = np.hstack([np.clip(Xt_ca, -8.0, 8.0), Ee_ca])
        X_j_te = np.hstack([np.clip(Xt_te, -8.0, 8.0), Ee_te])
        bc_j, bll_j = 1e-3, float("inf")
        for cv in Cs_j:
            lls = [log_loss(y_tr[tr_i][iva], clip_prob(LogisticRegression(C=cv, max_iter=500).fit(X_j_tr[itr], y_tr[tr_i][itr]).predict_proba(X_j_tr[iva])[:, 1])) for itr, iva in in_splits]
            if float(np.mean(lls)) < bll_j:
                bll_j, bc_j = float(np.mean(lls)), cv
        mj = LogisticRegression(C=bc_j, max_iter=600).fit(X_j_tr, y_tr[tr_i])
        oof_jr[va_i] = mj.predict_proba(X_j_va)[:, 1]
        ca_jr_l.append(mj.predict_proba(X_j_ca)[:, 1])
        te_jr_l.append(mj.predict_proba(X_j_te)[:, 1])

        # Also precompute PCA-256 for LightGBM & MLP matrix
        pca = PCA(n_components=256, random_state=42, svd_solver="full").fit(Ee_tr)
        sc_z = StandardScaler().fit(pca.transform(Ee_tr))
        fold_tab_pca.append({
            "tr_i": tr_i, "va_i": va_i, "in_splits": in_splits,
            "Xt_tr": Xt_tr, "Xt_va": Xt_va, "Xt_ca": Xt_ca, "Xt_te": Xt_te,
            "Z_tr": np.clip(sc_z.transform(pca.transform(Ee_tr)), -8.0, 8.0).astype(np.float32),
            "Z_va": np.clip(sc_z.transform(pca.transform(Ee_va)), -8.0, 8.0).astype(np.float32),
            "Z_ca": np.clip(sc_z.transform(pca.transform(Ee_ca)), -8.0, 8.0).astype(np.float32),
            "Z_te": np.clip(sc_z.transform(pca.transform(Ee_te)), -8.0, 8.0).astype(np.float32),
        })

    _, _, p_jr_te = platt_calibrate(oof_jr, y_tr, np.mean(ca_jr_l, axis=0), np.mean(te_jr_l, axis=0))
    _record("Full1024_Reg", "Joint_TabPlus1024_RidgeLR", p_jr_te)

    # 4. Additional Modern Learner Families: LightGBM (Fixed & Equal-Budget Tuned) + MLP across k in {0, 8, 64, 256}
    for k in (0, 8, 64, 256):
        oof_fl, ca_fl_l, te_fl_l = np.zeros(len(y_tr)), [], []
        oof_tl, ca_tl_l, te_tl_l = np.zeros(len(y_tr)), [], []
        oof_ml, ca_ml_l, te_ml_l = np.zeros(len(y_tr)), [], []
        for fc in fold_tab_pca:
            tr_i, va_i = fc["tr_i"], fc["va_i"]
            yf = y_tr[tr_i]
            X_tr = fc["Xt_tr"] if k == 0 else np.hstack([fc["Xt_tr"], fc["Z_tr"][:, :k]])
            X_va = fc["Xt_va"] if k == 0 else np.hstack([fc["Xt_va"], fc["Z_va"][:, :k]])
            X_ca = fc["Xt_ca"] if k == 0 else np.hstack([fc["Xt_ca"], fc["Z_ca"][:, :k]])
            X_te = fc["Xt_te"] if k == 0 else np.hstack([fc["Xt_te"], fc["Z_te"][:, :k]])

            # Fixed LightGBM (3 seeds)
            pv, pc, pt = [], [], []
            for s in SEEDS:
                m = make_lgb(LGB_GRID[0], s).fit(X_tr, yf)
                pv.append(m.predict_proba(X_va)[:, 1]); pc.append(m.predict_proba(X_ca)[:, 1]); pt.append(m.predict_proba(X_te)[:, 1])
            oof_fl[va_i] = np.mean(pv, axis=0); ca_fl_l.append(np.mean(pc, axis=0)); te_fl_l.append(np.mean(pt, axis=0))

            # Equal-budget Tuned LightGBM (8 candidates)
            bcfg, bll = LGB_GRID[0], float("inf")
            for cfg in LGB_GRID:
                lls = [log_loss(yf[iva], clip_prob(make_lgb(cfg, 42).fit(X_tr[itr], yf[itr]).predict_proba(X_tr[iva])[:, 1])) for itr, iva in fc["in_splits"]]
                if float(np.mean(lls)) < bll:
                    bll, bcfg = float(np.mean(lls)), cfg
            if bcfg["name"] == LGB_GRID[0]["name"]:
                oof_tl[va_i] = oof_fl[va_i]; ca_tl_l.append(ca_fl_l[-1]); te_tl_l.append(te_fl_l[-1])
            else:
                pv, pc, pt = [], [], []
                for s in SEEDS:
                    m = make_lgb(bcfg, s).fit(X_tr, yf)
                    pv.append(m.predict_proba(X_va)[:, 1]); pc.append(m.predict_proba(X_ca)[:, 1]); pt.append(m.predict_proba(X_te)[:, 1])
                oof_tl[va_i] = np.mean(pv, axis=0); ca_tl_l.append(np.mean(pc, axis=0)); te_tl_l.append(np.mean(pt, axis=0))

            # Shallow Regularized MLP (clip to [-6, 6] + inner alpha selection)
            Xm_tr, Xm_va, Xm_ca, Xm_te = np.clip(X_tr, -6, 6), np.clip(X_va, -6, 6), np.clip(X_ca, -6, 6), np.clip(X_te, -6, 6)
            ba, bll_m = 1.0, float("inf")
            for al in MLP_ALPHAS:
                lls = []
                for itr, iva in fc["in_splits"]:
                    mm = MLPClassifier(hidden_layer_sizes=(32,), alpha=al, max_iter=200, early_stopping=True, validation_fraction=0.15, n_iter_no_change=12, random_state=42).fit(Xm_tr[itr], yf[itr])
                    lls.append(log_loss(yf[iva], clip_prob(mm.predict_proba(Xm_tr[iva])[:, 1])))
                if float(np.mean(lls)) < bll_m:
                    bll_m, ba = float(np.mean(lls)), al
            pv, pc, pt = [], [], []
            for s in SEEDS:
                mm = MLPClassifier(hidden_layer_sizes=(32,), alpha=ba, max_iter=200, early_stopping=True, validation_fraction=0.15, n_iter_no_change=12, random_state=s).fit(Xm_tr, yf)
                pv.append(mm.predict_proba(Xm_va)[:, 1]); pc.append(mm.predict_proba(Xm_ca)[:, 1]); pt.append(mm.predict_proba(Xm_te)[:, 1])
            oof_ml[va_i] = np.mean(pv, axis=0); ca_ml_l.append(np.mean(pc, axis=0)); te_ml_l.append(np.mean(pt, axis=0))

        _, _, p_fl_te = platt_calibrate(oof_fl, y_tr, np.mean(ca_fl_l, axis=0), np.mean(te_fl_l, axis=0))
        _, _, p_tl_te = platt_calibrate(oof_tl, y_tr, np.mean(ca_tl_l, axis=0), np.mean(te_tl_l, axis=0))
        _, _, p_ml_te = platt_calibrate(oof_ml, y_tr, np.mean(ca_ml_l, axis=0), np.mean(te_ml_l, axis=0))
        _record("LightGBM", f"LGBM_Fixed__k{k}", p_fl_te)
        _record("LightGBM", f"LGBM_Tuned__k{k}", p_tl_te)
        _record("ShallowMLP", f"MLP32_Tuned__k{k}", p_ml_te)

    # 5. MIMIC-IV Strict Pure 8-PC Homogenized Sensitivity (ZERO embedding_l2_norm, ZERO lead_i_fallback!)
    mimic_pure8_detail = {}
    if cohort == "mimic":
        print("  Running MIMIC-IV Strict Pure 8-PC Homogenized Sensitivity (zero L2 norm, zero lead-I flag)...")
        sp_tr, sp_ca, sp_te = fit_pure8pc_probe(E_tr, y_tr, g_tr, E_ca, E_te, outer_splits)
        lf_p8 = fit_offset_late_fusion(p_s2_tr, sp_tr, y_tr, p_s2_ca, sp_ca, y_ca, p_s2_te, sp_te)
        _record("Pure8PC_Homog", "MIMIC_Pure8PC_Ungated", lf_p8["p_ungated_te"], {"probe_only_auroc": round(float(roc_auc_score(y_te, sp_te)), 4), "bw": lf_p8["stack_bw"]})
        _record("Pure8PC_Homog", "MIMIC_Pure8PC_CalGated", lf_p8["p_gated_te"], {"probe_only_auroc": round(float(roc_auc_score(y_te, sp_te)), 4), "gamma": lf_p8["stack_gamma"]})

        # Normotensive Firth check on OOT (cal + test) with pure 8-PC score!
        mu_p8 = float(np.mean(sp_tr))
        sd_p8 = max(float(np.std(sp_tr, ddof=1)), 1e-6)
        df_oot = pd.concat([df_ca, df_te], ignore_index=True)
        df_oot["s_pure8pc_z"] = (np.concatenate([sp_ca, sp_te]) - mu_p8) / sd_p8
        df_oot["s_orig8pc_z"] = (df_oot["s_waveform"].to_numpy(dtype=float) - float(np.mean(df_tr["s_waveform"]))) / max(float(np.std(df_tr["s_waveform"], ddof=1)), 1e-6)
        normo = (df_oot["twa_map_lt65"].notna() & (df_oot["twa_map_lt65"] <= 0.5) & df_oot["end6h_map_mean"].notna() & (df_oot["end6h_map_mean"] >= 65.0)).to_numpy()
        sub = df_oot.loc[normo].reset_index(drop=True)
        y_sub = sub[y_col].to_numpy(dtype=float)
        lp_s2 = safe_logit(sub["p_M2"].to_numpy(dtype=float))
        X_s2_p8 = np.column_stack([np.ones(len(sub)), sub["s_pure8pc_z"].to_numpy(), lp_s2])
        f_s2 = fit_firth_logit(X_s2_p8, y_sub, target_idx=1)

        m_joint_covs_hr = [
            "age_at_admit", "sex_male", "htn", "dm", "ckd", "copd", "chf", "prior_af",
            "proc_CABG", "proc_Valve", "proc_CABG_Valve", "proc_Aortic",
            "pre_t0_base_cr", "creatinine_last", "lactate_max", "hemoglobin_min",
            "platelets_min", "wbc_max", "ph_min", "bicarb_min",
            "hr_mean", "map_mean", "spo2_mean", "twa_map_lt65", "end6h_map_mean", "end6h_shock_index", "end6h_hr_mean",
        ]
        X_j_df, _ = build_joint_design(sub, y_sub, sub["s_pure8pc_z"].to_numpy(), m_joint_covs_hr)
        f_j = fit_firth_logit(X_j_df.to_numpy(dtype=float), y_sub, target_idx=1)
        corr_r = float(np.corrcoef(df_oot["s_pure8pc_z"], df_oot["s_orig8pc_z"])[0, 1])
        mimic_pure8_detail = {
            "corr_pure8pc_vs_orig8pc_oot": round(corr_r, 5),
            "normo_n": int(len(sub)),
            "normo_events": int(y_sub.sum()),
            "adj_stage2_firth": {"or": round(f_s2["or"], 3), "ci_lo": round(f_s2["pl_ci_lo"], 3), "ci_hi": round(f_s2["pl_ci_hi"], 3), "p_plrt": round(f_s2["p_plrt"], 5)},
            "retained_joint_hr_firth": {"or": round(f_j["or"], 3), "ci_lo": round(f_j["pl_ci_lo"], 3), "ci_hi": round(f_j["pl_ci_hi"], 3), "p_plrt": round(f_j["p_plrt"], 5)},
        }
        print(f"  [MIMIC PURE 8-PC] r(pure, orig)={corr_r:.4f} | Normo Adj.S2 Firth OR={f_s2['or']:.2f} (P={f_s2['p_plrt']:.4f}) | Joint+HR Firth OR={f_j['or']:.2f} (P={f_j['p_plrt']:.4f})")

    # Unified seed=42 2,000-bootstrap paired contrasts vs Stage2_V10_Ref & across LGBM/MLP k=0/8/64/256
    pairs = [
        ("PLS2_Offset_vs_Stage2", "PLS2_Offset_LateFusion", "Stage2_V10_Ref"),
        ("PLS4_Offset_vs_Stage2", "PLS4_Offset_LateFusion", "Stage2_V10_Ref"),
        ("PLS8_Offset_vs_Stage2", "PLS8_Offset_LateFusion", "Stage2_V10_Ref"),
        ("Full1024_Ridge_Offset_vs_Stage2", "Full1024_Ridge_Offset", "Stage2_V10_Ref"),
        ("Full1024_ENet_Offset_vs_Stage2",  "Full1024_ENet_Offset",  "Stage2_V10_Ref"),
        ("Joint_TabPlus1024_RidgeLR_vs_Stage2", "Joint_TabPlus1024_RidgeLR", "Stage2_V10_Ref"),
        ("LGBM_Fixed_k64_vs_k8",  "LGBM_Fixed__k64",  "LGBM_Fixed__k8"),
        ("LGBM_Fixed_k256_vs_k8", "LGBM_Fixed__k256", "LGBM_Fixed__k8"),
        ("LGBM_Tuned_k64_vs_k8",  "LGBM_Tuned__k64",  "LGBM_Tuned__k8"),
        ("LGBM_Tuned_k256_vs_k8", "LGBM_Tuned__k256", "LGBM_Tuned__k8"),
        ("LGBM_Tuned_k8_vs_k0",   "LGBM_Tuned__k8",   "LGBM_Tuned__k0"),
        ("LGBM_Tuned_k64_vs_k0",  "LGBM_Tuned__k64",  "LGBM_Tuned__k0"),
        ("MLP32_Tuned_k64_vs_k8", "MLP32_Tuned__k64", "MLP32_Tuned__k8"),
        ("MLP32_Tuned_k256_vs_k8","MLP32_Tuned__k256","MLP32_Tuned__k8"),
        ("MLP32_Tuned_k8_vs_k0",  "MLP32_Tuned__k8",  "MLP32_Tuned__k0"),
    ]
    if cohort == "mimic":
        pairs.append(("MIMIC_Pure8PC_CalGated_vs_Stage2", "MIMIC_Pure8PC_CalGated", "Stage2_V10_Ref"))
        pairs.append(("MIMIC_Pure8PC_CalGated_vs_Stage3", "MIMIC_Pure8PC_CalGated", "Stage3_V10_Ref"))

    boot_res = paired_boot_contrasts(y_te, df_te[pid_col].astype(str).to_numpy(), test_preds, pairs, n_boot=2000, seed=42)

    pd.DataFrame(rows).to_csv(OUT / f"r1_02_sup_proj_and_learners_{cohort}.csv", index=False)
    out_json = {
        "cohort": cohort,
        "elapsed_sec": round(time.time() - t0, 2),
        "meta_details": meta_details,
        "mimic_pure8pc_homogenized_sensitivity": mimic_pure8_detail,
        "paired_bootstraps_seed42": boot_res,
    }
    (OUT / f"r1_02_sup_proj_and_learners_{cohort}.json").write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")
    print(f"  [DONE] Module 1B {cohort} completed in {out_json['elapsed_sec']}s!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=["mimic", "vitaldb"])
    args = ap.parse_args()
    run_cohort(args.cohort)


if __name__ == "__main__":
    main()
