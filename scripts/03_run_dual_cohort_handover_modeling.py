#!/usr/bin/env python3
"""
03_run_dual_cohort_handover_modeling.py

Executes the complete locked Statistical Analysis Plan (SAP) for Study 43 (Route A):
  - Cohort 1: VitalDB Surgery-End Handover (T0 = opend, N ~ 5,500 non-cardiac operations)
  - Cohort 2: MIMIC-IV + MIMIC-IV-ECG Cardiac-Surgery 24h ICU Handover (T0 = intime + 24h, N ~ 7,820 admissions;
              2008-2016 Train/Cal -> 2017-2019 Locked Temporal Validation)

Evaluates:
  1. Nested Handover Comparators:
     - M0: Preoperative / Baseline Clinical Risk
     - M1: Full T0-Verified Structured Clinical + Static Chart
     - M2: M1 + Continuous Bedside Hemodynamic Instability Dynamics (TWA-MAP<65, Shock Index, Variability)
     - M3: Cross-Fitted Electro-Hemodynamic Handover Fusion (M2 + OOF L2-Projected ECGFounder + HRV/Drift)
     - M_naive64: Methodological Control (Naive 64-PCA concatenated XGBoost, explaining R18 variance dilution)
  2. Handover Blind-Spot Discovery:
     - Stratifies apparently compensated patients (TWA-MAP<65 low / end-MAP >= 65 mmHg, or non-top-quintile M1)
       by Cross-Fitted Waveform Phenotype (High vs Low), estimating adjusted OR, risk difference, and NRI/IDI.
  3. Actionable Capacity-Constrained Handover Triage & Decision Curve Analysis (DCA):
     - Event capture (Sensitivity), PPV, NNE, and rescued events per 1,000 handovers at Top 10% / 15% / 20%
       review capacities, plus DCA Net Benefit across 5%-30% threshold probabilities.
  4. Gate 02.4 Robustness & Sensitivity Suite:
     - VitalDB IPOW-weighted postop 7d KDIGO AKI, tested-only AKI, Death/AKI, static fluid/EBL sensitivity,
       and Leave-One-Department-Out stability.
     - MIMIC-IV Post-T0 30d Mortality, Post-T0 Major Adverse Deterioration (Death / New Stage 2-3 AKI / Reop),
       Post-T0 Incident AKI, Leave-One-Procedure-Out stability, and Forensic Bug-Fix Delta Audit.
"""
from __future__ import annotations

import joblib
import json
import math
import time
import warnings
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
import statsmodels.api as sm
import xgboost as xgb

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(os.environ.get("STUDY_WORKDIR", "."))
VITAL_DIR = ROOT / "vitaldb"
MIMIC_DIR = ROOT / "mimic"
RES_DIR = ROOT / "results"
DATA_LAYERS = ROOT / "data_layers"
RES_DIR.mkdir(parents=True, exist_ok=True)
DATA_LAYERS.mkdir(parents=True, exist_ok=True)

CLIP_EPS = 1e-6


def clip_prob(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), CLIP_EPS, 1.0 - CLIP_EPS)


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(clip_prob(p))


def binary_entropy(y: np.ndarray) -> float:
    p = float(np.mean(y))
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * math.log(p) - (1.0 - p) * math.log(1.0 - p))


def calibration_intercept_slope(y: np.ndarray, p: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, float]:
    lp = safe_logit(p)
    try:
        # Calibration-in-the-large (intercept with slope fixed to 1), IPOW-weighted when weights provided
        m_citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp, freq_weights=weights).fit(disp=0)
        citl = float(m_citl.params[0])
        # Calibration slope
        X_sl = np.column_stack([np.ones(len(y)), lp])
        m_sl = sm.GLM(y, X_sl, family=sm.families.Binomial(), freq_weights=weights).fit(disp=0)
        slope = float(m_sl.params[1])
        return citl, slope
    except Exception:
        return np.nan, np.nan


def compute_metrics(y: np.ndarray, p: np.ndarray, weights: np.ndarray | None = None) -> dict[str, float]:
    p_c = clip_prob(p)
    h = binary_entropy(y)
    ll = float(log_loss(y, p_c, sample_weight=weights))
    auc = float(roc_auc_score(y, p_c, sample_weight=weights))
    auprc = float(average_precision_score(y, p_c, sample_weight=weights))
    brier = float(brier_score_loss(y, p_c, sample_weight=weights))
    citl, slope = calibration_intercept_slope(y, p_c, weights=weights)
    return {
        "n": int(len(y)),
        "events": int(np.sum(y)),
        "prevalence": float(np.mean(y)),
        "entropy_nats": h,
        "auroc": auc,
        "auprc": auprc,
        "brier": brier,
        "log_loss": ll,
        "citl": citl,
        "cal_slope": slope,
    }


def compute_triage_at_capacity(y: np.ndarray, p: np.ndarray, top_frac: float) -> dict[str, float]:
    k = max(1, int(round(len(y) * top_frac)))
    order = np.argsort(-p, kind="mergesort")
    flagged = np.zeros(len(y), dtype=int)
    flagged[order[:k]] = 1
    tp = int(np.sum((flagged == 1) & (y == 1)))
    tot_pos = max(1, int(np.sum(y == 1)))
    sens = float(tp / tot_pos)
    ppv = float(tp / k)
    nne = float(1.0 / ppv) if ppv > 0 else np.inf
    captured_per_1000 = float(tp / len(y) * 1000.0)
    return {
        "top_frac": top_frac,
        "n_flagged": k,
        "tp": tp,
        "sensitivity": sens,
        "ppv": ppv,
        "nne": nne,
        "events_captured_per_1000": captured_per_1000,
    }


def compute_dca_curve(y: np.ndarray, probs_dict: dict[str, np.ndarray], thresholds: np.ndarray) -> pd.DataFrame:
    n = float(len(y))
    prev = float(np.mean(y))
    rows = []
    for pt in thresholds:
        w = pt / (1.0 - pt)
        nb_all = prev - (1.0 - prev) * w
        row: dict[str, float] = {"threshold": float(pt), "nb_treat_all": nb_all, "nb_treat_none": 0.0}
        for mname, p in probs_dict.items():
            pred = p >= pt
            tp = float(np.sum(pred & (y == 1)))
            fp = float(np.sum(pred & (y == 0)))
            row[f"nb_{mname}"] = (tp / n) - (fp / n) * w
        rows.append(row)
    return pd.DataFrame(rows)


def compute_continuous_nri_idi(y: np.ndarray, p_ref: np.ndarray, p_new: np.ndarray) -> dict[str, float]:
    ev = y == 1
    nev = y == 0
    up_ev = float(np.mean(p_new[ev] > p_ref[ev]) - np.mean(p_new[ev] < p_ref[ev]))
    down_nev = float(np.mean(p_new[nev] < p_ref[nev]) - np.mean(p_new[nev] > p_ref[nev]))
    c_nri = up_ev + down_nev
    idi = float((np.mean(p_new[ev]) - np.mean(p_ref[ev])) - (np.mean(p_new[nev]) - np.mean(p_ref[nev])))
    return {"cNRI": c_nri, "cNRI_events": up_ev, "cNRI_nonevents": down_nev, "IDI": idi}


def patient_cluster_bootstrap_paired(
    df_eval: pd.DataFrame,
    patient_col: str,
    y_col: str,
    p_ref_col: str,
    p_new_col: str,
    n_boot: int = 2000,
    seed: int = 42,
    weight_col: str | None = None,
) -> dict[str, Any]:
    """2,000-replicate patient-cluster bootstrap for paired delta AUROC, AUPRC, Brier, RPV (log-loss), cNRI, IDI, and Top-15% sensitivity (IPOW-weighted when weight_col provided)."""
    rng = np.random.default_rng(seed)
    pids = df_eval[patient_col].astype(str).unique()
    groups = {pid: g.index.to_numpy() for pid, g in df_eval.groupby(df_eval[patient_col].astype(str), sort=False)}

    y_full = df_eval[y_col].to_numpy(dtype=int)
    p0_full = clip_prob(df_eval[p_ref_col].to_numpy())
    p1_full = clip_prob(df_eval[p_new_col].to_numpy())
    w_full = df_eval[weight_col].to_numpy(dtype=float) if weight_col is not None else None
    h_full = binary_entropy(y_full)

    pt_dauc = float(roc_auc_score(y_full, p1_full, sample_weight=w_full) - roc_auc_score(y_full, p0_full, sample_weight=w_full))
    pt_dauprc = float(average_precision_score(y_full, p1_full, sample_weight=w_full) - average_precision_score(y_full, p0_full, sample_weight=w_full))
    pt_dbrier = float(brier_score_loss(y_full, p0_full, sample_weight=w_full) - brier_score_loss(y_full, p1_full, sample_weight=w_full))
    pt_rpv = float(log_loss(y_full, p0_full, sample_weight=w_full) - log_loss(y_full, p1_full, sample_weight=w_full))
    pt_rpv_norm = float(pt_rpv / h_full) if h_full > 0 else 0.0
    nri_pt = compute_continuous_nri_idi(y_full, p0_full, p1_full)
    t0_15 = compute_triage_at_capacity(y_full, p0_full, 0.15)
    t1_15 = compute_triage_at_capacity(y_full, p1_full, 0.15)
    pt_dsens15 = float(t1_15["sensitivity"] - t0_15["sensitivity"])

    d_auc, d_auprc, d_brier, d_rpv, d_rpv_n, d_nri, d_idi, d_sens15 = [], [], [], [], [], [], [], []
    auc0_b, auc1_b = [], []

    for _ in range(n_boot):
        drawn = rng.choice(pids, size=len(pids), replace=True)
        idx = np.concatenate([groups[pid] for pid in drawn])
        yb = y_full[idx]
        if yb.sum() < 3 or yb.sum() == len(yb):
            continue
        p0b = p0_full[idx]
        p1b = p1_full[idx]
        wb = w_full[idx] if w_full is not None else None
        hb = binary_entropy(yb)
        a0 = roc_auc_score(yb, p0b, sample_weight=wb)
        a1 = roc_auc_score(yb, p1b, sample_weight=wb)
        auc0_b.append(a0)
        auc1_b.append(a1)
        d_auc.append(a1 - a0)
        d_auprc.append(average_precision_score(yb, p1b, sample_weight=wb) - average_precision_score(yb, p0b, sample_weight=wb))
        d_brier.append(brier_score_loss(yb, p0b, sample_weight=wb) - brier_score_loss(yb, p1b, sample_weight=wb))
        rpv_b = log_loss(yb, p0b, sample_weight=wb) - log_loss(yb, p1b, sample_weight=wb)
        d_rpv.append(rpv_b)
        d_rpv_n.append(rpv_b / hb)
        ni = compute_continuous_nri_idi(yb, p0b, p1b)
        d_nri.append(ni["cNRI"])
        d_idi.append(ni["IDI"])
        s0 = compute_triage_at_capacity(yb, p0b, 0.15)["sensitivity"]
        s1 = compute_triage_at_capacity(yb, p1b, 0.15)["sensitivity"]
        d_sens15.append(s1 - s0)

    def _ci_p(arr: list[float], pt: float) -> dict[str, float]:
        a = np.asarray(arr, dtype=float)
        lo, hi = float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))
        # Two-sided bootstrap p-value
        p_pos = float(np.mean(a <= 0.0))
        p_neg = float(np.mean(a >= 0.0))
        pval = min(1.0, 2.0 * min(p_pos, p_neg))
        return {"est": pt, "ci_lo": lo, "ci_hi": hi, "p_boot": pval}

    return {
        "auroc_ref_ci": [float(np.quantile(auc0_b, 0.025)), float(np.quantile(auc0_b, 0.975))],
        "auroc_new_ci": [float(np.quantile(auc1_b, 0.025)), float(np.quantile(auc1_b, 0.975))],
        "delta_auroc": _ci_p(d_auc, pt_dauc),
        "delta_auprc": _ci_p(d_auprc, pt_dauprc),
        "brier_reduction": _ci_p(d_brier, pt_dbrier),
        "rpv_nats": _ci_p(d_rpv, pt_rpv),
        "rpv_entropy_norm": _ci_p(d_rpv_n, pt_rpv_norm),
        "cNRI": _ci_p(d_nri, nri_pt["cNRI"]),
        "IDI": _ci_p(d_idi, nri_pt["IDI"]),
        "delta_sens_top15pct": _ci_p(d_sens15, pt_dsens15),
    }


class TabularClinicalPipeline:
    """Patient-isolated cross-fitted regularized XGBoost + L2 Logistic ensemble with Platt calibration."""

    def __init__(self, num_cols: list[str], cat_cols: list[str], seeds: tuple[int, ...] = (42, 43, 44)):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.seeds = seeds

    def _fit_prep(self, df: pd.DataFrame):
        imp_num = SimpleImputer(strategy="median")
        scaler = RobustScaler()
        X_num = scaler.fit_transform(imp_num.fit_transform(df[self.num_cols])) if self.num_cols else np.empty((len(df), 0))
        if self.cat_cols:
            imp_cat = SimpleImputer(strategy="most_frequent")
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            X_cat = ohe.fit_transform(imp_cat.fit_transform(df[self.cat_cols].astype(str)))
        else:
            imp_cat = ohe = None
            X_cat = np.empty((len(df), 0))
        return (imp_num, scaler, imp_cat, ohe), np.hstack([X_num, X_cat]).astype(np.float32)

    def _apply_prep(self, prep, df: pd.DataFrame) -> np.ndarray:
        imp_num, scaler, imp_cat, ohe = prep
        X_num = scaler.transform(imp_num.transform(df[self.num_cols])) if self.num_cols else np.empty((len(df), 0))
        X_cat = ohe.transform(imp_cat.transform(df[self.cat_cols].astype(str))) if self.cat_cols else np.empty((len(df), 0))
        return np.hstack([X_num, X_cat]).astype(np.float32)

    def _fit_fold_models(self, X_tr: np.ndarray, y_tr: np.ndarray, sample_weight: np.ndarray | None = None) -> list[tuple[Any, Any]]:
        models_f = []
        X_tr_cl = np.clip(X_tr, -8.0, 8.0)
        for s in self.seeds:
            clf_xgb = xgb.XGBClassifier(
                n_estimators=260,
                max_depth=3,
                learning_rate=0.035,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=3.0,
                reg_alpha=0.5,
                min_child_weight=5,
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                random_state=s,
                n_jobs=1,
            )
            clf_xgb.fit(X_tr, y_tr, sample_weight=sample_weight)
            clf_lr = LogisticRegression(C=0.25, max_iter=1000, random_state=s)
            clf_lr.fit(X_tr_cl, y_tr, sample_weight=sample_weight)
            models_f.append((clf_xgb, clf_lr))
        return models_f

    @staticmethod
    def _predict_fold_models(models_f: list[tuple[Any, Any]], X_va: np.ndarray) -> np.ndarray:
        X_va_cl = np.clip(X_va, -8.0, 8.0)
        preds = []
        for clf_xgb, clf_lr in models_f:
            p_xgb = clf_xgb.predict_proba(X_va)[:, 1]
            p_lr = clf_lr.predict_proba(X_va_cl)[:, 1]
            preds.append(0.70 * p_xgb + 0.30 * p_lr)
        return np.mean(preds, axis=0)

    def fit_oof_and_predict(
        self,
        df_tr: pd.DataFrame,
        y_tr: np.ndarray,
        groups_tr: np.ndarray,
        df_ca: pd.DataFrame,
        y_ca: np.ndarray,
        df_te: pd.DataFrame,
        sample_weight_tr: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gkf = GroupKFold(n_splits=5)
        oof_raw = np.zeros(len(df_tr), dtype=np.float64)
        ca_folds, te_folds = [], []
        self.fitted_folds = []
        for tr_i, va_i in gkf.split(df_tr, y_tr, groups_tr):
            prep, X_f_tr = self._fit_prep(df_tr.iloc[tr_i])
            X_f_va = self._apply_prep(prep, df_tr.iloc[va_i])
            X_f_ca = self._apply_prep(prep, df_ca)
            X_f_te = self._apply_prep(prep, df_te)
            sw = sample_weight_tr[tr_i] if sample_weight_tr is not None else None
            models_f = self._fit_fold_models(X_f_tr, y_tr[tr_i], sw)
            self.fitted_folds.append({"prep": prep, "models": models_f})
            oof_raw[va_i] = self._predict_fold_models(models_f, X_f_va)
            ca_folds.append(self._predict_fold_models(models_f, X_f_ca))
            te_folds.append(self._predict_fold_models(models_f, X_f_te))

        ca_raw = np.mean(ca_folds, axis=0)
        te_raw = np.mean(te_folds, axis=0)

        # Platt calibration fitted on train OOF (never touching test!)
        platt = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
        platt.fit(safe_logit(oof_raw).reshape(-1, 1), y_tr, sample_weight=sample_weight_tr)
        self.fitted_platt = platt
        p_oof = platt.predict_proba(safe_logit(oof_raw).reshape(-1, 1))[:, 1]
        p_ca = platt.predict_proba(safe_logit(ca_raw).reshape(-1, 1))[:, 1]
        p_te = platt.predict_proba(safe_logit(te_raw).reshape(-1, 1))[:, 1]
        return clip_prob(p_oof), clip_prob(p_ca), clip_prob(p_te)


def fit_crossfitted_ecg_probe(
    E_tr: np.ndarray,
    valid_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    E_ca: np.ndarray,
    valid_ca: np.ndarray,
    E_te: np.ndarray,
    valid_te: np.ndarray,
    aux_tr: np.ndarray | None = None,
    aux_ca: np.ndarray | None = None,
    aux_te: np.ndarray | None = None,
    sample_weight_tr: np.ndarray | None = None,
    k_pca: int = 8,
    return_bundle: bool = False,
) -> tuple:
    """
    Nested patient-isolated OOF L2-penalized Foundation-ECG (exact k_pca=8 PCs) + Aux risk projection.
    Uses strictly patient-grouped inner GroupKFold(4) for C selection (zero cross-fold patient leakage!).
    Returns zero-centered OOF/Cal/Test waveform log-odds delta (exact 0.0 fallback when ECG invalid!).
    """
    gkf = GroupKFold(n_splits=5)
    oof_score = np.zeros(len(y_tr), dtype=np.float64)
    ca_scores, te_scores = [], []
    prior_logit = safe_logit(np.array([np.mean(y_tr)]))[0]

    Cs = np.logspace(-3.5, -0.5, 10)
    fold_bundles = []
    for tr_i, va_i in gkf.split(E_tr, y_tr, groups_tr):
        m_tr = valid_tr[tr_i] == 1
        scaler_e = StandardScaler()
        pca = PCA(n_components=k_pca, random_state=42, svd_solver="full")
        Z_tr = pca.fit_transform(scaler_e.fit_transform(E_tr[tr_i][m_tr]))
        Z_va = np.zeros((len(va_i), k_pca), dtype=np.float64)
        if (valid_tr[va_i] == 1).any():
            Z_va[valid_tr[va_i] == 1] = pca.transform(scaler_e.transform(E_tr[va_i][valid_tr[va_i] == 1]))
        Z_ca = np.zeros((len(E_ca), k_pca), dtype=np.float64)
        if (valid_ca == 1).any():
            Z_ca[valid_ca == 1] = pca.transform(scaler_e.transform(E_ca[valid_ca == 1]))
        Z_te = np.zeros((len(E_te), k_pca), dtype=np.float64)
        if (valid_te == 1).any():
            Z_te[valid_te == 1] = pca.transform(scaler_e.transform(E_te[valid_te == 1]))

        imp_a = sc_a = None
        if aux_tr is not None:
            imp_a = SimpleImputer(strategy="median")
            sc_a = RobustScaler()
            A_tr = np.clip(sc_a.fit_transform(imp_a.fit_transform(aux_tr[tr_i][m_tr])), -6.0, 6.0)
            A_va = np.clip(sc_a.transform(imp_a.transform(aux_tr[va_i])), -6.0, 6.0)
            A_ca = np.clip(sc_a.transform(imp_a.transform(aux_ca)), -6.0, 6.0)
            A_te = np.clip(sc_a.transform(imp_a.transform(aux_te)), -6.0, 6.0)
            F_tr = np.hstack([Z_tr, A_tr])
            F_va = np.hstack([Z_va, A_va])
            F_ca = np.hstack([Z_ca, A_ca])
            F_te = np.hstack([Z_te, A_te])
        else:
            F_tr, F_va, F_ca, F_te = Z_tr, Z_va, Z_ca, Z_te

        sw = sample_weight_tr[tr_i][m_tr] if sample_weight_tr is not None else None
        # Strictly patient-grouped inner CV for regularization strength C (R1 fix!)
        inner_groups = groups_tr[tr_i][m_tr]
        inner_y = y_tr[tr_i][m_tr]
        inner_splits = list(GroupKFold(n_splits=4).split(F_tr, inner_y, inner_groups))
        best_c, best_ll = float(Cs[0]), np.inf
        for c_val in Cs:
            fold_lls = []
            for itr, iva in inner_splits:
                if len(np.unique(inner_y[itr])) < 2 or len(np.unique(inner_y[iva])) < 2:
                    continue
                lr_in = LogisticRegression(C=float(c_val), penalty="l2", max_iter=1000, random_state=42)
                sw_in = sw[itr] if sw is not None else None
                lr_in.fit(F_tr[itr], inner_y[itr], sample_weight=sw_in)
                pr_in = clip_prob(lr_in.predict_proba(F_tr[iva])[:, 1])
                sw_va = sw[iva] if sw is not None else None
                fold_lls.append(float(log_loss(inner_y[iva], pr_in, sample_weight=sw_va)))
            if fold_lls and float(np.mean(fold_lls)) < best_ll:
                best_ll = float(np.mean(fold_lls))
                best_c = float(c_val)
        probe = LogisticRegression(C=best_c, penalty="l2", max_iter=1000, random_state=42)
        probe.fit(F_tr, inner_y, sample_weight=sw)
        if return_bundle:
            fold_bundles.append({
                "k_pca": k_pca,
                "prior_logit": float(prior_logit),
                "scaler_e": scaler_e,
                "pca": pca,
                "imp_a": imp_a,
                "sc_a": sc_a,
                "probe": probe,
            })

        s_va = safe_logit(probe.predict_proba(F_va)[:, 1]) - prior_logit
        s_va[valid_tr[va_i] == 0] = 0.0
        oof_score[va_i] = s_va

        s_ca = safe_logit(probe.predict_proba(F_ca)[:, 1]) - prior_logit
        s_ca[valid_ca == 0] = 0.0
        ca_scores.append(s_ca)

        s_te = safe_logit(probe.predict_proba(F_te)[:, 1]) - prior_logit
        s_te[valid_te == 0] = 0.0
        te_scores.append(s_te)

    if return_bundle:
        return oof_score, np.mean(ca_scores, axis=0), np.mean(te_scores, axis=0), fold_bundles
    return oof_score, np.mean(ca_scores, axis=0), np.mean(te_scores, axis=0)


def fit_fair_concatenated_pca_comparator(
    df_tr: pd.DataFrame, E_tr: np.ndarray, valid_tr: np.ndarray, y_tr: np.ndarray, groups_tr: np.ndarray,
    df_ca: pd.DataFrame, E_ca: np.ndarray, valid_ca: np.ndarray,
    df_te: pd.DataFrame, E_te: np.ndarray, valid_te: np.ndarray,
    num_cols: list[str], cat_cols: list[str],
    n_pca: int = 64,
    use_lr_blend: bool = True,
    sample_weight_tr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    V8 Anti-Strawman Fair Comparator: concatenates n_pca standardized ECGFounder PCs directly into the
    IDENTICAL hyperparameter-matched TabularClinicalPipeline (n_estimators=260, max_depth=3, lr=0.035,
    reg_lambda=3.0, reg_alpha=0.5, min_child_weight=5, scale_pos_weight=1.0, 3 seeds, 70/30 XGB+LR blend
    when use_lr_blend=True, or matched XGB-only when use_lr_blend=False). Zero hyperparameter sabotage.
    """
    gkf = GroupKFold(n_splits=5)
    oof_raw = np.zeros(len(df_tr), dtype=np.float64)
    ca_folds, te_folds = [], []
    pipe_helper = TabularClinicalPipeline(num_cols, cat_cols)

    for tr_i, va_i in gkf.split(df_tr, y_tr, groups_tr):
        prep, Xc_tr = pipe_helper._fit_prep(df_tr.iloc[tr_i])
        Xc_va = pipe_helper._apply_prep(prep, df_tr.iloc[va_i])
        Xc_ca = pipe_helper._apply_prep(prep, df_ca)
        Xc_te = pipe_helper._apply_prep(prep, df_te)

        m_tr = valid_tr[tr_i] == 1
        sc_e = StandardScaler().fit(E_tr[tr_i][m_tr])
        pca_k = PCA(n_components=n_pca, random_state=42, svd_solver="full").fit(sc_e.transform(E_tr[tr_i][m_tr]))
        sc_z = StandardScaler().fit(pca_k.transform(sc_e.transform(E_tr[tr_i][m_tr])))

        def _make_pca(E: np.ndarray, val_m: np.ndarray) -> np.ndarray:
            out = np.zeros((len(E), n_pca), dtype=np.float32)
            if (val_m == 1).any():
                out[val_m == 1] = np.clip(sc_z.transform(pca_k.transform(sc_e.transform(E[val_m == 1]))), -8.0, 8.0).astype(np.float32)
            return out

        Z_tr = _make_pca(E_tr[tr_i], valid_tr[tr_i])
        Z_va = _make_pca(E_tr[va_i], valid_tr[va_i])
        Z_ca = _make_pca(E_ca, valid_ca)
        Z_te = _make_pca(E_te, valid_te)

        X_tr_all = np.hstack([Xc_tr, Z_tr])
        X_va_all = np.hstack([Xc_va, Z_va])
        X_ca_all = np.hstack([Xc_ca, Z_ca])
        X_te_all = np.hstack([Xc_te, Z_te])
        sw = sample_weight_tr[tr_i] if sample_weight_tr is not None else None

        if use_lr_blend:
            models_f = pipe_helper._fit_fold_models(X_tr_all, y_tr[tr_i], sw)
            oof_raw[va_i] = pipe_helper._predict_fold_models(models_f, X_va_all)
            ca_folds.append(pipe_helper._predict_fold_models(models_f, X_ca_all))
            te_folds.append(pipe_helper._predict_fold_models(models_f, X_te_all))
        else:
            p_va_s, p_ca_s, p_te_s = [], [], []
            for s in pipe_helper.seeds:
                clf_xgb = xgb.XGBClassifier(
                    n_estimators=260, max_depth=3, learning_rate=0.035, subsample=0.8, colsample_bytree=0.8,
                    reg_lambda=3.0, reg_alpha=0.5, min_child_weight=5,
                    objective="binary:logistic", eval_metric="logloss", tree_method="hist", random_state=s, n_jobs=1,
                )
                clf_xgb.fit(X_tr_all, y_tr[tr_i], sample_weight=sw)
                p_va_s.append(clf_xgb.predict_proba(X_va_all)[:, 1])
                p_ca_s.append(clf_xgb.predict_proba(X_ca_all)[:, 1])
                p_te_s.append(clf_xgb.predict_proba(X_te_all)[:, 1])
            oof_raw[va_i] = np.mean(p_va_s, axis=0)
            ca_folds.append(np.mean(p_ca_s, axis=0))
            te_folds.append(np.mean(p_te_s, axis=0))

    platt = LogisticRegression(C=1.0, max_iter=1000).fit(safe_logit(oof_raw).reshape(-1, 1), y_tr, sample_weight=sample_weight_tr)
    return (
        clip_prob(platt.predict_proba(safe_logit(oof_raw).reshape(-1, 1))[:, 1]),
        clip_prob(platt.predict_proba(safe_logit(np.mean(ca_folds, axis=0)).reshape(-1, 1))[:, 1]),
        clip_prob(platt.predict_proba(safe_logit(np.mean(te_folds, axis=0)).reshape(-1, 1))[:, 1]),
    )


def fuse_stacked_calibrated(
    p_clin_tr: np.ndarray, s_wave_tr: np.ndarray, valid_tr: np.ndarray, y_tr: np.ndarray,
    p_clin_ca: np.ndarray, s_wave_ca: np.ndarray, valid_ca: np.ndarray, y_ca: np.ndarray,
    p_clin_te: np.ndarray, s_wave_te: np.ndarray, valid_te: np.ndarray,
    sample_weight_tr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """
    Calibration-Gated Non-Negative Stacking (R3 fix!):
      1) Fit non-negative meta-weights (b0, b_clin >= 0, b_wave >= 0) on train OOF.
      2) Evaluate candidate waveform gating multipliers gamma in {0.0, 0.15, 0.30, 0.50, 0.75, 1.0, 1.25}
         strictly minimizing log-loss on the held-out calibration split (cal).
         - At gamma == 0.0: exact identity pass-through p_fused == p_clin (zero refit drift!).
         - For ANY case with valid_ecg == 0: exact deterministic pass-through p_fused == p_clin!
      3) Also returns ungated 8-PC logistic stacking predictions (gamma = 1.0 fixed, R6 ablation!).
    """
    lp_tr = safe_logit(p_clin_tr)
    lp_ca = safe_logit(p_clin_ca)
    lp_te = safe_logit(p_clin_te)
    w_tr = np.ones(len(y_tr)) if sample_weight_tr is None else (sample_weight_tr / np.mean(sample_weight_tr))

    def _nll_tr(theta: np.ndarray) -> float:
        b0, bc, bw = theta
        eta = np.clip(b0 + bc * lp_tr + bw * s_wave_tr, -30.0, 30.0)
        pr = expit(eta)
        return float(-np.mean(w_tr * (y_tr * np.log(np.clip(pr, 1e-12, 1.0)) + (1.0 - y_tr) * np.log(np.clip(1.0 - pr, 1e-12, 1.0)))) + 0.02 * (bw ** 2))

    res_tr = minimize(_nll_tr, x0=np.array([0.0, 1.0, 0.2]), bounds=[(None, None), (0.2, 3.0), (0.0, 3.0)], method="L-BFGS-B")
    b0_base, b_clin, b_wave_raw = float(res_tr.x[0]), float(res_tr.x[1]), float(res_tr.x[2])

    def _apply_gate(p_c: np.ndarray, lp_c: np.ndarray, s_w: np.ndarray, v_m: np.ndarray, b0: float, bc: float, bw: float, gamma_val: float) -> np.ndarray:
        if gamma_val == 0.0 or bw <= 1e-12:
            return p_c.copy()
        pr = clip_prob(expit(b0 + bc * lp_c + bw * s_w))
        pr = np.where(v_m == 1, pr, p_c)
        return pr

    # Ungated ablation (gamma = 1.0 fixed, using train-fitted meta-weights)
    p_ug_tr = _apply_gate(p_clin_tr, lp_tr, s_wave_tr, valid_tr, b0_base, b_clin, b_wave_raw, 1.0)
    p_ug_ca = _apply_gate(p_clin_ca, lp_ca, s_wave_ca, valid_ca, b0_base, b_clin, b_wave_raw, 1.0)
    p_ug_te = _apply_gate(p_clin_te, lp_te, s_wave_te, valid_te, b0_base, b_clin, b_wave_raw, 1.0)

    # Start at gamma = 0.0 (exact p_clin identity baseline on calibration split)
    best_ca_ll = float(log_loss(y_ca, p_clin_ca))
    best_params = (0.0, 1.0, 0.0, 0.0)
    if b_wave_raw > 1e-12:
        for gamma in (0.15, 0.30, 0.50, 0.75, 1.0, 1.25):
            bw_cand = gamma * b_wave_raw
            pr_ca = _apply_gate(p_clin_ca, lp_ca, s_wave_ca, valid_ca, b0_base, b_clin, bw_cand, gamma)
            ll_ca = float(log_loss(y_ca, pr_ca))
            if ll_ca < best_ca_ll - 1e-7:
                best_ca_ll = ll_ca
                best_params = (b0_base, b_clin, bw_cand, gamma)

    b0_f, bc_f, bw_f, gamma_f = best_params
    p_tr = _apply_gate(p_clin_tr, lp_tr, s_wave_tr, valid_tr, b0_f, bc_f, bw_f, gamma_f)
    p_ca = _apply_gate(p_clin_ca, lp_ca, s_wave_ca, valid_ca, b0_f, bc_f, bw_f, gamma_f)
    p_te = _apply_gate(p_clin_te, lp_te, s_wave_te, valid_te, b0_f, bc_f, bw_f, gamma_f)

    coefs = {
        "intercept": b0_f,
        "beta_clin_logit": bc_f,
        "beta_waveform_score": bw_f,
        "cal_gate_gamma": gamma_f,
        "raw_train_beta_wave": b_wave_raw,
        "k_pca_locked": 8,
    }
    return p_tr, p_ca, p_te, p_ug_tr, p_ug_ca, p_ug_te, coefs


def evaluate_blindspot_stratification(
    df_eval: pd.DataFrame,
    y_col: str,
    p_clin_col: str,
    s_wave_col: str,
    hemo_stable_mask: np.ndarray,
    wave_hi_thresh: float,
    joint_cov_cols: list[str] | None = None,
    wave_mu_ref: float | None = None,
    wave_sd_ref: float | None = None,
) -> dict[str, Any]:
    """
    V8.1 Strictly Out-of-Train Blind-Spot Stratification with Unified Training-SD Standardization,
    Robust HC3 SEs + Full Joint Confounder Stress Test (100% SSOT with Fig 3e & Table 3!):
      1) hemodynamically_compensated: MAP >= 65 mmHg & TWA-MAP<65 <= 0.5 mmHg
      2) normotensive_low_intermediate_m1: TRUE intersection of hemo_stable_mask AND m1_non_top20 (<80th pct M1)
      3) clinically_low_intermediate_m1_all: all m1_non_top20
    """
    from scipy.stats import fisher_exact
    m1_low_mask = df_eval["m1_non_top20"].to_numpy(dtype=bool)
    normo_and_low_m1_mask = hemo_stable_mask & m1_low_mask
    assert int(normo_and_low_m1_mask.sum()) <= int(hemo_stable_mask.sum()), "Intersection cannot exceed parent normotensive set!"

    results = {}
    mu_w = float(np.mean(df_eval[s_wave_col])) if wave_mu_ref is None else float(wave_mu_ref)
    sd_w = max(float(np.std(df_eval[s_wave_col], ddof=1)), 1e-6) if wave_sd_ref is None else max(float(wave_sd_ref), 1e-6)

    def _fit_logit_hc3(y_arr: np.ndarray, X_df: pd.DataFrame, key: str) -> tuple[float, float, float, float]:
        for meth in ("newton", "bfgs"):
            try:
                fit = sm.Logit(y_arr, X_df).fit(disp=0, method=meth, maxiter=400, cov_type="HC3")
                b = float(fit.params[key])
                se = float(fit.bse[key])
                if np.isfinite(b) and np.isfinite(se) and se < 5.0:
                    return (
                        float(math.exp(b)),
                        float(math.exp(b - 1.959964 * se)),
                        float(math.exp(b + 1.959964 * se)),
                        float(fit.pvalues[key]),
                    )
            except Exception:
                continue
        return (np.nan, np.nan, np.nan, np.nan)

    for label, mask in [
        ("hemodynamically_compensated", hemo_stable_mask),
        ("normotensive_low_intermediate_m1", normo_and_low_m1_mask),
        ("clinically_low_intermediate_m1_all", m1_low_mask),
    ]:
        sub = df_eval.loc[mask].copy()
        y_arr = sub[y_col].to_numpy(dtype=float)
        wz = (sub[s_wave_col].to_numpy(dtype=float) - mu_w) / sd_w
        hi = sub[s_wave_col] >= wave_hi_thresh
        y_hi = sub.loc[hi, y_col].to_numpy(dtype=int)
        y_lo = sub.loc[~hi, y_col].to_numpy(dtype=int)
        r_hi = float(np.mean(y_hi)) if len(y_hi) else np.nan
        r_lo = float(np.mean(y_lo)) if len(y_lo) else np.nan
        rr = float(r_hi / max(r_lo, 1e-6)) if (len(y_hi) and len(y_lo)) else np.nan
        rd_pp = float((r_hi - r_lo) * 100.0)
        try:
            _, p_fish = fisher_exact([[int(y_hi.sum()), int(len(y_hi) - y_hi.sum())], [int(y_lo.sum()), int(len(y_lo) - y_lo.sum())]])
            p_fish = float(p_fish)
        except Exception:
            p_fish = np.nan

        # Crude continuous per-1-SD OR (HC3 robust SE)
        cr_or, cr_lo, cr_hi, cr_p = _fit_logit_hc3(
            y_arr, pd.DataFrame({"const": 1.0, "wave_z": wz}), "wave_z"
        )

        # M1-adjusted binary high vs low OR (HC3 robust SE)
        aor, aor_lo, aor_hi, p_val = _fit_logit_hc3(
            y_arr,
            pd.DataFrame({
                "const": 1.0,
                "wave_high": hi.astype(float).to_numpy(),
                "clin_logit": safe_logit(sub[p_clin_col].to_numpy()),
            }),
            "wave_high",
        )

        # M1-adjusted continuous per-1-SD OR (HC3 robust SE)
        aor_sd, aor_sd_lo, aor_sd_hi, p_sd = _fit_logit_hc3(
            y_arr,
            pd.DataFrame({
                "const": 1.0,
                "wave_z": wz,
                "clin_logit": safe_logit(sub[p_clin_col].to_numpy()),
            }),
            "wave_z",
        )

        # Joint multivariable confounder-adjusted continuous per-1-SD OR (G3.6-Adv SSOT stress test!)
        j_or = j_lo = j_hi = j_p = np.nan
        j_ncov_spec = int(len(joint_cov_cols)) if joint_cov_cols else 0
        j_ncov_ret = 0
        dropped_covs: list[str] = []
        if joint_cov_cols:
            Xj_dict: dict[str, np.ndarray] = {"const": np.ones(len(sub), dtype=float), "wave_z": wz}
            for c in joint_cov_cols:
                if c not in sub.columns:
                    dropped_covs.append(f"{c}(missing)")
                    continue
                v = pd.to_numeric(sub[c], errors="coerce").to_numpy(dtype=float)
                med = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
                v = np.where(np.isfinite(v), v, med)
                uniq = np.unique(v)
                if len(uniq) <= 1:
                    dropped_covs.append(f"{c}(const)")
                    continue
                if len(uniq) == 2:
                    ev1 = float(y_arr[v == uniq[1]].sum())
                    ev0 = float(y_arr[v == uniq[0]].sum())
                    if ev1 < 1.0 or ev0 < 1.0:
                        dropped_covs.append(f"{c}(zero_event_sep)")
                        continue
                sd_c = float(np.std(v, ddof=1))
                if sd_c <= 1e-8:
                    dropped_covs.append(f"{c}(zero_sd)")
                    continue
                Xj_dict[c] = (v - float(np.mean(v))) / sd_c
            j_ncov_ret = int(len(Xj_dict) - 2)
            j_or, j_lo, j_hi, j_p = _fit_logit_hc3(y_arr, pd.DataFrame(Xj_dict), "wave_z")

        results[label] = {
            "n_sub": int(len(sub)),
            "pct_of_cohort": round(float(len(sub) / len(df_eval) * 100.0), 2),
            "n_wave_high": int(hi.sum()),
            "events_wave_high": int(y_hi.sum()),
            "rate_wave_high_pct": round(r_hi * 100.0, 2),
            "n_wave_low": int((~hi).sum()),
            "events_wave_low": int(y_lo.sum()),
            "rate_wave_low_pct": round(r_lo * 100.0, 2),
            "risk_ratio": round(rr, 3),
            "abs_risk_diff_pp": round(rd_pp, 2),
            "p_fisher": p_fish,
            "crude_OR_per_SD": {"est": cr_or, "ci_lo": cr_lo, "ci_hi": cr_hi, "p": cr_p},
            "adj_OR_high_vs_low": {"est": aor, "ci_lo": aor_lo, "ci_hi": aor_hi, "p": p_val},
            "adj_OR_per_SD": {"est": aor_sd, "ci_lo": aor_sd_lo, "ci_hi": aor_sd_hi, "p": p_sd},
            "joint_confounder_adj_OR_per_SD": {
                "est": j_or, "ci_lo": j_lo, "ci_hi": j_hi, "p": j_p,
                "n_covs_specified": j_ncov_spec,
                "n_covs_retained": j_ncov_ret,
                "dropped_covs": dropped_covs,
            },
        }
    return results


def run_cohort_experiment(
    cohort_name: str,
    df: pd.DataFrame,
    E_mat: np.ndarray,
    valid_ecg: np.ndarray,
    aux_wave_cols: list[str],
    m0_num: list[str], m0_cat: list[str],
    m1_num: list[str], m1_cat: list[str],
    m2_num: list[str], m2_cat: list[str],
    patient_col: str,
    outcome_col: str,
    test_split_name: str,
    hemo_stable_fn,
    sample_weight_col: str | None = None,
    run_bootstrap: bool = True,
    save_frozen_bundle_path: Path | None = None,
    joint_cov_cols: list[str] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    print(f"\n=== Running {cohort_name} | Outcome: {outcome_col} ===")
    tr_mask = (df["outer_split"] == "train").to_numpy()
    ca_mask = (df["outer_split"] == "cal").to_numpy()
    te_mask = (df["outer_split"] == test_split_name).to_numpy()

    df_tr, df_ca, df_te = df.loc[tr_mask].reset_index(drop=True), df.loc[ca_mask].reset_index(drop=True), df.loc[te_mask].reset_index(drop=True)
    y_tr = df_tr[outcome_col].to_numpy(dtype=int)
    y_ca = df_ca[outcome_col].to_numpy(dtype=int)
    y_te = df_te[outcome_col].to_numpy(dtype=int)
    g_tr = df_tr[patient_col].astype(str).to_numpy()
    sw_tr = df_tr[sample_weight_col].to_numpy(dtype=float) if sample_weight_col else None
    sw_te = df_te[sample_weight_col].to_numpy(dtype=float) if sample_weight_col else None

    E_tr, E_ca, E_te = E_mat[tr_mask], E_mat[ca_mask], E_mat[te_mask]
    v_tr, v_ca, v_te = valid_ecg[tr_mask], valid_ecg[ca_mask], valid_ecg[te_mask]
    aux_tr = df_tr[aux_wave_cols].to_numpy(dtype=float) if aux_wave_cols else None
    aux_ca = df_ca[aux_wave_cols].to_numpy(dtype=float) if aux_wave_cols else None
    aux_te = df_te[aux_wave_cols].to_numpy(dtype=float) if aux_wave_cols else None

    p_m0_tr, p_m0_ca, p_m0_te = TabularClinicalPipeline(m0_num, m0_cat).fit_oof_and_predict(df_tr, y_tr, g_tr, df_ca, y_ca, df_te, sw_tr)
    p_m1_tr, p_m1_ca, p_m1_te = TabularClinicalPipeline(m1_num, m1_cat).fit_oof_and_predict(df_tr, y_tr, g_tr, df_ca, y_ca, df_te, sw_tr)
    pipe_m2 = TabularClinicalPipeline(m2_num, m2_cat)
    p_m2_tr, p_m2_ca, p_m2_te = pipe_m2.fit_oof_and_predict(df_tr, y_tr, g_tr, df_ca, y_ca, df_te, sw_tr)

    # Cross-fitted Foundation-ECG (strictly k_pca=8) + Aux waveform projection
    if save_frozen_bundle_path is not None:
        s_wave_tr, s_wave_ca, s_wave_te, wave_bundle = fit_crossfitted_ecg_probe(
            E_tr, v_tr, y_tr, g_tr, E_ca, v_ca, E_te, v_te, aux_tr, aux_ca, aux_te, sw_tr,
            k_pca=8, return_bundle=True,
        )
    else:
        s_wave_tr, s_wave_ca, s_wave_te = fit_crossfitted_ecg_probe(
            E_tr, v_tr, y_tr, g_tr, E_ca, v_ca, E_te, v_te, aux_tr, aux_ca, aux_te, sw_tr,
            k_pca=8, return_bundle=False,
        )
        wave_bundle = None

    # Fuse M1 + Waveform (M1_plus_ECG) AND M2 + Waveform (M3 = Calibration-Gated Electro-Hemodynamic Fusion)
    p_m1e_tr, p_m1e_ca, p_m1e_te, _, _, _, coef_m1e = fuse_stacked_calibrated(
        p_m1_tr, s_wave_tr, v_tr, y_tr, p_m1_ca, s_wave_ca, v_ca, y_ca, p_m1_te, s_wave_te, v_te, sw_tr
    )
    p_m3_tr, p_m3_ca, p_m3_te, p_ug8_tr, p_ug8_ca, p_ug8_te, coef_m3 = fuse_stacked_calibrated(
        p_m2_tr, s_wave_tr, v_tr, y_tr, p_m2_ca, s_wave_ca, v_ca, y_ca, p_m2_te, s_wave_te, v_te, sw_tr
    )

    # Export EXACT locked 5-fold production inference bundle for genuine CPU latency benchmark (R5 V3 fix!)
    # Replay on sample_tab_rows MUST match locked p_M2, s_waveform, and p_M3 bit-for-bit (<1e-12)!
    if save_frozen_bundle_path is not None and wave_bundle is not None:
        id_col = "caseid" if "caseid" in df_te.columns else "hadm_id"
        valid_pos = np.where(v_te == 1)[0][:200]
        sample_te = df_te.iloc[valid_pos].copy().reset_index(drop=True)
        joblib.dump({
            "cohort": cohort_name,
            "id_col": id_col,
            "m2_num_cols": m2_num,
            "m2_cat_cols": m2_cat,
            "aux_wave_cols": aux_wave_cols,
            "m2_fitted_folds": pipe_m2.fitted_folds,
            "m2_fitted_platt": pipe_m2.fitted_platt,
            "wave_fold_bundles": wave_bundle,
            "coef_m3": coef_m3,
            "sample_ids": sample_te[id_col].to_numpy(),
            "sample_tab_rows": sample_te[[*m2_num, *m2_cat, *aux_wave_cols]].copy(),
            "sample_ref_p_M2": p_m2_te[valid_pos].copy(),
            "sample_ref_s_waveform": s_wave_te[valid_pos].copy(),
            "sample_ref_p_M3": p_m3_te[valid_pos].copy(),
        }, save_frozen_bundle_path)
        print(f"  Saved EXACT locked 5-fold frozen production inference bundle to {save_frozen_bundle_path}")

    # V8 Anti-Strawman Fair Comparators (100% hyperparameter-matched to TabularClinicalPipeline!)
    p_n64_tr, p_n64_ca, p_n64_te = fit_fair_concatenated_pca_comparator(
        df_tr, E_tr, v_tr, y_tr, g_tr, df_ca, E_ca, v_ca, df_te, E_te, v_te, m2_num, m2_cat,
        n_pca=64, use_lr_blend=True, sample_weight_tr=sw_tr,
    )
    p_x8_tr, p_x8_ca, p_x8_te = fit_fair_concatenated_pca_comparator(
        df_tr, E_tr, v_tr, y_tr, g_tr, df_ca, E_ca, v_ca, df_te, E_te, v_te, m2_num, m2_cat,
        n_pca=8, use_lr_blend=True, sample_weight_tr=sw_tr,
    )
    p_x64_tr, p_x64_ca, p_x64_te = fit_fair_concatenated_pca_comparator(
        df_tr, E_tr, v_tr, y_tr, g_tr, df_ca, E_ca, v_ca, df_te, E_te, v_te, m2_num, m2_cat,
        n_pca=64, use_lr_blend=False, sample_weight_tr=sw_tr,
    )

    # Assemble prediction dataframe across all splits
    for d_part, m0p, m1p, m2p, m1ep, m3p, n64p, ug8p, x8p, x64p, swv in [
        (df_tr, p_m0_tr, p_m1_tr, p_m2_tr, p_m1e_tr, p_m3_tr, p_n64_tr, p_ug8_tr, p_x8_tr, p_x64_tr, s_wave_tr),
        (df_ca, p_m0_ca, p_m1_ca, p_m2_ca, p_m1e_ca, p_m3_ca, p_n64_ca, p_ug8_ca, p_x8_ca, p_x64_ca, s_wave_ca),
        (df_te, p_m0_te, p_m1_te, p_m2_te, p_m1e_te, p_m3_te, p_n64_te, p_ug8_te, p_x8_te, p_x64_te, s_wave_te),
    ]:
        d_part["p_M0"] = m0p
        d_part["p_M1"] = m1p
        d_part["p_M2"] = m2p
        d_part["p_M1_ECG"] = m1ep
        d_part["p_M3"] = m3p
        d_part["p_M_naive64"] = n64p          # Fair hyperparameter-matched 64-PCA M2-pipeline concatenation
        d_part["p_M_8pc_ungated"] = ug8p      # Ungated 8-PCA logistic stacking (gamma=1.0)
        d_part["p_M_8pc_xgb"] = x8p           # Fair hyperparameter-matched 8-PCA M2-pipeline concatenation
        d_part["p_M_64pc_xgb_only"] = x64p    # Fair hyperparameter-matched 64-PCA XGB-only (no LR blend)
        d_part["s_waveform"] = swv

    m1_top20_cut = float(np.quantile(df_tr["p_M1"], 0.80))
    wave_q75_cut = float(np.quantile(df_tr["s_waveform"], 0.75))
    for d_part in (df_tr, df_ca, df_te):
        d_part["m1_non_top20"] = d_part["p_M1"] < m1_top20_cut

    pred_all = pd.concat([df_tr, df_ca, df_te], ignore_index=True)
    df_oot = pd.concat([df_ca, df_te], ignore_index=True)  # V8 FIX: strictly OUT-OF-TRAIN (ZERO training rows!)

    models = ["M0", "M1", "M2", "M1_ECG", "M3", "M_naive64", "M_8pc_ungated", "M_8pc_xgb", "M_64pc_xgb_only"]
    stage_metrics = {}
    for st_name, d_part, sw_eval in [("train_oof", df_tr, sw_tr), ("cal", df_ca, None), ("locked_test", df_te, sw_te)]:
        yv = d_part[outcome_col].to_numpy(dtype=int)
        stage_metrics[st_name] = {m: compute_metrics(yv, d_part[f"p_{m}"].to_numpy(), sw_eval) for m in models}

    print("  Locked Test AUROCs:", {m: round(stage_metrics["locked_test"][m]["auroc"], 4) for m in models})
    print("  Locked Test LogLoss:", {m: round(stage_metrics["locked_test"][m]["log_loss"], 4) for m in models})

    triage_test = {
        f"top_{int(frac*100)}pct": {m: compute_triage_at_capacity(y_te, df_te[f"p_{m}"].to_numpy(), frac) for m in ["M0", "M1", "M2", "M3", "M_naive64"]}
        for frac in (0.10, 0.15, 0.20)
    }

    tr_wave_mu = float(np.mean(df_tr["s_waveform"]))
    tr_wave_sd = max(float(np.std(df_tr["s_waveform"], ddof=1)), 1e-6)
    blindspot_test = evaluate_blindspot_stratification(
        df_te, outcome_col, "p_M1", "s_waveform", hemo_stable_fn(df_te), wave_q75_cut,
        joint_cov_cols=joint_cov_cols, wave_mu_ref=tr_wave_mu, wave_sd_ref=tr_wave_sd,
    )
    blindspot_oot = evaluate_blindspot_stratification(
        df_oot, outcome_col, "p_M1", "s_waveform", hemo_stable_fn(df_oot), wave_q75_cut,
        joint_cov_cols=joint_cov_cols, wave_mu_ref=tr_wave_mu, wave_sd_ref=tr_wave_sd,
    )

    boot_contrasts = {}
    if run_bootstrap:
        print("  Running 2,000-replicate patient-cluster bootstraps on Locked Test ...")
        boot_contrasts["M2_vs_M1_continuous_hemodynamic_gain"] = patient_cluster_bootstrap_paired(df_te, patient_col, outcome_col, "p_M1", "p_M2", n_boot=2000, seed=41, weight_col=sample_weight_col)
        boot_contrasts["M3_vs_M1_full_handover_gain"] = patient_cluster_bootstrap_paired(df_te, patient_col, outcome_col, "p_M1", "p_M3", n_boot=2000, seed=42, weight_col=sample_weight_col)
        boot_contrasts["M3_vs_M2_isolated_ecg_autonomic_gain"] = patient_cluster_bootstrap_paired(df_te, patient_col, outcome_col, "p_M2", "p_M3", n_boot=2000, seed=43, weight_col=sample_weight_col)
        boot_contrasts["M1_ECG_vs_M1_ecg_over_static_clinical"] = patient_cluster_bootstrap_paired(df_te, patient_col, outcome_col, "p_M1", "p_M1_ECG", n_boot=2000, seed=44, weight_col=sample_weight_col)
        boot_contrasts["M3_vs_M_naive64_architecture_rescue"] = patient_cluster_bootstrap_paired(df_te, patient_col, outcome_col, "p_M_naive64", "p_M3", n_boot=2000, seed=45, weight_col=sample_weight_col)
        boot_contrasts["M3_vs_M_8pc_ungated_gating_isolation"] = patient_cluster_bootstrap_paired(df_te, patient_col, outcome_col, "p_M_8pc_ungated", "p_M3", n_boot=2000, seed=46, weight_col=sample_weight_col)
        boot_contrasts["M3_vs_M_8pc_xgb_modelclass_isolation"] = patient_cluster_bootstrap_paired(df_te, patient_col, outcome_col, "p_M_8pc_xgb", "p_M3", n_boot=2000, seed=47, weight_col=sample_weight_col)
        boot_contrasts["M3_vs_M_64pc_xgb_only"] = patient_cluster_bootstrap_paired(df_te, patient_col, outcome_col, "p_M_64pc_xgb_only", "p_M3", n_boot=2000, seed=48, weight_col=sample_weight_col)

    res = {
        "cohort": cohort_name,
        "outcome": outcome_col,
        "n_train": int(len(df_tr)),
        "n_cal": int(len(df_ca)),
        "n_test": int(len(df_te)),
        "fusion_coefficients_m3": coef_m3,
        "fusion_coefficients_m1_ecg": coef_m1e,
        "locked_thresholds_from_train": {"m1_top20_prob": m1_top20_cut, "waveform_q75_score": wave_q75_cut},
        "stage_metrics": stage_metrics,
        "triage_locked_test": triage_test,
        "blindspot_locked_test": blindspot_test,
        "blindspot_out_of_train": blindspot_oot,
        "bootstrap_locked_test": boot_contrasts,
    }
    return res, pred_all


def main() -> None:
    t0_all = time.time()
    # =========================================================================
    # 1. COHORT 1: VITALDB CLEAN NON-ESRD SURGERY-END HANDOVER (T0 = opend)
    # =========================================================================
    v_clin = pd.read_parquet(VITAL_DIR / "vitaldb_handover_clinical_hemo_hrv.parquet")
    v_allc = pd.read_parquet(VITAL_DIR / "vitaldb_allcomers_fallback_master.parquet")
    v_emb = pd.read_parquet(VITAL_DIR / "vitaldb_handover_ecgfounder_embeddings.parquet")

    emb_mean_cols = [f"emb_mean_{j:04d}" for j in range(1024)]
    emb_end_cols = [f"emb_end_{j:04d}" for j in range(1024)]

    def _prep_vital_df_and_emb(df_in: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        merged = df_in.merge(v_emb[["caseid", *emb_mean_cols, *emb_end_cols]], on="caseid", how="left", validate="one_to_one")
        e_mean = merged[emb_mean_cols].fillna(0.0).to_numpy(dtype=np.float32)
        e_end = merged[emb_end_cols].fillna(0.0).to_numpy(dtype=np.float32)
        e_mat = 0.5 * e_mean + 0.5 * e_end
        v_ok = (merged["ecg_valid"].fillna(0).to_numpy(dtype=int) == 1).astype(int)
        d_out = df_in.copy()
        d_out["preop_ecg_abn"] = (~d_out["preop_ecg"].fillna("Normal Sinus Rhythm").isin(["Normal", "Normal Sinus Rhythm"])).astype(int)
        d_out["preop_pft_abn"] = (d_out["preop_pft"].fillna("Normal") != "Normal").astype(int)
        d_out["log1p_preop_hosp_days"] = np.log1p(np.clip(d_out["preop_hospital_days"].fillna(0.0), 0.0, None))
        d_out["dept_GS"] = (d_out["department"].astype(str) == "General surgery").astype(int)
        d_out["dept_TS"] = (d_out["department"].astype(str) == "Thoracic surgery").astype(int)
        d_out["dept_GYN"] = (d_out["department"].astype(str) == "Gynecology").astype(int)
        d_out["approach_Open"] = (d_out["approach"].astype(str) == "Open").astype(int)
        return d_out, e_mat, v_ok

    df_v_ecg, E_vital_ecg, valid_vital_ecg = _prep_vital_df_and_emb(v_clin)
    df_v_allc, E_vital_allc, valid_vital_allc = _prep_vital_df_and_emb(v_allc)

    v_m0_num = ["age", "sex_male", "bmi", "asa", "is_emergency", "preop_htn", "preop_dm", "t0_egfr", "t0_hb"]
    v_m0_cat = ["department"]

    v_m1_num = [
        *v_m0_num, "height", "weight", "preop_ecg_abn", "preop_pft_abn",
        "operation_duration_min", "elapsed_anesthesia_at_opend_min", "preop_hospital_days",
        "t0_cr", "t0_bun", "t0_alb", "t0_plt", "t0_wbc", "t0_na", "t0_k", "t0_gluc", "t0_ast", "t0_alt",
        "used_invasive_art", "map_mean", "hr_mean", "spo2_mean",
    ]
    v_m1_cat = ["department", "approach", "position"]

    v_m2_num = [
        *v_m1_num,
        "map_min", "map_std", "map_cv", "map_arv", "twa_map_lt65", "minutes_map_lt65", "minutes_map_lt55",
        "hr_max", "hr_std", "spo2_min", "minutes_spo2_lt92",
        "end15m_hr", "end15m_map", "end15m_spo2", "end15m_shock_index",
    ]
    v_m2_cat = v_m1_cat

    v_aux_wave = [
        "ecg_intraop_cosine_drift", "ecg_window_dispersion", "ecg_window_sd_mean",
        "hrv_mean_rr", "hrv_sdnn", "hrv_rmssd", "hrv_pnn50", "hrv_cv_rr", "hrv_sd1", "hrv_sd2",
    ]
    v_joint_covs = [
        "age", "sex_male", "bmi", "asa", "is_emergency", "preop_htn", "preop_dm",
        "t0_egfr", "t0_hb", "t0_cr", "t0_alb", "t0_wbc", "t0_plt",
        "operation_duration_min", "log1p_preop_hosp_days", "used_invasive_art",
        "dept_GS", "dept_TS", "dept_GYN", "approach_Open", "is_organ_transplant",
        "map_mean", "hr_mean", "twa_map_lt65", "end15m_map", "end15m_shock_index",
    ]

    def v_hemo_stable(d: pd.DataFrame) -> np.ndarray:
        return (
            d["twa_map_lt65"].notna() & (d["twa_map_lt65"] <= 0.5) &
            d["end15m_map"].notna() & (d["end15m_map"] >= 65.0)
        ).to_numpy()

    # Primary VitalDB Clean Non-ESRD De Novo Organ Injury (Death OR non-ESRD 7d KDIGO AKI; excludes planned ICU & ESRD!)
    res_v_prim, pred_v_prim = run_cohort_experiment(
        "VitalDB_Clean_DeNovo_OrganInjury", df_v_ecg, E_vital_ecg, valid_vital_ecg, v_aux_wave,
        v_m0_num, v_m0_cat, v_m1_num, v_m1_cat, v_m2_num, v_m2_cat,
        patient_col="subjectid", outcome_col="post_opend_de_novo_organ_injury", test_split_name="test",
        hemo_stable_fn=v_hemo_stable, run_bootstrap=True,
        save_frozen_bundle_path=RES_DIR / "frozen_inference_benchmark_bundle.joblib",
        joint_cov_cols=v_joint_covs,
    )
    pred_v_prim.to_parquet(DATA_LAYERS / "vitaldb_primary_predictions.parquet", index=False)

    # Co-Primary Hard Severe VitalDB Endpoint: In-Hospital Death OR Clean Non-ESRD Stage 2-3 KDIGO AKI
    res_v_severe, pred_v_severe = run_cohort_experiment(
        "VitalDB_Clean_Severe_OrganInjury", df_v_ecg, E_vital_ecg, valid_vital_ecg, v_aux_wave,
        v_m0_num, v_m0_cat, v_m1_num, v_m1_cat, v_m2_num, v_m2_cat,
        patient_col="subjectid", outcome_col="post_opend_severe_organ_injury", test_split_name="test",
        hemo_stable_fn=v_hemo_stable, run_bootstrap=True,
        joint_cov_cols=v_joint_covs,
    )
    pred_v_severe.to_parquet(DATA_LAYERS / "vitaldb_severe_predictions.parquet", index=False)

    # All-Comers Unique Non-ESRD Fallback Sensitivity (includes QC-failed ECG patients falling back to exact M2!)
    res_v_allcomers, pred_v_allcomers = run_cohort_experiment(
        "VitalDB_AllComers_NonESRD_Fallback", df_v_allc, E_vital_allc, valid_vital_allc, v_aux_wave,
        v_m0_num, v_m0_cat, v_m1_num, v_m1_cat, v_m2_num, v_m2_cat,
        patient_col="subjectid", outcome_col="post_opend_de_novo_organ_injury", test_split_name="test",
        hemo_stable_fn=v_hemo_stable, run_bootstrap=True,
        joint_cov_cols=v_joint_covs,
    )
    pred_v_allcomers.to_parquet(DATA_LAYERS / "vitaldb_allcomers_fallback_predictions.parquet", index=False)

    # VitalDB DCA curve on Locked Test (includes fair hyperparameter-matched comparators!)
    te_v = pred_v_prim[pred_v_prim["outer_split"] == "test"]
    dca_v = compute_dca_curve(
        te_v["post_opend_de_novo_organ_injury"].to_numpy(dtype=int),
        {m: te_v[f"p_{m}"].to_numpy() for m in ["M0", "M1", "M2", "M3", "M_naive64", "M_8pc_xgb", "M_8pc_ungated"]},
        np.linspace(0.02, 0.35, 67),
    )
    dca_v.to_csv(DATA_LAYERS / "vitaldb_dca_locked_test.csv", index=False)

    # VitalDB IPOW-Weighted 7d AKI Sensitivity (V8 E30 FIX: use log1p_preop_hosp_days + department/approach in train-only IPOW!)
    ipow_num_cols = [c if c != "preop_hospital_days" else "log1p_preop_hosp_days" for c in v_m1_num] + [
        "dept_GS", "dept_TS", "dept_GYN", "approach_Open", "is_organ_transplant"
    ]
    tr_ipw_mask = (df_v_ecg["outer_split"] == "train").to_numpy()
    imp_ipw = SimpleImputer(strategy="median").fit(df_v_ecg.loc[tr_ipw_mask, ipow_num_cols])
    sc_ipw = StandardScaler().fit(imp_ipw.transform(df_v_ecg.loc[tr_ipw_mask, ipow_num_cols]))
    X_ipw = sc_ipw.transform(imp_ipw.transform(df_v_ecg[ipow_num_cols]))
    p_obs = LogisticRegression(C=0.5, max_iter=1000).fit(
        X_ipw[tr_ipw_mask], df_v_ecg.loc[tr_ipw_mask, "has_postop_cr_7d"]
    ).predict_proba(X_ipw)[:, 1]
    p_obs = np.clip(p_obs, 0.10, 0.98)
    marg_obs = float(df_v_ecg.loc[tr_ipw_mask, "has_postop_cr_7d"].mean())
    df_v_ecg["ipow_weight"] = np.clip(marg_obs / p_obs, 0.25, 4.0)

    def _ipow_max_smd(df_sub: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
        tested = df_sub["has_postop_cr_7d"] == 1
        w = df_sub.loc[tested, "ipow_weight"].to_numpy(dtype=float)
        rows = []
        for col in cols:
            x_all = pd.to_numeric(df_sub[col], errors="coerce").to_numpy(dtype=float)
            x_t = x_all[tested.to_numpy()]
            m_all = np.isfinite(x_all)
            m_t = np.isfinite(x_t)
            if m_all.sum() < 10 or m_t.sum() < 10:
                continue
            mu_all = float(np.mean(x_all[m_all]))
            sd_all = float(np.std(x_all[m_all], ddof=1))
            if sd_all <= 1e-12:
                continue
            mu_u = float(np.mean(x_t[m_t]))
            w_m = w[m_t]
            mu_w = float(np.sum(w_m * x_t[m_t]) / np.sum(w_m))
            rows.append({
                "feature": col,
                "unweighted_abs_smd": abs(mu_u - mu_all) / sd_all,
                "weighted_abs_smd": abs(mu_w - mu_all) / sd_all,
            })
        df_s = pd.DataFrame(rows)
        return {
            "max_unweighted_abs_smd": round(float(df_s["unweighted_abs_smd"].max()), 4),
            "max_weighted_abs_smd": round(float(df_s["weighted_abs_smd"].max()), 4),
            "n_weighted_ge_010": int((df_s["weighted_abs_smd"] >= 0.10).sum()),
            "worst_weighted_feature": str(df_s.loc[df_s["weighted_abs_smd"].idxmax(), "feature"]),
        }

    ipow_balance_overall = _ipow_max_smd(df_v_ecg, ipow_num_cols)
    ipow_balance_test = _ipow_max_smd(df_v_ecg[df_v_ecg["outer_split"] == "test"], ipow_num_cols)
    print(f"  VitalDB IPOW Balance: overall={ipow_balance_overall} | test={ipow_balance_test}")

    tested_mask = (df_v_ecg["has_postop_cr_7d"] == 1).to_numpy()
    res_v_aki_ipow, _ = run_cohort_experiment(
        "VitalDB_Postop_7d_AKI_IPOW", df_v_ecg.loc[tested_mask].reset_index(drop=True),
        E_vital_ecg[tested_mask], valid_vital_ecg[tested_mask], v_aux_wave,
        v_m0_num, v_m0_cat, v_m1_num, v_m1_cat, v_m2_num, v_m2_cat,
        patient_col="subjectid", outcome_col="postop_aki_7d", test_split_name="test",
        hemo_stable_fn=v_hemo_stable, sample_weight_col="ipow_weight", run_bootstrap=True,
        joint_cov_cols=v_joint_covs,
    )
    res_v_aki_ipow["ipow_balance_overall"] = ipow_balance_overall
    res_v_aki_ipow["ipow_balance_locked_test"] = ipow_balance_test

    # Secondary Non-Transplant Escalation (excludes organ transplants with protocolized ICU admission!)
    nontx_mask = (df_v_ecg["is_organ_transplant"] == 0).to_numpy()
    res_v_nontx, _ = run_cohort_experiment(
        "VitalDB_NonTransplant_Escalation", df_v_ecg.loc[nontx_mask].reset_index(drop=True),
        E_vital_ecg[nontx_mask], valid_vital_ecg[nontx_mask], v_aux_wave,
        v_m0_num, v_m0_cat, v_m1_num, v_m1_cat, v_m2_num, v_m2_cat,
        patient_col="subjectid", outcome_col="post_opend_nontx_escalation", test_split_name="test",
        hemo_stable_fn=v_hemo_stable, run_bootstrap=True,
        joint_cov_cols=[c for c in v_joint_covs if c != "is_organ_transplant"],
    )

    # Sensitivity adding static charted fluid/blood/vasopressor totals
    static_intraop = ["intraop_ebl", "intraop_uo", "intraop_rbc", "intraop_crystalloid", "intraop_colloid", "intraop_eph", "intraop_phe"]
    res_v_fluid_sens, _ = run_cohort_experiment(
        "VitalDB_Sensitivity_With_Charted_Totals", df_v_ecg, E_vital_ecg, valid_vital_ecg, v_aux_wave,
        v_m0_num, v_m0_cat, [*v_m1_num, *static_intraop], v_m1_cat, [*v_m2_num, *static_intraop], v_m2_cat,
        patient_col="subjectid", outcome_col="post_opend_de_novo_organ_injury", test_split_name="test",
        hemo_stable_fn=v_hemo_stable, run_bootstrap=False,
        joint_cov_cols=v_joint_covs,
    )

    # =========================================================================
    # 2. COHORT 2: MIMIC-IV + MIMIC-IV-ECG CLEAN OPEN CARDIAC 24h ICU HANDOVER
    # =========================================================================
    df_m = pd.read_parquet(MIMIC_DIR / "mimic_handover_clean_master.parquet")
    m_emb_cols = [f"embedding_{j:04d}" for j in range(1024)]
    E_mimic = df_m[m_emb_cols].fillna(0.0).to_numpy(dtype=np.float32)
    valid_mimic = df_m["ecg_embedded_ok"].fillna(0).to_numpy(dtype=int)
    df_m_tab = df_m.drop(columns=m_emb_cols).copy()

    m_m0_num = [
        "age_at_admit", "sex_male", "race_white", "race_black", "race_asian", "race_hispanic",
        "htn", "dm", "ckd", "copd", "pad", "prior_mi", "prior_cabg_pci", "chf", "dyslipidemia", "smoking", "prior_af",
        "proc_CABG", "proc_Valve", "proc_CABG_Valve", "proc_Aortic", "proc_OtherCardiac", "pre_t0_base_cr",
    ]
    m_m1_num = [
        *m_m0_num,
        "hr_mean", "sbp_mean", "dbp_mean", "map_mean", "spo2_mean", "rr_mean", "temp_mean",
        "lactate_mean", "lactate_max", "lactate_last",
        "hemoglobin_min", "hemoglobin_mean", "wbc_max", "wbc_mean", "platelets_min", "platelets_mean",
        "bun_max", "bun_mean", "creatinine_max", "creatinine_mean", "creatinine_last",
        "glucose_max", "ph_min", "bicarb_min", "potassium_min", "potassium_max", "sodium_min", "sodium_max",
    ]
    m_m2_num = [
        *m_m1_num,
        "hr_min", "hr_max", "hr_std", "sbp_min", "sbp_max", "dbp_min", "dbp_max",
        "map_min", "map_max", "map_std", "spo2_min", "rr_max", "temp_min", "temp_max",
        "twa_map_lt65", "hours_map_lt65",
        "end6h_hr_mean", "end6h_map_mean", "end6h_sbp_mean", "end6h_shock_index", "end6h_pulse_pressure",
    ]
    m_aux_wave = ["embedding_l2_norm", "ecg_lead_i_fallback"]
    m_joint_covs = [
        "age_at_admit", "sex_male", "htn", "dm", "ckd", "copd", "chf", "prior_af",
        "proc_CABG", "proc_Valve", "proc_CABG_Valve", "proc_Aortic",
        "pre_t0_base_cr", "creatinine_last", "lactate_max", "hemoglobin_min",
        "platelets_min", "wbc_max", "ph_min", "bicarb_min",
        "hr_mean", "map_mean", "spo2_mean", "twa_map_lt65", "end6h_map_mean", "end6h_shock_index",
    ]

    def m_hemo_stable(d: pd.DataFrame) -> np.ndarray:
        return (
            d["twa_map_lt65"].notna() & (d["twa_map_lt65"] <= 0.5) &
            d["end6h_map_mean"].notna() & (d["end6h_map_mean"] >= 65.0)
        ).to_numpy()

    # Primary MIMIC Experiment: Clean Open Cardiac Surgery Post-T0 30d MAKE-30 (V8 stratified split!)
    res_m_prim, pred_m_prim = run_cohort_experiment(
        "MIMIC_Clean_OpenCardiac_MAKE30", df_m_tab, E_mimic, valid_mimic, m_aux_wave,
        m_m0_num, [], m_m1_num, [], m_m2_num, [],
        patient_col="subject_id", outcome_col="post_t0_major_adverse_30d", test_split_name="test",
        hemo_stable_fn=m_hemo_stable, run_bootstrap=True,
        save_frozen_bundle_path=RES_DIR / "mimic_frozen_inference_benchmark_bundle.joblib",
        joint_cov_cols=m_joint_covs,
    )
    te_m = pred_m_prim[pred_m_prim["outer_split"] == "test"]
    oot_m = pred_m_prim[pred_m_prim["outer_split"].isin(["cal", "test"])]
    prim_q75_m = float(res_m_prim["locked_thresholds_from_train"]["waveform_q75_score"])
    res_m_prim["blindspot_locked_test_mortality30d_using_primary_wave"] = evaluate_blindspot_stratification(
        te_m, "death_post_t0_30d", "p_M1", "s_waveform", m_hemo_stable(te_m), prim_q75_m, joint_cov_cols=m_joint_covs
    )
    res_m_prim["blindspot_out_of_train_mortality30d_using_primary_wave"] = evaluate_blindspot_stratification(
        oot_m, "death_post_t0_30d", "p_M1", "s_waveform", m_hemo_stable(oot_m), prim_q75_m, joint_cov_cols=m_joint_covs
    )
    pred_m_prim.to_parquet(DATA_LAYERS / "mimic_primary_predictions.parquet", index=False)

    dca_m = compute_dca_curve(
        te_m["post_t0_major_adverse_30d"].to_numpy(dtype=int),
        {m: te_m[f"p_{m}"].to_numpy() for m in ["M0", "M1", "M2", "M3", "M_naive64", "M_8pc_xgb", "M_8pc_ungated"]},
        np.linspace(0.02, 0.35, 67),
    )
    dca_m.to_csv(DATA_LAYERS / "mimic_dca_locked_test.csv", index=False)

    # Co-Primary MIMIC Hard Mortality Endpoint: Post-T0 30-day All-Cause Mortality
    res_m_death, pred_m_death = run_cohort_experiment(
        "MIMIC_Clean_OpenCardiac_Mortality30d", df_m_tab, E_mimic, valid_mimic, m_aux_wave,
        m_m0_num, [], m_m1_num, [], m_m2_num, [],
        patient_col="subject_id", outcome_col="death_post_t0_30d", test_split_name="test",
        hemo_stable_fn=m_hemo_stable, run_bootstrap=True,
        joint_cov_cols=m_joint_covs,
    )
    pred_m_death.to_parquet(DATA_LAYERS / "mimic_mortality30d_predictions.parquet", index=False)

    # Secondary MIMIC Endpoint: Strictly Post-T0 Incident KDIGO AKI (among patients free of Stage>=1 AKI at T0)
    aki_free_mask = (df_m_tab["already_aki_stage1_at_t0"] == 0).to_numpy()
    res_m_inc_aki, _ = run_cohort_experiment(
        "MIMIC_Clean_PostT0_Incident_AKI", df_m_tab.loc[aki_free_mask].reset_index(drop=True),
        E_mimic[aki_free_mask], valid_mimic[aki_free_mask], m_aux_wave,
        m_m0_num, [], m_m1_num, [], m_m2_num, [],
        patient_col="subject_id", outcome_col="post_t0_incident_aki", test_split_name="test",
        hemo_stable_fn=m_hemo_stable, run_bootstrap=True,
        joint_cov_cols=m_joint_covs,
    )

    # Secondary Era-Shift Sensitivity: Train/Cal in 2008-2016 -> Evaluate on 2017-2019 (explicitly preserving anchor_year_group era check!)
    from sklearn.model_selection import StratifiedShuffleSplit
    df_m_era = df_m_tab.copy()
    is_late_era = df_m_era["legacy_era_split"] == "era_2017_2019"
    dev_pos = np.where(~is_late_era.to_numpy())[0]
    sss_era = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_r, ca_r = next(sss_era.split(df_m_era.iloc[dev_pos], df_m_era.iloc[dev_pos]["post_t0_major_adverse_30d"]))
    era_split = np.full(len(df_m_era), "test_era", dtype=object)
    era_split[dev_pos[tr_r]] = "train"
    era_split[dev_pos[ca_r]] = "cal"
    df_m_era["outer_split"] = era_split
    res_m_era, _ = run_cohort_experiment(
        "MIMIC_2017_2019_Era_Sensitivity", df_m_era, E_mimic, valid_mimic, m_aux_wave,
        m_m0_num, [], m_m1_num, [], m_m2_num, [],
        patient_col="subject_id", outcome_col="post_t0_major_adverse_30d", test_split_name="test_era",
        hemo_stable_fn=m_hemo_stable, run_bootstrap=True,
        joint_cov_cols=m_joint_covs,
    )

    # Leave-One-Department/Procedure-Out Stability Check on Locked Test
    lodo_rows = []
    for dept, g in te_v.groupby("department"):
        rem = te_v[te_v["department"] != dept]
        if rem["post_opend_de_novo_organ_injury"].sum() >= 10:
            lodo_rows.append({
                "cohort": "VitalDB", "left_out": str(dept), "n_rem": int(len(rem)),
                "auroc_M1": float(roc_auc_score(rem["post_opend_de_novo_organ_injury"], rem["p_M1"])),
                "auroc_M3": float(roc_auc_score(rem["post_opend_de_novo_organ_injury"], rem["p_M3"])),
                "rpv_M3_vs_M1": float(log_loss(rem["post_opend_de_novo_organ_injury"], clip_prob(rem["p_M1"])) - log_loss(rem["post_opend_de_novo_organ_injury"], clip_prob(rem["p_M3"]))),
            })
    for proc, g in te_m.groupby("procedure_type"):
        rem = te_m[te_m["procedure_type"] != proc]
        if rem["post_t0_major_adverse_30d"].sum() >= 10:
            lodo_rows.append({
                "cohort": "MIMIC-IV", "left_out": str(proc), "n_rem": int(len(rem)),
                "auroc_M1": float(roc_auc_score(rem["post_t0_major_adverse_30d"], rem["p_M1"])),
                "auroc_M3": float(roc_auc_score(rem["post_t0_major_adverse_30d"], rem["p_M3"])),
                "rpv_M3_vs_M1": float(log_loss(rem["post_t0_major_adverse_30d"], clip_prob(rem["p_M1"])) - log_loss(rem["post_t0_major_adverse_30d"], clip_prob(rem["p_M3"]))),
            })
    pd.DataFrame(lodo_rows).to_csv(DATA_LAYERS / "leave_one_group_out_stability.csv", index=False)

    master_results = {
        "version": "V8_CLEAN_G05_G36_REMEDIATED",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_seconds": round(time.time() - t0_all, 2),
        "vitaldb_primary_de_novo_organ_injury": res_v_prim,
        "vitaldb_coprimary_severe_organ_injury": res_v_severe,
        "vitaldb_allcomers_nonesrd_fallback": res_v_allcomers,
        "vitaldb_postop_7d_aki_ipow": res_v_aki_ipow,
        "vitaldb_nontransplant_escalation": res_v_nontx,
        "vitaldb_sensitivity_with_charted_totals": res_v_fluid_sens,
        "mimic_primary_major_adverse_30d": res_m_prim,
        "mimic_coprimary_mortality_30d": res_m_death,
        "mimic_post_t0_incident_aki": res_m_inc_aki,
        "mimic_era_2017_2019_sensitivity": res_m_era,
        "leave_one_group_out_stability": lodo_rows,
    }
    out_json = RES_DIR / "MASTER_ROUTEA_RESULTS_LOCKED.json"
    out_json.write_text(json.dumps(master_results, indent=2) + "\n")
    print(f"\n✅ Saved complete V8 locked modeling results to {out_json} in {master_results['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
