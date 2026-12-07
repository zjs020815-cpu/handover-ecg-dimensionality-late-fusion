#!/usr/bin/env python3
"""
v10_01_recompute_pure8pc_ssot.py

Master V10 Single-Source-of-Truth (SSOT) recomputation engine for Study 43:
  - Target Track: Elsevier Medical Informatics (CMPB -> JBI -> IJMI, 0 APC)
  - Feature Harmonization (Option 2): Upgrades VitalDB primary s_waveform to
    PURE 8-PC ECGFounder morphology (zero HRV, zero intraoperative drift),
    harmonizing both cohorts onto a pure pretrained ECGFounder morphology probe.
  - Preserves exact locked Stage 0/1/2 and PCA-concatenation comparators
    (which have 0.0% dependence on VitalDB auxiliary HRV features) while
    recomputing VitalDB Pure 8-PC s_waveform, late-fusion M3/M1_ECG/Ungated,
    unified-seed (seed=42) 2,000-replicate paired bootstraps, exact integer
    triage budgets, DCA integrated net benefits, exact Firth penalized logistic
    regression (profile penalized likelihood 95% CIs & PLRT P), reproducible
    true leverage-inflated HC3 (exported for R sandwich cross-verification),
    Stage 2 logit adjustment, 8-covariate clinical DAG (+ terminal HR), formal
    normotension x s_waveform interaction tests, VitalDB tested-only & IPOW
    normotensive regressions, 4-arm VitalDB feature ablation, HRV fragmentation
    diagnostics, MIMIC comorbidity/rhythm/vasopressor/lead-time stress tests,
    extended calibration-gate gamma grid [0, 5.0] + 200 calibration bootstraps,
    and all V10 figure data layers and publication tables.

All original handoff and credentialed addon directories are opened STRICTLY READ-ONLY.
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

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2, fisher_exact, mannwhitneyu, norm, spearmanr
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from v10_stats_helpers import (  # noqa: E402
    build_joint_design,
    clip_prob,
    fit_firth_logit,
    fit_mle_and_sandwiches,
    safe_logit,
    sanitize_json,
)

# Read-only source directories (auto-resolved relative to script location; override via env)
_DEFAULT_ROOT = SCRIPT_DIR.parent.parent
V10_ROOT = Path(os.environ.get("STUDY43_V10_ROOT", str(_DEFAULT_ROOT)))
ADDON_DIR = Path(os.environ.get(
    "STUDY43_ADDON_DIR",
    str(V10_ROOT.parent / "Study43_Local_Recompute_Data_Addon"),
))
V9_HANDOFF_DIR = Path(os.environ.get(
    "STUDY43_V9_HANDOFF_DIR",
    str(V10_ROOT.parent / "Study43_Windows_Handoff_20261205"),
))

RES_OUT = V10_ROOT / "05_LOCKED_TABLES_AND_RESULTS" / "results_locked"
DL_OUT = V10_ROOT / "05_LOCKED_TABLES_AND_RESULTS" / "data_layers_csv"
TBL_OUT = V10_ROOT / "05_LOCKED_TABLES_AND_RESULTS" / "tables"
PARQ_OUT = V10_ROOT / "05_LOCKED_TABLES_AND_RESULTS" / "v10_predictions_local"
RCHK_OUT = V10_ROOT / "05_LOCKED_TABLES_AND_RESULTS" / "r_hc3_verify_v10"

for d in (RES_OUT, DL_OUT, TBL_OUT, PARQ_OUT, RCHK_OUT):
    d.mkdir(parents=True, exist_ok=True)


# =============================================================================
# CORE METRICS, BOOTSTRAP, PROBE, FUSION, AND TRIAGE HELPERS
# =============================================================================
def binary_entropy(y: np.ndarray) -> float:
    p = float(np.mean(y))
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * math.log(p) - (1.0 - p) * math.log(1.0 - p))


def calibration_intercept_slope(y: np.ndarray, p: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, float]:
    lp = safe_logit(p)
    try:
        m_citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp, freq_weights=weights).fit(disp=0)
        citl = float(m_citl.params[0])
        m_sl = sm.GLM(y, np.column_stack([np.ones(len(y)), lp]), family=sm.families.Binomial(), freq_weights=weights).fit(disp=0)
        slope = float(m_sl.params[1])
        return citl, slope
    except Exception:
        return float("nan"), float("nan")


def compute_metrics(y: np.ndarray, p: np.ndarray, weights: np.ndarray | None = None) -> dict[str, Any]:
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


def compute_triage_exact_pct(y: np.ndarray, p: np.ndarray, pct_int: int) -> dict[str, Any]:
    """Unified exact integer budget function eliminating 155-vs-154 floating-point drift."""
    frac = pct_int / 100.0
    k = max(1, int(round(len(y) * frac)))
    order = np.argsort(-p, kind="mergesort")
    tp = int(np.sum(y[order[:k]] == 1))
    tot_pos = max(1, int(np.sum(y == 1)))
    sens = float(tp / tot_pos)
    ppv = float(tp / k)
    nne = float(1.0 / ppv) if ppv > 0 else float("nan")
    captured_per_1000 = float(tp / len(y) * 1000.0)
    return {
        "capacity_pct": int(pct_int),
        "top_frac": frac,
        "n_flagged": int(k),
        "tp": int(tp),
        "sensitivity": sens,
        "sensitivity_pct": 100.0 * sens,
        "ppv": ppv,
        "ppv_pct": 100.0 * ppv,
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


def compute_inb(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> float:
    n = float(len(y))
    nbs = []
    for pt in thresholds:
        w = pt / (1.0 - pt)
        pred = p >= pt
        tp = float(np.sum(pred & (y == 1)))
        fp = float(np.sum(pred & (y == 0)))
        nbs.append((tp / n) - (fp / n) * w)
    return float(np.mean(nbs))


def compute_continuous_nri_idi(y: np.ndarray, p_ref: np.ndarray, p_new: np.ndarray) -> dict[str, float]:
    ev = y == 1
    nev = y == 0
    up_ev = float(np.mean(p_new[ev] > p_ref[ev]) - np.mean(p_new[ev] < p_ref[ev]))
    down_nev = float(np.mean(p_new[nev] < p_ref[nev]) - np.mean(p_new[nev] > p_ref[nev]))
    c_nri = up_ev + down_nev
    idi = float((np.mean(p_new[ev]) - np.mean(p_ref[ev])) - (np.mean(p_new[nev]) - np.mean(p_ref[nev])))
    return {"cNRI": c_nri, "cNRI_events": up_ev, "cNRI_nonevents": down_nev, "IDI": idi}


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1.0 + (z ** 2) / n
    ctr = (p + (z ** 2) / (2.0 * n)) / den
    hlf = (z * math.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)) / den
    return (max(0.0, ctr - hlf), min(1.0, ctr + hlf))


def fmt_med_iqr(s: pd.Series, digits: int = 1) -> str:
    v = pd.to_numeric(s, errors="coerce").dropna().astype(float)
    if len(v) == 0:
        return "—"
    q25, q50, q75 = np.quantile(v, [0.25, 0.50, 0.75])
    return f"{q50:.{digits}f} ({q25:.{digits}f}–{q75:.{digits}f})"


def fmt_n_pct(s: pd.Series) -> str:
    v = pd.to_numeric(s, errors="coerce").dropna().astype(int)
    k = int(v.sum())
    n = max(1, len(v))
    return f"{k:,} ({100.0 * k / n:.1f}%)"


def paired_bootstrap_suite(
    df_eval: pd.DataFrame,
    patient_col: str,
    y_col: str,
    contrasts: list[tuple[str, str, str]],
    n_boot: int = 2000,
    seed: int = 42,
    weight_col: str | None = None,
) -> dict[str, Any]:
    """
    Unified patient-cluster bootstrap using IDENTICAL 2,000 draws across all
    contrasts within a cohort, guaranteeing exact consistency when M3 == M2.
    Also computes DCA 10%-20% iNB and 10% fixed NB contrasts.
    """
    rng = np.random.default_rng(seed)
    pids = df_eval[patient_col].astype(str).unique()
    groups = {pid: g.index.to_numpy() for pid, g in df_eval.groupby(df_eval[patient_col].astype(str), sort=False)}
    y_full = df_eval[y_col].to_numpy(dtype=int)
    w_full = df_eval[weight_col].to_numpy(dtype=float) if weight_col else None
    h_full = binary_entropy(y_full)
    dca_grid_10_20 = np.linspace(0.10, 0.20, 21)

    # Pre-draw valid bootstrap indices once
    boot_indices: list[np.ndarray] = []
    for _ in range(n_boot):
        drawn = rng.choice(pids, size=len(pids), replace=True)
        idx = np.concatenate([groups[pid] for pid in drawn])
        yb = y_full[idx]
        if yb.sum() < 3 or yb.sum() == len(yb):
            continue
        boot_indices.append(idx)

    # Pre-cache per-model clipped probabilities
    all_cols = sorted(set([c for _, r, n in contrasts for c in (r, n)]))
    p_map = {col: clip_prob(df_eval[col].to_numpy()) for col in all_cols}

    # Precompute single-model bootstrap metrics once
    model_auc_b: dict[str, np.ndarray] = {}
    model_auprc_b: dict[str, np.ndarray] = {}
    model_brier_b: dict[str, np.ndarray] = {}
    model_ll_b: dict[str, np.ndarray] = {}
    model_inb_b: dict[str, np.ndarray] = {}
    model_nb10_b: dict[str, np.ndarray] = {}
    nb_draws = len(boot_indices)
    h_b = np.empty(nb_draws, dtype=float)
    for bi, idx in enumerate(boot_indices):
        h_b[bi] = binary_entropy(y_full[idx])

    for col in all_cols:
        p = p_map[col]
        aucs = np.empty(nb_draws, dtype=float)
        auprcs = np.empty(nb_draws, dtype=float)
        briers = np.empty(nb_draws, dtype=float)
        lls = np.empty(nb_draws, dtype=float)
        inbs = np.empty(nb_draws, dtype=float)
        nb10s = np.empty(nb_draws, dtype=float)
        for bi, idx in enumerate(boot_indices):
            yb = y_full[idx]
            pb = p[idx]
            wb = w_full[idx] if w_full is not None else None
            aucs[bi] = roc_auc_score(yb, pb, sample_weight=wb)
            auprcs[bi] = average_precision_score(yb, pb, sample_weight=wb)
            briers[bi] = brier_score_loss(yb, pb, sample_weight=wb)
            lls[bi] = log_loss(yb, pb, sample_weight=wb)
            inbs[bi] = compute_inb(yb, pb, dca_grid_10_20)
            nb10s[bi] = compute_inb(yb, pb, np.array([0.10]))
        model_auc_b[col] = aucs
        model_auprc_b[col] = auprcs
        model_brier_b[col] = briers
        model_ll_b[col] = lls
        model_inb_b[col] = inbs
        model_nb10_b[col] = nb10s

    def _ci_p(arr: np.ndarray, pt: float) -> dict[str, float]:
        if np.all(np.abs(arr) <= 1e-15) and abs(pt) <= 1e-15:
            return {"est": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_boot": 1.0}
        lo, hi = float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))
        p_pos = float(np.mean(arr <= 0.0))
        p_neg = float(np.mean(arr >= 0.0))
        pval = min(1.0, 2.0 * min(p_pos, p_neg))
        return {"est": float(pt), "ci_lo": lo, "ci_hi": hi, "p_boot": float(pval)}

    out: dict[str, Any] = {}
    for cname, ref_col, new_col in contrasts:
        p0, p1 = p_map[ref_col], p_map[new_col]
        pt_dauc = float(roc_auc_score(y_full, p1, sample_weight=w_full) - roc_auc_score(y_full, p0, sample_weight=w_full))
        pt_dauprc = float(average_precision_score(y_full, p1, sample_weight=w_full) - average_precision_score(y_full, p0, sample_weight=w_full))
        pt_dbrier = float(brier_score_loss(y_full, p0, sample_weight=w_full) - brier_score_loss(y_full, p1, sample_weight=w_full))
        pt_rpv = float(log_loss(y_full, p0, sample_weight=w_full) - log_loss(y_full, p1, sample_weight=w_full))
        pt_rpv_n = float(pt_rpv / h_full) if h_full > 0 else 0.0
        nri_pt = compute_continuous_nri_idi(y_full, p0, p1)
        pt_inb_ref = compute_inb(y_full, p0, dca_grid_10_20)
        pt_inb_new = compute_inb(y_full, p1, dca_grid_10_20)
        pt_dinb = pt_inb_new - pt_inb_ref
        pt_nb10_ref = compute_inb(y_full, p0, np.array([0.10]))
        pt_nb10_new = compute_inb(y_full, p1, np.array([0.10]))
        pt_dnb10 = pt_nb10_new - pt_nb10_ref

        d_nri = np.empty(nb_draws, dtype=float)
        d_idi = np.empty(nb_draws, dtype=float)
        if np.all(np.abs(p1 - p0) <= 1e-15):
            d_nri[:] = 0.0
            d_idi[:] = 0.0
        else:
            for bi, idx in enumerate(boot_indices):
                ni = compute_continuous_nri_idi(y_full[idx], p0[idx], p1[idx])
                d_nri[bi] = ni["cNRI"]
                d_idi[bi] = ni["IDI"]

        d_auc = model_auc_b[new_col] - model_auc_b[ref_col]
        d_auprc = model_auprc_b[new_col] - model_auprc_b[ref_col]
        d_brier = model_brier_b[ref_col] - model_brier_b[new_col]
        d_rpv = model_ll_b[ref_col] - model_ll_b[new_col]
        d_rpv_n = d_rpv / h_b
        d_inb = model_inb_b[new_col] - model_inb_b[ref_col]
        d_nb10 = model_nb10_b[new_col] - model_nb10_b[ref_col]

        out[cname] = {
            "auroc_ref_ci": [float(np.quantile(model_auc_b[ref_col], 0.025)), float(np.quantile(model_auc_b[ref_col], 0.975))],
            "auroc_new_ci": [float(np.quantile(model_auc_b[new_col], 0.025)), float(np.quantile(model_auc_b[new_col], 0.975))],
            "delta_auroc": _ci_p(d_auc, pt_dauc),
            "delta_auprc": _ci_p(d_auprc, pt_dauprc),
            "brier_reduction": _ci_p(d_brier, pt_dbrier),
            "rpv_nats": _ci_p(d_rpv, pt_rpv),
            "rpv_entropy_norm": _ci_p(d_rpv_n, pt_rpv_n),
            "cNRI": _ci_p(d_nri, nri_pt["cNRI"]),
            "IDI": _ci_p(d_idi, nri_pt["IDI"]),
            "inb_10_20_ref_per100": float(100.0 * pt_inb_ref),
            "inb_10_20_new_per100": float(100.0 * pt_inb_new),
            "delta_inb_10_20_per1000": _ci_p(1000.0 * d_inb, 1000.0 * pt_dinb),
            "nb_10_ref_per100": float(100.0 * pt_nb10_ref),
            "nb_10_new_per100": float(100.0 * pt_nb10_new),
            "delta_nb_10_per1000": _ci_p(1000.0 * d_nb10, 1000.0 * pt_dnb10),
        }
    return out


def fit_crossfitted_ecg_probe(
    E_tr: np.ndarray, valid_tr: np.ndarray, y_tr: np.ndarray, groups_tr: np.ndarray,
    E_ca: np.ndarray, valid_ca: np.ndarray,
    E_te: np.ndarray, valid_te: np.ndarray,
    aux_tr: np.ndarray | None = None,
    aux_ca: np.ndarray | None = None,
    aux_te: np.ndarray | None = None,
    k_pca: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Patient-grouped 5-fold cross-fitted L2 ECGFounder probe (exact inner GroupKFold(4))."""
    gkf = GroupKFold(n_splits=5)
    oof_score = np.zeros(len(y_tr), dtype=np.float64)
    ca_scores, te_scores = [], []
    prior_logit = safe_logit(np.array([np.mean(y_tr)]))[0]
    Cs = np.logspace(-3.5, -0.5, 10)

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
                lr_in.fit(F_tr[itr], inner_y[itr])
                pr_in = clip_prob(lr_in.predict_proba(F_tr[iva])[:, 1])
                fold_lls.append(float(log_loss(inner_y[iva], pr_in)))
            if fold_lls and float(np.mean(fold_lls)) < best_ll:
                best_ll = float(np.mean(fold_lls))
                best_c = float(c_val)
        probe = LogisticRegression(C=best_c, penalty="l2", max_iter=1000, random_state=42)
        probe.fit(F_tr, inner_y)

        s_va = safe_logit(probe.predict_proba(F_va)[:, 1]) - prior_logit
        s_va[valid_tr[va_i] == 0] = 0.0
        oof_score[va_i] = s_va

        s_ca = safe_logit(probe.predict_proba(F_ca)[:, 1]) - prior_logit
        s_ca[valid_ca == 0] = 0.0
        ca_scores.append(s_ca)

        s_te = safe_logit(probe.predict_proba(F_te)[:, 1]) - prior_logit
        s_te[valid_te == 0] = 0.0
        te_scores.append(s_te)

    return oof_score, np.mean(ca_scores, axis=0), np.mean(te_scores, axis=0)


def fuse_stacked_calibrated(
    p_clin_tr: np.ndarray, s_wave_tr: np.ndarray, valid_tr: np.ndarray, y_tr: np.ndarray,
    p_clin_ca: np.ndarray, s_wave_ca: np.ndarray, valid_ca: np.ndarray, y_ca: np.ndarray,
    p_clin_te: np.ndarray, s_wave_te: np.ndarray, valid_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    lp_tr = safe_logit(p_clin_tr)
    lp_ca = safe_logit(p_clin_ca)
    lp_te = safe_logit(p_clin_te)

    def _nll_tr(theta: np.ndarray) -> float:
        b0, bc, bw = theta
        eta = np.clip(b0 + bc * lp_tr + bw * s_wave_tr, -30.0, 30.0)
        pr = expit(eta)
        return float(-np.mean(y_tr * np.log(np.clip(pr, 1e-12, 1.0)) + (1.0 - y_tr) * np.log(np.clip(1.0 - pr, 1e-12, 1.0))) + 0.02 * (bw ** 2))

    res_tr = minimize(_nll_tr, x0=np.array([0.0, 1.0, 0.2]), bounds=[(None, None), (0.2, 3.0), (0.0, 3.0)], method="L-BFGS-B")
    b0_base, b_clin, b_wave_raw = float(res_tr.x[0]), float(res_tr.x[1]), float(res_tr.x[2])

    def _apply_gate(p_c: np.ndarray, lp_c: np.ndarray, s_w: np.ndarray, v_m: np.ndarray, b0: float, bc: float, bw: float, gamma_val: float) -> np.ndarray:
        if gamma_val == 0.0 or bw <= 1e-12:
            return p_c.copy()
        pr = clip_prob(expit(b0 + bc * lp_c + bw * s_w))
        return np.where(v_m == 1, pr, p_c)

    p_ug_tr = _apply_gate(p_clin_tr, lp_tr, s_wave_tr, valid_tr, b0_base, b_clin, b_wave_raw, 1.0)
    p_ug_ca = _apply_gate(p_clin_ca, lp_ca, s_wave_ca, valid_ca, b0_base, b_clin, b_wave_raw, 1.0)
    p_ug_te = _apply_gate(p_clin_te, lp_te, s_wave_te, valid_te, b0_base, b_clin, b_wave_raw, 1.0)

    best_ca_ll = float(log_loss(y_ca, p_clin_ca))
    best_params = (0.0, 1.0, 0.0, 0.0)
    cal_search_invoked = False
    if b_wave_raw > 1e-12:
        cal_search_invoked = True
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
        "raw_train_intercept": b0_base,
        "raw_train_beta_clin": b_clin,
        "raw_train_beta_wave": b_wave_raw,
        "cal_search_invoked": cal_search_invoked,
        "k_pca_locked": 8,
    }
    return p_tr, p_ca, p_te, p_ug_tr, p_ug_ca, p_ug_te, coefs


def run_gamma_grid_audit(df: pd.DataFrame, y_col: str, valid_col: str, s_col: str = "s_waveform", n_boot: int = 200) -> dict[str, Any]:
    tr = df[df["outer_split"] == "train"]
    ca = df[df["outer_split"] == "cal"]
    te = df[df["outer_split"] == "test"]
    lp_tr, y_tr, s_tr = safe_logit(tr["p_M2"].to_numpy()), tr[y_col].to_numpy(dtype=int), tr[s_col].to_numpy(dtype=float)
    lp_ca, y_ca, s_ca, p2_ca = safe_logit(ca["p_M2"].to_numpy()), ca[y_col].to_numpy(dtype=int), ca[s_col].to_numpy(dtype=float), clip_prob(ca["p_M2"].to_numpy())
    lp_te, y_te, s_te, p2_te = safe_logit(te["p_M2"].to_numpy()), te[y_col].to_numpy(dtype=int), te[s_col].to_numpy(dtype=float), clip_prob(te["p_M2"].to_numpy())
    v_ca = ca[valid_col].to_numpy(dtype=int) if valid_col in ca.columns else np.ones(len(ca), dtype=int)
    v_te = te[valid_col].to_numpy(dtype=int) if valid_col in te.columns else np.ones(len(te), dtype=int)

    def _nll(theta):
        b0, bc, bw = theta
        pr = expit(np.clip(b0 + bc * lp_tr + bw * s_tr, -30, 30))
        return float(-np.mean(y_tr * np.log(np.clip(pr, 1e-12, 1.0)) + (1 - y_tr) * np.log(np.clip(1 - pr, 1e-12, 1.0))) + 0.02 * (bw ** 2))

    res = minimize(_nll, np.array([0.0, 1.0, 0.2]), bounds=[(None, None), (0.2, 3.0), (0.0, 3.0)], method="L-BFGS-B")
    b0, bc, bw_raw = [float(x) for x in res.x]

    grid = [0.0, 0.15, 0.30, 0.50, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    curve = []
    for g in grid:
        if g == 0.0 or bw_raw <= 1e-12:
            pc, pt = p2_ca, p2_te
        else:
            pc = np.where(v_ca == 1, clip_prob(expit(b0 + bc * lp_ca + g * bw_raw * s_ca)), p2_ca)
            pt = np.where(v_te == 1, clip_prob(expit(b0 + bc * lp_te + g * bw_raw * s_te)), p2_te)
        curve.append({
            "gamma": g,
            "eff_beta_wave": float(g * bw_raw),
            "cal_log_loss": float(log_loss(y_ca, pc)),
            "test_log_loss": float(log_loss(y_te, pt)),
            "test_auroc": float(roc_auc_score(y_te, pt)),
        })

    rng = np.random.default_rng(2026)
    g_orig = [0.0, 0.15, 0.30, 0.50, 0.75, 1.0, 1.25]
    chosen_orig, chosen_ext = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_ca), size=len(y_ca))
        if y_ca[idx].sum() < 2 or y_ca[idx].sum() == len(idx):
            continue
        if bw_raw <= 1e-12:
            chosen_orig.append(0.0)
            chosen_ext.append(0.0)
            continue
        for g_list, store in [(g_orig, chosen_orig), (grid, chosen_ext)]:
            best_ll = float(log_loss(y_ca[idx], p2_ca[idx]))
            best_g = 0.0
            for g in g_list[1:]:
                pc = np.where(v_ca[idx] == 1, clip_prob(expit(b0 + bc * lp_ca[idx] + g * bw_raw * s_ca[idx])), p2_ca[idx])
                ll = float(log_loss(y_ca[idx], pc))
                if ll < best_ll - 1e-7:
                    best_ll = ll
                    best_g = g
            store.append(best_g)

    def _dist(arr: list[float]) -> dict[str, int]:
        vals, cnts = np.unique(arr, return_counts=True)
        return {f"{v:.2f}": int(c) for v, c in zip(vals, cnts)}

    return {
        "raw_train_intercept": b0,
        "raw_train_beta_clin": bc,
        "raw_train_beta_wave": bw_raw,
        "cal_search_invoked": bool(bw_raw > 1e-12),
        "curve": curve,
        "boot_n": len(chosen_orig),
        "boot_dist_orig_0_125": _dist(chosen_orig),
        "boot_dist_ext_0_500": _dist(chosen_ext),
        "pct_hit_upper_125": round(100.0 * float(np.mean(np.isclose(chosen_orig, 1.25))), 1),
        "pct_hit_upper_500": round(100.0 * float(np.mean(np.isclose(chosen_ext, 5.0))), 1),
        "pct_zero_orig": round(100.0 * float(np.mean(np.isclose(chosen_orig, 0.0))), 1),
    }


def eval_stratum_full(
    sub: pd.DataFrame,
    y_col: str,
    s_col: str,
    wave_mu: float,
    wave_sd: float,
    wave_q75: float,
    joint_covs: list[str],
    dag_covs: list[str],
    term_hr_col: str,
    export_r_tag: str | None = None,
) -> dict[str, Any]:
    y_arr = sub[y_col].to_numpy(dtype=float)
    wz = (sub[s_col].to_numpy(dtype=float) - wave_mu) / max(wave_sd, 1e-6)
    hi = sub[s_col].to_numpy(dtype=float) >= wave_q75
    y_hi, y_lo = y_arr[hi].astype(int), y_arr[~hi].astype(int)
    r_hi = float(np.mean(y_hi)) if len(y_hi) else float("nan")
    r_lo = float(np.mean(y_lo)) if len(y_lo) else float("nan")
    rr = float(r_hi / max(r_lo, 1e-6)) if (len(y_hi) and len(y_lo)) else float("nan")
    rd_pp = float((r_hi - r_lo) * 100.0)
    try:
        _, p_fish = fisher_exact([[int(y_hi.sum()), int(len(y_hi) - y_hi.sum())], [int(y_lo.sum()), int(len(y_lo) - y_lo.sum())]])
        p_fish = float(p_fish)
    except Exception:
        p_fish = float("nan")

    def _run_spec(X_df: pd.DataFrame, compute_profile: bool = True) -> dict[str, Any]:
        return {
            "n_covs": int(X_df.shape[1] - 2),
            "firth": fit_firth_logit(X_df.to_numpy(dtype=float), y_arr, target_idx=1, compute_profile_ci=compute_profile),
            "mle_sandwiches": fit_mle_and_sandwiches(X_df, y_arr, "wave_z"),
        }

    X_crude = pd.DataFrame({"const": 1.0, "wave_z": wz})
    X_m1 = pd.DataFrame({"const": 1.0, "wave_z": wz, "m1_logit": safe_logit(sub["p_M1"].to_numpy())})
    X_m2 = pd.DataFrame({"const": 1.0, "wave_z": wz, "m2_logit": safe_logit(sub["p_M2"].to_numpy())})
    X_dag, _ = build_joint_design(sub, y_arr, wz, dag_covs, drop_sep=True)
    X_dag_hr, _ = build_joint_design(sub, y_arr, wz, [*dag_covs, term_hr_col], drop_sep=True)
    X_joint, dropped = build_joint_design(sub, y_arr, wz, joint_covs, drop_sep=True)
    X_joint_hr, dropped_hr = build_joint_design(sub, y_arr, wz, [*joint_covs, term_hr_col], drop_sep=True)
    X_joint_all, _ = build_joint_design(sub, y_arr, wz, joint_covs, drop_sep=False)

    if export_r_tag is not None:
        df_exp = X_joint.copy()
        df_exp.insert(0, "y", y_arr.astype(int))
        df_exp.to_csv(RCHK_OUT / f"{export_r_tag}_joint.csv", index=False)
        df_exp_hr = X_joint_hr.copy()
        df_exp_hr.insert(0, "y", y_arr.astype(int))
        df_exp_hr.to_csv(RCHK_OUT / f"{export_r_tag}_joint_hr.csv", index=False)

    out = {
        "n": int(len(sub)),
        "events": int(y_arr.sum()),
        "epv_joint_retained": round(float(y_arr.sum()) / max(1, X_joint.shape[1] - 1), 2),
        "n_wave_high": int(hi.sum()),
        "events_wave_high": int(y_hi.sum()),
        "rate_wave_high_pct": round(100.0 * r_hi, 2),
        "n_wave_low": int((~hi).sum()),
        "events_wave_low": int(y_lo.sum()),
        "rate_wave_low_pct": round(100.0 * r_lo, 2),
        "risk_ratio": round(rr, 3),
        "abs_risk_diff_pp": round(rd_pp, 2),
        "p_fisher": p_fish,
        "dropped_joint_covs": dropped,
        "dropped_joint_hr_covs": dropped_hr,
        "crude": _run_spec(X_crude),
        "adj_m1": _run_spec(X_m1),
        "adj_m2": _run_spec(X_m2),
        "dag_8cov": _run_spec(X_dag),
        "dag_8cov_plus_hr": _run_spec(X_dag_hr),
        "joint_retained": _run_spec(X_joint),
        "joint_plus_hr": _run_spec(X_joint_hr),
        "joint_all_covs_firth": fit_firth_logit(X_joint_all.to_numpy(dtype=float), y_arr, target_idx=1, compute_profile_ci=True),
    }
    return out


def eval_interaction_full_oot(
    df_oot_obs: pd.DataFrame,
    y_col: str,
    s_col: str,
    wave_mu: float,
    wave_sd: float,
    normo_mask: np.ndarray,
) -> dict[str, Any]:
    y_arr = df_oot_obs[y_col].to_numpy(dtype=float)
    wz = (df_oot_obs[s_col].to_numpy(dtype=float) - wave_mu) / max(wave_sd, 1e-6)
    nm = normo_mask.astype(float)
    out = {}
    for stage_lbl, p_col in [("adj_m1", "p_M1"), ("adj_m2", "p_M2")]:
        cl = safe_logit(df_oot_obs[p_col].to_numpy())
        X_int = pd.DataFrame({"const": 1.0, "wave_z": wz, "normo": nm, "wave_x_normo": wz * nm, "clin_logit": cl})
        firth_int = fit_firth_logit(X_int.to_numpy(dtype=float), y_arr, target_idx=3, compute_profile_ci=True)
        mle_int = fit_mle_and_sandwiches(X_int, y_arr, "wave_x_normo")

        # Separate strata (normo vs non-normo)
        X_nm = pd.DataFrame({"const": 1.0, "wave_z": wz[normo_mask], "clin_logit": cl[normo_mask]})
        X_nn = pd.DataFrame({"const": 1.0, "wave_z": wz[~normo_mask], "clin_logit": cl[~normo_mask]})
        out[stage_lbl] = {
            "n_total": int(len(df_oot_obs)),
            "n_normo": int(normo_mask.sum()),
            "ev_normo": int(y_arr[normo_mask].sum()),
            "n_non_normo": int((~normo_mask).sum()),
            "ev_non_normo": int(y_arr[~normo_mask].sum()),
            "normo_firth": fit_firth_logit(X_nm.to_numpy(dtype=float), y_arr[normo_mask], target_idx=1, compute_profile_ci=True),
            "non_normo_firth": fit_firth_logit(X_nn.to_numpy(dtype=float), y_arr[~normo_mask], target_idx=1, compute_profile_ci=True),
            "interaction_firth": firth_int,
            "interaction_mle": mle_int,
        }
    return out


def main() -> None:
    t0 = time.time()
    print("=== Study 43 V10 Master SSOT Recompute (Unified Pure 8-PC ECGFounder) ===")

    # -------------------------------------------------------------------------
    # 0. Load read-only locked V9 references & credentialed parquets
    # -------------------------------------------------------------------------
    v9_master = json.loads((V9_HANDOFF_DIR / "05_LOCKED_TABLES_AND_RESULTS/results_locked/MASTER_ROUTEA_RESULTS_LOCKED.json").read_text(encoding="utf-8"))
    v9_b1b2 = json.loads((V9_HANDOFF_DIR / "05_LOCKED_TABLES_AND_RESULTS/results_locked/B1_B2_REVISIONS_LOCKED.json").read_text(encoding="utf-8"))
    v9_ab = json.loads((V9_HANDOFF_DIR / "05_LOCKED_TABLES_AND_RESULTS/results_locked/AB_STRENGTHENING_LOCKED.json").read_text(encoding="utf-8"))

    vp_orig = pd.read_parquet(ADDON_DIR / "data_layers/vitaldb_primary_predictions.parquet")
    vs_orig = pd.read_parquet(ADDON_DIR / "data_layers/vitaldb_severe_predictions.parquet")
    va_orig = pd.read_parquet(ADDON_DIR / "data_layers/vitaldb_allcomers_fallback_predictions.parquet")
    v_emb = pd.read_parquet(ADDON_DIR / "vitaldb/vitaldb_handover_ecgfounder_embeddings.parquet")
    v_clin_full = pd.read_parquet(ADDON_DIR / "vitaldb/vitaldb_handover_clinical_hemo_hrv.parquet")

    mp_orig = pd.read_parquet(ADDON_DIR / "data_layers/mimic_primary_predictions.parquet")
    md_orig = pd.read_parquet(ADDON_DIR / "data_layers/mimic_mortality30d_predictions.parquet")
    m_full = pd.read_parquet(ADDON_DIR / "mimic/mimic_handover_clean_master.parquet")
    m_vaso = pd.read_parquet(ADDON_DIR / "mimic/mimic_pre_t0_vasopressor_audit.parquet")

    emb_mean_cols = [f"emb_mean_{j:04d}" for j in range(1024)]
    emb_end_cols = [f"emb_end_{j:04d}" for j in range(1024)]
    v_emb_idx = v_emb[["caseid", *emb_mean_cols, *emb_end_cols]]

    def _get_v_emb(df_in: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        m = df_in[["caseid", "ecg_valid"]].merge(v_emb_idx, on="caseid", how="left", validate="one_to_one")
        e_mat = 0.5 * m[emb_mean_cols].fillna(0.0).to_numpy(dtype=np.float32) + 0.5 * m[emb_end_cols].fillna(0.0).to_numpy(dtype=np.float32)
        v_ok = (m["ecg_valid"].fillna(0).to_numpy(dtype=int) == 1).astype(int)
        return e_mat, v_ok

    def _upgrade_vital_df_pure8pc(df_in: pd.DataFrame, y_col: str, aux_cols: list[str] | None = None) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
        df = df_in.copy()
        df["s_waveform_v9_hrv"] = df["s_waveform"].copy()
        E_mat, v_ok = _get_v_emb(df)
        tr_m = (df["outer_split"] == "train").to_numpy()
        ca_m = (df["outer_split"] == "cal").to_numpy()
        te_m = (df["outer_split"] == "test").to_numpy()

        aux_tr = df.loc[tr_m, aux_cols].to_numpy(dtype=float) if aux_cols else None
        aux_ca = df.loc[ca_m, aux_cols].to_numpy(dtype=float) if aux_cols else None
        aux_te = df.loc[te_m, aux_cols].to_numpy(dtype=float) if aux_cols else None

        s_tr, s_ca, s_te = fit_crossfitted_ecg_probe(
            E_mat[tr_m], v_ok[tr_m], df.loc[tr_m, y_col].to_numpy(dtype=int), df.loc[tr_m, "subjectid"].astype(str).to_numpy(),
            E_mat[ca_m], v_ok[ca_m], E_mat[te_m], v_ok[te_m],
            aux_tr=aux_tr, aux_ca=aux_ca, aux_te=aux_te, k_pca=8,
        )
        s_all = np.zeros(len(df), dtype=np.float64)
        s_all[tr_m], s_all[ca_m], s_all[te_m] = s_tr, s_ca, s_te
        df["s_waveform"] = s_all

        p1_tr, p1_ca, p1_te = df.loc[tr_m, "p_M1"].to_numpy(), df.loc[ca_m, "p_M1"].to_numpy(), df.loc[te_m, "p_M1"].to_numpy()
        p2_tr, p2_ca, p2_te = df.loc[tr_m, "p_M2"].to_numpy(), df.loc[ca_m, "p_M2"].to_numpy(), df.loc[te_m, "p_M2"].to_numpy()
        y_tr = df.loc[tr_m, y_col].to_numpy(dtype=int)
        y_ca = df.loc[ca_m, y_col].to_numpy(dtype=int)

        m1e_tr, m1e_ca, m1e_te, _, _, _, coef_m1e = fuse_stacked_calibrated(
            p1_tr, s_tr, v_ok[tr_m], y_tr, p1_ca, s_ca, v_ok[ca_m], y_ca, p1_te, s_te, v_ok[te_m]
        )
        m3_tr, m3_ca, m3_te, ug_tr, ug_ca, ug_te, coef_m3 = fuse_stacked_calibrated(
            p2_tr, s_tr, v_ok[tr_m], y_tr, p2_ca, s_ca, v_ok[ca_m], y_ca, p2_te, s_te, v_ok[te_m]
        )

        for cname, arr_tr, arr_ca, arr_te in [
            ("p_M1_ECG", m1e_tr, m1e_ca, m1e_te),
            ("p_M3", m3_tr, m3_ca, m3_te),
            ("p_M_8pc_ungated", ug_tr, ug_ca, ug_te),
        ]:
            buf = np.zeros(len(df), dtype=np.float64)
            buf[tr_m], buf[ca_m], buf[te_m] = arr_tr, arr_ca, arr_te
            df[cname] = buf

        return df, coef_m3, coef_m1e

    # -------------------------------------------------------------------------
    # 1. Upgrade VitalDB Primary, Severe, and AllComers to PURE 8-PC ECGFounder
    # -------------------------------------------------------------------------
    print("[1/7] Upgrading VitalDB Primary / Severe / AllComers to Pure 8-PC ECGFounder (zero HRV, zero drift)...")
    vp, v_coef_m3, v_coef_m1e = _upgrade_vital_df_pure8pc(vp_orig, "post_opend_de_novo_organ_injury", aux_cols=None)
    vs, vs_coef_m3, _ = _upgrade_vital_df_pure8pc(vs_orig, "post_opend_severe_organ_injury", aux_cols=None)
    va, va_coef_m3, _ = _upgrade_vital_df_pure8pc(va_orig, "post_opend_de_novo_organ_injury", aux_cols=None)

    print("  VitalDB Primary Pure-8PC coef_m3:", v_coef_m3)
    print("  VitalDB Severe  Pure-8PC coef_m3:", vs_coef_m3)
    print("  VitalDB AllCom  Pure-8PC coef_m3:", va_coef_m3)

    # Save V10 prediction parquets (local recompute artifact)
    vp.to_parquet(PARQ_OUT / "vitaldb_v10_pure8pc_primary_predictions.parquet", index=False)
    vs.to_parquet(PARQ_OUT / "vitaldb_v10_pure8pc_severe_predictions.parquet", index=False)
    va.to_parquet(PARQ_OUT / "vitaldb_v10_pure8pc_allcomers_predictions.parquet", index=False)

    # Merge exact MetaVision vasopressor audit into MIMIC on stay_id (fixes V9 hadm_id join bug!)
    mp = mp_orig.copy()
    if "stay_id" in mp.columns and "stay_id" in m_vaso.columns:
        v_cols_join = [c for c in ["stay_id", "vaso_any_pre24h", "vaso_active_at_t0", "n_vaso_agents"] if c in m_vaso.columns]
        mp = mp.merge(m_vaso[v_cols_join].drop_duplicates("stay_id"), on="stay_id", how="left")
    mp.to_parquet(PARQ_OUT / "mimic_v10_primary_predictions.parquet", index=False)

    # -------------------------------------------------------------------------
    # 2. Compute Stage Metrics, Unified-Seed Bootstraps, Holm P, DCA & Triage
    # -------------------------------------------------------------------------
    print("[2/7] Computing unified-seed (seed=42) 2,000-rep bootstraps, Holm P, DCA & integer-budget triage...")
    models_all = ["M0", "M1", "M2", "M1_ECG", "M3", "M_naive64", "M_8pc_ungated", "M_8pc_xgb", "M_64pc_xgb_only"]
    contrast_specs = [
        ("M2_vs_M1_continuous_hemodynamic_gain", "p_M1", "p_M2"),
        ("M3_vs_M1_full_handover_gain", "p_M1", "p_M3"),
        ("M3_vs_M2_isolated_ecg_gain", "p_M2", "p_M3"),
        ("M1_ECG_vs_M1_ecg_over_clinical", "p_M1", "p_M1_ECG"),
        ("M3_vs_M_naive64_concat64_contrast", "p_M_naive64", "p_M3"),
        ("M3_vs_M_8pc_ungated_gating_contrast", "p_M_8pc_ungated", "p_M3"),
        ("M3_vs_M_8pc_xgb_concat8_contrast", "p_M_8pc_xgb", "p_M3"),
        ("M3_vs_M_64pc_xgb_only", "p_M_64pc_xgb_only", "p_M3"),
    ]

    def _summarize_experiment(df: pd.DataFrame, pid_col: str, y_col: str, coef_m3: dict, coef_m1e: dict | None = None) -> dict[str, Any]:
        st_m = {}
        for s_lbl, s_key in [("train_oof", "train"), ("cal", "cal"), ("locked_test", "test")]:
            part = df[df["outer_split"] == s_key]
            yv = part[y_col].to_numpy(dtype=int)
            st_m[s_lbl] = {m: compute_metrics(yv, part[f"p_{m}"].to_numpy()) for m in models_all}
        te = df[df["outer_split"] == "test"].reset_index(drop=True)
        tr = df[df["outer_split"] == "train"]
        y_te = te[y_col].to_numpy(dtype=int)
        boot = paired_bootstrap_suite(te, pid_col, y_col, contrast_specs, n_boot=2000, seed=42)
        triage = {
            f"top_{pct}pct": {m: compute_triage_exact_pct(y_te, te[f"p_{m}"].to_numpy(), pct) for m in ["M0", "M1", "M2", "M3", "M_naive64"]}
            for pct in (10, 15, 20)
        }
        max_m3_m2_diff = float(np.max(np.abs(te["p_M3"].to_numpy() - te["p_M2"].to_numpy())))
        return {
            "n_train": int((df["outer_split"] == "train").sum()),
            "n_cal": int((df["outer_split"] == "cal").sum()),
            "n_test": int(len(te)),
            "fusion_coefficients_m3": coef_m3,
            "fusion_coefficients_m1_ecg": coef_m1e,
            "max_test_abs_diff_M3_vs_M2": max_m3_m2_diff,
            "locked_thresholds_from_train": {
                "m1_top20_prob": float(np.quantile(tr["p_M1"], 0.80)),
                "waveform_q75_score": float(np.quantile(tr["s_waveform"], 0.75)),
                "waveform_train_mean": float(np.mean(tr["s_waveform"])),
                "waveform_train_sd": float(np.std(tr["s_waveform"], ddof=1)),
            },
            "stage_metrics": st_m,
            "triage_locked_test": triage,
            "bootstrap_locked_test": boot,
        }

    v_prim_res = _summarize_experiment(vp, "subjectid", "post_opend_de_novo_organ_injury", v_coef_m3, v_coef_m1e)
    v_sev_res = _summarize_experiment(vs, "subjectid", "post_opend_severe_organ_injury", vs_coef_m3)
    v_allc_res = _summarize_experiment(va, "subjectid", "post_opend_de_novo_organ_injury", va_coef_m3)
    m_prim_res = _summarize_experiment(
        mp, "subject_id", "post_t0_major_adverse_30d",
        v9_master["mimic_primary_major_adverse_30d"]["fusion_coefficients_m3"],
        v9_master["mimic_primary_major_adverse_30d"]["fusion_coefficients_m1_ecg"],
    )
    m_death_res = _summarize_experiment(
        md_orig, "subject_id", "death_post_t0_30d",
        v9_master["mimic_coprimary_mortality_30d"]["fusion_coefficients_m3"],
    )

    # Holm-Bonferroni across the 4 primary contrasts
    p4_raw = [
        v_prim_res["bootstrap_locked_test"]["M3_vs_M2_isolated_ecg_gain"]["delta_auroc"]["p_boot"],
        v_prim_res["bootstrap_locked_test"]["M3_vs_M_naive64_concat64_contrast"]["delta_auroc"]["p_boot"],
        m_prim_res["bootstrap_locked_test"]["M3_vs_M2_isolated_ecg_gain"]["delta_auroc"]["p_boot"],
        m_prim_res["bootstrap_locked_test"]["M3_vs_M_naive64_concat64_contrast"]["delta_auroc"]["p_boot"],
    ]
    p4_holm = holm_bonferroni(p4_raw)
    holm_summary = {
        "VitalDB_M3_vs_M2": {"p_raw": p4_raw[0], "p_holm": p4_holm[0]},
        "VitalDB_M3_vs_Concat64": {"p_raw": p4_raw[1], "p_holm": p4_holm[1]},
        "MIMIC_M3_vs_M2": {"p_raw": p4_raw[2], "p_holm": p4_holm[2]},
        "MIMIC_M3_vs_Concat64": {"p_raw": p4_raw[3], "p_holm": p4_holm[3]},
    }
    print("  Holm-Bonferroni 4 primary contrasts:", holm_summary)

    # -------------------------------------------------------------------------
    # 3. Complete Firth + True HC3 + Stage 2 + DAG + Interaction Suite
    # -------------------------------------------------------------------------
    print("[3/7] Running exact Firth (profile CI), True HC3, Stage 2 Logit, DAG+HR, and Interactions...")
    v_joint_covs = [
        "age", "sex_male", "bmi", "asa", "is_emergency", "preop_htn", "preop_dm",
        "t0_egfr", "t0_hb", "t0_cr", "t0_alb", "t0_wbc", "t0_plt",
        "operation_duration_min", "log1p_preop_hosp_days", "used_invasive_art",
        "dept_GS", "dept_TS", "dept_GYN", "approach_Open", "is_organ_transplant",
        "map_mean", "hr_mean", "twa_map_lt65", "end15m_map", "end15m_shock_index",
    ]
    v_dag_covs = ["age", "sex_male", "asa", "is_emergency", "t0_egfr", "t0_hb", "operation_duration_min", "end15m_map"]

    m_joint_covs = [
        "age_at_admit", "sex_male", "htn", "dm", "ckd", "copd", "chf", "prior_af",
        "proc_CABG", "proc_Valve", "proc_CABG_Valve", "proc_Aortic",
        "pre_t0_base_cr", "creatinine_last", "lactate_max", "hemoglobin_min",
        "platelets_min", "wbc_max", "ph_min", "bicarb_min",
        "hr_mean", "map_mean", "spo2_mean", "twa_map_lt65", "end6h_map_mean", "end6h_shock_index",
    ]
    m_dag_covs = ["age_at_admit", "sex_male", "proc_CABG", "creatinine_last", "lactate_max", "hemoglobin_min", "end6h_map_mean", "twa_map_lt65"]

    def v_normo_mask(d: pd.DataFrame) -> np.ndarray:
        return (d["twa_map_lt65"].notna() & (d["twa_map_lt65"] <= 0.5) & d["end15m_map"].notna() & (d["end15m_map"] >= 65.0)).to_numpy()

    def m_normo_mask(d: pd.DataFrame) -> np.ndarray:
        return (d["twa_map_lt65"].notna() & (d["twa_map_lt65"] <= 0.5) & d["end6h_map_mean"].notna() & (d["end6h_map_mean"] >= 65.0)).to_numpy()

    v_tr_mu = v_prim_res["locked_thresholds_from_train"]["waveform_train_mean"]
    v_tr_sd = v_prim_res["locked_thresholds_from_train"]["waveform_train_sd"]
    v_q75 = v_prim_res["locked_thresholds_from_train"]["waveform_q75_score"]
    v_m1_cut = v_prim_res["locked_thresholds_from_train"]["m1_top20_prob"]

    m_tr_mu = m_prim_res["locked_thresholds_from_train"]["waveform_train_mean"]
    m_tr_sd = m_prim_res["locked_thresholds_from_train"]["waveform_train_sd"]
    m_q75 = m_prim_res["locked_thresholds_from_train"]["waveform_q75_score"]
    m_m1_cut = m_prim_res["locked_thresholds_from_train"]["m1_top20_prob"]

    vp["wave_z"] = (vp["s_waveform"] - v_tr_mu) / max(v_tr_sd, 1e-6)
    vp["m1_non_top20"] = vp["p_M1"] < v_m1_cut
    vp["m1_logit"] = safe_logit(vp["p_M1"].to_numpy())
    mp["wave_z"] = (mp["s_waveform"] - m_tr_mu) / max(m_tr_sd, 1e-6)
    mp["m1_non_top20"] = mp["p_M1"] < m_m1_cut
    mp["m1_logit"] = safe_logit(mp["p_M1"].to_numpy())

    v_oot = vp[vp["outer_split"] != "train"].copy().reset_index(drop=True)
    v_te = vp[vp["outer_split"] == "test"].copy().reset_index(drop=True)
    m_oot = mp[mp["outer_split"] != "train"].copy().reset_index(drop=True)
    m_te = mp[mp["outer_split"] == "test"].copy().reset_index(drop=True)

    # Primary 4 OOT + 4 Test-alone strata
    normo_primary = {
        "MIMIC_OOT_all_normo": eval_stratum_full(
            m_oot.loc[m_normo_mask(m_oot)], "post_t0_major_adverse_30d", "s_waveform",
            m_tr_mu, m_tr_sd, m_q75, m_joint_covs, m_dag_covs, "end6h_hr_mean", export_r_tag="mimic_oot_all",
        ),
        "MIMIC_OOT_strict_low_m1": eval_stratum_full(
            m_oot.loc[m_normo_mask(m_oot) & m_oot["m1_non_top20"].to_numpy(bool)], "post_t0_major_adverse_30d", "s_waveform",
            m_tr_mu, m_tr_sd, m_q75, m_joint_covs, m_dag_covs, "end6h_hr_mean", export_r_tag="mimic_oot_strict",
        ),
        "VitalDB_Pure8PC_OOT_all_normo": eval_stratum_full(
            v_oot.loc[v_normo_mask(v_oot)], "post_opend_de_novo_organ_injury", "s_waveform",
            v_tr_mu, v_tr_sd, v_q75, v_joint_covs, v_dag_covs, "end15m_hr", export_r_tag="vitaldb_pure8pc_oot_all",
        ),
        "VitalDB_Pure8PC_OOT_strict_low_m1": eval_stratum_full(
            v_oot.loc[v_normo_mask(v_oot) & v_oot["m1_non_top20"].to_numpy(bool)], "post_opend_de_novo_organ_injury", "s_waveform",
            v_tr_mu, v_tr_sd, v_q75, v_joint_covs, v_dag_covs, "end15m_hr", export_r_tag="vitaldb_pure8pc_oot_strict",
        ),
        "MIMIC_Test_all_normo": eval_stratum_full(
            m_te.loc[m_normo_mask(m_te)], "post_t0_major_adverse_30d", "s_waveform",
            m_tr_mu, m_tr_sd, m_q75, m_joint_covs, m_dag_covs, "end6h_hr_mean",
        ),
        "MIMIC_Test_strict_low_m1": eval_stratum_full(
            m_te.loc[m_normo_mask(m_te) & m_te["m1_non_top20"].to_numpy(bool)], "post_t0_major_adverse_30d", "s_waveform",
            m_tr_mu, m_tr_sd, m_q75, m_joint_covs, m_dag_covs, "end6h_hr_mean",
        ),
        "VitalDB_Pure8PC_Test_all_normo": eval_stratum_full(
            v_te.loc[v_normo_mask(v_te)], "post_opend_de_novo_organ_injury", "s_waveform",
            v_tr_mu, v_tr_sd, v_q75, v_joint_covs, v_dag_covs, "end15m_hr",
        ),
        "VitalDB_Pure8PC_Test_strict_low_m1": eval_stratum_full(
            v_te.loc[v_normo_mask(v_te) & v_te["m1_non_top20"].to_numpy(bool)], "post_opend_de_novo_organ_injury", "s_waveform",
            v_tr_mu, v_tr_sd, v_q75, v_joint_covs, v_dag_covs, "end15m_hr",
        ),
    }

    # Formal full-OOT normotension x s_waveform interaction tests
    m_obs_m = (m_oot["twa_map_lt65"].notna() & m_oot["end6h_map_mean"].notna()).to_numpy()
    v_obs_m = (v_oot["twa_map_lt65"].notna() & v_oot["end15m_map"].notna()).to_numpy()
    interactions = {
        "MIMIC_OOT_interaction": eval_interaction_full_oot(
            m_oot.loc[m_obs_m].reset_index(drop=True), "post_t0_major_adverse_30d", "s_waveform",
            m_tr_mu, m_tr_sd, m_normo_mask(m_oot.loc[m_obs_m]),
        ),
        "VitalDB_Pure8PC_OOT_interaction": eval_interaction_full_oot(
            v_oot.loc[v_obs_m].reset_index(drop=True), "post_opend_de_novo_organ_injury", "s_waveform",
            v_tr_mu, v_tr_sd, v_normo_mask(v_oot.loc[v_obs_m]),
        ),
    }

    # -------------------------------------------------------------------------
    # 4. VitalDB Surveillance Bias (Tested-only + IPOW), Vasopressor, 4-Arm Ablation & HRV Fragmentation
    # -------------------------------------------------------------------------
    print("[4/7] Running VitalDB Pure-8PC surveillance/IPOW, zero-vasopressor, 4-arm ablation & HRV fragmentation...")
    # Fit training-only IPOW propensity matching Script 03 exactly
    ipow_cols = [
        "age", "sex_male", "bmi", "asa", "is_emergency", "preop_htn", "preop_dm", "t0_egfr", "t0_hb",
        "height", "weight", "preop_ecg_abn", "preop_pft_abn",
        "operation_duration_min", "elapsed_anesthesia_at_opend_min", "log1p_preop_hosp_days",
        "t0_cr", "t0_bun", "t0_alb", "t0_plt", "t0_wbc", "t0_na", "t0_k", "t0_gluc", "t0_ast", "t0_alt",
        "used_invasive_art", "map_mean", "hr_mean", "spo2_mean",
        "dept_GS", "dept_TS", "dept_GYN", "approach_Open", "is_organ_transplant",
    ]
    tr_ip = (vp["outer_split"] == "train").to_numpy()
    imp_ip = SimpleImputer(strategy="median").fit(vp.loc[tr_ip, ipow_cols])
    sc_ip = StandardScaler().fit(imp_ip.transform(vp.loc[tr_ip, ipow_cols]))
    X_ip = sc_ip.transform(imp_ip.transform(vp[ipow_cols]))
    p_obs = np.clip(LogisticRegression(C=0.5, max_iter=1000).fit(X_ip[tr_ip], vp.loc[tr_ip, "has_postop_cr_7d"]).predict_proba(X_ip)[:, 1], 0.10, 0.98)
    vp["ipow_weight"] = np.clip(float(vp.loc[tr_ip, "has_postop_cr_7d"].mean()) / p_obs, 0.25, 4.0)
    v_oot = vp[vp["outer_split"] != "train"].copy().reset_index(drop=True)

    v_normo_oot = v_oot.loc[v_normo_mask(v_oot)].copy()
    v_normo_oot["wave_hi"] = (v_normo_oot["s_waveform"] >= v_q75).astype(int)
    v_scr_hi = v_normo_oot.loc[v_normo_oot["wave_hi"] == 1, "has_postop_cr_7d"]
    v_scr_lo = v_normo_oot.loc[v_normo_oot["wave_hi"] == 0, "has_postop_cr_7d"]
    _, p_scr_diff = fisher_exact([
        [int(v_scr_hi.sum()), int(len(v_scr_hi) - v_scr_hi.sum())],
        [int(v_scr_lo.sum()), int(len(v_scr_lo) - v_scr_lo.sum())],
    ])

    def _fit_ipow_glm(sub: pd.DataFrame, cov_cols: list[str] | None, use_m2: bool = False) -> dict[str, Any]:
        y_a = sub["post_opend_de_novo_organ_injury"].to_numpy(dtype=float)
        wz = sub["wave_z"].to_numpy(dtype=float)
        w = sub["ipow_weight"].to_numpy(dtype=float)
        if use_m2:
            X_df = pd.DataFrame({"const": 1.0, "wave_z": wz, "m2_logit": safe_logit(sub["p_M2"].to_numpy())})
        else:
            X_df, _ = build_joint_design(sub, y_a, wz, cov_cols or [], drop_sep=True)
        fit = sm.GLM(y_a, X_df, family=sm.families.Binomial(), freq_weights=w).fit(cov_type="HC0")
        b, se, pv = float(fit.params["wave_z"]), float(fit.bse["wave_z"]), float(fit.pvalues["wave_z"])
        return {"or": math.exp(b), "ci_lo": math.exp(b - 1.959964 * se), "ci_hi": math.exp(b + 1.959964 * se), "p": pv}

    v_normo_tested = v_normo_oot[v_normo_oot["has_postop_cr_7d"] == 1].copy()
    v_strict_tested = v_normo_tested[v_normo_tested["m1_non_top20"]].copy()
    v_novaso_normo = v_normo_oot[(v_normo_oot["intraop_eph"].fillna(0) == 0) & (v_normo_oot["intraop_phe"].fillna(0) == 0)].copy()

    vital_surveillance = {
        "scr_testing_rate_high_pct": round(100.0 * float(v_scr_hi.mean()), 2),
        "scr_testing_rate_low_pct": round(100.0 * float(v_scr_lo.mean()), 2),
        "scr_testing_n_high": f"{int(v_scr_hi.sum())}/{len(v_scr_hi)}",
        "scr_testing_n_low": f"{int(v_scr_lo.sum())}/{len(v_scr_lo)}",
        "scr_testing_fisher_p": float(p_scr_diff),
        "tested_only_all_normo": eval_stratum_full(
            v_normo_tested, "post_opend_de_novo_organ_injury", "s_waveform",
            v_tr_mu, v_tr_sd, v_q75, v_joint_covs, v_dag_covs, "end15m_hr",
        ),
        "tested_only_strict_normo": eval_stratum_full(
            v_strict_tested, "post_opend_de_novo_organ_injury", "s_waveform",
            v_tr_mu, v_tr_sd, v_q75, v_joint_covs, v_dag_covs, "end15m_hr",
        ),
        "ipow_all_normo_joint": _fit_ipow_glm(v_normo_tested, v_joint_covs, use_m2=False),
        "ipow_all_normo_joint_hr": _fit_ipow_glm(v_normo_tested, [*v_joint_covs, "end15m_hr"], use_m2=False),
        "ipow_all_normo_adj_m2": _fit_ipow_glm(v_normo_tested, None, use_m2=True),
        "ipow_strict_normo_joint": _fit_ipow_glm(v_strict_tested, v_joint_covs, use_m2=False),
        "ipow_strict_normo_adj_m2": _fit_ipow_glm(v_strict_tested, None, use_m2=True),
        "zero_vasopressor_normo": eval_stratum_full(
            v_novaso_normo, "post_opend_de_novo_organ_injury", "s_waveform",
            v_tr_mu, v_tr_sd, v_q75, v_joint_covs, v_dag_covs, "end15m_hr",
        ),
    }

    # 4-Arm VitalDB Feature Ablation (Arm 0..Arm 3)
    v_aux_all = [
        "ecg_intraop_cosine_drift", "ecg_window_dispersion", "ecg_window_sd_mean",
        "hrv_mean_rr", "hrv_sdnn", "hrv_rmssd", "hrv_pnn50", "hrv_cv_rr", "hrv_sd1", "hrv_sd2",
    ]
    v_aux_no_meanrr = [c for c in v_aux_all if c != "hrv_mean_rr"]
    v_aux_drift_only = ["ecg_intraop_cosine_drift", "ecg_window_dispersion", "ecg_window_sd_mean"]
    ablation_arms = []
    for arm_id, arm_lbl, aux_list in [
        ("Arm0_Orig_8PC_10Aux", "Original (8-PC + 3 Drift + 7 HRV)", v_aux_all),
        ("Arm1_Drop_MeanRR", "Drop Mean RR (8-PC + 3 Drift + 6 HRV)", v_aux_no_meanrr),
        ("Arm2_Drop_AllHRV", "Drop All 7 HRV (8-PC + 3 Drift)", v_aux_drift_only),
        ("Arm3_Pure_8PC_V10", "V10 Primary: Pure 8-PC ECGFounder (Zero HRV/Drift)", None),
    ]:
        if arm_id == "Arm3_Pure_8PC_V10":
            df_arm = vp
            coef_arm = v_coef_m3
        else:
            df_arm, coef_arm, _ = _upgrade_vital_df_pure8pc(vp_orig, "post_opend_de_novo_organ_injury", aux_cols=aux_list)
        tr_a = df_arm[df_arm["outer_split"] == "train"]
        te_a = df_arm[df_arm["outer_split"] == "test"]
        oot_a = df_arm[df_arm["outer_split"] != "train"].copy()
        mu_a, sd_a = float(tr_a["s_waveform"].mean()), max(float(tr_a["s_waveform"].std(ddof=1)), 1e-6)
        q75_a = float(np.quantile(tr_a["s_waveform"], 0.75))
        oot_a["m1_non_top20"] = oot_a["p_M1"] < v_m1_cut
        nm_a = oot_a.loc[v_normo_mask(oot_a)]
        st_a = oot_a.loc[v_normo_mask(oot_a) & oot_a["m1_non_top20"].to_numpy(bool)]

        r_all = eval_stratum_full(nm_a, "post_opend_de_novo_organ_injury", "s_waveform", mu_a, sd_a, q75_a, v_joint_covs, v_dag_covs, "end15m_hr")
        r_str = eval_stratum_full(st_a, "post_opend_de_novo_organ_injury", "s_waveform", mu_a, sd_a, q75_a, v_joint_covs, v_dag_covs, "end15m_hr")
        ok_hr = nm_a["end15m_hr"].notna().to_numpy()
        rho_hr, _ = spearmanr(nm_a.loc[ok_hr, "s_waveform"], nm_a.loc[ok_hr, "end15m_hr"])
        auc_probe_te = float(roc_auc_score(te_a["post_opend_de_novo_organ_injury"], te_a["s_waveform"]))
        ablation_arms.append({
            "arm_id": arm_id,
            "arm_label": arm_lbl,
            "standalone_test_auroc": round(auc_probe_te, 4),
            "spearman_rho_end15m_hr": round(float(rho_hr), 3),
            "raw_train_beta_wave": round(float(coef_arm["raw_train_beta_wave"]), 4),
            "cal_gate_gamma": float(coef_arm["cal_gate_gamma"]),
            "all_normo_high_rate_pct": r_all["rate_wave_high_pct"],
            "all_normo_low_rate_pct": r_all["rate_wave_low_pct"],
            "all_normo_firth_joint_or": round(r_all["joint_retained"]["firth"]["or"], 3),
            "all_normo_firth_joint_lo": round(r_all["joint_retained"]["firth"]["pl_ci_lo"], 3),
            "all_normo_firth_joint_hi": round(r_all["joint_retained"]["firth"]["pl_ci_hi"], 3),
            "all_normo_firth_joint_p": round(r_all["joint_retained"]["firth"]["p_plrt"], 4),
            "all_normo_firth_plus_hr_or": round(r_all["joint_plus_hr"]["firth"]["or"], 3),
            "all_normo_firth_plus_hr_lo": round(r_all["joint_plus_hr"]["firth"]["pl_ci_lo"], 3),
            "all_normo_firth_plus_hr_hi": round(r_all["joint_plus_hr"]["firth"]["pl_ci_hi"], 3),
            "all_normo_firth_plus_hr_p": round(r_all["joint_plus_hr"]["firth"]["p_plrt"], 4),
            "all_normo_hc3_joint_or": round(r_all["joint_retained"]["mle_sandwiches"]["hc3_true"]["or"], 3),
            "all_normo_hc3_joint_p": round(r_all["joint_retained"]["mle_sandwiches"]["hc3_true"]["p"], 4),
            "strict_firth_plus_hr_or": round(r_str["joint_plus_hr"]["firth"]["or"], 3),
            "strict_firth_plus_hr_lo": round(r_str["joint_plus_hr"]["firth"]["pl_ci_lo"], 3),
            "strict_firth_plus_hr_hi": round(r_str["joint_plus_hr"]["firth"]["pl_ci_hi"], 3),
            "strict_firth_plus_hr_p": round(r_str["joint_plus_hr"]["firth"]["p_plrt"], 4),
            "strict_hc3_joint_or": round(r_str["joint_retained"]["mle_sandwiches"]["hc3_true"]["or"], 3),
            "strict_hc3_joint_p": round(r_str["joint_retained"]["mle_sandwiches"]["hc3_true"]["p"], 4),
        })
    pd.DataFrame(ablation_arms).to_csv(DL_OUT / "s2_vitaldb_feature_ablation_arms.csv", index=False)
    pd.DataFrame(ablation_arms).to_csv(TBL_OUT / "Supplementary_Table_S4_VitalDB_HR_HRV_Ablation.csv", index=False)

    # HRV Fragmentation diagnostics (both under V9 HRV-score and V10 Pure-8PC score!)
    v_normo_oot["sd1_sd2_ratio"] = v_normo_oot["hrv_sd1"] / v_normo_oot["hrv_sd2"].replace(0, np.nan)
    v_normo_oot["crmssd"] = v_normo_oot["hrv_rmssd"] / ((v_normo_oot["hrv_mean_rr"] / 1000.0) ** 2).replace(0, np.nan)
    v9_q75 = float(v9_master["vitaldb_primary_de_novo_organ_injury"]["locked_thresholds_from_train"]["waveform_q75_score"])
    v_normo_oot["wave_hi_v9"] = (v_normo_oot["s_waveform_v9_hrv"] >= v9_q75).astype(int)

    def _frag_summary(flag_col: str, score_col: str) -> dict[str, Any]:
        out_f = {}
        for mcol, mlbl in [("hrv_sd1", "SD1 (ms)"), ("hrv_sd2", "SD2 (ms)"), ("sd1_sd2_ratio", "SD1/SD2 ratio"), ("hrv_rmssd", "RMSSD (ms)"), ("crmssd", "HR-corrected cRMSSD (ms/s^2)"), ("hrv_pnn50", "pNN50 (%)"), ("end15m_hr", "Terminal 15-min HR (bpm)")]:
            hi_v = v_normo_oot.loc[v_normo_oot[flag_col] == 1, mcol].dropna()
            lo_v = v_normo_oot.loc[v_normo_oot[flag_col] == 0, mcol].dropna()
            ok = v_normo_oot[mcol].notna()
            rho, p_rho = spearmanr(v_normo_oot.loc[ok, score_col], v_normo_oot.loc[ok, mcol])
            smd = float((hi_v.mean() - lo_v.mean()) / math.sqrt(max(0.5 * (hi_v.var(ddof=1) + lo_v.var(ddof=1)), 1e-8)))
            _, p_mw = mannwhitneyu(hi_v, lo_v, alternative="two-sided")
            out_f[mcol] = {
                "label": mlbl,
                "high_med": round(float(hi_v.median()), 3),
                "high_iqr": f"{hi_v.quantile(0.25):.2f}–{hi_v.quantile(0.75):.2f}",
                "low_med": round(float(lo_v.median()), 3),
                "low_iqr": f"{lo_v.quantile(0.25):.2f}–{lo_v.quantile(0.75):.2f}",
                "signed_smd": round(smd, 3),
                "spearman_rho": round(float(rho), 3),
                "p_mw": float(p_mw),
                "p_rho": float(p_rho),
            }
        return out_f

    hrv_frag = {
        "under_v10_pure8pc_score": _frag_summary("wave_hi", "s_waveform"),
        "under_v9_hrv_included_score": _frag_summary("wave_hi_v9", "s_waveform_v9_hrv"),
    }

    # -------------------------------------------------------------------------
    # 5. MIMIC-IV Confounding, Rhythm, Procedure, Vasopressor & ECG-Timing Stress
    # -------------------------------------------------------------------------
    print("[5/7] Running MIMIC-IV comorbidity, AF/CHF, procedure, vasopressor & ECG-timing stress tests...")
    m_normo_oot = m_oot.loc[m_normo_mask(m_oot)].copy()
    mimic_stress: dict[str, Any] = {}
    for s_key, mask_s, extra_covs in [
        ("has_prior_adm_1", m_normo_oot["has_prior_adm"] == 1, []),
        ("has_prior_adm_0", m_normo_oot["has_prior_adm"] == 0, []),
        ("all_plus_has_prior_adm", pd.Series(True, index=m_normo_oot.index), ["has_prior_adm"]),
        ("no_prior_af_or_chf", (m_normo_oot["prior_af"] == 0) & (m_normo_oot["chf"] == 0), []),
        ("isolated_cabg", m_normo_oot["proc_CABG"] == 1, []),
        ("valve_or_combined", m_normo_oot["proc_CABG"] == 0, []),
        ("off_vasopressor_at_t0", m_normo_oot["vaso_active_at_t0"].fillna(0) == 0, []),
        ("active_vasopressor_at_t0", m_normo_oot["vaso_active_at_t0"].fillna(0) == 1, []),
        ("all_plus_ecg_lead_time", pd.Series(True, index=m_normo_oot.index), ["ecg_lead_time_hr"]),
        ("ecg_lt_12h", m_normo_oot["ecg_lead_time_hr"] < 12.0, []),
        ("ecg_12_18h", (m_normo_oot["ecg_lead_time_hr"] >= 12.0) & (m_normo_oot["ecg_lead_time_hr"] < 18.0), []),
        ("ecg_18_24h", m_normo_oot["ecg_lead_time_hr"] >= 18.0, []),
    ]:
        sub_m = m_normo_oot.loc[mask_s].copy()
        mimic_stress[s_key] = eval_stratum_full(
            sub_m, "post_t0_major_adverse_30d", "s_waveform",
            m_tr_mu, m_tr_sd, m_q75, [*m_joint_covs, *extra_covs], [*m_dag_covs, *extra_covs], "end6h_hr_mean",
        )

    # Extended calibration-gate gamma grid [0, 5.0] + 200 calibration bootstraps
    gamma_audit = {
        "MIMIC_IV": run_gamma_grid_audit(mp, "post_t0_major_adverse_30d", "ecg_embedded_ok", "s_waveform", n_boot=200),
        "VitalDB_Pure8PC": run_gamma_grid_audit(vp, "post_opend_de_novo_organ_injury", "ecg_valid", "s_waveform", n_boot=200),
    }
    gamma_rows = []
    for ck, gd in gamma_audit.items():
        for pt in gd["curve"]:
            gamma_rows.append({"cohort": ck, **pt})
    pd.DataFrame(gamma_rows).to_csv(DL_OUT / "s1_e_gamma_extended_grid.csv", index=False)

    # -------------------------------------------------------------------------
    # 6. Export ALL V10 Figure Data Layers (SSOT-Locked CSVs!)
    # -------------------------------------------------------------------------
    print("[6/7] Exporting all V10 SSOT figure data layers & publication tables...")

    # (a) Fig 1d: Locked-test Pure-8PC waveform score distributions by outcome
    dist_rows, dist_stats = [], []
    for coh_k, d_ev, y_c in [
        ("VitalDB", v_te, "post_opend_de_novo_organ_injury"),
        ("MIMIC-IV", m_te, "post_t0_major_adverse_30d"),
    ]:
        for yv in (0, 1):
            for val in d_ev.loc[d_ev[y_c] == yv, "wave_z"].dropna():
                dist_rows.append({"cohort": coh_k, "event": int(yv), "wave_z": float(np.clip(val, -3.2, 3.6))})
        z0 = d_ev.loc[d_ev[y_c] == 0, "wave_z"].dropna()
        z1 = d_ev.loc[d_ev[y_c] == 1, "wave_z"].dropna()
        _, p_mw = mannwhitneyu(z1, z0, alternative="two-sided")
        dist_stats.append({
            "cohort": coh_k,
            "n_event0": int(len(z0)), "n_event1": int(len(z1)),
            "med_event0": float(np.median(z0)), "iqr_lo_0": float(np.quantile(z0, 0.25)), "iqr_hi_0": float(np.quantile(z0, 0.75)),
            "med_event1": float(np.median(z1)), "iqr_lo_1": float(np.quantile(z1, 0.25)), "iqr_hi_1": float(np.quantile(z1, 0.75)),
            "p_mannwhitney": float(p_mw),
        })
    pd.DataFrame(dist_rows).to_csv(DL_OUT / "f1_d_waveform_score_distributions.csv", index=False)
    pd.DataFrame(dist_stats).to_csv(DL_OUT / "f1_d_waveform_score_stats.csv", index=False)

    # (b) Pre-T0 ECG lead time / cutoff margins (Fig 1c)
    s1a_m = pd.DataFrame({"cohort": "MIMIC-IV", "margin_hr": m_full["ecg_lead_time_hr"].dropna()})
    s1a_m.to_csv(DL_OUT / "f1_c_mimic_ecg_leadtime.csv", index=False)
    s1a_v = pd.DataFrame({"cohort": "VitalDB", "margin_sec": (v_clin_full["opend"] - v_clin_full["max_sample_time_sec"]).dropna().clip(upper=30.0)})
    s1a_v.to_csv(DL_OUT / "f1_c_vitaldb_cutoff_margin.csv", index=False)

    # (c) Fig 2a-d: ROC & Calibration Deciles (NOW INCLUDING Fair 64-PCA on calibration plots!)
    roc_rows, cal_bin_rows, cal_rug_rows = [], [], []
    for coh_k, d_ev, y_c in [
        ("VitalDB", v_te, "post_opend_de_novo_organ_injury"),
        ("MIMIC-IV", m_te, "post_t0_major_adverse_30d"),
    ]:
        yv = d_ev[y_c].to_numpy(dtype=int)
        for m_code in ["M0", "M1", "M2", "M3", "M_naive64", "M_8pc_xgb"]:
            pv = clip_prob(d_ev[f"p_{m_code}"].to_numpy())
            fpr, tpr, _ = roc_curve(yv, pv)
            if len(fpr) > 240:
                idx = np.unique(np.linspace(0, len(fpr) - 1, 240).round().astype(int))
                fpr, tpr = fpr[idx], tpr[idx]
            for fx, ty in zip(fpr, tpr):
                roc_rows.append({"cohort": coh_k, "model": m_code, "fpr": float(fx), "tpr": float(ty)})
        for m_code in ["M1", "M3", "M_naive64"]:
            pv = clip_prob(d_ev[f"p_{m_code}"].to_numpy())
            bins = pd.qcut(pv, q=10, labels=False, duplicates="drop")
            for b_i in sorted(np.unique(bins)):
                m_b = bins == b_i
                nb, kb = int(m_b.sum()), int(yv[m_b].sum())
                lo_b, hi_b = wilson_ci(kb, nb)
                cal_bin_rows.append({
                    "cohort": coh_k, "model": m_code, "bin": int(b_i) + 1,
                    "pred_mean": float(np.mean(pv[m_b])), "obs_rate": float(kb / max(1, nb)),
                    "obs_lo": float(lo_b), "obs_hi": float(hi_b), "n_bin": nb,
                })
        pv_m3 = clip_prob(d_ev["p_M3"].to_numpy())
        for p_val, y_i in zip(pv_m3, yv):
            cal_rug_rows.append({"cohort": coh_k, "pred": float(p_val), "event": int(y_i)})
    pd.DataFrame(roc_rows).to_csv(DL_OUT / "f2_a_b_roc_curves.csv", index=False)
    pd.DataFrame(cal_bin_rows).to_csv(DL_OUT / "f2_c_d_calibration_deciles.csv", index=False)
    pd.DataFrame(cal_rug_rows).to_csv(DL_OUT / "f2_c_d_calibration_rug.csv", index=False)

    # (d) Fig 2e: Paired Bootstrap Contrasts (unified seed=42, explicit P_Holm!)
    contrast_rows = []
    for coh_k, exp_obj in [("VitalDB", v_prim_res), ("MIMIC-IV", m_prim_res)]:
        bc = exp_obj["bootstrap_locked_test"]
        for c_key, c_lbl, h_key in [
            ("M3_vs_M1_full_handover_gain", "Stage 3 vs Stage 1", None),
            ("M2_vs_M1_continuous_hemodynamic_gain", "Stage 2 vs Stage 1", None),
            ("M3_vs_M2_isolated_ecg_gain", "Stage 3 vs Stage 2*", f"{coh_k.split('-')[0]}_M3_vs_M2"),
            ("M3_vs_M_naive64_concat64_contrast", "Stage 3 vs 64-PC*", f"{coh_k.split('-')[0]}_M3_vs_Concat64"),
        ]:
            b = bc[c_key]
            contrast_rows.append({
                "cohort": coh_k, "contrast_key": c_key, "contrast_label": c_lbl,
                "d_auroc": b["delta_auroc"]["est"], "d_auroc_lo": b["delta_auroc"]["ci_lo"],
                "d_auroc_hi": b["delta_auroc"]["ci_hi"], "p_auroc": b["delta_auroc"]["p_boot"],
                "p_holm": holm_summary[h_key]["p_holm"] if h_key else None,
                "rpv_norm_pct": 100.0 * b["rpv_entropy_norm"]["est"],
                "p_rpv": b["rpv_entropy_norm"]["p_boot"],
            })
    pd.DataFrame(contrast_rows).to_csv(DL_OUT / "f2_e_paired_contrasts.csv", index=False)

    # (e) PCA Dimensionality Sweep (SSOT exact from B1_B2_REVISIONS_LOCKED.json, fixing all 6 S1 AUPRC errors!)
    pca_sweep_rows = []
    for cname in ("MIMIC-IV", "VitalDB"):
        ref_m3 = m_prim_res["stage_metrics"]["locked_test"]["M3"]["auroc"] if cname == "MIMIC-IV" else v_prim_res["stage_metrics"]["locked_test"]["M3"]["auroc"]
        ref_m2 = m_prim_res["stage_metrics"]["locked_test"]["M2"]["auroc"] if cname == "MIMIC-IV" else v_prim_res["stage_metrics"]["locked_test"]["M2"]["auroc"]
        for r in v9_b1b2["B1_pca_dimensionality_sensitivity"]["cohorts"][cname]:
            pca_sweep_rows.append({
                "cohort": cname,
                "k_pca": int(r["k_pca"]),
                "auroc": float(r["auroc"]),
                "auroc_ci_lo": float(r["auroc_ci_lo"]),
                "auroc_ci_hi": float(r["auroc_ci_hi"]),
                "auprc": float(r["auprc"]),
                "log_loss": float(r["log_loss"]),
                "brier": float(r["brier"]),
                "citl": float(r["citl"]),
                "cal_slope": float(r["cal_slope"]),
                "delta_auroc_M3_minus_k": round(ref_m3 - float(r["auroc"]), 4),
                "p_boot_vs_M3": float(r["p_boot_vs_M3"]),
                "m3_ref_auroc": round(ref_m3, 4),
                "m2_ref_auroc": round(ref_m2, 4),
            })
    pd.DataFrame(pca_sweep_rows).to_csv(DL_OUT / "f2_pca_dimensionality_sweep.csv", index=False)
    pd.DataFrame(pca_sweep_rows).to_csv(TBL_OUT / "Supplementary_Table_S1_PCA_Dimensionality_Sensitivity.csv", index=False)

    # (f) Fig 3a-d: 2D Joint Plane, 4-Phenotype Bars, Continuous Dose-Response
    pts_2d, grid_2d, cut_rows, dose_rows, pheno_rows = [], [], [], [], []
    for coh_k, d_all, d_ev, y_c, res_obj, obs_m, norm_m in [
        ("VitalDB", vp, v_oot, "post_opend_de_novo_organ_injury", v_prim_res, v_obs_m, v_normo_mask(v_oot)),
        ("MIMIC-IV", mp, m_oot, "post_t0_major_adverse_30d", m_prim_res, m_obs_m, m_normo_mask(m_oot)),
    ]:
        tr_sub = d_all[d_all["outer_split"] == "train"]
        cl_tr = safe_logit(tr_sub["p_M1"].to_numpy())
        cl_mu, cl_sd = float(np.mean(cl_tr)), max(float(np.std(cl_tr, ddof=1)), 1e-6)
        w_mu = res_obj["locked_thresholds_from_train"]["waveform_train_mean"]
        w_sd = max(res_obj["locked_thresholds_from_train"]["waveform_train_sd"], 1e-6)
        m1_cut_p = res_obj["locked_thresholds_from_train"]["m1_top20_prob"]
        wv_cut_s = res_obj["locked_thresholds_from_train"]["waveform_q75_score"]
        x_cut_z = float((safe_logit(np.array([m1_cut_p]))[0] - cl_mu) / cl_sd)
        y_cut_z = float((wv_cut_s - w_mu) / w_sd)
        cut_rows.append({"cohort": coh_k, "x_cut_z": x_cut_z, "y_cut_z": y_cut_z})

        d_ev_norm = d_ev.loc[norm_m].copy()
        cl_ev_z = (safe_logit(d_ev_norm["p_M1"].to_numpy()) - cl_mu) / cl_sd
        for cx, wy, yi, m1_low in zip(cl_ev_z, d_ev_norm["wave_z"].to_numpy(), d_ev_norm[y_c].to_numpy(int), d_ev_norm["m1_non_top20"].to_numpy(int)):
            pts_2d.append({
                "cohort": coh_k, "clin_z": float(np.clip(cx, -2.6, 3.2)), "wave_z": float(np.clip(wy, -2.6, 3.2)),
                "event": int(yi), "m1_non_top20": int(m1_low), "x_cut_z": x_cut_z, "y_cut_z": y_cut_z,
            })

        X_surf = np.column_stack([np.ones(len(tr_sub)), (cl_tr - cl_mu) / cl_sd, tr_sub["wave_z"].to_numpy()])
        fit_surf = sm.Logit(tr_sub[y_c].to_numpy(dtype=float), X_surf).fit(disp=0)
        for gx in np.linspace(-2.6, 3.2, 65):
            for gy in np.linspace(-2.6, 3.2, 65):
                lp = float(fit_surf.params[0] + fit_surf.params[1] * gx + fit_surf.params[2] * gy)
                grid_2d.append({"cohort": coh_k, "gx": float(gx), "gy": float(gy), "risk_pct": float(100.0 * expit(lp))})

        # 4-phenotype bars (observed MAP rows only)
        d_obs = d_ev.loc[obs_m].reset_index(drop=True)
        hc = norm_m[obs_m]
        wh = (d_obs["s_waveform"] >= wv_cut_s).to_numpy()
        for ord_i, (gcode, glbl, msk) in enumerate([
            ("Normo_Low", "MAP >= 65\nLow score", hc & (~wh)),
            ("Normo_High", "MAP >= 65\nHigh score", hc & wh),
            ("NonNormo_Low", "Hypotensive\nLow score", (~hc) & (~wh)),
            ("NonNormo_High", "Hypotensive\nHigh score", (~hc) & wh),
        ], start=1):
            sub_y = d_obs.loc[msk, y_c].to_numpy(dtype=int)
            ng, evg = int(len(sub_y)), int(sub_y.sum())
            lo, hi = wilson_ci(evg, ng)
            pheno_rows.append({
                "cohort": coh_k, "order": ord_i, "group_code": gcode, "group_label": glbl,
                "n": ng, "events": evg, "rate_pct": 100.0 * evg / max(1, ng),
                "ci_lo_pct": 100.0 * lo, "ci_hi_pct": 100.0 * hi,
            })

        # Continuous dose-response (BOTH normotensive & non-normotensive ribbons!)
        z_grid = np.linspace(-2.0, 2.5, 60)
        for t_flag, t_lbl in [(True, "Normotensive"), (False, "Non-normotensive")]:
            sub_t = d_obs.loc[hc if t_flag else (~hc)]
            fit_sp = sm.GLM(sub_t[y_c].to_numpy(float), pd.DataFrame({"const": 1.0, "z": sub_t["wave_z"].to_numpy(float)}), family=sm.families.Binomial()).fit(disp=0)
            pr = fit_sp.get_prediction(pd.DataFrame({"const": 1.0, "z": z_grid})).summary_frame()
            for zv, mu_v, lo_v, hi_v in zip(z_grid, pr["mean"], pr["mean_ci_lower"], pr["mean_ci_upper"]):
                dose_rows.append({
                    "cohort": coh_k, "tier_label": t_lbl, "wave_z": float(zv),
                    "risk_pct": float(100.0 * mu_v), "ci_lo_pct": float(100.0 * lo_v), "ci_hi_pct": float(100.0 * hi_v),
                })

    pd.DataFrame(pts_2d).to_csv(DL_OUT / "f3_a_b_joint_risk_plane_pts.csv", index=False)
    pd.DataFrame(grid_2d).to_csv(DL_OUT / "f3_a_b_joint_risk_grid.csv", index=False)
    pd.DataFrame(cut_rows).to_csv(DL_OUT / "f3_a_b_locked_cutoffs.csv", index=False)
    pd.DataFrame(pheno_rows).to_csv(DL_OUT / "f3_c_4phenotype_bars.csv", index=False)
    pd.DataFrame(dose_rows).to_csv(DL_OUT / "f3_d_continuous_dose_response.csv", index=False)

    # (g) Fig 3e: Firth Penalized Likelihood + Stage 2 Logit + 8-Cov DAG+HR + Joint 27-Cov Stress Forest
    f3e_rows = []
    for skey, coh_k, slbl in [
        ("MIMIC_OOT_all_normo", "MIMIC-IV", "MIMIC Normotensive\n(n=1,186; 47 ev)"),
        ("MIMIC_OOT_strict_low_m1", "MIMIC-IV", "MIMIC Normo + Low M1\n(n=998; 20 ev)"),
        ("VitalDB_Pure8PC_OOT_all_normo", "VitalDB", "VitalDB Normotensive\n(n=1,595; 80 ev)"),
        ("VitalDB_Pure8PC_OOT_strict_low_m1", "VitalDB", "VitalDB Normo + Low M1\n(n=1,289; 30 ev)"),
    ]:
        blk = normo_primary[skey]
        for albl, mkey in [
            ("Adj. Stage 2 (Firth)", "adj_m2"),
            ("8-Cov DAG+HR (Firth)", "dag_8cov_plus_hr"),
            ("Joint 26/27-Cov+HR (Firth)", "joint_plus_hr"),
            ("Joint 26-Cov (True HC3)", "joint_retained"),
        ]:
            if albl.endswith("(True HC3)"):
                obj = blk[mkey]["mle_sandwiches"]["hc3_true"]
                f3e_rows.append({
                    "cohort": coh_k, "stratum": slbl, "model": albl, "n": blk["n"], "events": blk["events"],
                    "or": obj["or"], "ci_lo": obj["ci_lo"], "ci_hi": obj["ci_hi"], "p_val": obj["p"],
                })
            else:
                obj = blk[mkey]["firth"]
                f3e_rows.append({
                    "cohort": coh_k, "stratum": slbl, "model": albl, "n": blk["n"], "events": blk["events"],
                    "or": obj["or"], "ci_lo": obj["pl_ci_lo"], "ci_hi": obj["pl_ci_hi"], "p_val": obj["p_plrt"],
                })
    pd.DataFrame(f3e_rows).to_csv(DL_OUT / "f3_e_firth_and_hc3_stress.csv", index=False)

    # (h) Fig 3f: Whole-OOT Subgroup Forest (Firth PL, explicitly labeled All OOT!)
    sub_rows = []
    for coh_k, d_src, y_c, lbl0, m0_b, lbl1, m1_b in [
        ("VitalDB", v_oot, "post_opend_de_novo_organ_injury", "Age < 65 yr", v_oot["age"] < 65, "Age >= 65 yr", v_oot["age"] >= 65),
        ("VitalDB", v_oot, "post_opend_de_novo_organ_injury", "Female sex", v_oot["sex_male"] == 0, "Male sex", v_oot["sex_male"] == 1),
        ("VitalDB", v_oot, "post_opend_de_novo_organ_injury", "ASA I–II", v_oot["asa"] <= 2, "ASA III–IV", v_oot["asa"] >= 3),
        ("MIMIC-IV", m_oot, "post_t0_major_adverse_30d", "Isolated CABG", m_oot["proc_CABG"] == 1, "Valve / combined / other", m_oot["proc_CABG"] == 0),
        ("MIMIC-IV", m_oot, "post_t0_major_adverse_30d", "No prior CKD code", m_oot["ckd"] == 0, "Prior CKD code", m_oot["ckd"] == 1),
    ]:
        X_i = np.column_stack([np.ones(len(d_src)), d_src["wave_z"].to_numpy(), m1_b.astype(float).to_numpy(), d_src["wave_z"].to_numpy() * m1_b.astype(float).to_numpy(), d_src["m1_logit"].to_numpy()])
        p_int = fit_firth_logit(X_i, d_src[y_c].to_numpy(float), target_idx=3, compute_profile_ci=True)["p_plrt"]
        for s_lbl, s_m in [(lbl0, m0_b), (lbl1, m1_b)]:
            sd_s = d_src.loc[s_m]
            X_s = np.column_stack([np.ones(len(sd_s)), sd_s["wave_z"].to_numpy(), sd_s["m1_logit"].to_numpy()])
            fr = fit_firth_logit(X_s, sd_s[y_c].to_numpy(float), target_idx=1, compute_profile_ci=True)
            sub_rows.append({
                "cohort": coh_k, "subgroup": s_lbl, "n": int(len(sd_s)), "events": int(sd_s[y_c].sum()),
                "aor_per_sd": fr["or"], "ci_lo": fr["pl_ci_lo"], "ci_hi": fr["pl_ci_hi"],
                "p_val": fr["p_plrt"], "p_interaction": p_int,
            })
    pd.DataFrame(sub_rows).to_csv(DL_OUT / "f3_f_whole_oot_subgroup_forest.csv", index=False)

    # (i) Fig 4a-f: DCA Curves, Exact Integer Capacity Triage Sweep, LODO/LOPO, Sensitivity Suite
    dca_v = compute_dca_curve(
        v_te["post_opend_de_novo_organ_injury"].to_numpy(int),
        {m: v_te[f"p_{m}"].to_numpy() for m in ["M0", "M1", "M2", "M3", "M_naive64", "M_8pc_xgb", "M_8pc_ungated"]},
        np.linspace(0.02, 0.35, 67),
    )
    dca_m = compute_dca_curve(
        m_te["post_t0_major_adverse_30d"].to_numpy(int),
        {m: m_te[f"p_{m}"].to_numpy() for m in ["M0", "M1", "M2", "M3", "M_naive64", "M_8pc_xgb", "M_8pc_ungated"]},
        np.linspace(0.02, 0.35, 67),
    )
    dca_v.to_csv(DL_OUT / "f4_a_vitaldb_dca_locked_test.csv", index=False)
    dca_m.to_csv(DL_OUT / "f4_b_mimic_dca_locked_test.csv", index=False)

    cap_rows = []
    for coh_k, d_ev, y_c in [
        ("VitalDB", v_te, "post_opend_de_novo_organ_injury"),
        ("MIMIC-IV", m_te, "post_t0_major_adverse_30d"),
    ]:
        yv = d_ev[y_c].to_numpy(int)
        for pct in range(5, 36):
            for m_code in ["M1", "M2", "M3", "M_naive64"]:
                tr_d = compute_triage_exact_pct(yv, d_ev[f"p_{m_code}"].to_numpy(), pct)
                cap_rows.append({
                    "cohort": coh_k, "model": m_code, "capacity_pct": pct, "n_flagged": tr_d["n_flagged"],
                    "tp": tr_d["tp"], "sensitivity_pct": tr_d["sensitivity_pct"],
                    "ppv_pct": tr_d["ppv_pct"], "nne": tr_d["nne"], "captured_per_1000": tr_d["events_captured_per_1000"],
                })
    pd.DataFrame(cap_rows).to_csv(DL_OUT / "f4_c_d_capacity_triage_sweep.csv", index=False)

    lodo_rows = []
    for dept, _ in v_te.groupby("department"):
        rem = v_te[v_te["department"] != dept]
        if rem["post_opend_de_novo_organ_injury"].sum() >= 10:
            lodo_rows.append({
                "cohort": "VitalDB", "left_out": str(dept), "n_rem": int(len(rem)),
                "auroc_M1": float(roc_auc_score(rem["post_opend_de_novo_organ_injury"], rem["p_M1"])),
                "auroc_M3": float(roc_auc_score(rem["post_opend_de_novo_organ_injury"], rem["p_M3"])),
            })
    for proc, _ in m_te.groupby("procedure_type"):
        rem = m_te[m_te["procedure_type"] != proc]
        if rem["post_t0_major_adverse_30d"].sum() >= 10:
            lodo_rows.append({
                "cohort": "MIMIC-IV", "left_out": str(proc), "n_rem": int(len(rem)),
                "auroc_M1": float(roc_auc_score(rem["post_t0_major_adverse_30d"], rem["p_M1"])),
                "auroc_M3": float(roc_auc_score(rem["post_t0_major_adverse_30d"], rem["p_M3"])),
            })
    pd.DataFrame(lodo_rows).to_csv(DL_OUT / "f4_e_leave_one_group_out.csv", index=False)

    # (j) Supplementary Figure S1 layers (durations, IPOW SMD balance, MIMIC era calibration)
    v_clin_full[["department", "operation_duration_min", "n_vital_pts_last30m"]].to_csv(DL_OUT / "s1_b_vital_duration.csv", index=False)
    ipow_plot_cols = [
        ("age", "Age"), ("sex_male", "Male sex"), ("bmi", "BMI"), ("asa", "ASA physical status"),
        ("is_emergency", "Emergency surgery"), ("operation_duration_min", "Operation duration"),
        ("log1p_preop_hosp_days", "Preop hospital days (log)"), ("t0_egfr", "Baseline eGFR"),
        ("t0_hb", "Preop hemoglobin"), ("t0_alb", "Preop albumin"),
        ("used_invasive_art", "Invasive arterial line"), ("twa_map_lt65", "TWA-MAP < 65 mmHg"),
    ]
    tested_all = vp["has_postop_cr_7d"].to_numpy() == 1
    w_ip_arr = vp["ipow_weight"].to_numpy(float)
    smd_rows = []
    for col_c, lbl_c in ipow_plot_cols:
        x_all = vp[col_c].fillna(vp.loc[tr_ip, col_c].median()).to_numpy(float)
        sd_all = max(float(np.std(x_all)), 1e-6)
        smd_rows.append({
            "covariate": lbl_c,
            "smd_unweighted": abs(float(np.mean(x_all[tested_all]) - np.mean(x_all))) / sd_all,
            "smd_ipow": abs(float(np.average(x_all[tested_all], weights=w_ip_arr[tested_all])) - float(np.mean(x_all))) / sd_all,
        })
    pd.DataFrame(smd_rows).to_csv(DL_OUT / "s1_c_ipow_smd_balance.csv", index=False)
    m_oot[["outer_split", "anchor_year_group", "post_t0_major_adverse_30d", "p_M1", "p_M3"]].to_csv(DL_OUT / "s1_d_mimic_temporal_stability.csv", index=False)

    # (k) Supplementary Table S2 & Fig S2c-d: Pure-8PC Normotensive Physiological Interpretability (ALL rows, zero omitted null rows!)
    # Compute training-fitted PC1-PC8 for both cohorts
    Ev_all, _ = _get_v_emb(vp)
    tr_v_m = (vp["outer_split"] == "train").to_numpy()
    sc_v = StandardScaler().fit(Ev_all[tr_v_m])
    pca_v = PCA(n_components=8, random_state=42, svd_solver="full").fit(sc_v.transform(Ev_all[tr_v_m]))
    Zv = pca_v.transform(sc_v.transform(Ev_all))
    for j in range(8):
        vp[f"ecg_pc{j+1}"] = Zv[:, j]
    v_normo_s2 = vp.loc[(vp["outer_split"] != "train") & v_normo_mask(vp)].copy()
    v_normo_s2["wave_hi"] = (v_normo_s2["s_waveform"] >= v_q75).astype(int)
    v_normo_s2["sd1_sd2_ratio"] = v_normo_s2["hrv_sd1"] / v_normo_s2["hrv_sd2"].replace(0, np.nan)
    v_normo_s2["crmssd"] = v_normo_s2["hrv_rmssd"] / ((v_normo_s2["hrv_mean_rr"] / 1000.0) ** 2).replace(0, np.nan)

    m_emb_cols = [f"embedding_{j:04d}" for j in range(1024)]
    m_e_join = mp[["hadm_id"]].merge(m_full[["hadm_id", *m_emb_cols]].drop_duplicates("hadm_id"), on="hadm_id", how="left", validate="one_to_one")
    Em_all = m_e_join[m_emb_cols].fillna(0.0).to_numpy(dtype=np.float32)
    tr_m_m = (mp["outer_split"] == "train").to_numpy()
    sc_m = StandardScaler().fit(Em_all[tr_m_m])
    pca_m = PCA(n_components=8, random_state=42, svd_solver="full").fit(sc_m.transform(Em_all[tr_m_m]))
    Zm = pca_m.transform(sc_m.transform(Em_all))
    for j in range(8):
        mp[f"ecg_pc{j+1}"] = Zm[:, j]
    m_normo_s2 = mp.loc[(mp["outer_split"] != "train") & m_normo_mask(mp)].copy()
    m_normo_s2["wave_hi"] = (m_normo_s2["s_waveform"] >= m_q75).astype(int)

    def _summarize_s2(df_s: pd.DataFrame, coh_lbl: str, specs: list[tuple[str, str, str, str]]) -> list[dict]:
        rows = []
        hi_df = df_s[df_s["wave_hi"] == 1]
        lo_df = df_s[df_s["wave_hi"] == 0]
        sw = df_s["s_waveform"].to_numpy(float)
        for col, lbl, dom, ftype in specs:
            if col not in df_s.columns:
                continue
            v_all = pd.to_numeric(df_s[col], errors="coerce")
            v_hi = pd.to_numeric(hi_df[col], errors="coerce").dropna()
            v_lo = pd.to_numeric(lo_df[col], errors="coerce").dropna()
            if len(v_hi) < 5 or len(v_lo) < 5:
                continue
            ok = v_all.notna().to_numpy()
            rho, p_rho = spearmanr(sw[ok], v_all.to_numpy(float)[ok])
            if ftype == "binary":
                p1, p0 = float(v_hi.mean()), float(v_lo.mean())
                hi_s, lo_s = f"{int(v_hi.sum())} ({100*p1:.1f}%)", f"{int(v_lo.sum())} ({100*p0:.1f}%)"
                smd = (p1 - p0) / math.sqrt(max(0.5 * (p1 * (1 - p1) + p0 * (1 - p0)), 1e-8))
                _, pval = fisher_exact([[int(v_hi.sum()), int(len(v_hi) - v_hi.sum())], [int(v_lo.sum()), int(len(v_lo) - v_lo.sum())]])
            else:
                hi_s = f"{v_hi.median():.2f} ({v_hi.quantile(0.25):.2f}–{v_hi.quantile(0.75):.2f})"
                lo_s = f"{v_lo.median():.2f} ({v_lo.quantile(0.25):.2f}–{v_lo.quantile(0.75):.2f})"
                smd = (v_hi.mean() - v_lo.mean()) / math.sqrt(max(0.5 * (v_hi.var(ddof=1) + v_lo.var(ddof=1)), 1e-8))
                _, pval = mannwhitneyu(v_hi, v_lo, alternative="two-sided")
            rows.append({
                "cohort": coh_lbl, "domain": dom, "feature": col, "label": lbl, "type": ftype,
                "high_score": hi_s, "low_score": lo_s, "signed_smd": round(float(smd), 3),
                "spearman_rho": round(float(rho), 3), "p_value": float(pval), "p_spearman": float(p_rho),
            })
        return rows

    v_s2_rows = _summarize_s2(v_normo_s2, "VitalDB", [
        ("end15m_hr", "Terminal 15-min HR (bpm)", "Hemodynamics", "cont"),
        ("hr_mean", "Pre-T0 mean HR (bpm)", "Hemodynamics", "cont"),
        ("end15m_shock_index", "Terminal 15-min shock index", "Hemodynamics", "cont"),
        ("end15m_map", "Terminal 15-min MAP (mmHg)", "Hemodynamics", "cont"),
        ("twa_map_lt65", "TWA-MAP < 65 mmHg", "Hemodynamics", "cont"),
        ("hrv_mean_rr", "Mean NN interval (ms)", "External HRV (not in score)", "cont"),
        ("crmssd", "HR-corrected cRMSSD (ms/s²)", "External HRV (not in score)", "cont"),
        ("sd1_sd2_ratio", "Poincaré SD1/SD2 ratio", "External HRV (not in score)", "cont"),
        ("hrv_rmssd", "RMSSD (ms)", "External HRV (not in score)", "cont"),
        ("hrv_sd1", "Poincaré SD1 (ms)", "External HRV (not in score)", "cont"),
        ("hrv_sd2", "Poincaré SD2 (ms)", "External HRV (not in score)", "cont"),
        ("hrv_sdnn", "SDNN (ms)", "External HRV (not in score)", "cont"),
        ("hrv_pnn50", "pNN50 (%)", "External HRV (not in score)", "cont"),
        ("ecg_window_dispersion", "ECG window dispersion", "External ECG Drift", "cont"),
        ("ecg_intraop_cosine_drift", "Intraop ECG cosine drift", "External ECG Drift", "cont"),
        ("age", "Age (yr)", "Clinical", "cont"),
        ("sex_male", "Male sex", "Clinical", "binary"),
        ("asa", "ASA physical status", "Clinical", "cont"),
        ("t0_egfr", "Preop eGFR (mL/min/1.73m²)", "Clinical", "cont"),
        ("t0_hb", "Preop hemoglobin (g/dL)", "Clinical", "cont"),
        ("operation_duration_min", "Operation duration (min)", "Clinical", "cont"),
        *[(f"ecg_pc{j}", f"ECGFounder PC{j}", "Embedding PC", "cont") for j in range(1, 9)],
    ])
    m_s2_rows = _summarize_s2(m_normo_s2, "MIMIC-IV", [
        ("proc_CABG", "Isolated CABG", "Procedure", "binary"),
        ("proc_Valve", "Valve surgery", "Procedure", "binary"),
        ("proc_CABG_Valve", "Combined CABG + valve", "Procedure", "binary"),
        ("age_at_admit", "Age (yr)", "Clinical", "cont"),
        ("sex_male", "Male sex", "Clinical", "binary"),
        ("bicarb_min", "Min pre-T0 bicarbonate (mmol/L)", "Laboratory", "cont"),
        ("hemoglobin_min", "Min pre-T0 hemoglobin (g/dL)", "Laboratory", "cont"),
        ("lactate_max", "Max pre-T0 lactate (mmol/L)", "Laboratory", "cont"),
        ("creatinine_last", "Last pre-T0 creatinine (mg/dL)", "Laboratory", "cont"),
        ("prior_af", "Prior AF (prior-adm coded)", "Comorbidity", "binary"),
        ("chf", "Prior CHF (prior-adm coded)", "Comorbidity", "binary"),
        ("has_prior_adm", "Has prior hospitalization record", "Comorbidity", "binary"),
        ("end6h_hr_mean", "Terminal 6-h HR (bpm)", "Hemodynamics", "cont"),
        ("hr_mean", "24-h mean HR (bpm)", "Hemodynamics", "cont"),
        ("end6h_map_mean", "Terminal 6-h MAP (mmHg)", "Hemodynamics", "cont"),
        ("end6h_shock_index", "Terminal 6-h shock index", "Hemodynamics", "cont"),
        ("vaso_active_at_t0", "Active vasopressor at T0", "Hemodynamics", "binary"),
        *[(f"ecg_pc{j}", f"ECGFounder PC{j}", "Embedding PC", "cont") for j in range(1, 9)],
    ])
    pd.DataFrame(v_s2_rows).to_csv(DL_OUT / "s2_c_vitaldb_pure8pc_interpretability.csv", index=False)
    pd.DataFrame(m_s2_rows).to_csv(DL_OUT / "s2_d_mimic_interpretability.csv", index=False)
    pd.DataFrame([*v_s2_rows, *m_s2_rows]).to_csv(TBL_OUT / "Supplementary_Table_S2_Normotensive_Interpretability_Full.csv", index=False)

    # (l) Expanded Publication Table 1 (includes ASA, Emergency, Procedure mix, and Prior-Admission Capture Rate!)
    v_dev, m_dev = vp[vp["outer_split"] != "test"], mp[mp["outer_split"] != "test"]
    t1_rows = [
        {"Characteristic": "Unique patients (1 handover/patient), n", "VitalDB_Dev": f"{len(v_dev):,}", "VitalDB_Test": f"{len(v_te):,}", "MIMIC_Dev": f"{len(m_dev):,}", "MIMIC_Test": f"{len(m_te):,}"},
        {"Characteristic": "Age, yr, median (IQR)", "VitalDB_Dev": fmt_med_iqr(v_dev["age"]), "VitalDB_Test": fmt_med_iqr(v_te["age"]), "MIMIC_Dev": fmt_med_iqr(m_dev["age_at_admit"]), "MIMIC_Test": fmt_med_iqr(m_te["age_at_admit"])},
        {"Characteristic": "Male sex, n (%)", "VitalDB_Dev": fmt_n_pct(v_dev["sex_male"]), "VitalDB_Test": fmt_n_pct(v_te["sex_male"]), "MIMIC_Dev": fmt_n_pct(m_dev["sex_male"]), "MIMIC_Test": fmt_n_pct(m_te["sex_male"])},
        {"Characteristic": "Prior hospitalization record (MIMIC comorbidity source), n (%)", "VitalDB_Dev": "N/A (preop chart)", "VitalDB_Test": "N/A (preop chart)", "MIMIC_Dev": fmt_n_pct(m_dev["has_prior_adm"]), "MIMIC_Test": fmt_n_pct(m_te["has_prior_adm"])},
        {"Characteristic": "Hypertension, n (%)*", "VitalDB_Dev": fmt_n_pct(v_dev["preop_htn"]), "VitalDB_Test": fmt_n_pct(v_te["preop_htn"]), "MIMIC_Dev": fmt_n_pct(m_dev["htn"]), "MIMIC_Test": fmt_n_pct(m_te["htn"])},
        {"Characteristic": "Diabetes mellitus, n (%)*", "VitalDB_Dev": fmt_n_pct(v_dev["preop_dm"]), "VitalDB_Test": fmt_n_pct(v_te["preop_dm"]), "MIMIC_Dev": fmt_n_pct(m_dev["dm"]), "MIMIC_Test": fmt_n_pct(m_te["dm"])},
        {"Characteristic": "ASA class III–IV / Emergency surgery (VitalDB), n (%)", "VitalDB_Dev": f"{int((v_dev['asa']>=3).sum()):,} ({100*(v_dev['asa']>=3).mean():.1f}%) / {int(v_dev['is_emergency'].sum()):,} ({100*v_dev['is_emergency'].mean():.1f}%)", "VitalDB_Test": f"{int((v_te['asa']>=3).sum()):,} ({100*(v_te['asa']>=3).mean():.1f}%) / {int(v_te['is_emergency'].sum()):,} ({100*v_te['is_emergency'].mean():.1f}%)", "MIMIC_Dev": "—", "MIMIC_Test": "—"},
        {"Characteristic": "Isolated CABG / Valve or combined (MIMIC-IV), n (%)", "VitalDB_Dev": "—", "VitalDB_Test": "—", "MIMIC_Dev": f"{int(m_dev['proc_CABG'].sum()):,} ({100*m_dev['proc_CABG'].mean():.1f}%) / {int((m_dev['proc_CABG']==0).sum()):,} ({100*(m_dev['proc_CABG']==0).mean():.1f}%)", "MIMIC_Test": f"{int(m_te['proc_CABG'].sum()):,} ({100*m_te['proc_CABG'].mean():.1f}%) / {int((m_te['proc_CABG']==0).sum()):,} ({100*(m_te['proc_CABG']==0).mean():.1f}%)"},
        {"Characteristic": "Handover landmark window", "VitalDB_Dev": fmt_med_iqr(v_dev["operation_duration_min"]) + " min", "VitalDB_Test": fmt_med_iqr(v_te["operation_duration_min"]) + " min", "MIMIC_Dev": "24.0 h ICU", "MIMIC_Test": "24.0 h ICU"},
        {"Characteristic": "Pre-T0 creatinine, mg/dL", "VitalDB_Dev": fmt_med_iqr(v_dev["t0_cr"], 2), "VitalDB_Test": fmt_med_iqr(v_te["t0_cr"], 2), "MIMIC_Dev": fmt_med_iqr(m_dev["creatinine_last"], 2), "MIMIC_Test": fmt_med_iqr(m_te["creatinine_last"], 2)},
        {"Characteristic": "7-day post-T0 SCr surveillance, n (%)", "VitalDB_Dev": fmt_n_pct(v_dev["has_postop_cr_7d"]), "VitalDB_Test": fmt_n_pct(v_te["has_postop_cr_7d"]), "MIMIC_Dev": fmt_n_pct(m_dev["has_post_t0_cr_7d"]), "MIMIC_Test": fmt_n_pct(m_te["has_post_t0_cr_7d"])},
        {"Characteristic": "Pre-T0 MAP mean, mmHg", "VitalDB_Dev": fmt_med_iqr(v_dev["map_mean"]), "VitalDB_Test": fmt_med_iqr(v_te["map_mean"]), "MIMIC_Dev": fmt_med_iqr(m_dev["map_mean"]), "MIMIC_Test": fmt_med_iqr(m_te["map_mean"])},
        {"Characteristic": "Pre-T0 TWA-MAP < 65 mmHg, mmHg", "VitalDB_Dev": fmt_med_iqr(v_dev["twa_map_lt65"], 2), "VitalDB_Test": fmt_med_iqr(v_te["twa_map_lt65"], 2), "MIMIC_Dev": fmt_med_iqr(m_dev["twa_map_lt65"], 2), "MIMIC_Test": fmt_med_iqr(m_te["twa_map_lt65"], 2)},
        {"Characteristic": "Primary post-T0 organ-injury outcome, n (%)", "VitalDB_Dev": fmt_n_pct(v_dev["post_opend_de_novo_organ_injury"]), "VitalDB_Test": fmt_n_pct(v_te["post_opend_de_novo_organ_injury"]), "MIMIC_Dev": fmt_n_pct(m_dev["post_t0_major_adverse_30d"]), "MIMIC_Test": fmt_n_pct(m_te["post_t0_major_adverse_30d"])},
    ]
    pd.DataFrame(t1_rows).to_csv(TBL_OUT / "Table1_Baseline_Characteristics_V10.csv", index=False)

    # -------------------------------------------------------------------------
    # 7. Save Complete Strict-RFC-8259 V10 Master JSON
    # -------------------------------------------------------------------------
    print("[7/7] Writing strict RFC 8259 MASTER_V10_PURE8PC_LOCKED.json...")
    v10_master = {
        "version": "V10_CMPB_PURE8PC_SSOT_20261206",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "harmonization_policy": "VitalDB primary s_waveform upgraded to pure 8-PC ECGFounder (zero HRV, zero drift); MIMIC-IV retains pure 8-PC ECGFounder + L2 norm + lead-fallback indicator (zero HRV).",
        "holm_4_primary_contrasts": holm_summary,
        "vitaldb_primary_pure8pc": v_prim_res,
        "vitaldb_coprimary_severe_pure8pc": v_sev_res,
        "vitaldb_allcomers_fallback_pure8pc": v_allc_res,
        "mimic_primary_v10": m_prim_res,
        "mimic_coprimary_mortality30d_v10": m_death_res,
        "v9_secondary_benchmarks_reference": {
            "vitaldb_postop_7d_aki_ipow": v9_master["vitaldb_postop_7d_aki_ipow"],
            "vitaldb_nontransplant_escalation": v9_master["vitaldb_nontransplant_escalation"],
            "vitaldb_sensitivity_with_charted_totals": v9_master["vitaldb_sensitivity_with_charted_totals"],
            "mimic_post_t0_incident_aki": v9_master["mimic_post_t0_incident_aki"],
            "mimic_era_2017_2019_sensitivity": v9_master["mimic_era_2017_2019_sensitivity"],
        },
        "normotensive_primary_and_test_alone": normo_primary,
        "normotension_x_waveform_interactions": interactions,
        "vitaldb_surveillance_ipow_vasopressor": vital_surveillance,
        "vitaldb_4arm_feature_ablation": ablation_arms,
        "vitaldb_hrv_fragmentation": hrv_frag,
        "mimic_confounding_rhythm_timing_stress": mimic_stress,
        "gamma_extended_grid_0_to_5": gamma_audit,
        "pca_dimensionality_sweep": pca_sweep_rows,
        "waveform_score_distributions_stats": dist_stats,
        "leave_one_group_out_stability": lodo_rows,
        "cpu_latency_benchmark_locked": v9_ab.get("A2_cdss_inference_latency_and_graceful_fallback", {}),
        "missing_map_oot_audit": {
            "vitaldb_oot_missing_map_n": int((~v_obs_m).sum()),
            "vitaldb_oot_missing_map_events": int(v_oot.loc[~v_obs_m, "post_opend_de_novo_organ_injury"].sum()),
            "vitaldb_oot_missing_map_rate_pct": round(100.0 * float(v_oot.loc[~v_obs_m, "post_opend_de_novo_organ_injury"].mean()), 2),
            "mimic_oot_missing_map_n": int((~m_obs_m).sum()),
            "mimic_oot_missing_map_events": int(m_oot.loc[~m_obs_m, "post_t0_major_adverse_30d"].sum()),
        },
    }

    out_json = RES_OUT / "MASTER_V10_PURE8PC_LOCKED.json"
    out_json.write_text(json.dumps(sanitize_json(v10_master), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"DONE: {out_json} ({out_json.stat().st_size:,} bytes) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
