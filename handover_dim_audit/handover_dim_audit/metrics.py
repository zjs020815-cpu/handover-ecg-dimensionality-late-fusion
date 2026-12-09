"""Core calibration, discrimination, clinical utility, and paired patient-cluster bootstrap metrics."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

CLIP_EPS = 1e-6


def safe_clip_prob(p: np.ndarray, eps: float = CLIP_EPS) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def safe_logit(p: np.ndarray, eps: float = CLIP_EPS) -> np.ndarray:
    return logit(safe_clip_prob(p, eps=eps))


def fit_citl_and_slope(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """MLE calibration-in-the-large (intercept with unit slope) and logistic calibration slope."""
    y_arr = np.asarray(y, dtype=np.float64)
    lp = safe_logit(p)
    if len(y_arr) < 5 or np.sum(y_arr) == 0 or np.sum(y_arr) == len(y_arr):
        return float("nan"), float("nan")

    def _nll_int(a_arr: np.ndarray) -> float:
        q = safe_clip_prob(expit(lp + float(a_arr[0])))
        return float(-np.mean(y_arr * np.log(q) + (1.0 - y_arr) * np.log(1.0 - q)))

    res_i = minimize(_nll_int, x0=np.array([0.0]), method="BFGS")
    citl = float(res_i.x[0]) if res_i.success else float("nan")

    def _nll_slp(th: np.ndarray) -> float:
        q = safe_clip_prob(expit(float(th[0]) + float(th[1]) * lp))
        return float(-np.mean(y_arr * np.log(q) + (1.0 - y_arr) * np.log(1.0 - q)))

    res_s = minimize(_nll_slp, x0=np.array([0.0, 1.0]), method="BFGS")
    slope = float(res_s.x[1]) if res_s.success else float("nan")
    return citl, slope


def calc_net_benefit(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
    """Decision-curve Net Benefit per patient at probability threshold pt."""
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = safe_clip_prob(p)
    pred_pos = p_arr >= threshold
    n = float(len(y_arr))
    tp = float(np.sum(pred_pos & (y_arr == 1.0)))
    fp = float(np.sum(pred_pos & (y_arr == 0.0)))
    odds = threshold / (1.0 - threshold)
    return (tp / n) - (fp / n) * odds


def calc_binary_metrics(y: np.ndarray, p: np.ndarray, nb_thresholds: tuple[float, ...] = (0.05, 0.10, 0.15)) -> dict[str, float]:
    y_arr = np.asarray(y, dtype=np.int64)
    p_arr = safe_clip_prob(p)
    citl, slope = fit_citl_and_slope(y_arr, p_arr)
    oe = float(np.sum(y_arr) / max(float(np.sum(p_arr)), 1e-12))
    out: dict[str, float] = {
        "n": float(len(y_arr)),
        "events": float(np.sum(y_arr)),
        "auroc": float(roc_auc_score(y_arr, p_arr)),
        "auprc": float(average_precision_score(y_arr, p_arr)),
        "log_loss": float(log_loss(y_arr, p_arr)),
        "brier": float(brier_score_loss(y_arr, p_arr)),
        "oe_ratio": oe,
        "citl": citl,
        "cal_slope": slope,
    }
    for pt in nb_thresholds:
        out[f"nb_per100_at_{int(round(pt * 100))}pct"] = 100.0 * calc_net_benefit(y_arr, p_arr, pt)
    return out


def paired_cluster_bootstrap(
    y: np.ndarray,
    group_ids: np.ndarray,
    p_new: np.ndarray,
    p_ref: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired patient-cluster bootstrap for ΔAUROC and ΔLogLoss (positive ΔLogLoss = new improves LogLoss)."""
    y_arr = np.asarray(y, dtype=np.int64)
    g_arr = np.asarray(group_ids)
    p1 = safe_clip_prob(p_new)
    p0 = safe_clip_prob(p_ref)

    pt_dauc = float(roc_auc_score(y_arr, p1) - roc_auc_score(y_arr, p0))
    pt_dll = float(log_loss(y_arr, p0) - log_loss(y_arr, p1))

    uniq_g, inv = np.unique(g_arr, return_inverse=True)
    # Pre-index row positions per unique cluster
    cluster_rows = [np.flatnonzero(inv == i) for i in range(len(uniq_g))]
    one_to_one = len(uniq_g) == len(y_arr)

    rng = np.random.default_rng(seed)
    d_aucs: list[float] = []
    d_lls: list[float] = []
    n_g = len(uniq_g)

    for _ in range(n_boot):
        draw = rng.integers(0, n_g, size=n_g)
        idx = draw if one_to_one else np.concatenate([cluster_rows[i] for i in draw])
        ys = y_arr[idx]
        s = int(np.sum(ys))
        if s < 2 or s >= len(ys) - 1:
            continue
        d_aucs.append(float(roc_auc_score(ys, p1[idx]) - roc_auc_score(ys, p0[idx])))
        d_lls.append(float(log_loss(ys, p0[idx]) - log_loss(ys, p1[idx])))

    da = np.asarray(d_aucs, dtype=np.float64)
    dl = np.asarray(d_lls, dtype=np.float64)

    def _p_two_sided(arr: np.ndarray) -> float:
        if len(arr) == 0:
            return float("nan")
        p_pos = float(np.mean(arr >= 0.0))
        p_neg = float(np.mean(arr <= 0.0))
        return min(1.0, 2.0 * min(p_pos, p_neg))

    return {
        "n_valid_boot": int(len(da)),
        "delta_auroc": round(pt_dauc, 5),
        "delta_auroc_ci_lo": round(float(np.quantile(da, 0.025)), 5),
        "delta_auroc_ci_hi": round(float(np.quantile(da, 0.975)), 5),
        "delta_auroc_p": round(_p_two_sided(da), 5),
        "delta_logloss_pos_better": round(pt_dll, 5),
        "delta_logloss_ci_lo": round(float(np.quantile(dl, 0.025)), 5),
        "delta_logloss_ci_hi": round(float(np.quantile(dl, 0.975)), 5),
        "delta_logloss_p": round(_p_two_sided(dl), 5),
    }
