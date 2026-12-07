#!/usr/bin/env python3
"""
v10_stats_helpers.py
Shared exact Firth (1993) penalized logistic regression with profile penalized
likelihood 95% CIs & PLRT P values, plus exact MLE / HC0 / true leverage-inflated
HC3 sandwich variance estimators (cross-verified against R sandwich::vcovHC).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import chi2, norm


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p_c = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def clip_prob(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf and numpy scalars for strict RFC 8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (not math.isfinite(v)) else v
    return obj


def _firth_eval(X: np.ndarray, y: np.ndarray, beta: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    eta = np.clip(X @ beta, -30.0, 30.0)
    p = expit(eta)
    w = np.clip(p * (1.0 - p), 1e-12, None)
    ll = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
    info = X.T @ (X * w[:, None])
    sign, logdet = np.linalg.slogdet(info)
    if sign <= 0 or not np.isfinite(logdet):
        return -np.inf, np.full_like(beta, np.nan), info, np.zeros(len(y))
    pen_ll = ll + 0.5 * float(logdet)
    info_inv = np.linalg.inv(info)
    h = w * np.sum((X @ info_inv) * X, axis=1)
    u_star = X.T @ (y - p + h * (0.5 - p))
    return pen_ll, u_star, info, h


def fit_firth_logit(
    X: np.ndarray,
    y: np.ndarray,
    target_idx: int = 1,
    compute_profile_ci: bool = True,
    max_iter: int = 200,
    tol: float = 1e-9,
) -> dict[str, Any]:
    n, p_dim = X.shape
    beta = np.zeros(p_dim, dtype=np.float64)
    p_bar = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    beta[0] = math.log(p_bar / (1.0 - p_bar))

    pen_ll, u_star, info, _ = _firth_eval(X, y, beta)
    converged = False
    for _ in range(max_iter):
        if np.max(np.abs(u_star)) < tol:
            converged = True
            break
        try:
            step = np.linalg.solve(info, u_star)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(info) @ u_star
        max_s = float(np.max(np.abs(step)))
        if max_s > 5.0:
            step = step * (5.0 / max_s)
        alpha = 1.0
        improved = False
        for _ in range(30):
            cand = beta + alpha * step
            c_ll, c_u, c_info, _ = _firth_eval(X, y, cand)
            if np.isfinite(c_ll) and c_ll >= pen_ll - 1e-12:
                beta, pen_ll, u_star, info = cand, c_ll, c_u, c_info
                improved = True
                break
            alpha *= 0.5
        if not improved:
            break
        if np.max(np.abs(alpha * step)) < tol and np.max(np.abs(u_star)) < 1e-6:
            converged = True
            break

    cov = np.linalg.pinv(info)
    b_hat = float(beta[target_idx])
    se_wald = float(math.sqrt(max(cov[target_idx, target_idx], 1e-18)))
    p_wald = float(2.0 * (1.0 - norm.cdf(abs(b_hat / se_wald))))
    res: dict[str, Any] = {
        "converged": bool(converged),
        "max_abs_score": float(np.max(np.abs(u_star))),
        "pen_ll": float(pen_ll),
        "beta": b_hat,
        "se_wald": se_wald,
        "or": float(math.exp(b_hat)) if abs(b_hat) <= 40 else None,
        "wald_ci_lo": float(math.exp(b_hat - 1.959964 * se_wald)) if abs(b_hat - 1.959964 * se_wald) <= 40 else None,
        "wald_ci_hi": float(math.exp(b_hat + 1.959964 * se_wald)) if abs(b_hat + 1.959964 * se_wald) <= 40 else None,
        "p_wald": p_wald,
    }
    if not compute_profile_ci:
        return res

    free_idx = [j for j in range(p_dim) if j != target_idx]

    def max_pen_ll_given(b_fixed: float) -> float:
        b_cur = beta.copy()
        b_cur[target_idx] = b_fixed
        cur_ll, cur_u, cur_info, _ = _firth_eval(X, y, b_cur)
        if not np.isfinite(cur_ll):
            b_cur = np.zeros(p_dim, dtype=np.float64)
            b_cur[0] = math.log(p_bar / (1.0 - p_bar))
            b_cur[target_idx] = b_fixed
            cur_ll, cur_u, cur_info, _ = _firth_eval(X, y, b_cur)
        for _ in range(120):
            u_f = cur_u[free_idx]
            if np.max(np.abs(u_f)) < 1e-8:
                break
            info_ff = cur_info[np.ix_(free_idx, free_idx)]
            try:
                step_f = np.linalg.solve(info_ff, u_f)
            except np.linalg.LinAlgError:
                step_f = np.linalg.pinv(info_ff) @ u_f
            ms = float(np.max(np.abs(step_f)))
            if ms > 5.0:
                step_f = step_f * (5.0 / ms)
            alpha = 1.0
            ok = False
            for _ in range(25):
                cand = b_cur.copy()
                cand[free_idx] += alpha * step_f
                cand[target_idx] = b_fixed
                c_ll, c_u, c_info, _ = _firth_eval(X, y, cand)
                if np.isfinite(c_ll) and c_ll >= cur_ll - 1e-12:
                    b_cur, cur_ll, cur_u, cur_info = cand, c_ll, c_u, c_info
                    ok = True
                    break
                alpha *= 0.5
            if not ok or (np.max(np.abs(alpha * step_f)) < 1e-9 and np.max(np.abs(cur_u[free_idx])) < 1e-6):
                break
        return float(cur_ll)

    ll_null = max_pen_ll_given(0.0)
    lr_stat = max(0.0, 2.0 * (pen_ll - ll_null))
    p_plrt = float(chi2.sf(lr_stat, df=1))
    target_ll = pen_ll - 0.5 * float(chi2.ppf(0.95, df=1))

    def f_prof(b_val: float) -> float:
        return max_pen_ll_given(b_val) - target_ll

    step_s = max(se_wald, 0.05)
    lo_b = np.nan
    for mult in (2.0, 3.0, 4.5, 6.5, 10.0, 15.0):
        c_lo = b_hat - mult * step_s
        if f_prof(c_lo) < 0:
            lo_b = brentq(f_prof, c_lo, b_hat, xtol=1e-6, maxiter=80)
            break
    hi_b = np.nan
    for mult in (2.0, 3.0, 4.5, 6.5, 10.0, 15.0):
        c_hi = b_hat + mult * step_s
        if f_prof(c_hi) < 0:
            hi_b = brentq(f_prof, b_hat, c_hi, xtol=1e-6, maxiter=80)
            break

    res.update({
        "plrt_stat": float(lr_stat),
        "p_plrt": p_plrt,
        "pl_ci_lo": float(math.exp(lo_b)) if (np.isfinite(lo_b) and abs(lo_b) <= 40) else None,
        "pl_ci_hi": float(math.exp(hi_b)) if (np.isfinite(hi_b) and abs(hi_b) <= 40) else None,
    })
    return res


def fit_mle_and_sandwiches(X_df: pd.DataFrame, y: np.ndarray, key: str = "wave_z") -> dict[str, Any]:
    X = X_df.to_numpy(dtype=np.float64)
    cols = list(X_df.columns)
    idx = cols.index(key)

    fit = None
    for meth in ("newton", "bfgs"):
        try:
            f_try = sm.Logit(y, X_df).fit(disp=0, method=meth, maxiter=400)
            if np.isfinite(f_try.params[key]) and np.isfinite(f_try.bse[key]):
                fit = f_try
                break
        except Exception:
            continue
    if fit is None:
        return {"converged": False}

    beta = fit.params.to_numpy(dtype=np.float64)
    p_hat = np.clip(expit(np.clip(X @ beta, -30.0, 30.0)), 1e-12, 1.0 - 1e-12)
    w = p_hat * (1.0 - p_hat)
    resid = y - p_hat
    info = X.T @ (X * w[:, None])
    bread = np.linalg.inv(info)
    h = w * np.sum((X @ bread) * X, axis=1)

    se_mle = float(math.sqrt(max(bread[idx, idx], 1e-18)))
    cov_hc0 = bread @ (X.T @ (X * (resid ** 2)[:, None])) @ bread
    se_hc0 = float(math.sqrt(max(cov_hc0[idx, idx], 1e-18)))
    denom = np.clip(1.0 - h, 1e-6, None)
    cov_hc3 = bread @ (X.T @ (X * ((resid / denom) ** 2)[:, None])) @ bread
    se_hc3 = float(math.sqrt(max(cov_hc3[idx, idx], 1e-18)))

    p_lrt = np.nan
    X_red = X_df.drop(columns=[key])
    for meth in ("newton", "bfgs"):
        try:
            f_red = sm.Logit(y, X_red).fit(disp=0, method=meth, maxiter=400)
            p_lrt = float(chi2.sf(max(0.0, 2.0 * (float(fit.llf) - float(f_red.llf))), df=1))
            break
        except Exception:
            continue

    b = float(beta[idx])

    def _safe_exp(v: float) -> float | None:
        if not np.isfinite(v) or v > 40.0:
            return None
        if v < -40.0:
            return 0.0
        return float(math.exp(v))

    def _pack(se: float) -> dict[str, Any]:
        return {
            "or": _safe_exp(b),
            "ci_lo": _safe_exp(b - 1.959964 * se),
            "ci_hi": _safe_exp(b + 1.959964 * se),
            "se": float(se) if np.isfinite(se) else None,
            "p": float(2.0 * (1.0 - norm.cdf(abs(b / se)))) if (np.isfinite(se) and se > 0) else None,
        }

    return {
        "converged": bool(fit.mle_retvals.get("converged", True)),
        "mle_wald": _pack(se_mle),
        "p_lrt": float(p_lrt) if np.isfinite(p_lrt) else None,
        "hc0": _pack(se_hc0),
        "hc3_true": _pack(se_hc3),
        "h_max": float(np.max(h)),
    }


def build_joint_design(
    sub: pd.DataFrame,
    y_arr: np.ndarray,
    wz: np.ndarray,
    cov_cols: list[str],
    drop_sep: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    Xj: dict[str, np.ndarray] = {"const": np.ones(len(sub), dtype=float), "wave_z": wz}
    dropped: list[str] = []
    for c in cov_cols:
        if c not in sub.columns:
            dropped.append(f"{c}(missing)")
            continue
        v = pd.to_numeric(sub[c], errors="coerce").to_numpy(dtype=float)
        med = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
        v = np.where(np.isfinite(v), v, med)
        uniq = np.unique(v)
        if len(uniq) <= 1:
            dropped.append(f"{c}(const)")
            continue
        if drop_sep and len(uniq) == 2:
            if float(y_arr[v == uniq[1]].sum()) < 1.0 or float(y_arr[v == uniq[0]].sum()) < 1.0:
                dropped.append(f"{c}(zero_event_sep)")
                continue
        sd_c = float(np.std(v, ddof=1))
        if sd_c <= 1e-8:
            dropped.append(f"{c}(zero_sd)")
            continue
        Xj[c] = (v - float(np.mean(v))) / sd_c
    return pd.DataFrame(Xj), dropped
