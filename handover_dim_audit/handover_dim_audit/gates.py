"""Five-Gate Governance & Dimensionality Audit Engine for Multimodal Clinical Fusion."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler, StandardScaler

from .metrics import calc_binary_metrics, safe_clip_prob, safe_logit


def _platt_calibrate(oof_raw: np.ndarray, y_tr: np.ndarray, ca_raw: np.ndarray, te_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    platt = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    platt.fit(safe_logit(oof_raw).reshape(-1, 1), y_tr)
    return (
        safe_clip_prob(platt.predict_proba(safe_logit(oof_raw).reshape(-1, 1))[:, 1]),
        safe_clip_prob(platt.predict_proba(safe_logit(ca_raw).reshape(-1, 1))[:, 1]),
        safe_clip_prob(platt.predict_proba(safe_logit(te_raw).reshape(-1, 1))[:, 1]),
    )


def audit_split_isolation(
    splits: np.ndarray,
    group_ids: np.ndarray,
    feature_times: np.ndarray | None = None,
    index_times: np.ndarray | None = None,
    allow_missing_timestamps: bool = False,
) -> dict[str, Any]:
    """Gate 1: Verify strict patient-level isolation across ALL splits and pre-index timestamp hygiene."""
    sp = np.asarray(splits, dtype=str)
    g = np.asarray(group_ids)
    all_splits = sorted(set(sp.tolist()))
    split_sets: dict[str, set[Any]] = {name: set(g[sp == name].tolist()) for name in all_splits}

    overlaps: dict[str, int] = {}
    for i, a in enumerate(all_splits):
        for b in all_splits[i + 1 :]:
            overlaps[f"{a}_{b}"] = len(split_sets[a] & split_sets[b])

    n_post_index = 0
    n_missing_ts = 0
    if feature_times is not None and index_times is not None:
        ft = pd.to_datetime(feature_times, errors="coerce")
        it = pd.to_datetime(index_times, errors="coerce")
        missing_mask = ft.isna() | it.isna()
        n_missing_ts = int(np.sum(missing_mask))
        valid = ~missing_mask
        n_post_index = int(np.sum((ft > it) & valid))

    ts_ok = (n_post_index == 0) and (allow_missing_timestamps or n_missing_ts == 0)
    passed = (sum(overlaps.values()) == 0) and ts_ok
    return {
        "gate": "Gate1_SplitAndTimestampIsolation",
        "status": "PASS" if passed else "FAIL",
        "split_counts": {k: int(np.sum(sp == k)) for k in all_splits},
        "unique_groups_by_split": {k: len(v) for k, v in split_sets.items()},
        "cross_split_group_overlaps": overlaps,
        "post_index_timestamp_violations": n_post_index,
        "missing_timestamp_violations": n_missing_ts,
    }


def audit_dimensionality_and_shuffle(
    X_tab_tr: np.ndarray,
    E_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_tab_ca: np.ndarray,
    E_ca: np.ndarray,
    X_tab_te: np.ndarray,
    E_te: np.ndarray,
    y_te: np.ndarray,
    k_grid: tuple[int, ...] = (0, 4, 8, 16, 32, 64),
    n_splits: int = 5,
    shuffle_seeds: tuple[int, ...] = (101, 102, 103),
    strata_tr: np.ndarray | None = None,
    shuffle_eval_splits: bool = False,
    c_grid: tuple[float, ...] = (0.003, 0.01, 0.03, 0.1, 0.25, 1.0),
    complexity_tax_threshold: float = -0.015,
) -> dict[str, Any]:
    """
    Gate 2: Fold-internal dimensionality stress test (k PCs + r = k / N_events,train) paired with
    within-stratum shuffled-modality negative control across fixed and equal-budget tuned L2 models.
    """
    y_tr = np.asarray(y_tr, dtype=np.int64)
    y_te = np.asarray(y_te, dtype=np.int64)
    g_tr = np.asarray(g_tr)
    n_ev_tr = int(np.sum(y_tr))
    max_k_valid = min(int(E_tr.shape[1]), max(1, int(len(y_tr) * (1.0 - 1.0 / n_splits)) - 2))
    k_use = [k for k in k_grid if k == 0 or k <= max_k_valid]
    if 0 not in k_use:
        k_use = [0] + k_use

    outer_splits = list(GroupKFold(n_splits=n_splits).split(X_tab_tr, y_tr, g_tr))

    def _run_sweep(E_tr_in: np.ndarray, E_ca_in: np.ndarray, E_te_in: np.ndarray) -> list[dict[str, Any]]:
        max_k = max(k_use)
        fold_cache = []
        for tr_i, va_i in outer_splits:
            imp = SimpleImputer(strategy="median").fit(X_tab_tr[tr_i])
            sc_t = RobustScaler().fit(imp.transform(X_tab_tr[tr_i]))
            Xt_tr = np.clip(sc_t.transform(imp.transform(X_tab_tr[tr_i])), -8.0, 8.0)
            Xt_va = np.clip(sc_t.transform(imp.transform(X_tab_tr[va_i])), -8.0, 8.0)
            Xt_ca = np.clip(sc_t.transform(imp.transform(X_tab_ca)), -8.0, 8.0)
            Xt_te = np.clip(sc_t.transform(imp.transform(X_tab_te)), -8.0, 8.0)

            if max_k > 0:
                imp_e = SimpleImputer(strategy="median").fit(E_tr_in[tr_i])
                sc_e = StandardScaler().fit(imp_e.transform(E_tr_in[tr_i]))
                pca = PCA(n_components=max_k, random_state=42, svd_solver="full").fit(sc_e.transform(imp_e.transform(E_tr_in[tr_i])))
                Z_tr_raw = pca.transform(sc_e.transform(imp_e.transform(E_tr_in[tr_i])))
                sc_z = StandardScaler().fit(Z_tr_raw)
                Z_tr = np.clip(sc_z.transform(Z_tr_raw), -8.0, 8.0)
                Z_va = np.clip(sc_z.transform(pca.transform(sc_e.transform(imp_e.transform(E_tr_in[va_i])))), -8.0, 8.0)
                Z_ca = np.clip(sc_z.transform(pca.transform(sc_e.transform(imp_e.transform(E_ca_in)))), -8.0, 8.0)
                Z_te = np.clip(sc_z.transform(pca.transform(sc_e.transform(imp_e.transform(E_te_in)))), -8.0, 8.0)
            else:
                Z_tr = Z_va = Z_ca = Z_te = np.zeros((0, 0), dtype=np.float64)

            in_sp = list(GroupKFold(n_splits=3).split(Xt_tr, y_tr[tr_i], g_tr[tr_i]))
            fold_cache.append((tr_i, va_i, in_sp, Xt_tr, Xt_va, Xt_ca, Xt_te, Z_tr, Z_va, Z_ca, Z_te))

        rows = []
        base_fix = base_tun = None
        for k in k_use:
            oof_f, ca_f, te_f = np.zeros(len(y_tr)), [], []
            oof_t, ca_t, te_t = np.zeros(len(y_tr)), [], []
            c_chosen = []
            for tr_i, va_i, in_sp, Xt_tr, Xt_va, Xt_ca, Xt_te, Z_tr, Z_va, Z_ca, Z_te in fold_cache:
                yf = y_tr[tr_i]
                Xtr = Xt_tr if k == 0 else np.hstack([Xt_tr, Z_tr[:, :k]])
                Xva = Xt_va if k == 0 else np.hstack([Xt_va, Z_va[:, :k]])
                Xca = Xt_ca if k == 0 else np.hstack([Xt_ca, Z_ca[:, :k]])
                Xte = Xt_te if k == 0 else np.hstack([Xt_te, Z_te[:, :k]])

                mf = LogisticRegression(C=0.25, max_iter=1000).fit(Xtr, yf)
                oof_f[va_i] = mf.predict_proba(Xva)[:, 1]
                ca_f.append(mf.predict_proba(Xca)[:, 1])
                te_f.append(mf.predict_proba(Xte)[:, 1])

                bc, bll = float(c_grid[0]), float("inf")
                for cv in c_grid:
                    lls = [
                        log_loss(yf[iva], safe_clip_prob(LogisticRegression(C=float(cv), max_iter=800).fit(Xtr[itr], yf[itr]).predict_proba(Xtr[iva])[:, 1]))
                        for itr, iva in in_sp
                    ]
                    mll = float(np.mean(lls))
                    if mll < bll:
                        bll, bc = mll, float(cv)
                c_chosen.append(bc)
                mt = LogisticRegression(C=bc, max_iter=1000).fit(Xtr, yf)
                oof_t[va_i] = mt.predict_proba(Xva)[:, 1]
                ca_t.append(mt.predict_proba(Xca)[:, 1])
                te_t.append(mt.predict_proba(Xte)[:, 1])

            po_f, _, pt_f = _platt_calibrate(oof_f, y_tr, np.mean(ca_f, axis=0), np.mean(te_f, axis=0))
            po_t, _, pt_t = _platt_calibrate(oof_t, y_tr, np.mean(ca_t, axis=0), np.mean(te_t, axis=0))
            auc_f_oof, auc_f_te, ll_f_te = float(roc_auc_score(y_tr, po_f)), float(roc_auc_score(y_te, pt_f)), float(log_loss(y_te, pt_f))
            auc_t_oof, auc_t_te, ll_t_te = float(roc_auc_score(y_tr, po_t)), float(roc_auc_score(y_te, pt_t)), float(log_loss(y_te, pt_t))
            if k == 0:
                base_fix = (auc_f_te, ll_f_te)
                base_tun = (auc_t_te, ll_t_te)
            assert base_fix is not None and base_tun is not None
            rows.append({
                "k": int(k),
                "r_k_over_events": round(k / max(float(n_ev_tr), 1.0), 4),
                "fixed_oof_auroc": round(auc_f_oof, 5),
                "fixed_test_auroc": round(auc_f_te, 5),
                "fixed_delta_auroc_vs_k0": round(auc_f_te - base_fix[0], 5),
                "fixed_delta_ll_pos_better": round(base_fix[1] - ll_f_te, 5),
                "tuned_oof_auroc": round(auc_t_oof, 5),
                "tuned_test_auroc": round(auc_t_te, 5),
                "tuned_delta_auroc_vs_k0": round(auc_t_te - base_tun[0], 5),
                "tuned_delta_ll_pos_better": round(base_tun[1] - ll_t_te, 5),
                "tuned_median_C": float(np.median(c_chosen)),
            })
        return rows

    real_rows = _run_sweep(E_tr, E_ca, E_te)

    # Within-stratum Shuffled-Modality Negative Control (destroys patient-level signal while preserving marginal spectrum)
    strata_arr = np.zeros(len(y_tr), dtype=int) if strata_tr is None else np.asarray(strata_tr)
    shuf_accum: dict[int, list[dict[str, Any]]] = {k: [] for k in k_use}
    for sd in shuffle_seeds:
        rng = np.random.default_rng(sd)
        perm_tr = np.arange(len(y_tr))
        for st in np.unique(strata_arr):
            pos = np.flatnonzero(strata_arr == st)
            perm_tr[pos] = rng.permutation(pos)
        E_tr_s = E_tr[perm_tr]
        E_ca_s = E_ca[rng.permutation(len(E_ca))] if shuffle_eval_splits else E_ca
        E_te_s = E_te[rng.permutation(len(E_te))] if shuffle_eval_splits else E_te
        s_rows = _run_sweep(E_tr_s, E_ca_s, E_te_s)
        for r in s_rows:
            shuf_accum[int(r["k"])].append(r)

    summary_curve = []
    for r in real_rows:
        k = int(r["k"])
        sr = shuf_accum[k]
        shuf_fix_dauc = float(np.mean([x["fixed_delta_auroc_vs_k0"] for x in sr]))
        shuf_tun_dauc = float(np.mean([x["tuned_delta_auroc_vs_k0"] for x in sr]))
        summary_curve.append({
            **r,
            "shuffle_fixed_delta_auroc_vs_k0": round(shuf_fix_dauc, 5),
            "shuffle_tuned_delta_auroc_vs_k0": round(shuf_tun_dauc, 5),
            "real_minus_shuffle_tuned_auroc": round(r["tuned_delta_auroc_vs_k0"] - shuf_tun_dauc, 5),
        })

    worst_tuned_drop = min(x["tuned_delta_auroc_vs_k0"] for x in summary_curve)
    worst_fixed_drop = min(x["fixed_delta_auroc_vs_k0"] for x in summary_curve)
    best_real_minus_shuf = max(x["real_minus_shuffle_tuned_auroc"] for x in summary_curve if x["k"] > 0) if len(summary_curve) > 1 else 0.0

    if worst_tuned_drop < complexity_tax_threshold:
        status = "FAIL_COMPLEXITY_TAX"
    elif worst_fixed_drop < complexity_tax_threshold:
        status = "WARN_FIXED_PIPELINE_TAX"
    else:
        status = "PASS"

    return {
        "gate": "Gate2_DimensionalityAndShuffleAudit",
        "status": status,
        "n_train": int(len(y_tr)),
        "events_train": n_ev_tr,
        "worst_fixed_delta_auroc": round(worst_fixed_drop, 5),
        "worst_tuned_delta_auroc": round(worst_tuned_drop, 5),
        "max_real_minus_shuffle_tuned_auroc": round(best_real_minus_shuf, 5),
        "curve": summary_curve,
    }


def audit_gated_late_fusion_and_fallback(
    p_base_tr: np.ndarray,
    E_tr: np.ndarray,
    qc_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    p_base_ca: np.ndarray,
    E_ca: np.ndarray,
    qc_ca: np.ndarray,
    y_ca: np.ndarray,
    p_base_te: np.ndarray,
    E_te: np.ndarray,
    qc_te: np.ndarray,
    y_te: np.ndarray,
    n_pcs: int = 8,
    n_splits: int = 5,
    cal_ll_gate_eps: float = 0.0,
    p_base_temp: np.ndarray | None = None,
    E_temp: np.ndarray | None = None,
    qc_temp: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Gate 3: Cross-fitted low-dimensional modality scalar score + anchored logistic offset late fusion
    gated strictly on independent calibration-split ΔLogLoss (binary on/off gate; standalone toolkit
    uses fixed-slope logistic offset, whereas full Study43 paper scripts evaluate a 7-point gamma grid),
    with exact fallback identity assertion. Optional temporal evaluation inputs (p_base_temp, E_temp,
    qc_temp) are scored through the exact same frozen fold scalers/PCAs/probes for Gate 4.
    """
    y_tr = np.asarray(y_tr, dtype=np.int64)
    y_ca = np.asarray(y_ca, dtype=np.int64)
    y_te = np.asarray(y_te, dtype=np.int64)
    qc_tr = np.asarray(qc_tr, dtype=np.int64)
    qc_ca = np.asarray(qc_ca, dtype=np.int64)
    qc_te = np.asarray(qc_te, dtype=np.int64)

    has_temp = (p_base_temp is not None) and (E_temp is not None)
    p2_temp = safe_clip_prob(p_base_temp) if has_temp else None
    qc_tp = np.asarray(qc_temp, dtype=np.int64) if (has_temp and qc_temp is not None) else (np.ones(len(E_temp), dtype=np.int64) if has_temp else None)

    p2_tr = safe_clip_prob(p_base_tr)
    p2_ca = safe_clip_prob(p_base_ca)
    p2_te = safe_clip_prob(p_base_te)

    outer_splits = list(GroupKFold(n_splits=n_splits).split(E_tr, y_tr, g_tr))
    prior_l = float(safe_logit(np.array([np.mean(y_tr)]))[0])
    oof_s = np.zeros(len(y_tr), dtype=np.float64)
    ca_l, te_l, tp_l = [], [], []
    k_eff = min(int(n_pcs), int(E_tr.shape[1]))

    for tr_i, va_i in outer_splits:
        ok = qc_tr[tr_i] == 1
        sc_e = StandardScaler().fit(E_tr[tr_i][ok])
        pca = PCA(n_components=k_eff, random_state=42, svd_solver="full").fit(sc_e.transform(E_tr[tr_i][ok]))
        Z_tr_raw = pca.transform(sc_e.transform(E_tr[tr_i][ok]))
        sc_z = StandardScaler().fit(Z_tr_raw)
        Z_tr = np.clip(sc_z.transform(Z_tr_raw), -8.0, 8.0)

        in_sp = list(GroupKFold(n_splits=3).split(Z_tr, y_tr[tr_i][ok], g_tr[tr_i][ok]))
        bc, bll = 0.01, float("inf")
        for cv in (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0):
            lls = [
                log_loss(y_tr[tr_i][ok][iva], safe_clip_prob(LogisticRegression(C=cv, max_iter=800).fit(Z_tr[itr], y_tr[tr_i][ok][itr]).predict_proba(Z_tr[iva])[:, 1]))
                for itr, iva in in_sp
            ]
            if float(np.mean(lls)) < bll:
                bll, bc = float(np.mean(lls)), cv

        clf = LogisticRegression(C=bc, max_iter=1000).fit(Z_tr, y_tr[tr_i][ok])

        # Transform and score strictly on QC-pass rows so NaN/corrupt QC-fail embeddings never crash PCA/scaler
        sv = np.zeros(len(va_i), dtype=np.float64)
        ok_va = qc_tr[va_i] == 1
        if np.any(ok_va):
            Z_va = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_tr[va_i][ok_va]))), -8.0, 8.0)
            sv[ok_va] = safe_logit(clf.predict_proba(Z_va)[:, 1]) - prior_l
        oof_s[va_i] = sv

        sc_v = np.zeros(len(E_ca), dtype=np.float64)
        ok_ca = qc_ca == 1
        if np.any(ok_ca):
            Z_ca = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_ca[ok_ca]))), -8.0, 8.0)
            sc_v[ok_ca] = safe_logit(clf.predict_proba(Z_ca)[:, 1]) - prior_l
        ca_l.append(sc_v)

        st_v = np.zeros(len(E_te), dtype=np.float64)
        ok_te = qc_te == 1
        if np.any(ok_te):
            Z_te = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_te[ok_te]))), -8.0, 8.0)
            st_v[ok_te] = safe_logit(clf.predict_proba(Z_te)[:, 1]) - prior_l
        te_l.append(st_v)

        if has_temp:
            assert E_temp is not None and qc_tp is not None
            stp_v = np.zeros(len(E_temp), dtype=np.float64)
            ok_tp = qc_tp == 1
            if np.any(ok_tp):
                Z_tp = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_temp[ok_tp]))), -8.0, 8.0)
                stp_v[ok_tp] = safe_logit(clf.predict_proba(Z_tp)[:, 1]) - prior_l
            tp_l.append(stp_v)

    s_ca = np.mean(ca_l, axis=0)
    s_te = np.mean(te_l, axis=0)
    s_tp = np.mean(tp_l, axis=0) if has_temp else None

    # Fit anchored offset logistic fusion strictly on OOF training predictions: logit(p) = a + logit(p_base) + gamma * s_mod
    lp_tr, lp_ca, lp_te = safe_logit(p2_tr), safe_logit(p2_ca), safe_logit(p2_te)
    ok_tr = qc_tr == 1

    def _nll(th: np.ndarray) -> float:
        q = safe_clip_prob(expit(float(th[0]) + lp_tr[ok_tr] + float(th[1]) * oof_s[ok_tr]))
        return float(-np.mean(y_tr[ok_tr] * np.log(q) + (1.0 - y_tr[ok_tr]) * np.log(1.0 - q)) + 1e-4 * float(th[1]) ** 2)

    res = minimize(_nll, x0=np.array([0.0, 0.0]), method="BFGS")
    a_hat, g_hat = float(res.x[0]), float(res.x[1])

    p_off_ca = np.where(qc_ca == 1, safe_clip_prob(expit(a_hat + lp_ca + g_hat * s_ca)), p2_ca)
    p_off_te = np.where(qc_te == 1, safe_clip_prob(expit(a_hat + lp_te + g_hat * s_te)), p2_te)

    ll_base_ca = float(log_loss(y_ca, p2_ca))
    ll_off_ca = float(log_loss(y_ca, p_off_ca))
    delta_ll_cal = ll_base_ca - ll_off_ca
    gate_activated = delta_ll_cal > cal_ll_gate_eps

    p_gated_te = p_off_te.copy() if gate_activated else p2_te.copy()

    preds_dict: dict[str, Any] = {"p_offset_te": p_off_te, "p_gated_te": p_gated_te, "s_te": s_te}
    if has_temp:
        assert p2_temp is not None and qc_tp is not None and s_tp is not None
        lp_tp = safe_logit(p2_temp)
        p_off_tp = np.where(qc_tp == 1, safe_clip_prob(expit(a_hat + lp_tp + g_hat * s_tp)), p2_temp)
        p_gated_tp = p_off_tp.copy() if gate_activated else p2_temp.copy()
        preds_dict["p_offset_temp"] = p_off_tp
        preds_dict["p_gated_temp"] = p_gated_tp
        preds_dict["s_temp"] = s_tp

    # Cryptographic exact fallback identity check on missing / QC-failed rows
    fb_mask = qc_te == 0
    if int(np.sum(fb_mask)) > 0:
        max_fb_err_off = float(np.max(np.abs(p_off_te[fb_mask] - p2_te[fb_mask])))
        max_fb_err_gated = float(np.max(np.abs(p_gated_te[fb_mask] - p2_te[fb_mask])))
    else:
        max_fb_err_off = 0.0
        max_fb_err_gated = 0.0
    fallback_exact = (max_fb_err_off == 0.0) and (max_fb_err_gated == 0.0)

    return {
        "gate": "Gate3_CalibrationGatedLateFusionAndFallback",
        "status": "PASS" if fallback_exact else "FAIL_FALLBACK_LEAK",
        "n_pcs": k_eff,
        "offset_intercept": round(a_hat, 5),
        "offset_gamma": round(g_hat, 5),
        "cal_base_logloss": round(ll_base_ca, 6),
        "cal_offset_logloss": round(ll_off_ca, 6),
        "cal_delta_logloss_model_minus_ref": round(ll_off_ca - ll_base_ca, 6),
        "cal_delta_logloss_pos_better": round(delta_ll_cal, 6),
        "cal_gate_activated": bool(gate_activated),
        "fallback_n_test_qc0": int(np.sum(fb_mask)),
        "fallback_max_abs_diff": max(max_fb_err_off, max_fb_err_gated),
        "fallback_identity_exact": bool(fallback_exact),
        "test_metrics_base": {k: round(v, 5) for k, v in calc_binary_metrics(y_te, p2_te).items()},
        "test_metrics_offset_ungated": {k: round(v, 5) for k, v in calc_binary_metrics(y_te, p_off_te).items()},
        "test_metrics_cal_gated": {k: round(v, 5) for k, v in calc_binary_metrics(y_te, p_gated_te).items()},
        "predictions": preds_dict,
    }


def audit_temporal_recalibration_roi(
    p_base_adapt: np.ndarray,
    y_adapt: np.ndarray,
    p_base_eval: np.ndarray,
    p_fused_eval: np.ndarray,
    y_eval: np.ndarray,
    nb_threshold: float = 0.10,
) -> dict[str, Any]:
    """
    Gate 4: Benchmark 1-parameter tabular intercept recalibration (zero new modality)
    against uncalibrated multimodal addition under prospective temporal drift.
    """
    ya = np.asarray(y_adapt, dtype=np.float64)
    lpa = safe_logit(p_base_adapt)

    def _nll(a_arr: np.ndarray) -> float:
        q = safe_clip_prob(expit(lpa + float(a_arr[0])))
        return float(-np.mean(ya * np.log(q) + (1.0 - ya) * np.log(1.0 - q)))

    res = minimize(_nll, x0=np.array([0.0]), method="BFGS")
    a_recal = float(res.x[0])
    p_recal_eval = safe_clip_prob(expit(safe_logit(p_base_eval) + a_recal))

    m_base = calc_binary_metrics(y_eval, p_base_eval, nb_thresholds=(nb_threshold,))
    m_recal = calc_binary_metrics(y_eval, p_recal_eval, nb_thresholds=(nb_threshold,))
    m_fused = calc_binary_metrics(y_eval, p_fused_eval, nb_thresholds=(nb_threshold,))

    nb_k = f"nb_per100_at_{int(round(nb_threshold * 100))}pct"
    recal_beats_uncal_fused = (m_recal["log_loss"] < m_fused["log_loss"]) and (abs(m_recal["citl"]) < abs(m_fused["citl"]))
    return {
        "gate": "Gate4_ProspectiveRecalibrationROI",
        "status": "RECAL_PRIORITY" if recal_beats_uncal_fused else "MODALITY_COMPETITIVE",
        "recal_intercept_a": round(a_recal, 5),
        "eval_base": {k: round(v, 5) for k, v in m_base.items()},
        "eval_recal_tabular_only": {k: round(v, 5) for k, v in m_recal.items()},
        "eval_uncal_fused": {k: round(v, 5) for k, v in m_fused.items()},
        "delta_ll_recal_minus_base": round(m_recal["log_loss"] - m_base["log_loss"], 5),
        "delta_ll_recal_minus_fused": round(m_recal["log_loss"] - m_fused["log_loss"], 5),
        "delta_ll_direction": "Model - Reference (negative = better proper scoring)",
        "delta_nb_recal_vs_fused": round(m_recal[nb_k] - m_fused[nb_k], 5),
    }


def audit_subgroup_fairness(
    y: np.ndarray,
    p: np.ndarray,
    subgroups: dict[str, np.ndarray],
    min_events: int = 10,
    max_citl_warn: float = 0.25,
) -> dict[str, Any]:
    """Gate 5: TRIPOD+AI 2024 subgroup calibration & discrimination audit with low-event NE suppression."""
    y_arr = np.asarray(y, dtype=np.int64)
    p_arr = safe_clip_prob(p)
    rows = []
    flagged_drift = []

    for dim_name, labels in subgroups.items():
        lab_arr = np.asarray(labels, dtype=str)
        for val in sorted(np.unique(lab_arr).tolist()):
            mask = lab_arr == val
            n_s = int(np.sum(mask))
            ev_s = int(np.sum(y_arr[mask]))
            if ev_s < min_events or (n_s - ev_s) < min_events:
                rows.append({
                    "dimension": dim_name,
                    "stratum": val,
                    "n": n_s,
                    "events": ev_s,
                    "status": f"NE (<{min_events} ev)",
                    "auroc": None,
                    "oe_ratio": None,
                    "citl": None,
                    "cal_slope": None,
                })
            else:
                m = calc_binary_metrics(y_arr[mask], p_arr[mask], nb_thresholds=())
                drift = abs(m["citl"]) > max_citl_warn
                if drift:
                    flagged_drift.append(f"{dim_name}={val} (CITL={m['citl']:+.3f})")
                rows.append({
                    "dimension": dim_name,
                    "stratum": val,
                    "n": n_s,
                    "events": ev_s,
                    "status": "WARN_CAL_DRIFT" if drift else "OK",
                    "auroc": round(m["auroc"], 4),
                    "oe_ratio": round(m["oe_ratio"], 3),
                    "citl": round(m["citl"], 3),
                    "cal_slope": round(m["cal_slope"], 3),
                })

    if len(subgroups) == 0 or len(rows) == 0:
        status = "NOT_EVALUATED"
        reason = "No requested subgroup columns were present in the evaluation dataset."
    elif all(str(r["status"]).startswith("NE") for r in rows):
        status = "NOT_EVALUATED_LOW_EVENTS"
        reason = f"All subgroup strata fell below min_events={min_events}."
    elif flagged_drift:
        status = "WARN_SUBGROUP_DRIFT"
        reason = None
    else:
        status = "PASS"
        reason = None

    return {
        "gate": "Gate5_SubgroupFairnessTRIPODAI",
        "status": status,
        "reason": reason,
        "min_events_threshold": int(min_events),
        "n_evaluated_strata": int(sum(1 for r in rows if not str(r["status"]).startswith("NE"))),
        "flagged_drift_strata": flagged_drift,
        "rows": rows,
    }


def run_full_five_gate_audit(
    df_meta: pd.DataFrame,
    X_tab: np.ndarray,
    E_mod: np.ndarray,
    p_base: np.ndarray,
    k_grid: tuple[int, ...] = (0, 4, 8, 16, 32, 64),
    n_pcs: int = 8,
    subgroup_cols: tuple[str, ...] = ("sex", "age_group"),
    strata_col: str | None = None,
    shuffle_seeds: tuple[int, ...] = (101, 102, 103),
    temporal_split: str | None = None,
) -> dict[str, Any]:
    """
    Convenience orchestrator running all 5 gates end-to-end on a split-annotated dataset.

    If `temporal_split` is specified (or a split named 'test_temporal' exists in df_meta['split']),
    Gate 4 evaluates temporal recalibration ROI strictly on that temporal split rather than the
    regular 'test' split. If Gate 1 fails (any cross-split overlap or timestamp violation), Gate 4
    recommendations are blocked (status='BLOCKED_BY_GATE1_LEAKAGE') and top-level overall_status is
    marked 'BLOCKED_BY_GATE1_LEAKAGE'.
    """
    sp = df_meta["split"].astype(str).to_numpy()
    tr, ca, te = sp == "train", sp == "cal", sp == "test"
    temp_name = temporal_split if temporal_split is not None else ("test_temporal" if np.any(sp == "test_temporal") else None)
    tp_mask = (sp == temp_name) if (temp_name is not None and np.any(sp == temp_name)) else None

    y = df_meta["y"].to_numpy(dtype=np.int64)
    g = df_meta["group_id"].to_numpy()
    qc = df_meta["modality_qc"].to_numpy(dtype=np.int64) if "modality_qc" in df_meta.columns else np.ones(len(df_meta), dtype=np.int64)
    tr_ok, ca_ok, te_ok = tr & (qc == 1), ca & (qc == 1), te & (qc == 1)
    strata_tr = df_meta.loc[tr_ok, strata_col].to_numpy() if (strata_col is not None and strata_col in df_meta.columns) else None

    g1 = audit_split_isolation(
        sp, g,
        feature_times=df_meta["feature_time"].to_numpy() if "feature_time" in df_meta.columns else None,
        index_times=df_meta["index_time"].to_numpy() if "index_time" in df_meta.columns else None,
    )
    g2 = audit_dimensionality_and_shuffle(
        X_tab[tr_ok], E_mod[tr_ok], y[tr_ok], g[tr_ok],
        X_tab[ca_ok], E_mod[ca_ok],
        X_tab[te_ok], E_mod[te_ok], y[te_ok],
        k_grid=k_grid,
        shuffle_seeds=shuffle_seeds,
        strata_tr=strata_tr,
    )
    g3 = audit_gated_late_fusion_and_fallback(
        p_base[tr], E_mod[tr], qc[tr], y[tr], g[tr],
        p_base[ca], E_mod[ca], qc[ca], y[ca],
        p_base[te], E_mod[te], qc[te], y[te],
        n_pcs=n_pcs,
        p_base_temp=p_base[tp_mask] if tp_mask is not None else None,
        E_temp=E_mod[tp_mask] if tp_mask is not None else None,
        qc_temp=qc[tp_mask] if tp_mask is not None else None,
    )
    if g1["status"] != "PASS":
        g4: dict[str, Any] = {
            "gate": "Gate4_ProspectiveRecalibrationROI",
            "status": "BLOCKED_BY_GATE1_LEAKAGE",
            "eval_split_used": temp_name if tp_mask is not None else "test",
            "eval_n": int(np.sum(tp_mask)) if tp_mask is not None else int(np.sum(te)),
            "blocked_reason": "Gate 1 failed (cross-split patient overlap or timestamp violation); temporal recalibration recommendations are suppressed until split hygiene passes.",
            "delta_ll_recal_minus_base": None,
            "delta_ll_recal_minus_fused": None,
            "delta_nb_recal_vs_fused": None,
        }
    elif tp_mask is not None:
        g4 = audit_temporal_recalibration_roi(
            p_base[ca], y[ca],
            p_base[tp_mask], g3["predictions"]["p_offset_temp"], y[tp_mask],
        )
        g4["eval_split_used"] = temp_name
        g4["eval_n"] = int(np.sum(tp_mask))
    else:
        g4 = audit_temporal_recalibration_roi(
            p_base[ca], y[ca],
            p_base[te], g3["predictions"]["p_offset_te"], y[te],
        )
        g4["eval_split_used"] = "test"
        g4["eval_n"] = int(np.sum(te))

    missing_sub_cols = [c for c in subgroup_cols if c not in df_meta.columns]
    sub_map = {c: df_meta.loc[te, c].to_numpy() for c in subgroup_cols if c in df_meta.columns}
    g5 = audit_subgroup_fairness(y[te], g3["predictions"]["p_gated_te"], sub_map)
    g5["missing_subgroup_cols"] = missing_sub_cols

    g3_clean = {k: v for k, v in g3.items() if k != "predictions"}
    overall_status = "BLOCKED_BY_GATE1_LEAKAGE" if g1["status"] != "PASS" else (
        "FAIL" if g3_clean["status"] != "PASS" else (
            "WARN" if (g2["status"] != "PASS" or g5["status"] not in ("PASS",)) else "PASS"
        )
    )
    return {
        "overall_status": overall_status,
        "Gate1": g1,
        "Gate2": g2,
        "Gate3": g3_clean,
        "Gate4": g4,
        "Gate5": g5,
    }
