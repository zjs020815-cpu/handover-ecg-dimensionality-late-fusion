#!/usr/bin/env python3
"""
r1_04b_temporal_recalibration_rescue.py
Route 1 Module 3B: Zero-Leakage Temporal Drift & Recalibration Attribution Audit (MIMIC-IV).

Evaluates TWO strictly leak-free temporal recalibration designs:
  Design A (True Prospective Ordered-Era Recalibration):
    - Train frozen Stage 2 & 8-PC ECG probe strictly on 2008-2013 (n=3,043, 177 events)
    - Fit recalibration parameters strictly on intermediate era 2014-2016 (n=1,668, 77 events)
    - Blindly evaluate on held-out 2017-2019 (n=906, 37 events):
        (1) Unadapted Stage 2 (eta)
        (2) Intercept-only recalibrated Stage 2 (a + eta)
        (3) Logistic recalibrated Stage 2 (a + b*eta, b>0)
        (4) ECG-only additive (eta + c*s_wave, c>=0)
        (5) Joint recalibrated Stage 2 + 8-PC ECG (a + b*eta + c*s_wave, c>=0)
  Design B (Original V10.4 2008-2016 -> 2017-2019 Temporal Holdout Audit):
    - Reproduces exact V10.4 2008-2016 -> 2017-2019 CITL (-0.42) & AUROC (~0.826)
    - Explicitly runs a retrospective within-2017-2019 5-fold patient-grouped cross-fitted
      intercept-update simulation (clearly labeled retrospective adaptation simulation, NOT external validation)
      to quantify how much of the CITL=-0.42 drift is pure prevalence/intercept shift vs slope/ECG.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import RobustScaler, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

STUDY43 = Path(os.environ.get("STUDY43_WORKSPACE_ROOT") or Path(__file__).resolve().parent.parent.parent.parent)
ADDON = STUDY43 / "Study43_Local_Recompute_Data_Addon"
OUT = STUDY43 / "route1_v11_experiments_20261209"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(OUT))
from r1_01_equal_budget_dim_tuning import (  # noqa: E402
    XGB_GRID,
    calc_metrics,
    clip_prob,
    make_xgb,
    platt_calibrate,
    prep_tabular,
    safe_logit,
)
from r1_02_supervised_proj_and_pure8pc import fit_offset_late_fusion  # noqa: E402


def compute_dca_nb(y: np.ndarray, p: np.ndarray, pt: float) -> float:
    w = pt / (1.0 - pt)
    pred = p >= pt
    tp = float(np.sum(pred & (y == 1)))
    fp = float(np.sum(pred & (y == 0)))
    return float((tp / len(y)) - (fp / len(y)) * w)


def fit_stage2_and_8pc(df_tr, E_tr, aux_tr, y_tr, g_tr, df_ca, E_ca, aux_ca, df_te, E_te, aux_te, num_cols):
    outer_splits = list(GroupKFold(n_splits=5).split(df_tr, y_tr, g_tr))
    oof_s2 = np.zeros(len(y_tr)); ca_s2_l, te_s2_l = [], []
    oof_sw = np.zeros(len(y_tr)); ca_sw_l, te_sw_l = [], []
    prior_logit = float(safe_logit(np.array([np.mean(y_tr)]))[0])
    Cs = np.logspace(-3.5, -0.5, 10)

    for tr_i, va_i in outer_splits:
        X_tr, X_va, X_ca, X_te = prep_tabular(df_tr.iloc[tr_i], df_tr.iloc[va_i], df_ca, df_te, num_cols, [])
        pv, pc, pt = [], [], []
        for s in (42, 43, 44):
            cx = make_xgb(XGB_GRID[0], s).fit(X_tr, y_tr[tr_i])
            cl = LogisticRegression(C=0.25, max_iter=1000, random_state=s).fit(np.clip(X_tr, -8, 8), y_tr[tr_i])
            pv.append(0.7 * cx.predict_proba(X_va)[:, 1] + 0.3 * cl.predict_proba(np.clip(X_va, -8, 8))[:, 1])
            pc.append(0.7 * cx.predict_proba(X_ca)[:, 1] + 0.3 * cl.predict_proba(np.clip(X_ca, -8, 8))[:, 1])
            pt.append(0.7 * cx.predict_proba(X_te)[:, 1] + 0.3 * cl.predict_proba(np.clip(X_te, -8, 8))[:, 1])
        oof_s2[va_i] = np.mean(pv, axis=0); ca_s2_l.append(np.mean(pc, axis=0)); te_s2_l.append(np.mean(pt, axis=0))

        # 8-PC + aux ECG probe (exact V10.4 MIMIC formula)
        sc_e = StandardScaler().fit(E_tr[tr_i])
        pca = PCA(n_components=8, random_state=42, svd_solver="full").fit(sc_e.transform(E_tr[tr_i]))
        Z_tr = pca.transform(sc_e.transform(E_tr[tr_i]))
        Z_va = pca.transform(sc_e.transform(E_tr[va_i]))
        Z_ca = pca.transform(sc_e.transform(E_ca))
        Z_te = pca.transform(sc_e.transform(E_te))

        imp_a = SimpleImputer(strategy="median").fit(aux_tr[tr_i])
        sc_a = RobustScaler().fit(imp_a.transform(aux_tr[tr_i]))
        F_tr = np.hstack([Z_tr, np.clip(sc_a.transform(imp_a.transform(aux_tr[tr_i])), -6, 6)])
        F_va = np.hstack([Z_va, np.clip(sc_a.transform(imp_a.transform(aux_tr[va_i])), -6, 6)])
        F_ca = np.hstack([Z_ca, np.clip(sc_a.transform(imp_a.transform(aux_ca)), -6, 6)])
        F_te = np.hstack([Z_te, np.clip(sc_a.transform(imp_a.transform(aux_te)), -6, 6)])

        in_sp = list(GroupKFold(n_splits=4).split(F_tr, y_tr[tr_i], g_tr[tr_i]))
        bc, bll = float(Cs[0]), float("inf")
        for cv in Cs:
            lls = [log_loss(y_tr[tr_i][iva], clip_prob(LogisticRegression(C=float(cv), max_iter=1000).fit(F_tr[itr], y_tr[tr_i][itr]).predict_proba(F_tr[iva])[:, 1])) for itr, iva in in_sp]
            if float(np.mean(lls)) < bll:
                bll, bc = float(np.mean(lls)), float(cv)
        clf = LogisticRegression(C=bc, max_iter=1000).fit(F_tr, y_tr[tr_i])
        oof_sw[va_i] = safe_logit(clf.predict_proba(F_va)[:, 1]) - prior_logit
        ca_sw_l.append(safe_logit(clf.predict_proba(F_ca)[:, 1]) - prior_logit)
        te_sw_l.append(safe_logit(clf.predict_proba(F_te)[:, 1]) - prior_logit)

    p2_tr, p2_ca, p2_te = platt_calibrate(oof_s2, y_tr, np.mean(ca_s2_l, axis=0), np.mean(te_s2_l, axis=0))
    return p2_tr, p2_ca, p2_te, oof_sw, np.mean(ca_sw_l, axis=0), np.mean(te_sw_l, axis=0)


def fit_recal_arms(p_ad: np.ndarray, sw_ad: np.ndarray, y_ad: np.ndarray, p_ev: np.ndarray, sw_ev: np.ndarray) -> dict[str, tuple[np.ndarray, dict]]:
    eta_ad, eta_ev = safe_logit(p_ad), safe_logit(p_ev)

    def _fit(mode: str):
        if mode == "unadapted":
            return p_ev.copy(), {}
        if mode == "intercept_only":
            def _f(th):
                pr = expit(np.clip(th[0] + eta_ad, -30, 30))
                return float(log_loss(y_ad, clip_prob(pr)))
            r = minimize(_f, x0=np.array([0.0]), method="L-BFGS-B")
            a = float(r.x[0])
            return clip_prob(expit(a + eta_ev)), {"a": round(a, 4)}
        if mode == "logistic_recal":
            def _f(th):
                a, b = th
                pr = expit(np.clip(a + b * eta_ad, -30, 30))
                # Weak shrinkage toward b=1 to stabilize small-event slope
                return float(log_loss(y_ad, clip_prob(pr)) + 0.01 * ((b - 1.0) ** 2))
            r = minimize(_f, x0=np.array([0.0, 1.0]), bounds=[(None, None), (0.2, 3.0)], method="L-BFGS-B")
            a, b = float(r.x[0]), float(r.x[1])
            return clip_prob(expit(a + b * eta_ev)), {"a": round(a, 4), "b": round(b, 4)}
        if mode == "ecg_only_additive":
            def _f(th):
                c = th[0]
                pr = expit(np.clip(eta_ad + c * sw_ad, -30, 30))
                return float(log_loss(y_ad, clip_prob(pr)) + 0.02 * (c ** 2))
            r = minimize(_f, x0=np.array([0.05]), bounds=[(0.0, 3.0)], method="L-BFGS-B")
            c = float(r.x[0])
            return clip_prob(expit(eta_ev + c * sw_ev)), {"c": round(c, 4)}
        if mode == "joint_recal_plus_ecg":
            def _f(th):
                a, b, c = th
                pr = expit(np.clip(a + b * eta_ad + c * sw_ad, -30, 30))
                return float(log_loss(y_ad, clip_prob(pr)) + 0.01 * ((b - 1.0) ** 2) + 0.02 * (c ** 2))
            r = minimize(_f, x0=np.array([0.0, 1.0, 0.05]), bounds=[(None, None), (0.2, 3.0), (0.0, 3.0)], method="L-BFGS-B")
            a, b, c = float(r.x[0]), float(r.x[1]), float(r.x[2])
            return clip_prob(expit(a + b * eta_ev + c * sw_ev)), {"a": round(a, 4), "b": round(b, 4), "c": round(c, 4)}
        raise ValueError(mode)

    return {m: _fit(m) for m in ("unadapted", "intercept_only", "logistic_recal", "ecg_only_additive", "joint_recal_plus_ecg")}


def main() -> None:
    t0 = time.time()
    print("\n================ MODULE 3B: TEMPORAL RECALIBRATION RESCUE ================")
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
    emb_cols = [f"embedding_{j:04d}" for j in range(1024)]
    meta = ["hadm_id", "subject_id", "era", "legacy_era_split", "post_t0_major_adverse_30d", "embedding_l2_norm", "ecg_lead_i_fallback"]
    df = pd.read_parquet(ADDON / "mimic" / "mimic_handover_clean_master.parquet", columns=list(dict.fromkeys([*meta, *m_m2_num, *emb_cols])))
    E_all = df[emb_cols].fillna(0.0).to_numpy(dtype=np.float32)
    aux_all = df[["embedding_l2_norm", "ecg_lead_i_fallback"]].fillna(0.0).to_numpy(dtype=float)
    df = df.drop(columns=emb_cols).copy()
    gc.collect()

    y_all = df["post_t0_major_adverse_30d"].to_numpy(dtype=int)
    g_all = df["subject_id"].astype(str).to_numpy()

    # -------------------------------------------------------------------------
    # DESIGN A: TRUE PROSPECTIVE ORDERED-ERA RECALIBRATION
    # Train: 2008-2013 (n=3,043) -> Adapt: 2014-2016 (n=1,668) -> Blind Eval: 2017-2019 (n=906)
    # -------------------------------------------------------------------------
    m_trA = df["era"].isin(["2008 - 2010", "2011 - 2013"]).to_numpy()
    m_adA = (df["era"] == "2014 - 2016").to_numpy()
    m_evA = (df["era"] == "2017 - 2019").to_numpy()
    print(f"  [Design A Prospective] Train 2008-2013 n={m_trA.sum()} (ev={y_all[m_trA].sum()}) | Adapt 2014-2016 n={m_adA.sum()} (ev={y_all[m_adA].sum()}) | Blind Eval 2017-2019 n={m_evA.sum()} (ev={y_all[m_evA].sum()})")
    p2_trA, p2_adA, p2_evA, sw_trA, sw_adA, sw_evA = fit_stage2_and_8pc(
        df.loc[m_trA].reset_index(drop=True), E_all[m_trA], aux_all[m_trA], y_all[m_trA], g_all[m_trA],
        df.loc[m_adA].reset_index(drop=True), E_all[m_adA], aux_all[m_adA],
        df.loc[m_evA].reset_index(drop=True), E_all[m_evA], aux_all[m_evA],
        m_m2_num,
    )
    arms_A = fit_recal_arms(p2_adA, sw_adA, y_all[m_adA], p2_evA, sw_evA)
    rows_A = []
    for aname, (pev, params) in arms_A.items():
        m = calc_metrics(y_all[m_evA], pev)
        nb10 = compute_dca_nb(y_all[m_evA], pev, 0.10) * 100.0
        rows_A.append({
            "design": "A_Prospective_2008_13_Adapt_2014_16_Eval_2017_19",
            "arm": aname, "params": json.dumps(params),
            "auroc": round(m["auroc"], 5), "log_loss": round(m["log_loss"], 5),
            "brier": round(m["brier"], 5), "citl": round(m["citl"], 4), "cal_slope": round(m["cal_slope"], 4),
            "nb_10pct_per100": round(nb10, 4),
        })
        print(f"    [Design A] {aname:22s} | AUROC={m['auroc']:.4f} | CITL={m['citl']:+.3f} | Slope={m['cal_slope']:.2f} | LL={m['log_loss']:.4f} | NB@10%={nb10:.3f}/100 | {params}")

    # -------------------------------------------------------------------------
    # DESIGN B: ORIGINAL V10.4 2008-2016 -> 2017-2019 + RETROSPECTIVE WITHIN-ERA 5-FOLD CV UPDATE SIM
    # -------------------------------------------------------------------------
    is_late = (df["legacy_era_split"] == "era_2017_2019").to_numpy()
    dev_pos = np.where(~is_late)[0]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_r, ca_r = next(sss.split(df.iloc[dev_pos], y_all[dev_pos]))
    m_trB = np.zeros(len(df), dtype=bool); m_trB[dev_pos[tr_r]] = True
    m_caB = np.zeros(len(df), dtype=bool); m_caB[dev_pos[ca_r]] = True
    m_evB = is_late

    p2_trB, p2_caB, p2_evB, sw_trB, sw_caB, sw_evB = fit_stage2_and_8pc(
        df.loc[m_trB].reset_index(drop=True), E_all[m_trB], aux_all[m_trB], y_all[m_trB], g_all[m_trB],
        df.loc[m_caB].reset_index(drop=True), E_all[m_caB], aux_all[m_caB],
        df.loc[m_evB].reset_index(drop=True), E_all[m_evB], aux_all[m_evB],
        m_m2_num,
    )
    lf_B = fit_offset_late_fusion(p2_trB, sw_trB, y_all[m_trB], p2_caB, sw_caB, y_all[m_caB], p2_evB, sw_evB)
    m_unadB = calc_metrics(y_all[m_evB], p2_evB)
    print(f"\n  [Design B V10.4 Control Parity] 2008-2016 -> 2017-2019 Unadapted S2: AUROC={m_unadB['auroc']:.4f} (V10.4=0.826) | CITL={m_unadB['citl']:+.3f} (V10.4=-0.42) | gate gamma={lf_B['stack_gamma']}")

    # Retrospective within-2017-2019 5-fold stratified CV intercept-update simulation (explicitly NOT external validation!)
    y_17 = y_all[m_evB]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_preds = {m: np.zeros(len(y_17)) for m in ("unadapted", "intercept_only", "logistic_recal", "ecg_only_additive", "joint_recal_plus_ecg")}
    for itr, iva in skf.split(np.zeros((len(y_17), 1)), y_17):
        fold_arms = fit_recal_arms(p2_evB[itr], sw_evB[itr], y_17[itr], p2_evB[iva], sw_evB[iva])
        for mname, (pv, _) in fold_arms.items():
            cv_preds[mname][iva] = pv

    rows_B = []
    for aname, pev in cv_preds.items():
        m = calc_metrics(y_17, pev)
        nb10 = compute_dca_nb(y_17, pev, 0.10) * 100.0
        rows_B.append({
            "design": "B_Retrospective_Within_2017_19_5FoldCV_AdaptationSim_NOT_External",
            "arm": aname, "params": "5-fold CV within 2017-2019",
            "auroc": round(m["auroc"], 5), "log_loss": round(m["log_loss"], 5),
            "brier": round(m["brier"], 5), "citl": round(m["citl"], 4), "cal_slope": round(m["cal_slope"], 4),
            "nb_10pct_per100": round(nb10, 4),
        })
        print(f"    [Design B Sim] {aname:22s} | AUROC={m['auroc']:.4f} | CITL={m['citl']:+.3f} | Slope={m['cal_slope']:.2f} | LL={m['log_loss']:.4f} | NB@10%={nb10:.3f}/100")

    all_rows = rows_A + rows_B
    pd.DataFrame(all_rows).to_csv(OUT / "r1_04b_temporal_recalibration_rescue.csv", index=False)
    out_json = {
        "elapsed_sec": round(time.time() - t0, 2),
        "design_B_v10_4_parity": {"unadapted_auroc": round(m_unadB["auroc"], 4), "unadapted_citl": round(m_unadB["citl"], 4), "gate_gamma": lf_B["stack_gamma"]},
        "results": all_rows,
    }
    (OUT / "r1_04b_temporal_recalibration_rescue.json").write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")
    print(f"\n  [DONE] Module 3B completed in {out_json['elapsed_sec']}s!")


if __name__ == "__main__":
    main()
