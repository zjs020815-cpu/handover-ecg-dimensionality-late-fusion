#!/usr/bin/env python3
"""
r1_01_equal_budget_dim_tuning.py
Route 1 Module 1A: Equal-Budget Per-k Hyperparameter Retuning & Learner Decomposition
across k in {0, 4, 8, 16, 32, 64, 128, 256} for MIMIC-IV and VitalDB.

Strictly obeys:
  - Single-threaded, column-selective, low-RAM (<350 MB RSS) execution per cohort (--cohort mimic|vitaldb)
  - Zero leakage: all imputers, scalers, PCA rotations, inner 3-fold hyperparam selection,
    OOF blend-weight selection, and Platt calibration fitted strictly inside outer training split
  - Hard control-arm parity check against locked V10.4 Stage 2 / 8-PC / 64-PC test AUROCs
  - Unified seed=42 2,000-replicate patient-cluster paired bootstrap contrasts
"""
from __future__ import annotations

import argparse
import gc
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
from scipy.special import logit
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
import statsmodels.api as sm
import xgboost as xgb

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

STUDY43 = Path(os.environ.get("STUDY43_WORKSPACE_ROOT") or Path(__file__).resolve().parent.parent.parent.parent)
ADDON = STUDY43 / "Study43_Local_Recompute_Data_Addon"
OUT = STUDY43 / "route1_v11_experiments_20261209"
OUT_PREDS = OUT / "preds"
# OUT_PREDS created on demand when executed as __main__

CLIP_EPS = 1e-6
K_GRID = [0, 4, 8, 16, 32, 64, 128, 256]

# Exact 8 equal-budget candidates per learner family (Candidate 0 / C=0.25 match locked V10.4 defaults!)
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
BLEND_W_GRID = [0.0, 0.3, 0.5, 0.7, 1.0]
SEEDS = (42, 43, 44)


def clip_prob(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), CLIP_EPS, 1.0 - CLIP_EPS)


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(clip_prob(p))


def platt_calibrate(oof_raw: np.ndarray, y_tr: np.ndarray, ca_raw: np.ndarray, te_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    platt = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    platt.fit(safe_logit(oof_raw).reshape(-1, 1), y_tr)
    return (
        clip_prob(platt.predict_proba(safe_logit(oof_raw).reshape(-1, 1))[:, 1]),
        clip_prob(platt.predict_proba(safe_logit(ca_raw).reshape(-1, 1))[:, 1]),
        clip_prob(platt.predict_proba(safe_logit(te_raw).reshape(-1, 1))[:, 1]),
    )


def calc_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p_c = clip_prob(p)
    lp = safe_logit(p_c)
    try:
        citl = float(sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit(disp=0).params[0])
        slope = float(sm.GLM(y, np.column_stack([np.ones(len(y)), lp]), family=sm.families.Binomial()).fit(disp=0).params[1])
    except Exception:
        citl, slope = float("nan"), float("nan")
    return {
        "auroc": float(roc_auc_score(y, p_c)),
        "auprc": float(average_precision_score(y, p_c)),
        "log_loss": float(log_loss(y, p_c)),
        "brier": float(brier_score_loss(y, p_c)),
        "citl": citl,
        "cal_slope": slope,
    }


def paired_boot_contrasts(
    y: np.ndarray,
    pids: np.ndarray,
    p_dict: dict[str, np.ndarray],
    pairs: list[tuple[str, str, str]],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    uniq_p = np.unique(pids)
    # 1 row per patient in both cohorts, verify fast path
    assert len(uniq_p) == len(y), "Expected 1 row per unique patient!"
    n = len(y)
    boot_idx = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ys = y[idx].sum()
        if ys >= 3 and ys < n:
            boot_idx.append(idx)

    out = {}
    for label, new_k, ref_k in pairs:
        p1 = clip_prob(p_dict[new_k])
        p0 = clip_prob(p_dict[ref_k])
        pt_dauc = float(roc_auc_score(y, p1) - roc_auc_score(y, p0))
        pt_dll = float(log_loss(y, p0) - log_loss(y, p1))  # positive = new improves log_loss
        d_aucs, d_lls = [], []
        for idx in boot_idx:
            yb = y[idx]
            d_aucs.append(roc_auc_score(yb, p1[idx]) - roc_auc_score(yb, p0[idx]))
            d_lls.append(log_loss(yb, p0[idx]) - log_loss(yb, p1[idx]))

        def _summ(arr: list[float], pt: float) -> dict[str, float]:
            a = np.asarray(arr, dtype=float)
            lo, hi = float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))
            p_val = min(1.0, 2.0 * min(float(np.mean(a <= 0.0)), float(np.mean(a >= 0.0))))
            return {"est": round(pt, 5), "ci_lo": round(lo, 5), "ci_hi": round(hi, 5), "p_boot": round(p_val, 5)}

        out[label] = {"delta_auroc": _summ(d_aucs, pt_dauc), "delta_logloss_pos_better": _summ(d_lls, pt_dll)}
    return out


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


def load_cohort(cohort: str):
    if cohort == "mimic":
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
        num_cols = [
            *m_m1_num,
            "hr_min", "hr_max", "hr_std", "sbp_min", "sbp_max", "dbp_min", "dbp_max",
            "map_min", "map_max", "map_std", "spo2_min", "rr_max", "temp_min", "temp_max",
            "twa_map_lt65", "hours_map_lt65",
            "end6h_hr_mean", "end6h_map_mean", "end6h_sbp_mean", "end6h_shock_index", "end6h_pulse_pressure",
        ]
        cat_cols: list[str] = []
        emb_cols = [f"embedding_{j:04d}" for j in range(1024)]
        meta_cols = ["hadm_id", "subject_id", "outer_split", "post_t0_major_adverse_30d", "ecg_embedded_ok"]
        df = pd.read_parquet(ADDON / "mimic" / "mimic_handover_clean_master.parquet", columns=[*meta_cols, *num_cols, *emb_cols])
        E_mat = df[emb_cols].fillna(0.0).to_numpy(dtype=np.float32)
        df = df.drop(columns=emb_cols).copy()
        valid_ecg = df["ecg_embedded_ok"].fillna(0).to_numpy(dtype=int)
        return df, E_mat, valid_ecg, num_cols, cat_cols, "subject_id", "hadm_id", "post_t0_major_adverse_30d"

    if cohort == "vitaldb":
        v_m0_num = ["age", "sex_male", "bmi", "asa", "is_emergency", "preop_htn", "preop_dm", "t0_egfr", "t0_hb"]
        v_m1_num = [
            *v_m0_num, "height", "weight", "preop_ecg_abn", "preop_pft_abn",
            "operation_duration_min", "elapsed_anesthesia_at_opend_min", "preop_hospital_days",
            "t0_cr", "t0_bun", "t0_alb", "t0_plt", "t0_wbc", "t0_na", "t0_k", "t0_gluc", "t0_ast", "t0_alt",
            "used_invasive_art", "map_mean", "hr_mean", "spo2_mean",
        ]
        num_cols = [
            *v_m1_num,
            "map_min", "map_std", "map_cv", "map_arv", "twa_map_lt65", "minutes_map_lt65", "minutes_map_lt55",
            "hr_max", "hr_std", "spo2_min", "minutes_spo2_lt92",
            "end15m_hr", "end15m_map", "end15m_spo2", "end15m_shock_index",
        ]
        cat_cols = ["department", "approach", "position"]
        raw_needed = [c for c in num_cols if c not in ("preop_ecg_abn", "preop_pft_abn")] + [
            "caseid", "subjectid", "outer_split", "post_opend_de_novo_organ_injury", "ecg_valid", "preop_ecg", "preop_pft", *cat_cols
        ]
        raw_needed = list(dict.fromkeys(raw_needed))
        df = pd.read_parquet(ADDON / "vitaldb" / "vitaldb_handover_clinical_hemo_hrv.parquet", columns=raw_needed)
        df["preop_ecg_abn"] = (~df["preop_ecg"].fillna("Normal Sinus Rhythm").isin(["Normal", "Normal Sinus Rhythm"])).astype(int)
        df["preop_pft_abn"] = (df["preop_pft"].fillna("Normal") != "Normal").astype(int)

        emb_mean_cols = [f"emb_mean_{j:04d}" for j in range(1024)]
        emb_end_cols = [f"emb_end_{j:04d}" for j in range(1024)]
        v_emb = pd.read_parquet(ADDON / "vitaldb" / "vitaldb_handover_ecgfounder_embeddings.parquet", columns=["caseid", *emb_mean_cols, *emb_end_cols])
        merged = df[["caseid"]].merge(v_emb, on="caseid", how="left", validate="one_to_one")
        del v_emb
        gc.collect()
        E_mat = (0.5 * merged[emb_mean_cols].fillna(0.0).to_numpy(dtype=np.float32) + 0.5 * merged[emb_end_cols].fillna(0.0).to_numpy(dtype=np.float32)).astype(np.float32)
        del merged
        gc.collect()
        valid_ecg = (df["ecg_valid"].fillna(0).to_numpy(dtype=int) == 1).astype(int)
        return df, E_mat, valid_ecg, num_cols, cat_cols, "subjectid", "caseid", "post_opend_de_novo_organ_injury"

    raise ValueError(f"Unknown cohort: {cohort}")


def prep_tabular(df_tr: pd.DataFrame, df_va: pd.DataFrame, df_ca: pd.DataFrame, df_te: pd.DataFrame, num_cols: list[str], cat_cols: list[str]):
    imp_n = SimpleImputer(strategy="median")
    sc_n = RobustScaler()
    Xn_tr = sc_n.fit_transform(imp_n.fit_transform(df_tr[num_cols]))
    Xn_va = sc_n.transform(imp_n.transform(df_va[num_cols]))
    Xn_ca = sc_n.transform(imp_n.transform(df_ca[num_cols]))
    Xn_te = sc_n.transform(imp_n.transform(df_te[num_cols]))
    if cat_cols:
        imp_c = SimpleImputer(strategy="most_frequent")
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        Xc_tr = ohe.fit_transform(imp_c.fit_transform(df_tr[cat_cols].astype(str)))
        Xc_va = ohe.transform(imp_c.transform(df_va[cat_cols].astype(str)))
        Xc_ca = ohe.transform(imp_c.transform(df_ca[cat_cols].astype(str)))
        Xc_te = ohe.transform(imp_c.transform(df_te[cat_cols].astype(str)))
        return (
            np.hstack([Xn_tr, Xc_tr]).astype(np.float32),
            np.hstack([Xn_va, Xc_va]).astype(np.float32),
            np.hstack([Xn_ca, Xc_ca]).astype(np.float32),
            np.hstack([Xn_te, Xc_te]).astype(np.float32),
        )
    return Xn_tr.astype(np.float32), Xn_va.astype(np.float32), Xn_ca.astype(np.float32), Xn_te.astype(np.float32)


def run_cohort(cohort: str) -> None:
    t0 = time.time()
    print(f"\n================ MODULE 1A: {cohort.upper()} ================")
    df, E_mat, valid_ecg, num_cols, cat_cols, pid_col, id_col, y_col = load_cohort(cohort)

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
    v_tr, v_ca, v_te = valid_ecg[tr_m], valid_ecg[ca_m], valid_ecg[te_m]
    del E_mat, df
    gc.collect()

    gkf = GroupKFold(n_splits=5)
    outer_splits = list(gkf.split(df_tr, y_tr, g_tr))
    max_k = max(K_GRID)

    # Precompute per-outer-fold tabular design + full top-256 PCA (identical prefix for any k <= 256!)
    print(f"  Precomputing 5 outer-fold tabular + top-{max_k} PCA matrices...")
    fold_cache = []
    for fi, (tr_i, va_i) in enumerate(outer_splits):
        Xt_tr, Xt_va, Xt_ca, Xt_te = prep_tabular(df_tr.iloc[tr_i], df_tr.iloc[va_i], df_ca, df_te, num_cols, cat_cols)
        m_ok = v_tr[tr_i] == 1
        sc_e = StandardScaler().fit(E_tr[tr_i][m_ok])
        pca = PCA(n_components=max_k, random_state=42, svd_solver="full").fit(sc_e.transform(E_tr[tr_i][m_ok]))
        Z_raw_tr = pca.transform(sc_e.transform(E_tr[tr_i][m_ok]))
        sc_z = StandardScaler().fit(Z_raw_tr)

        def _proj(E_sub: np.ndarray, val_sub: np.ndarray) -> np.ndarray:
            out = np.zeros((len(E_sub), max_k), dtype=np.float32)
            if (val_sub == 1).any():
                out[val_sub == 1] = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_sub[val_sub == 1]))), -8.0, 8.0).astype(np.float32)
            return out

        Z_tr = _proj(E_tr[tr_i], v_tr[tr_i])
        Z_va = _proj(E_tr[va_i], v_tr[va_i])
        Z_ca = _proj(E_ca, v_ca)
        Z_te = _proj(E_te, v_te)

        # Inner 3-fold patient-grouped CV splits inside outer fold
        in_splits = list(GroupKFold(n_splits=3).split(Xt_tr, y_tr[tr_i], g_tr[tr_i]))
        fold_cache.append({
            "tr_i": tr_i, "va_i": va_i, "in_splits": in_splits,
            "Xt_tr": Xt_tr, "Xt_va": Xt_va, "Xt_ca": Xt_ca, "Xt_te": Xt_te,
            "Z_tr": Z_tr, "Z_va": Z_va, "Z_ca": Z_ca, "Z_te": Z_te,
            "explained_var_cum": np.cumsum(pca.explained_variance_ratio_).tolist(),
        })
    del E_tr, E_ca, E_te
    gc.collect()

    arms = ["Fixed_70_30", "Fixed_XGB", "Fixed_LR", "Tuned_XGB", "Tuned_LR", "Tuned_70_30", "Tuned_OptBlend"]
    test_preds: dict[str, np.ndarray] = {}
    summary_rows: list[dict[str, Any]] = []
    tuning_logs: dict[str, Any] = {}

    for k in K_GRID:
        tk = time.time()
        oof_fxgb = np.zeros(len(y_tr)); ca_fxgb_l, te_fxgb_l = [], []
        oof_flr  = np.zeros(len(y_tr)); ca_flr_l,  te_flr_l  = [], []
        oof_txgb = np.zeros(len(y_tr)); ca_txgb_l, te_txgb_l = [], []
        oof_tlr  = np.zeros(len(y_tr)); ca_tlr_l,  te_tlr_l  = [], []

        chosen_xgb_names, chosen_lr_cs = [], []

        for fi, fc in enumerate(fold_cache):
            tr_i, va_i = fc["tr_i"], fc["va_i"]
            yf = y_tr[tr_i]
            if k == 0:
                X_tr, X_va, X_ca, X_te = fc["Xt_tr"], fc["Xt_va"], fc["Xt_ca"], fc["Xt_te"]
            else:
                X_tr = np.hstack([fc["Xt_tr"], fc["Z_tr"][:, :k]])
                X_va = np.hstack([fc["Xt_va"], fc["Z_va"][:, :k]])
                X_ca = np.hstack([fc["Xt_ca"], fc["Z_ca"][:, :k]])
                X_te = np.hstack([fc["Xt_te"], fc["Z_te"][:, :k]])
            X_tr_cl = np.clip(X_tr, -8.0, 8.0)
            X_va_cl = np.clip(X_va, -8.0, 8.0)
            X_ca_cl = np.clip(X_ca, -8.0, 8.0)
            X_te_cl = np.clip(X_te, -8.0, 8.0)

            # 1) Fixed V10.4 default XGB (3 seeds) & Fixed LR (C=0.25, 3 seeds)
            pv_x, pc_x, pt_x = [], [], []
            pv_l, pc_l, pt_l = [], [], []
            for s in SEEDS:
                cx = make_xgb(XGB_GRID[0], s).fit(X_tr, yf)
                pv_x.append(cx.predict_proba(X_va)[:, 1])
                pc_x.append(cx.predict_proba(X_ca)[:, 1])
                pt_x.append(cx.predict_proba(X_te)[:, 1])
                cl = LogisticRegression(C=0.25, max_iter=1000, random_state=s).fit(X_tr_cl, yf)
                pv_l.append(cl.predict_proba(X_va_cl)[:, 1])
                pc_l.append(cl.predict_proba(X_ca_cl)[:, 1])
                pt_l.append(cl.predict_proba(X_te_cl)[:, 1])
            oof_fxgb[va_i] = np.mean(pv_x, axis=0); ca_fxgb_l.append(np.mean(pc_x, axis=0)); te_fxgb_l.append(np.mean(pt_x, axis=0))
            oof_flr[va_i]  = np.mean(pv_l, axis=0); ca_flr_l.append(np.mean(pc_l, axis=0));  te_flr_l.append(np.mean(pt_l, axis=0))

            # 2) Equal-budget Inner 3-Fold Selection for XGB (8 candidates)
            best_x_cfg, best_x_ll = XGB_GRID[0], float("inf")
            for cfg in XGB_GRID:
                in_lls = []
                for itr, iva in fc["in_splits"]:
                    cx_in = make_xgb(cfg, 42).fit(X_tr[itr], yf[itr])
                    pr_in = clip_prob(cx_in.predict_proba(X_tr[iva])[:, 1])
                    in_lls.append(log_loss(yf[iva], pr_in))
                m_ll = float(np.mean(in_lls))
                if m_ll < best_x_ll:
                    best_x_ll = m_ll
                    best_x_cfg = cfg
            chosen_xgb_names.append(best_x_cfg["name"])

            if best_x_cfg["name"] == XGB_GRID[0]["name"]:
                oof_txgb[va_i] = oof_fxgb[va_i]; ca_txgb_l.append(ca_fxgb_l[-1]); te_txgb_l.append(te_fxgb_l[-1])
            else:
                pv_tx, pc_tx, pt_tx = [], [], []
                for s in SEEDS:
                    cx = make_xgb(best_x_cfg, s).fit(X_tr, yf)
                    pv_tx.append(cx.predict_proba(X_va)[:, 1])
                    pc_tx.append(cx.predict_proba(X_ca)[:, 1])
                    pt_tx.append(cx.predict_proba(X_te)[:, 1])
                oof_txgb[va_i] = np.mean(pv_tx, axis=0); ca_txgb_l.append(np.mean(pc_tx, axis=0)); te_txgb_l.append(np.mean(pt_tx, axis=0))

            # 3) Equal-budget Inner 3-Fold Selection for L2 Logistic (8 candidates)
            best_c, best_l_ll = 0.25, float("inf")
            for c_val in LR_GRID:
                in_lls = []
                for itr, iva in fc["in_splits"]:
                    cl_in = LogisticRegression(C=c_val, max_iter=1000, random_state=42).fit(X_tr_cl[itr], yf[itr])
                    pr_in = clip_prob(cl_in.predict_proba(X_tr_cl[iva])[:, 1])
                    in_lls.append(log_loss(yf[iva], pr_in))
                m_ll = float(np.mean(in_lls))
                if m_ll < best_l_ll:
                    best_l_ll = m_ll
                    best_c = c_val
            chosen_lr_cs.append(best_c)

            if best_c == 0.25:
                oof_tlr[va_i] = oof_flr[va_i]; ca_tlr_l.append(ca_flr_l[-1]); te_tlr_l.append(te_flr_l[-1])
            else:
                pv_tl, pc_tl, pt_tl = [], [], []
                for s in SEEDS:
                    cl = LogisticRegression(C=best_c, max_iter=1000, random_state=s).fit(X_tr_cl, yf)
                    pv_tl.append(cl.predict_proba(X_va_cl)[:, 1])
                    pc_tl.append(cl.predict_proba(X_ca_cl)[:, 1])
                    pt_tl.append(cl.predict_proba(X_te_cl)[:, 1])
                oof_tlr[va_i] = np.mean(pv_tl, axis=0); ca_tlr_l.append(np.mean(pc_tl, axis=0)); te_tlr_l.append(np.mean(pt_tl, axis=0))

        # Assemble raw split averages
        ca_fxgb, te_fxgb = np.mean(ca_fxgb_l, axis=0), np.mean(te_fxgb_l, axis=0)
        ca_flr,  te_flr  = np.mean(ca_flr_l, axis=0),  np.mean(te_flr_l, axis=0)
        ca_txgb, te_txgb = np.mean(ca_txgb_l, axis=0), np.mean(te_txgb_l, axis=0)
        ca_tlr,  te_tlr  = np.mean(ca_tlr_l, axis=0),  np.mean(te_tlr_l, axis=0)

        # Select optimal blend weight w on train OOF minimizing log-loss (strictly train-only!)
        best_w, best_w_ll = 0.7, float("inf")
        for w in BLEND_W_GRID:
            cand = w * oof_txgb + (1.0 - w) * oof_tlr
            ll_w = float(log_loss(y_tr, clip_prob(cand)))
            if ll_w < best_w_ll:
                best_w_ll = ll_w
                best_w = w

        raw_map = {
            "Fixed_70_30":    (0.70 * oof_fxgb + 0.30 * oof_flr, 0.70 * ca_fxgb + 0.30 * ca_flr, 0.70 * te_fxgb + 0.30 * te_flr),
            "Fixed_XGB":      (oof_fxgb, ca_fxgb, te_fxgb),
            "Fixed_LR":       (oof_flr,  ca_flr,  te_flr),
            "Tuned_XGB":      (oof_txgb, ca_txgb, te_txgb),
            "Tuned_LR":       (oof_tlr,  ca_tlr,  te_tlr),
            "Tuned_70_30":    (0.70 * oof_txgb + 0.30 * oof_tlr, 0.70 * ca_txgb + 0.30 * ca_tlr, 0.70 * te_txgb + 0.30 * te_tlr),
            "Tuned_OptBlend": (best_w * oof_txgb + (1.0 - best_w) * oof_tlr, best_w * ca_txgb + (1.0 - best_w) * ca_tlr, best_w * te_txgb + (1.0 - best_w) * te_tlr),
        }

        tuning_logs[f"k_{k}"] = {
            "xgb_selected_per_fold": chosen_xgb_names,
            "lr_C_selected_per_fold": chosen_lr_cs,
            "oof_opt_blend_w_xgb": best_w,
        }

        line_msg = []
        for arm in arms:
            p_oof, p_ca, p_te = platt_calibrate(raw_map[arm][0], y_tr, raw_map[arm][1], raw_map[arm][2])
            key = f"{arm}__k{k}"
            test_preds[key] = p_te
            m_tr = calc_metrics(y_tr, p_oof)
            m_ca = calc_metrics(y_ca, p_ca)
            m_te = calc_metrics(y_te, p_te)
            summary_rows.append({
                "cohort": cohort,
                "arm": arm,
                "k_pca": k,
                "k_over_train_events": round(k / float(y_tr.sum()), 4),
                "total_p_over_train_events": round((fold_cache[0]["Xt_tr"].shape[1] + k) / float(y_tr.sum()), 4),
                "oof_auroc": round(m_tr["auroc"], 5),
                "cal_auroc": round(m_ca["auroc"], 5),
                "test_auroc": round(m_te["auroc"], 5),
                "test_auprc": round(m_te["auprc"], 5),
                "test_logloss": round(m_te["log_loss"], 5),
                "test_brier": round(m_te["brier"], 5),
                "test_citl": round(m_te["citl"], 4),
                "test_cal_slope": round(m_te["cal_slope"], 4),
                "oof_opt_w_xgb": best_w if arm == "Tuned_OptBlend" else (0.7 if "70_30" in arm else (1.0 if "XGB" in arm else 0.0)),
            })
            if arm in ("Fixed_70_30", "Tuned_70_30", "Tuned_XGB", "Tuned_LR", "Tuned_OptBlend"):
                line_msg.append(f"{arm}={m_te['auroc']:.4f}")
        print(f"  k={k:3d} ({time.time()-tk:4.1f}s) | " + " | ".join(line_msg) + f" | w*={best_w} | C={chosen_lr_cs}")

    # Hard Control-Arm Parity Assertion against V10.4 locked results!
    expected_v10 = {
        "mimic":   {"Fixed_70_30__k0": 0.7949, "Fixed_70_30__k8": 0.7963, "Fixed_70_30__k64": 0.7238, "Fixed_XGB__k64": 0.7261},
        "vitaldb": {"Fixed_70_30__k0": 0.7987, "Fixed_70_30__k8": 0.8010, "Fixed_70_30__k64": 0.7814, "Fixed_XGB__k64": 0.8029},
    }[cohort]
    parity_check = {}
    for ek, ev in expected_v10.items():
        got = float(roc_auc_score(y_te, test_preds[ek]))
        diff = abs(got - ev)
        parity_check[ek] = {"v10_4_locked": ev, "reproduced": round(got, 4), "abs_diff": round(diff, 5)}
        assert diff < 0.005, f"Control-arm parity FAILED on {cohort} {ek}: got {got:.4f} vs expected {ev:.4f}!"
    print(f"  [PASS] Control-arm V10.4 parity check: {parity_check}")

    # Unified seed=42 2,000-bootstrap paired contrasts
    pairs = []
    for arm in arms:
        pairs.append((f"{arm}__k64_vs_k8",  f"{arm}__k64",  f"{arm}__k8"))
        pairs.append((f"{arm}__k256_vs_k8", f"{arm}__k256", f"{arm}__k8"))
        pairs.append((f"{arm}__k8_vs_k0",   f"{arm}__k8",   f"{arm}__k0"))
        pairs.append((f"{arm}__k64_vs_k0",  f"{arm}__k64",  f"{arm}__k0"))
        pairs.append((f"{arm}__k256_vs_k0", f"{arm}__k256", f"{arm}__k0"))
    # Direct Fixed vs Tuned rescue at k=64 and k=256
    pairs.append(("Rescue_Tuned7030_vs_Fixed7030_k64",     "Tuned_70_30__k64",    "Fixed_70_30__k64"))
    pairs.append(("Rescue_TunedOptBlend_vs_Fixed7030_k64", "Tuned_OptBlend__k64", "Fixed_70_30__k64"))
    pairs.append(("Rescue_TunedXGB_vs_FixedXGB_k64",       "Tuned_XGB__k64",      "Fixed_XGB__k64"))
    pairs.append(("Rescue_TunedLR_vs_FixedLR_k64",         "Tuned_LR__k64",       "Fixed_LR__k64"))
    pairs.append(("Rescue_TunedOptBlend_vs_Fixed7030_k256","Tuned_OptBlend__k256","Fixed_70_30__k256"))
    pairs.append(("TunedOptBlend_k8_vs_TunedOptBlend_k0",  "Tuned_OptBlend__k8",  "Tuned_OptBlend__k0"))

    print("  Running 2,000-replicate paired patient-cluster bootstraps (seed=42)...")
    boot_res = paired_boot_contrasts(y_te, df_te[pid_col].astype(str).to_numpy(), test_preds, pairs, n_boot=2000, seed=42)

    # Save CSV, JSON, and locked test prediction parquet
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(OUT / f"r1_01_dim_tuning_{cohort}.csv", index=False)

    df_p = df_te[[id_col, pid_col, y_col]].copy()
    for col_k, arr in test_preds.items():
        df_p[col_k] = arr.astype(np.float32)
    df_p.to_parquet(OUT_PREDS / f"r1_01_test_preds_{cohort}.parquet", index=False)

    out_json = {
        "cohort": cohort,
        "elapsed_sec": round(time.time() - t0, 2),
        "n_train": int(len(y_tr)),
        "events_train": int(y_tr.sum()),
        "n_test": int(len(y_te)),
        "events_test": int(y_te.sum()),
        "n_tabular_features_encoded": int(fold_cache[0]["Xt_tr"].shape[1]),
        "control_arm_v10_4_parity": parity_check,
        "pca_explained_var_fold0": {str(k): round(float(fold_cache[0]["explained_var_cum"][k - 1]), 4) for k in K_GRID if k > 0},
        "tuning_logs": tuning_logs,
        "paired_bootstraps_seed42": boot_res,
    }
    (OUT / f"r1_01_dim_tuning_{cohort}.json").write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")
    print(f"  [DONE] {cohort} saved in {out_json['elapsed_sec']}s!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=["mimic", "vitaldb"])
    args = ap.parse_args()
    run_cohort(args.cohort)


if __name__ == "__main__":
    main()
