#!/usr/bin/env python3
"""
v15_0_01_stage0_empirical_closures.py

Study43 V15.0 (v5.0.0) Stage-0 Empirical Closures:
  Part 1 (ISS-2): Same-Cohort (n = 2,930) Matched 94-Event LVEF Training Downsampling Control
                  across all 4 frozen encoders (10 random seeds x 2 regimes: prevalence-matched
                  94/1,574 and stratified-proportional 94/621), evaluated on the exact locked
                  n = 622 test split with paired within-patient DiD vs MAKE-30 (94 train events).
  Part 2 (ISS-1): Discovery Non-Whitened Raw-Eigenvalue PCA & Block-Total-Variance Normalization
                  Control across MIMIC-IV (1-lead & 12-lead ECGFounder), VitalDB (1-lead ECGFounder),
                  and LVEF n = 2,930 dimension sweep (k = 8, 32, 64, 128, 256; 12-lead EF & CODE).
  Part 3 (M01):   UCI MOVER Blood-Only Eligible Attrition Audit — Included (n = 7,002) vs
                  Excluded (n = 25,727) baseline demographics, acuity, procedure mix, SCr
                  ascertainment, and outcomes with standardized mean differences (|SMD|).
  Part 4 (M02):   Benjamini-Hochberg FDR and Holm-Bonferroni multiplicity adjustments across
                  the 7 exploratory five-cohort rule-mitigation contrasts in Table 5.

Outputs strictly non-patient aggregate CSVs and JSON (0 patient-level rows).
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

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

STUDY43 = Path(os.environ.get("STUDY43_ROOT", str(Path(__file__).resolve().parent.parent.parent)))
ADDON = STUDY43 / "Study43_Local_Recompute_Data_Addon"
R1_DIR = STUDY43 / "route1_v11_experiments_20261209"
R2_DIR = STUDY43 / "route2_v11_sprint_20261209"
R2_CACHE = R2_DIR / "cache"
MOVER_DIR = STUDY43 / "Study43_External_Confirmatory_V13" / "05_V14_4_BLOOD_ONLY_MOVER"
V15_MASTER = STUDY43 / "Study43_V15_0_Master_20261216"
V15_CSV_DIR = V15_MASTER / "05_LOCKED_TABLES_AND_RESULTS" / "data_layers_csv"
OUT = STUDY43 / "work_v15_0_stage0_closures"

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(R1_DIR))

from r1_01_equal_budget_dim_tuning import load_cohort  # noqa: E402
from v14_3_01_same_cohort_paired_and_unified_lvef import (  # noqa: E402
    C_ECG_GRID_8,
    LR_GRID,
    UNIFIED_PROBE_C_GRID,
    XGB_GRID,
    clip_prob,
    fit_block_lr,
    fit_stage3_stacking,
    fit_unified_ridge_probe,
    holm_adjust,
    make_xgb,
    paired_boot,
    paired_within_patient_did,
    platt_cal,
    predict_block_lr,
    preprocess_fold_exact,
    safe_logit,
)


def bh_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = min(prev, (m / float(rank + 1)) * pvals[idx])
        adj[idx] = val
        prev = val
    return [round(float(min(1.0, x)), 4) for x in adj]


# ---------------------------------------------------------------------------
# Fast unified suite for LVEF 94-event downsampling (matches v14_3_01 exactly)
# ---------------------------------------------------------------------------
def run_lvef_suite_fast(
    X_tab: np.ndarray,
    E: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    ca_idx: np.ndarray,
    te_idx: np.ndarray,
    xgb_seeds: tuple[int, ...] = (42, 43, 44),
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    X_tr, E_tr, y_tr = X_tab[tr_idx], E[tr_idx], y[tr_idx]
    X_ca, E_ca, y_ca = X_tab[ca_idx], E[ca_idx], y[ca_idx]
    X_te, E_te = X_tab[te_idx], E[te_idx]
    n_tab = X_tab.shape[1]
    n_tr, n_ca, n_te = len(tr_idx), len(ca_idx), len(te_idx)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(X_tr, y_tr))

    keys = [
        "tab_fixed70_30",
        "r1c_8pc_concat",
        "naive_fixed64",
        "iso_lr_k0",
        "naive_iso_lr64",
        "r3a_blockreg_lr_8cfg",
        "probe_8pc",
        "probe_64pc",
        "probe_fulld",
    ]
    oof = {k: np.zeros(n_tr, dtype=np.float64) for k in keys}
    ca = {k: np.zeros(n_ca, dtype=np.float64) for k in keys}
    te = {k: np.zeros(n_te, dtype=np.float64) for k in keys}
    c_tab_sel: list[float] = []
    c_ecg_sel: list[float] = []

    for fi, (f_tr, f_va) in enumerate(folds):
        yf = y_tr[f_tr]
        Xt_tr, Z_tr, Es_tr, Xt_va, Z_va, Es_va, Xt_ca, Z_ca, Es_ca, Xt_te, Z_te, Es_te = preprocess_fold_exact(
            X_tr[f_tr], E_tr[f_tr], X_tr[f_va], E_tr[f_va], X_ca, E_ca, X_te, E_te, k_max=64
        )
        inner_cv = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + fi).split(Xt_tr, yf))
        probe_cv = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=100 + fi).split(Xt_tr, yf))

        # Fixed 70/30 at k = 0, 8, 64
        for lbl, k_dim in [("tab_fixed70_30", 0), ("r1c_8pc_concat", 8), ("naive_fixed64", 64)]:
            X1 = Xt_tr if k_dim == 0 else np.hstack([Xt_tr, Z_tr[:, :k_dim]])
            Xv = Xt_va if k_dim == 0 else np.hstack([Xt_va, Z_va[:, :k_dim]])
            Xc = Xt_ca if k_dim == 0 else np.hstack([Xt_ca, Z_ca[:, :k_dim]])
            Xe = Xt_te if k_dim == 0 else np.hstack([Xt_te, Z_te[:, :k_dim]])
            px_v = np.zeros(len(f_va))
            px_c = np.zeros(n_ca)
            px_e = np.zeros(n_te)
            for sd in xgb_seeds:
                m = make_xgb(XGB_GRID[0], sd + 10 * fi).fit(X1, yf)
                px_v += m.predict_proba(Xv)[:, 1] / len(xgb_seeds)
                px_c += m.predict_proba(Xc)[:, 1] / len(xgb_seeds)
                px_e += m.predict_proba(Xe)[:, 1] / len(xgb_seeds)
            lr = LogisticRegression(C=0.25, solver="lbfgs", max_iter=1000).fit(X1, yf)
            oof[lbl][f_va] = 0.7 * px_v + 0.3 * lr.predict_proba(Xv)[:, 1]
            ca[lbl] += (0.7 * px_c + 0.3 * lr.predict_proba(Xc)[:, 1]) / 5.0
            te[lbl] += (0.7 * px_e + 0.3 * lr.predict_proba(Xe)[:, 1]) / 5.0

        # Tuned IsoLR k=0
        best_c0, best_ll0 = LR_GRID[0], 1e9
        for cv in LR_GRID:
            lls = [
                log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, solver="lbfgs", max_iter=800).fit(Xt_tr[itr], yf[itr]).predict_proba(Xt_tr[iva])[:, 1]))
                for itr, iva in inner_cv
            ]
            mll = float(np.mean(lls))
            if mll < best_ll0:
                best_ll0 = mll
                best_c0 = cv
        c_tab_sel.append(best_c0)
        m0 = LogisticRegression(C=best_c0, solver="lbfgs", max_iter=1000).fit(Xt_tr, yf)
        oof["iso_lr_k0"][f_va] = m0.predict_proba(Xt_va)[:, 1]
        ca["iso_lr_k0"] += m0.predict_proba(Xt_ca)[:, 1] / 5.0
        te["iso_lr_k0"] += m0.predict_proba(Xt_te)[:, 1] / 5.0

        # Tuned IsoLR k=64 + BlockReg LR k=64
        X64_tr = np.hstack([Xt_tr, Z_tr[:, :64]])
        X64_va = np.hstack([Xt_va, Z_va[:, :64]])
        X64_ca = np.hstack([Xt_ca, Z_ca[:, :64]])
        X64_te = np.hstack([Xt_te, Z_te[:, :64]])

        best_c64, best_ll64 = LR_GRID[0], 1e9
        for cv in LR_GRID:
            lls = [
                log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, solver="lbfgs", max_iter=800).fit(X64_tr[itr], yf[itr]).predict_proba(X64_tr[iva])[:, 1]))
                for itr, iva in inner_cv
            ]
            mll = float(np.mean(lls))
            if mll < best_ll64:
                best_ll64 = mll
                best_c64 = cv
        m64 = LogisticRegression(C=best_c64, solver="lbfgs", max_iter=1000).fit(X64_tr, yf)
        oof["naive_iso_lr64"][f_va] = m64.predict_proba(X64_va)[:, 1]
        ca["naive_iso_lr64"] += m64.predict_proba(X64_ca)[:, 1] / 5.0
        te["naive_iso_lr64"] += m64.predict_proba(X64_te)[:, 1] / 5.0

        best_ce, best_ll_br = C_ECG_GRID_8[0], 1e9
        for ce in C_ECG_GRID_8:
            lls = [
                log_loss(yf[iva], predict_block_lr(X64_tr[iva], *fit_block_lr(X64_tr[itr], yf[itr], n_tab, best_c0, ce)))
                for itr, iva in inner_cv
            ]
            mll = float(np.mean(lls))
            if mll < best_ll_br:
                best_ll_br = mll
                best_ce = ce
        c_ecg_sel.append(best_ce)
        wf, bf = fit_block_lr(X64_tr, yf, n_tab, best_c0, best_ce)
        oof["r3a_blockreg_lr_8cfg"][f_va] = predict_block_lr(X64_va, wf, bf)
        ca["r3a_blockreg_lr_8cfg"] += predict_block_lr(X64_ca, wf, bf) / 5.0
        te["r3a_blockreg_lr_8cfg"] += predict_block_lr(X64_te, wf, bf) / 5.0

        # Unified-grid Ridge probes (8-PC, 64-PC, Full-D)
        for pkey, F_tr, F_va, F_ca, F_te in [
            ("probe_8pc", Z_tr[:, :8], Z_va[:, :8], Z_ca[:, :8], Z_te[:, :8]),
            ("probe_64pc", Z_tr[:, :64], Z_va[:, :64], Z_ca[:, :64], Z_te[:, :64]),
            ("probe_fulld", Es_tr, Es_va, Es_ca, Es_te),
        ]:
            pv, pcv, ptv, _ = fit_unified_ridge_probe(F_tr, yf, F_va, F_ca, F_te, probe_cv)
            oof[pkey][f_va] = pv
            ca[pkey] += pcv / 5.0
            te[pkey] += ptv / 5.0

    cal_oof, cal_ca, cal_te = {}, {}, {}
    for k in keys:
        cal_oof[k], cal_ca[k], cal_te[k] = platt_cal(oof[k], y_tr, ca[k], te[k])

    z2_tr = safe_logit(cal_oof["tab_fixed70_30"])
    z2_ca = safe_logit(cal_ca["tab_fixed70_30"])
    z2_te = safe_logit(cal_te["tab_fixed70_30"])
    prior_l = float(safe_logit(np.array([np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4)]))[0])
    meta: dict[str, Any] = {
        "n_train": n_tr,
        "n_train_events": int(y_tr.sum()),
        "c_tab_median": float(np.median(c_tab_sel)),
        "c_ecg_median": float(np.median(c_ecg_sel)),
        "ecg_gt_tab_folds": int(sum(ce > ct for ce, ct in zip(c_ecg_sel, c_tab_sel))),
    }
    for label, pkey, out_g in [
        ("r1_8pc", "probe_8pc", "r1_8pc_gated_lf"),
        ("k64_lf", "probe_64pc", "k64_gated_lf"),
        ("fulld_lf", "probe_fulld", "fulld_gated_lf"),
    ]:
        s3 = fit_stage3_stacking(
            z2_tr, safe_logit(cal_oof[pkey]) - prior_l, y_tr,
            z2_ca, safe_logit(cal_ca[pkey]) - prior_l, y_ca,
            z2_te, safe_logit(cal_te[pkey]) - prior_l,
        )
        cal_te[out_g] = s3["p_gated_te"]
        meta[f"{label}_gamma_star"] = s3["gamma_star"]
    return cal_te, meta


def part1_lvef_94event_downsampling() -> dict[str, Any]:
    t0 = time.time()
    print("\n=== PART 1 (ISS-2): SAME-COHORT (n=2,930) MATCHED 94-EVENT LVEF TRAINING DOWNSAMPLING ===")
    df, E_1lead, _, num_cols, _, _, _, y_aki_col = load_cohort("mimic")
    ef = pd.read_parquet(R2_DIR / "mimic_5617_clean_echo_lvef.parquet")
    df_all = df.merge(ef, on="subject_id", how="left", validate="one_to_one")

    emb_all = {"ECGFounder_1Lead_LeadII": E_1lead.astype(np.float32)}
    d12 = pd.read_parquet(R2_CACHE / "mimic_5617_ecgfounder_12lead_emb.parquet").set_index("hadm_id").loc[df_all["hadm_id"]]
    emb_all["ECGFounder_12Lead"] = d12[[c for c in d12.columns if c.startswith("ef12_emb_")]].to_numpy(dtype=np.float32)
    dc = pd.read_parquet(R2_CACHE / "mimic_5617_code_resnet_emb.parquet").set_index("hadm_id").loc[df_all["hadm_id"]]
    emb_all["CODE_12Lead_ResNet1d"] = dc[[c for c in dc.columns if c.startswith("code_emb_")]].to_numpy(dtype=np.float32)
    dh = pd.read_parquet(R2_CACHE / "mimic_5617_hubert_ecg_small_emb.parquet").set_index("hadm_id").loc[df_all["hadm_id"]]
    emb_all["HuBERT_ECG_Small_12Lead"] = dh[[c for c in dh.columns if c.startswith("hubert_emb_")]].to_numpy(dtype=np.float32)

    mask_ef = df_all["lvef_pct"].notna().to_numpy()
    df_ef = df_all.loc[mask_ef].reset_index(drop=True)
    emb_ef = {k: v[mask_ef] for k, v in emb_all.items()}
    assert len(df_ef) == 2930

    X_tab72 = df_ef[num_cols].to_numpy(dtype=np.float64)
    y_ef40 = (df_ef["lvef_pct"].to_numpy() <= 40.0).astype(int)
    y_aki = df_ef[y_aki_col].to_numpy(dtype=int)

    tr_idx = np.where(df_ef["outer_split"].to_numpy() == "train")[0]
    ca_idx = np.where(df_ef["outer_split"].to_numpy() == "cal")[0]
    te_idx = np.where(df_ef["outer_split"].to_numpy() == "test")[0]
    y_ef_te, y_aki_te = y_ef40[te_idx], y_aki[te_idx]

    n_aki_tr_events = int(y_aki[tr_idx].sum())
    pos_tr = tr_idx[y_ef40[tr_idx] == 1]
    neg_tr = tr_idx[y_ef40[tr_idx] == 0]
    assert n_aki_tr_events == 94 and len(pos_tr) == 264 and len(neg_tr) == 1480

    enc_order = ["ECGFounder_12Lead", "CODE_12Lead_ResNet1d", "ECGFounder_1Lead_LeadII", "HuBERT_ECG_Small_12Lead"]
    seeds = list(range(201, 211))  # 10 independent downsampling seeds

    # First recover locked AKI predictions (94 train events) for paired DiD
    aki_preds = {}
    for enc in enc_order:
        p_ak, _ = run_lvef_suite_fast(X_tab72, emb_ef[enc], y_aki, tr_idx, ca_idx, te_idx)
        aki_preds[enc] = p_ak

    per_seed_rows = []
    summary_rows = []

    regimes = [
        ("Matched94_AllNeg_1574", len(neg_tr)),           # 94 pos + 1,480 neg (5.97% prev ~ MAKE 5.39%)
        ("Stratified94_NativePrev_621", int(round(94 * len(neg_tr) / len(pos_tr)))),  # 94 pos + 527 neg = 621 (15.14% prev)
    ]

    for reg_name, n_neg_keep in regimes:
        for enc in enc_order:
            print(f"  [{reg_name}] {enc} (10 seeds)...")
            seed_d864, seed_dfull_tab, seed_dfull_8, seed_dbr, seed_did = [], [], [], [], []
            seed_auc_tab, seed_auc_8, seed_auc_64, seed_auc_fulld, seed_auc_8lf, seed_auc_br, seed_auc_iso64 = [], [], [], [], [], [], []
            seed_c_ecg_med, seed_ecg_gt_tab = [], []
            # Mean predicted probabilities across the 10 seeds for locked test paired bootstrap
            mean_p = {k: np.zeros(len(te_idx), dtype=np.float64) for k in ["tab_fixed70_30", "r1c_8pc_concat", "naive_fixed64", "r1_8pc_gated_lf", "fulld_gated_lf", "naive_iso_lr64", "r3a_blockreg_lr_8cfg"]}

            for sd in seeds:
                rng = np.random.default_rng(sd)
                p_sub = rng.choice(pos_tr, size=94, replace=False)
                n_sub = neg_tr if n_neg_keep == len(neg_tr) else rng.choice(neg_tr, size=n_neg_keep, replace=False)
                sub_tr = np.sort(np.concatenate([p_sub, n_sub]))

                preds_ef, meta_ef = run_lvef_suite_fast(X_tab72, emb_ef[enc], y_ef40, sub_tr, ca_idx, te_idx)
                for mk in mean_p:
                    mean_p[mk] += preds_ef[mk] / len(seeds)

                a_tab = float(roc_auc_score(y_ef_te, preds_ef["tab_fixed70_30"]))
                a_8 = float(roc_auc_score(y_ef_te, preds_ef["r1c_8pc_concat"]))
                a_64 = float(roc_auc_score(y_ef_te, preds_ef["naive_fixed64"]))
                a_8lf = float(roc_auc_score(y_ef_te, preds_ef["r1_8pc_gated_lf"]))
                a_fd = float(roc_auc_score(y_ef_te, preds_ef["fulld_gated_lf"]))
                a_i64 = float(roc_auc_score(y_ef_te, preds_ef["naive_iso_lr64"]))
                a_br = float(roc_auc_score(y_ef_te, preds_ef["r3a_blockreg_lr_8cfg"]))

                d_8_64 = a_8 - a_64
                d_fd_tab = a_fd - a_tab
                d_fd_8lf = a_fd - a_8lf
                d_br_i64 = a_br - a_i64
                ak_d864 = float(roc_auc_score(y_aki_te, aki_preds[enc]["r1c_8pc_concat"]) - roc_auc_score(y_aki_te, aki_preds[enc]["naive_fixed64"]))
                did_v = ak_d864 - d_8_64

                seed_auc_tab.append(a_tab)
                seed_auc_8.append(a_8)
                seed_auc_64.append(a_64)
                seed_auc_8lf.append(a_8lf)
                seed_auc_fulld.append(a_fd)
                seed_auc_iso64.append(a_i64)
                seed_auc_br.append(a_br)
                seed_d864.append(d_8_64)
                seed_dfull_tab.append(d_fd_tab)
                seed_dfull_8.append(d_fd_8lf)
                seed_dbr.append(d_br_i64)
                seed_did.append(did_v)
                seed_c_ecg_med.append(meta_ef["c_ecg_median"])
                seed_ecg_gt_tab.append(meta_ef["ecg_gt_tab_folds"])

                per_seed_rows.append({
                    "regime": reg_name, "encoder": enc, "seed": sd,
                    "n_train": int(len(sub_tr)), "n_train_events": 94,
                    "tab_auroc": round(a_tab, 5), "concat8_auroc": round(a_8, 5), "concat64_auroc": round(a_64, 5),
                    "lf8_auroc": round(a_8lf, 5), "fulld_lf_auroc": round(a_fd, 5),
                    "isolr64_auroc": round(a_i64, 5), "blockreg_lr_auroc": round(a_br, 5),
                    "delta_8_minus_64": round(d_8_64, 5), "delta_fulld_vs_tab": round(d_fd_tab, 5),
                    "delta_fulld_vs_8lf": round(d_fd_8lf, 5), "delta_blockreg_vs_iso64": round(d_br_i64, 5),
                    "did_aki_minus_lvef94": round(did_v, 5),
                    "c_ecg_median": meta_ef["c_ecg_median"], "ecg_gt_tab_folds": meta_ef["ecg_gt_tab_folds"],
                })

            # Paired bootstrap on 10-seed ensemble test probabilities
            boot_864 = paired_boot(y_ef_te, mean_p["r1c_8pc_concat"], mean_p["naive_fixed64"], n_boot=2000, seed=42)
            boot_fd_tab = paired_boot(y_ef_te, mean_p["fulld_gated_lf"], mean_p["tab_fixed70_30"], n_boot=2000, seed=42)
            boot_fd_8lf = paired_boot(y_ef_te, mean_p["fulld_gated_lf"], mean_p["r1_8pc_gated_lf"], n_boot=2000, seed=42)
            boot_br = paired_boot(y_ef_te, mean_p["r3a_blockreg_lr_8cfg"], mean_p["naive_iso_lr64"], n_boot=2000, seed=42)
            boot_did = paired_within_patient_did(
                y_aki_te, aki_preds[enc]["r1c_8pc_concat"], aki_preds[enc]["naive_fixed64"],
                y_ef_te, mean_p["r1c_8pc_concat"], mean_p["naive_fixed64"],
                n_boot=2000, seed=42,
            )

            summary_rows.append({
                "regime": reg_name,
                "encoder": enc,
                "n_train": 94 + n_neg_keep,
                "n_train_events": 94,
                "n_seeds": len(seeds),
                "mean_tab_auroc": round(float(np.mean(seed_auc_tab)), 5),
                "mean_concat8_auroc": round(float(np.mean(seed_auc_8)), 5),
                "mean_concat64_auroc": round(float(np.mean(seed_auc_64)), 5),
                "mean_lf8_auroc": round(float(np.mean(seed_auc_8lf)), 5),
                "mean_fulld_lf_auroc": round(float(np.mean(seed_auc_fulld)), 5),
                "mean_isolr64_auroc": round(float(np.mean(seed_auc_iso64)), 5),
                "mean_blockreg_lr_auroc": round(float(np.mean(seed_auc_br)), 5),
                "mean_delta_8_minus_64": round(float(np.mean(seed_d864)), 5),
                "sd_delta_8_minus_64": round(float(np.std(seed_d864, ddof=1)), 5),
                "wins_64_over_8": int(sum(x < 0.0 for x in seed_d864)),
                "ens_delta_8_minus_64": boot_864["delta_auroc"],
                "ens_delta_8_minus_64_p": boot_864["auroc_p"],
                "mean_delta_fulld_vs_tab": round(float(np.mean(seed_dfull_tab)), 5),
                "ens_delta_fulld_vs_tab": boot_fd_tab["delta_auroc"],
                "ens_delta_fulld_vs_tab_p": boot_fd_tab["auroc_p"],
                "mean_delta_fulld_vs_8lf": round(float(np.mean(seed_dfull_8)), 5),
                "wins_fulld_over_8lf": int(sum(x > 0.0 for x in seed_dfull_8)),
                "ens_delta_fulld_vs_8lf": boot_fd_8lf["delta_auroc"],
                "ens_delta_fulld_vs_8lf_p": boot_fd_8lf["auroc_p"],
                "mean_delta_blockreg_vs_iso64": round(float(np.mean(seed_dbr)), 5),
                "wins_blockreg_over_iso64": int(sum(x > 0.0 for x in seed_dbr)),
                "ens_delta_blockreg_vs_iso64": boot_br["delta_auroc"],
                "ens_delta_blockreg_vs_iso64_p": boot_br["auroc_p"],
                "mean_did_aki_minus_lvef94": round(float(np.mean(seed_did)), 5),
                "wins_did_gt_0": int(sum(x > 0.0 for x in seed_did)),
                "ens_did_auroc": boot_did["did_auroc"],
                "ens_did_ci_lo": boot_did["did_auroc_ci_lo"],
                "ens_did_ci_hi": boot_did["did_auroc_ci_hi"],
                "ens_did_p": boot_did["did_auroc_p"],
                "median_c_ecg_across_seeds": round(float(np.median(seed_c_ecg_med)), 5),
            })

    df_seed = pd.DataFrame(per_seed_rows)
    df_sum = pd.DataFrame(summary_rows)
    # Add 4-encoder Holm P for ens_did_p inside each regime
    for reg_name in df_sum["regime"].unique():
        m = df_sum["regime"] == reg_name
        df_sum.loc[m, "ens_did_p_holm4"] = holm_adjust(df_sum.loc[m, "ens_did_p"].tolist())

    df_seed.to_csv(OUT / "v15_0_lvef_94event_downsampling_per_seed.csv", index=False)
    df_sum.to_csv(OUT / "v15_0_lvef_94event_downsampling_summary.csv", index=False)
    print(f"  Part 1 done in {time.time()-t0:.1f}s.")
    print(df_sum[["regime", "encoder", "mean_delta_8_minus_64", "wins_64_over_8", "mean_delta_fulld_vs_tab", "mean_delta_fulld_vs_8lf", "ens_did_auroc", "ens_did_p", "ens_did_p_holm4"]].to_string(index=False))
    return {"summary": summary_rows, "elapsed_s": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# Part 2 (ISS-1): Discovery Non-Whitened Raw PCA & Block-Total-Var Norm Control
# ---------------------------------------------------------------------------
def preprocess_discovery_scaling(
    Xt_tr_raw: np.ndarray,
    E_tr: np.ndarray,
    Xt_va_raw: np.ndarray,
    E_va: np.ndarray,
    Xt_ca_raw: np.ndarray,
    E_ca: np.ndarray,
    Xt_te_raw: np.ndarray,
    E_te: np.ndarray,
    scaling_mode: str,
    k_max: int = 64,
):
    """
    scaling_mode:
      - 'post_pca_zscore_clip8': column-wise z-standardization on PCs + clip +-8 (whitened)
      - 'raw_pca_eigenvalue':    natural PCA scores retaining eigenvalue variance decay (NO post-PCA whitening)
      - 'block_total_var_norm':  natural PCA scores scaled by ONE global scalar so sum(var(ECG)) == sum(var(Tab)),
                                 preserving eigenvalue decay across PC 1..k while matching block variance.
    """
    sc_e = StandardScaler()
    Es_tr = sc_e.fit_transform(np.nan_to_num(E_tr, nan=0.0))
    Es_va = sc_e.transform(np.nan_to_num(E_va, nan=0.0))
    Es_ca = sc_e.transform(np.nan_to_num(E_ca, nan=0.0))
    Es_te = sc_e.transform(np.nan_to_num(E_te, nan=0.0))

    k_fit = min(k_max, Es_tr.shape[0] - 1, Es_tr.shape[1])
    pca = PCA(n_components=k_fit, svd_solver="full")
    Z_tr_raw = pca.fit_transform(Es_tr)
    Z_va_raw = pca.transform(Es_va)
    Z_ca_raw = pca.transform(Es_ca)
    Z_te_raw = pca.transform(Es_te)

    if scaling_mode == "post_pca_zscore_clip8":
        sc_z = StandardScaler()
        Z_tr = np.clip(sc_z.fit_transform(Z_tr_raw), -8.0, 8.0).astype(np.float32)
        Z_va = np.clip(sc_z.transform(Z_va_raw), -8.0, 8.0).astype(np.float32)
        Z_ca = np.clip(sc_z.transform(Z_ca_raw), -8.0, 8.0).astype(np.float32)
        Z_te = np.clip(sc_z.transform(Z_te_raw), -8.0, 8.0).astype(np.float32)
    elif scaling_mode == "raw_pca_eigenvalue":
        Z_tr = Z_tr_raw.astype(np.float32)
        Z_va = Z_va_raw.astype(np.float32)
        Z_ca = Z_ca_raw.astype(np.float32)
        Z_te = Z_te_raw.astype(np.float32)
    elif scaling_mode == "block_total_var_norm":
        tab_var = float(np.sum(np.var(Xt_tr_raw, axis=0)))
        ecg_var = float(np.sum(np.var(Z_tr_raw, axis=0)))
        scale = math.sqrt(tab_var / max(ecg_var, 1e-12))
        Z_tr = (Z_tr_raw * scale).astype(np.float32)
        Z_va = (Z_va_raw * scale).astype(np.float32)
        Z_ca = (Z_ca_raw * scale).astype(np.float32)
        Z_te = (Z_te_raw * scale).astype(np.float32)
    else:
        raise ValueError(scaling_mode)
    return Z_tr, Z_va, Z_ca, Z_te


def prep_tabular_discovery(df_tr, df_va, df_ca, df_te, num_cols, cat_cols):
    imp_n = SimpleImputer(strategy="median")
    sc_n = RobustScaler()
    Xn_tr = np.clip(sc_n.fit_transform(imp_n.fit_transform(df_tr[num_cols])), -8.0, 8.0)
    Xn_va = np.clip(sc_n.transform(imp_n.transform(df_va[num_cols])), -8.0, 8.0)
    Xn_ca = np.clip(sc_n.transform(imp_n.transform(df_ca[num_cols])), -8.0, 8.0)
    Xn_te = np.clip(sc_n.transform(imp_n.transform(df_te[num_cols])), -8.0, 8.0)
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


def eval_scaling_cohort(cohort_label: str, df: pd.DataFrame, E: np.ndarray, num_cols: list[str], cat_cols: list[str], y_col: str) -> list[dict[str, Any]]:
    tr_m = df["outer_split"].to_numpy() == "train"
    ca_m = df["outer_split"].to_numpy() == "cal"
    te_m = df["outer_split"].to_numpy() == "test"
    df_tr, df_ca, df_te = df.loc[tr_m].reset_index(drop=True), df.loc[ca_m].reset_index(drop=True), df.loc[te_m].reset_index(drop=True)
    E_tr, E_ca, E_te = E[tr_m], E[ca_m], E[te_m]
    y_tr, y_ca, y_te = df_tr[y_col].to_numpy(dtype=int), df_ca[y_col].to_numpy(dtype=int), df_te[y_col].to_numpy(dtype=int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(df_tr, y_tr))
    n_tr, n_ca, n_te = len(df_tr), len(df_ca), len(df_te)

    # Precompute tabular fold matrices once
    tab_folds = []
    for fi, (f_tr, f_va) in enumerate(folds):
        Xt_tr, Xt_va, Xt_ca, Xt_te = prep_tabular_discovery(df_tr.iloc[f_tr], df_tr.iloc[f_va], df_ca, df_te, num_cols, cat_cols)
        inner_cv = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + fi).split(Xt_tr, y_tr[f_tr]))
        best_c0, best_ll0 = LR_GRID[0], 1e9
        for cv in LR_GRID:
            lls = [
                log_loss(y_tr[f_tr][iva], clip_prob(LogisticRegression(C=cv, solver="lbfgs", max_iter=800).fit(Xt_tr[itr], y_tr[f_tr][itr]).predict_proba(Xt_tr[iva])[:, 1]))
                for itr, iva in inner_cv
            ]
            if float(np.mean(lls)) < best_ll0:
                best_ll0 = float(np.mean(lls))
                best_c0 = cv
        tab_folds.append((fi, f_tr, f_va, Xt_tr, Xt_va, Xt_ca, Xt_te, inner_cv, best_c0))

    # Tabular baseline (identical across scaling modes)
    oof_t0, ca_t0, te_t0 = np.zeros(n_tr), np.zeros(n_ca), np.zeros(n_te)
    oof_l0, ca_l0, te_l0 = np.zeros(n_tr), np.zeros(n_ca), np.zeros(n_te)
    for fi, f_tr, f_va, Xt_tr, Xt_va, Xt_ca, Xt_te, _, best_c0 in tab_folds:
        yf = y_tr[f_tr]
        px_v, px_c, px_e = np.zeros(len(f_va)), np.zeros(n_ca), np.zeros(n_te)
        for sd in (42, 43, 44):
            m = make_xgb(XGB_GRID[0], sd + 10 * fi).fit(Xt_tr, yf)
            px_v += m.predict_proba(Xt_va)[:, 1] / 3.0
            px_c += m.predict_proba(Xt_ca)[:, 1] / 3.0
            px_e += m.predict_proba(Xt_te)[:, 1] / 3.0
        lr_f = LogisticRegression(C=0.25, solver="lbfgs", max_iter=1000).fit(Xt_tr, yf)
        oof_t0[f_va] = 0.7 * px_v + 0.3 * lr_f.predict_proba(Xt_va)[:, 1]
        ca_t0 += (0.7 * px_c + 0.3 * lr_f.predict_proba(Xt_ca)[:, 1]) / 5.0
        te_t0 += (0.7 * px_e + 0.3 * lr_f.predict_proba(Xt_te)[:, 1]) / 5.0

        m0 = LogisticRegression(C=best_c0, solver="lbfgs", max_iter=1000).fit(Xt_tr, yf)
        oof_l0[f_va] = m0.predict_proba(Xt_va)[:, 1]
        ca_l0 += m0.predict_proba(Xt_ca)[:, 1] / 5.0
        te_l0 += m0.predict_proba(Xt_te)[:, 1] / 5.0

    _, _, p_t0 = platt_cal(oof_t0, y_tr, ca_t0, te_t0)
    _, _, p_l0 = platt_cal(oof_l0, y_tr, ca_l0, te_l0)
    rows = []

    for smode in ["post_pca_zscore_clip8", "raw_pca_eigenvalue", "block_total_var_norm"]:
        oof_8, ca_8, te_8 = np.zeros(n_tr), np.zeros(n_ca), np.zeros(n_te)
        oof_64, ca_64, te_64 = np.zeros(n_tr), np.zeros(n_ca), np.zeros(n_te)
        oof_i64, ca_i64, te_i64 = np.zeros(n_tr), np.zeros(n_ca), np.zeros(n_te)
        oof_br, ca_br, te_br = np.zeros(n_tr), np.zeros(n_ca), np.zeros(n_te)

        for fi, f_tr, f_va, Xt_tr, Xt_va, Xt_ca, Xt_te, inner_cv, best_c0 in tab_folds:
            yf = y_tr[f_tr]
            n_tab = Xt_tr.shape[1]
            Z_tr, Z_va, Z_ca, Z_te = preprocess_discovery_scaling(
                Xt_tr, E_tr[f_tr], Xt_va, E_tr[f_va], Xt_ca, E_ca, Xt_te, E_te, smode, k_max=64
            )
            for k_dim, o_arr, c_arr, t_arr in [(8, oof_8, ca_8, te_8), (64, oof_64, ca_64, te_64)]:
                X1 = np.hstack([Xt_tr, Z_tr[:, :k_dim]])
                Xv = np.hstack([Xt_va, Z_va[:, :k_dim]])
                Xc = np.hstack([Xt_ca, Z_ca[:, :k_dim]])
                Xe = np.hstack([Xt_te, Z_te[:, :k_dim]])
                px_v, px_c, px_e = np.zeros(len(f_va)), np.zeros(n_ca), np.zeros(n_te)
                for sd in (42, 43, 44):
                    m = make_xgb(XGB_GRID[0], sd + 10 * fi).fit(X1, yf)
                    px_v += m.predict_proba(Xv)[:, 1] / 3.0
                    px_c += m.predict_proba(Xc)[:, 1] / 3.0
                    px_e += m.predict_proba(Xe)[:, 1] / 3.0
                lr_f = LogisticRegression(C=0.25, solver="lbfgs", max_iter=1000).fit(X1, yf)
                o_arr[f_va] = 0.7 * px_v + 0.3 * lr_f.predict_proba(Xv)[:, 1]
                c_arr += (0.7 * px_c + 0.3 * lr_f.predict_proba(Xc)[:, 1]) / 5.0
                t_arr += (0.7 * px_e + 0.3 * lr_f.predict_proba(Xe)[:, 1]) / 5.0

            X64_tr = np.hstack([Xt_tr, Z_tr[:, :64]])
            X64_va = np.hstack([Xt_va, Z_va[:, :64]])
            X64_ca = np.hstack([Xt_ca, Z_ca[:, :64]])
            X64_te = np.hstack([Xt_te, Z_te[:, :64]])

            best_c64, best_ll64 = LR_GRID[0], 1e9
            for cv in LR_GRID:
                lls = [
                    log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, solver="lbfgs", max_iter=800).fit(X64_tr[itr], yf[itr]).predict_proba(X64_tr[iva])[:, 1]))
                    for itr, iva in inner_cv
                ]
                if float(np.mean(lls)) < best_ll64:
                    best_ll64 = float(np.mean(lls))
                    best_c64 = cv
            m64 = LogisticRegression(C=best_c64, solver="lbfgs", max_iter=1000).fit(X64_tr, yf)
            oof_i64[f_va] = m64.predict_proba(X64_va)[:, 1]
            ca_i64 += m64.predict_proba(X64_ca)[:, 1] / 5.0
            te_i64 += m64.predict_proba(X64_te)[:, 1] / 5.0

            best_ce, best_ll_br = C_ECG_GRID_8[0], 1e9
            for ce in C_ECG_GRID_8:
                lls = [
                    log_loss(yf[iva], predict_block_lr(X64_tr[iva], *fit_block_lr(X64_tr[itr], yf[itr], n_tab, best_c0, ce)))
                    for itr, iva in inner_cv
                ]
                if float(np.mean(lls)) < best_ll_br:
                    best_ll_br = float(np.mean(lls))
                    best_ce = ce
            wf, bf = fit_block_lr(X64_tr, yf, n_tab, best_c0, best_ce)
            oof_br[f_va] = predict_block_lr(X64_va, wf, bf)
            ca_br += predict_block_lr(X64_ca, wf, bf) / 5.0
            te_br += predict_block_lr(X64_te, wf, bf) / 5.0

        _, _, p_8 = platt_cal(oof_8, y_tr, ca_8, te_8)
        _, _, p_64 = platt_cal(oof_64, y_tr, ca_64, te_64)
        _, _, p_i64 = platt_cal(oof_i64, y_tr, ca_i64, te_i64)
        _, _, p_br = platt_cal(oof_br, y_tr, ca_br, te_br)

        b_64_t0 = paired_boot(y_te, p_64, p_t0, n_boot=2000, seed=42)
        b_8_64 = paired_boot(y_te, p_8, p_64, n_boot=2000, seed=42)
        b_i64_l0 = paired_boot(y_te, p_i64, p_l0, n_boot=2000, seed=42)
        b_br_i64 = paired_boot(y_te, p_br, p_i64, n_boot=2000, seed=42)
        rows.append({
            "cohort": cohort_label,
            "scaling_mode": smode,
            "tab_fixed70_auroc": round(float(roc_auc_score(y_te, p_t0)), 5),
            "concat8_auroc": round(float(roc_auc_score(y_te, p_8)), 5),
            "concat64_auroc": round(float(roc_auc_score(y_te, p_64)), 5),
            "delta_64_vs_tab": b_64_t0["delta_auroc"], "delta_64_vs_tab_p": b_64_t0["auroc_p"],
            "delta_8_vs_64": b_8_64["delta_auroc"], "delta_8_vs_64_p": b_8_64["auroc_p"],
            "delta_8_vs_64_ll": b_8_64["delta_logloss"], "delta_8_vs_64_ll_p": b_8_64["logloss_p"],
            "isolr0_auroc": round(float(roc_auc_score(y_te, p_l0)), 5),
            "isolr64_auroc": round(float(roc_auc_score(y_te, p_i64)), 5),
            "blockreg64_auroc": round(float(roc_auc_score(y_te, p_br)), 5),
            "delta_isolr64_vs_0": b_i64_l0["delta_auroc"], "delta_isolr64_vs_0_p": b_i64_l0["auroc_p"],
            "delta_blockreg_vs_iso64": b_br_i64["delta_auroc"], "delta_blockreg_vs_iso64_p": b_br_i64["auroc_p"],
        })
    return rows


def part2_discovery_nonwhitened_pca_and_lvef_sweep() -> dict[str, Any]:
    t0 = time.time()
    print("\n=== PART 2 (ISS-1): DISCOVERY NON-WHITENED RAW PCA & BLOCK-VAR NORM CONTROL ===")
    all_rows = []

    # 1. MIMIC-IV 1-lead & 12-lead ECGFounder
    df_m, E_m1, _, num_m, cat_m, _, _, y_m = load_cohort("mimic")
    d12 = pd.read_parquet(R2_CACHE / "mimic_5617_ecgfounder_12lead_emb.parquet").set_index("hadm_id").loc[df_m["hadm_id"]]
    E_m12 = d12[[c for c in d12.columns if c.startswith("ef12_emb_")]].to_numpy(dtype=np.float32)

    print("  Running MIMIC-IV 1-lead ECGFounder (3 scaling modes)...")
    all_rows.extend(eval_scaling_cohort("MIMIC_1Lead_ECGFounder", df_m, E_m1, num_m, cat_m, y_m))
    print("  Running MIMIC-IV 12-lead ECGFounder (3 scaling modes)...")
    all_rows.extend(eval_scaling_cohort("MIMIC_12Lead_ECGFounder", df_m, E_m12, num_m, cat_m, y_m))

    # 2. VitalDB 1-lead ECGFounder (primary 5,149)
    df_v, E_v1, valid_v, num_v, cat_v, _, _, y_v = load_cohort("vitaldb")
    df_v_pri = df_v.loc[valid_v == 1].reset_index(drop=True)
    E_v_pri = E_v1[valid_v == 1]
    assert len(df_v_pri) == 5149
    print("  Running VitalDB 1-lead ECGFounder (3 scaling modes)...")
    all_rows.extend(eval_scaling_cohort("VitalDB_1Lead_ECGFounder", df_v_pri, E_v_pri, num_v, cat_v, y_v))

    # 3. LVEF n=2,930 k-sweep (k = 8, 32, 64, 128, 256) comparing whitened vs raw_pca_eigenvalue on 12-lead EF & CODE
    ef = pd.read_parquet(R2_DIR / "mimic_5617_clean_echo_lvef.parquet")
    df_all = df_m.merge(ef, on="subject_id", how="left", validate="one_to_one")
    dc = pd.read_parquet(R2_CACHE / "mimic_5617_code_resnet_emb.parquet").set_index("hadm_id").loc[df_all["hadm_id"]]
    E_code = dc[[c for c in dc.columns if c.startswith("code_emb_")]].to_numpy(dtype=np.float32)
    mask_ef = df_all["lvef_pct"].notna().to_numpy()
    df_ef = df_all.loc[mask_ef].reset_index(drop=True)
    y_ef = (df_ef["lvef_pct"].to_numpy() <= 40.0).astype(int)
    tr_idx = np.where(df_ef["outer_split"].to_numpy() == "train")[0]
    ca_idx = np.where(df_ef["outer_split"].to_numpy() == "cal")[0]
    te_idx = np.where(df_ef["outer_split"].to_numpy() == "test")[0]
    X_tab = df_ef[num_m].to_numpy(dtype=np.float64)

    sweep_rows = []
    for enc_lbl, E_sub in [("ECGFounder_12Lead", E_m12[mask_ef]), ("CODE_12Lead_ResNet1d", E_code[mask_ef])]:
        print(f"  Running LVEF k=8..256 whitening vs raw-PCA sweep ({enc_lbl})...")
        X_tr, E_tr, y_tr = X_tab[tr_idx], E_sub[tr_idx], y_ef[tr_idx]
        X_ca, E_ca, y_ca = X_tab[ca_idx], E_sub[ca_idx], y_ef[ca_idx]
        X_te, E_te, y_te = X_tab[te_idx], E_sub[te_idx], y_ef[te_idx]
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X_tr, y_tr))
        n_tr, n_ca, n_te = len(tr_idx), len(ca_idx), len(te_idx)

        # Compute baseline tab_70_30 once
        f_tab = []
        oof_t0, ca_t0, te_t0 = np.zeros(n_tr), np.zeros(n_ca), np.zeros(n_te)
        for fi, (f_tr, f_va) in enumerate(folds):
            imp = SimpleImputer(strategy="median")
            sc = StandardScaler()
            Xt_tr = np.clip(sc.fit_transform(imp.fit_transform(X_tr[f_tr])), -8.0, 8.0).astype(np.float32)
            Xt_va = np.clip(sc.transform(imp.transform(X_tr[f_va])), -8.0, 8.0).astype(np.float32)
            Xt_ca = np.clip(sc.transform(imp.transform(X_ca)), -8.0, 8.0).astype(np.float32)
            Xt_te = np.clip(sc.transform(imp.transform(X_te)), -8.0, 8.0).astype(np.float32)
            probe_cv = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=100 + fi).split(Xt_tr, y_tr[f_tr]))
            yf = y_tr[f_tr]
            px_v, px_c, px_e = np.zeros(len(f_va)), np.zeros(n_ca), np.zeros(n_te)
            for sd in (42, 43, 44):
                m = make_xgb(XGB_GRID[0], sd + 10 * fi).fit(Xt_tr, yf)
                px_v += m.predict_proba(Xt_va)[:, 1] / 3.0
                px_c += m.predict_proba(Xt_ca)[:, 1] / 3.0
                px_e += m.predict_proba(Xt_te)[:, 1] / 3.0
            lr = LogisticRegression(C=0.25, solver="lbfgs", max_iter=1000).fit(Xt_tr, yf)
            oof_t0[f_va] = 0.7 * px_v + 0.3 * lr.predict_proba(Xt_va)[:, 1]
            ca_t0 += (0.7 * px_c + 0.3 * lr.predict_proba(Xt_ca)[:, 1]) / 5.0
            te_t0 += (0.7 * px_e + 0.3 * lr.predict_proba(Xt_te)[:, 1]) / 5.0
            f_tab.append((fi, f_tr, f_va, Xt_tr, Xt_va, Xt_ca, Xt_te, probe_cv))

        cal_oof_t0, cal_ca_t0, cal_te_t0 = platt_cal(oof_t0, y_tr, ca_t0, te_t0)
        z2_tr, z2_ca, z2_te = safe_logit(cal_oof_t0), safe_logit(cal_ca_t0), safe_logit(cal_te_t0)
        prior_l = float(safe_logit(np.array([np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4)]))[0])

        for smode in ["post_pca_zscore_clip8", "raw_pca_eigenvalue"]:
            z_folds = []
            for fi, f_tr, f_va, Xt_tr, Xt_va, Xt_ca, Xt_te, probe_cv in f_tab:
                Z_tr, Z_va, Z_ca, Z_te = preprocess_discovery_scaling(
                    Xt_tr, E_tr[f_tr], Xt_va, E_tr[f_va], Xt_ca, E_ca, Xt_te, E_te, smode, k_max=256
                )
                z_folds.append((fi, f_tr, f_va, probe_cv, Z_tr, Z_va, Z_ca, Z_te))
            for k in [8, 32, 64, 128, 256]:
                oof_p, ca_p, te_p = np.zeros(n_tr), np.zeros(n_ca), np.zeros(n_te)
                for fi, f_tr, f_va, probe_cv, Z_tr, Z_va, Z_ca, Z_te in z_folds:
                    pv, pcv, ptv, _ = fit_unified_ridge_probe(Z_tr[:, :k], y_tr[f_tr], Z_va[:, :k], Z_ca[:, :k], Z_te[:, :k], probe_cv)
                    oof_p[f_va] = pv
                    ca_p += pcv / 5.0
                    te_p += ptv / 5.0
                s3 = fit_stage3_stacking(z2_tr, safe_logit(oof_p) - prior_l, y_tr, z2_ca, safe_logit(ca_p) - prior_l, y_ca, z2_te, safe_logit(te_p) - prior_l)
                sweep_rows.append({
                    "encoder": enc_lbl, "scaling_mode": smode, "k_pca": k,
                    "probe_test_auroc": round(float(roc_auc_score(y_te, clip_prob(te_p))), 5),
                    "gated_lf_test_auroc": round(float(roc_auc_score(y_te, s3["p_gated_te"])), 5),
                    "gated_lf_test_logloss": round(float(log_loss(y_te, s3["p_gated_te"])), 5),
                })

    df_disc = pd.DataFrame(all_rows)
    df_sw = pd.DataFrame(sweep_rows)
    df_disc.to_csv(OUT / "v15_0_discovery_nonwhitened_pca_control.csv", index=False)
    df_sw.to_csv(OUT / "v15_0_lvef_whitening_vs_rawpca_sweep.csv", index=False)
    print(f"  Part 2 done in {time.time()-t0:.1f}s.")
    print(df_disc[["cohort", "scaling_mode", "tab_fixed70_auroc", "concat8_auroc", "concat64_auroc", "delta_8_vs_64", "delta_8_vs_64_p", "delta_blockreg_vs_iso64", "delta_blockreg_vs_iso64_p"]].to_string(index=False))
    print("\n  LVEF k=8..256 whitening vs raw-PCA:")
    print(df_sw.to_string(index=False))
    return {"discovery": all_rows, "lvef_sweep": sweep_rows, "elapsed_s": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# Part 3 (M01): UCI MOVER Included (7,002) vs Excluded (25,727) Baseline Table
# ---------------------------------------------------------------------------
def smd_continuous(a: pd.Series, b: pd.Series) -> float:
    xa = pd.to_numeric(a, errors="coerce").dropna().to_numpy(dtype=float)
    xb = pd.to_numeric(b, errors="coerce").dropna().to_numpy(dtype=float)
    if len(xa) < 2 or len(xb) < 2:
        return float("nan")
    s = math.sqrt(0.5 * (float(np.var(xa, ddof=1)) + float(np.var(xb, ddof=1))))
    return round(abs(float(np.mean(xa) - np.mean(xb))) / max(s, 1e-12), 3)


def smd_binary(p1: float, p2: float) -> float:
    denom = math.sqrt(max(0.5 * (p1 * (1.0 - p1) + p2 * (1.0 - p2)), 1e-12))
    return round(abs(p1 - p2) / denom, 3)


def part3_mover_included_vs_excluded() -> dict[str, Any]:
    print("\n=== PART 3 (M01): UCI MOVER INCLUDED (7,002) vs EXCLUDED (25,727) AUDIT ===")
    el = pd.read_parquet(MOVER_DIR / "mover_clinical_blood_only_eligible.parquet")
    inc = pd.read_parquet(MOVER_DIR / "route2_mover_blood_only_master_with_ef1l.parquet", columns=["LOG_ID", "MRN"])
    assert len(el) == 32729 and len(inc) == 7002

    inc_ids = set(inc["LOG_ID"].astype(str))
    el["is_included"] = el["LOG_ID"].astype(str).isin(inc_ids).astype(int)
    d_in = el.loc[el["is_included"] == 1].copy()
    d_ex = el.loc[el["is_included"] == 0].copy()
    assert len(d_in) == 7002 and len(d_ex) == 25727

    rows = []

    def add_cont(label: str, col: str, digits: int = 1):
        xa = pd.to_numeric(d_in[col], errors="coerce").dropna()
        xb = pd.to_numeric(d_ex[col], errors="coerce").dropna()
        fa = f"{xa.median():.{digits}f} ({xa.quantile(0.25):.{digits}f}–{xa.quantile(0.75):.{digits}f})"
        fb = f"{xb.median():.{digits}f} ({xb.quantile(0.25):.{digits}f}–{xb.quantile(0.75):.{digits}f})"
        rows.append({
            "characteristic": label,
            "included_7002": fa,
            "excluded_25727": fb,
            "included_nonmissing_n": int(len(xa)),
            "excluded_nonmissing_n": int(len(xb)),
            "abs_smd": smd_continuous(xa, xb),
        })

    def add_bin(label: str, mask_in: pd.Series, mask_ex: pd.Series):
        n1, n2 = int(mask_in.sum()), int(mask_ex.sum())
        p1, p2 = n1 / len(d_in), n2 / len(d_ex)
        rows.append({
            "characteristic": label,
            "included_7002": f"{n1:,} ({100*p1:.1f}%)",
            "excluded_25727": f"{n2:,} ({100*p2:.1f}%)",
            "included_nonmissing_n": len(d_in),
            "excluded_nonmissing_n": len(d_ex),
            "abs_smd": smd_binary(p1, p2),
        })

    add_cont("Age, yr, median (IQR)", "age", 1)
    add_bin("Male sex, n (%)", d_in["sex_male"] == 1, d_ex["sex_male"] == 1)
    add_cont("Body mass index, kg/m2, median (IQR)", "bmi", 1)
    add_bin("ASA class III–IV, n (%)", d_in["asa"] >= 3, d_ex["asa"] >= 3)
    add_cont("Operating-room duration, min, median (IQR)", "or_duration_min", 0)
    add_bin("Inpatient surgical admission, n (%)", d_in["is_inpatient"] == 1, d_ex["is_inpatient"] == 1)
    add_bin("Postoperative ICU admission, n (%)", d_in["icu_admin"] == 1, d_ex["icu_admin"] == 1)
    add_cont("Hospital length of stay, days, median (IQR)", "LOS", 1)
    add_bin("Baseline blood SCr observed (pre-T0), n (%)", d_in["pre_t0_base_cr"].notna(), d_ex["pre_t0_base_cr"].notna())
    add_cont("Baseline blood SCr, mg/dL, median (IQR)", "pre_t0_base_cr", 2)
    add_bin("Postoperative 7-day blood SCr observed, n (%)", d_in["has_post_op_cr_7d"] == 1, d_ex["has_post_op_cr_7d"] == 1)
    add_bin("Paired baseline + 7-day blood SCr observed, n (%)", d_in["has_paired_cr_7d"] == 1, d_ex["has_paired_cr_7d"] == 1)
    add_bin("Blood-only primary outcome (KDIGO stage 1–3 SCr AKI or death), n (%)", d_in["primary_outcome"] == 1, d_ex["primary_outcome"] == 1)
    add_bin("Blood-only severe outcome (KDIGO stage 2–3 SCr AKI or death), n (%)", d_in["severe_outcome"] == 1, d_ex["severe_outcome"] == 1)
    add_bin("In-hospital death, n (%)", d_in["in_hosp_death"] == 1, d_ex["in_hosp_death"] == 1)

    # Top patient class groups
    for grp in d_in["PATIENT_CLASS_GROUP"].value_counts().head(4).index.tolist():
        add_bin(f"Patient class: {grp}, n (%)", d_in["PATIENT_CLASS_GROUP"] == grp, d_ex["PATIENT_CLASS_GROUP"] == grp)

    df_cmp = pd.DataFrame(rows)
    df_cmp.to_csv(OUT / "v15_0_mover_included_vs_excluded_baseline.csv", index=False)
    print(df_cmp[["characteristic", "included_7002", "excluded_25727", "abs_smd"]].to_string(index=False))
    return {"n_eligible": 32729, "n_included": 7002, "n_excluded": 25727, "rows": rows}


# ---------------------------------------------------------------------------
# Part 4 (M02): Multiplicity (BH-FDR & Holm) across Table 5 7 Mitigation Rules
# ---------------------------------------------------------------------------
def part4_table5_multiplicity() -> dict[str, Any]:
    print("\n=== PART 4 (M02): TABLE 5 EXPLORATORY 5-COHORT MULTIPLICITY AUDIT (BH & HOLM) ===")
    m1 = pd.read_csv(V15_CSV_DIR / "v14_3_ext_fulld_and_singlefactor_meta.csv")
    m2 = pd.read_csv(V15_CSV_DIR / "v14_ext_scaling_comparison_meta.csv")

    # Extract exact 7 rule-mitigation rows matching Table 5
    specs = [
        ("Direct 8-PC concat vs 64-PC concat", "m1", "Direct_8PC_Concat_vs_64PC_Concat"),
        ("Full-D Ridge gated LF vs fixed 64-PC", "m1", "FullD_GatedLF_vs_Naive_Fixed64"),
        ("8-PC gated LF vs tuned optimal 64-PC", "m2", "R1_8PC_Gated_LF_vs_Naive_TunedOptBlend64"),
        ("8-PC gated LF vs fixed 64-PC concat", "m1", "R1_8PC_GatedLF_vs_Naive_Fixed64"),
        ("Adaptive k* gated LF vs fixed 64-PC", "m2", "R2a_Adapt_Gated_LF_vs_Naive_Fixed64"),
        ("Block regularized LR vs isotropic LR 64-PC", "m1", "R3a_BlockReg_LR8_vs_Naive_IsoLR64"),
        ("Block weighted XGBoost vs tuned XGB 64-PC", "m2", "R3b_BlockWeight_XGB_vs_Naive_TunedXGB64"),
    ]
    rows = []
    for label, src, cname in specs:
        rec: dict[str, Any] = {"rule_contrast": label, "source_contrast": cname}
        for met in ["delta_auroc", "delta_logloss"]:
            if src == "m1":
                r = m1[(m1["pool"] == "5Cohort_Primary_EF") & (m1["mode"] == "singlefactor_postpca_ON") & (m1["contrast"] == cname) & (m1["metric"] == met)].iloc[0]
            else:
                r = m2[(m2["tier"] == "Tier3_5Cohort_Exploratory") & (m2["scaling_mode"] == "post_pca_zscore_clip8") & (m2["encoder_or_e5"] == "ef12+E5_Clean_NoUndatedHist") & (m2["contrast"] == cname) & (m2["metric"] == met)].iloc[0]
            rec[f"{met}_est"] = round(float(r["pooled_est"]), 5)
            rec[f"{met}_kh_p"] = round(float(r["kh_p"]), 6)
            rec[f"{met}_dl_p"] = round(float(r["dl_p"]), 6)
        rows.append(rec)

    df_m = pd.DataFrame(rows)
    df_m["auroc_kh_p_bh7"] = bh_adjust(df_m["delta_auroc_kh_p"].tolist())
    df_m["auroc_kh_p_holm7"] = holm_adjust(df_m["delta_auroc_kh_p"].tolist())
    df_m["logloss_kh_p_bh7"] = bh_adjust(df_m["delta_logloss_kh_p"].tolist())
    df_m["logloss_kh_p_holm7"] = holm_adjust(df_m["delta_logloss_kh_p"].tolist())
    df_m.to_csv(OUT / "v15_0_external_table5_multiplicity.csv", index=False)
    print(df_m[["rule_contrast", "delta_auroc_est", "delta_auroc_kh_p", "auroc_kh_p_bh7", "auroc_kh_p_holm7", "delta_logloss_kh_p", "logloss_kh_p_bh7"]].to_string(index=False))
    return {"rows": df_m.to_dict(orient="records")}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    res = {
        "benchmark_id": "STUDY43_V15_0_STAGE0_EMPIRICAL_CLOSURES",
        "part3_mover_attrition": part3_mover_included_vs_excluded(),
        "part4_table5_multiplicity": part4_table5_multiplicity(),
        "part2_discovery_nonwhitened_pca": part2_discovery_nonwhitened_pca_and_lvef_sweep(),
        "part1_lvef_94event_downsampling": part1_lvef_94event_downsampling(),
        "total_elapsed_s": round(time.time() - t_all, 1),
    }
    (OUT / "v15_0_stage0_empirical_closures_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    # Sync strictly non-patient aggregate CSVs into V15.0 master data_layers_csv
    for fname in [
        "v15_0_lvef_94event_downsampling_summary.csv",
        "v15_0_lvef_94event_downsampling_per_seed.csv",
        "v15_0_discovery_nonwhitened_pca_control.csv",
        "v15_0_lvef_whitening_vs_rawpca_sweep.csv",
        "v15_0_mover_included_vs_excluded_baseline.csv",
        "v15_0_external_table5_multiplicity.csv",
    ]:
        src = OUT / fname
        dst = V15_CSV_DIR / fname
        dst.write_bytes(src.read_bytes())
    print(f"\nALL V15.0 STAGE-0 CLOSURES COMPLETE in {time.time() - t_all:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
