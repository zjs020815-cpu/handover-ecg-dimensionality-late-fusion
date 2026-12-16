#!/usr/bin/env python3
"""
v15_0_01b_lvef_94event_downsampling_fast.py

Fast parallelized Part 1 (ISS-2) companion for v15_0_01_stage0_empirical_closures.py:
Same-Cohort (n = 2,930) Matched 94-Event LVEF Training Downsampling Control
across all 4 frozen encoders x 2 regimes x 10 independent random seeds (seeds 201..210).

Identical mathematics to v14_3_01_same_cohort_paired_and_unified_lvef.py:
  - Exact locked n = 2,930 split (1,744 train / 564 cal / 622 test), 72 clinical features
  - Exact full-SVD fold-internal PCA + post-PCA z-standardization (+-8 clip, zero pre-PCA clip)
  - Exact 9-point Ridge probe C grid with 4-fold inner CV (warm-started convex L-BFGS for speed)
  - Exact 3-seed XGBoost + L2-LR fixed 70/30, IsoLR64, 8-cfg BlockReg LR, and Gated Late Fusion
  - 4-way encoder parallelism (1 thread/worker, < 1 GB total RAM)

Outputs strictly non-patient aggregate CSVs and JSON (0 patient rows).
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

STUDY43 = Path(os.environ.get("STUDY43_ROOT", str(Path(__file__).resolve().parent.parent.parent)))
R1_DIR = STUDY43 / "route1_v11_experiments_20261209"
R2_DIR = STUDY43 / "route2_v11_sprint_20261209"
R2_CACHE = R2_DIR / "cache"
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
    holm_adjust,
    make_xgb,
    paired_boot,
    paired_within_patient_did,
    platt_cal,
    predict_block_lr,
    preprocess_fold_exact,
    safe_logit,
)


def fit_probe_warm(F_tr, yf, F_va, F_ca, F_te, probe_cv):
    """Exact same convex L2 logistic regression on UNIFIED_PROBE_C_GRID with warm-start along C path."""
    best_c, best_ll = UNIFIED_PROBE_C_GRID[0], 1e9
    models = [LogisticRegression(C=UNIFIED_PROBE_C_GRID[0], solver="lbfgs", max_iter=600, warm_start=True) for _ in probe_cv]
    for cv in UNIFIED_PROBE_C_GRID:
        lls = []
        for m, (itr, iva) in zip(models, probe_cv):
            m.set_params(C=cv)
            m.fit(F_tr[itr], yf[itr])
            lls.append(log_loss(yf[iva], clip_prob(m.predict_proba(F_tr[iva])[:, 1])))
        mll = float(np.mean(lls))
        if mll < best_ll:
            best_ll = mll
            best_c = cv
    mdl = LogisticRegression(C=best_c, solver="lbfgs", max_iter=800).fit(F_tr, yf)
    return mdl.predict_proba(F_va)[:, 1], mdl.predict_proba(F_ca)[:, 1], mdl.predict_proba(F_te)[:, 1], best_c


def fit_iso_lr_warm(X_tr, yf, inner_cv):
    best_c, best_ll = LR_GRID[0], 1e9
    models = [LogisticRegression(C=LR_GRID[0], solver="lbfgs", max_iter=600, warm_start=True) for _ in inner_cv]
    for cv in LR_GRID:
        lls = []
        for m, (itr, iva) in zip(models, inner_cv):
            m.set_params(C=cv)
            m.fit(X_tr[itr], yf[itr])
            lls.append(log_loss(yf[iva], clip_prob(m.predict_proba(X_tr[iva])[:, 1])))
        mll = float(np.mean(lls))
        if mll < best_ll:
            best_ll = mll
            best_c = cv
    mdl = LogisticRegression(C=best_c, solver="lbfgs", max_iter=800).fit(X_tr, yf)
    return mdl, best_c


def run_suite_warm(
    X_tab: np.ndarray,
    E: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    ca_idx: np.ndarray,
    te_idx: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    X_tr, E_tr, y_tr = X_tab[tr_idx], E[tr_idx], y[tr_idx]
    X_ca, E_ca, y_ca = X_tab[ca_idx], E[ca_idx], y[ca_idx]
    X_te, E_te = X_tab[te_idx], E[te_idx]
    n_tab = X_tab.shape[1]
    n_tr, n_ca, n_te = len(tr_idx), len(ca_idx), len(te_idx)

    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X_tr, y_tr))
    keys = [
        "tab_fixed70_30", "r1c_8pc_concat", "naive_fixed64",
        "iso_lr_k0", "naive_iso_lr64", "r3a_blockreg_lr_8cfg",
        "probe_8pc", "probe_64pc", "probe_fulld",
    ]
    oof = {k: np.zeros(n_tr, dtype=np.float64) for k in keys}
    ca = {k: np.zeros(n_ca, dtype=np.float64) for k in keys}
    te = {k: np.zeros(n_te, dtype=np.float64) for k in keys}
    c_tab_sel, c_ecg_sel = [], []

    for fi, (f_tr, f_va) in enumerate(folds):
        yf = y_tr[f_tr]
        Xt_tr, Z_tr, Es_tr, Xt_va, Z_va, Es_va, Xt_ca, Z_ca, Es_ca, Xt_te, Z_te, Es_te = preprocess_fold_exact(
            X_tr[f_tr], E_tr[f_tr], X_tr[f_va], E_tr[f_va], X_ca, E_ca, X_te, E_te, k_max=64
        )
        inner_cv = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + fi).split(Xt_tr, yf))
        probe_cv = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=100 + fi).split(Xt_tr, yf))

        for lbl, k_dim in [("tab_fixed70_30", 0), ("r1c_8pc_concat", 8), ("naive_fixed64", 64)]:
            X1 = Xt_tr if k_dim == 0 else np.hstack([Xt_tr, Z_tr[:, :k_dim]])
            Xv = Xt_va if k_dim == 0 else np.hstack([Xt_va, Z_va[:, :k_dim]])
            Xc = Xt_ca if k_dim == 0 else np.hstack([Xt_ca, Z_ca[:, :k_dim]])
            Xe = Xt_te if k_dim == 0 else np.hstack([Xt_te, Z_te[:, :k_dim]])
            px_v, px_c, px_e = np.zeros(len(f_va)), np.zeros(n_ca), np.zeros(n_te)
            for sd in (42, 43, 44):
                m = make_xgb(XGB_GRID[0], sd + 10 * fi).fit(X1, yf)
                px_v += m.predict_proba(Xv)[:, 1] / 3.0
                px_c += m.predict_proba(Xc)[:, 1] / 3.0
                px_e += m.predict_proba(Xe)[:, 1] / 3.0
            lr = LogisticRegression(C=0.25, solver="lbfgs", max_iter=800).fit(X1, yf)
            oof[lbl][f_va] = 0.7 * px_v + 0.3 * lr.predict_proba(Xv)[:, 1]
            ca[lbl] += (0.7 * px_c + 0.3 * lr.predict_proba(Xc)[:, 1]) / 5.0
            te[lbl] += (0.7 * px_e + 0.3 * lr.predict_proba(Xe)[:, 1]) / 5.0

        m0, best_c0 = fit_iso_lr_warm(Xt_tr, yf, inner_cv)
        c_tab_sel.append(best_c0)
        oof["iso_lr_k0"][f_va] = m0.predict_proba(Xt_va)[:, 1]
        ca["iso_lr_k0"] += m0.predict_proba(Xt_ca)[:, 1] / 5.0
        te["iso_lr_k0"] += m0.predict_proba(Xt_te)[:, 1] / 5.0

        X64_tr = np.hstack([Xt_tr, Z_tr[:, :64]])
        X64_va = np.hstack([Xt_va, Z_va[:, :64]])
        X64_ca = np.hstack([Xt_ca, Z_ca[:, :64]])
        X64_te = np.hstack([Xt_te, Z_te[:, :64]])

        m64, _ = fit_iso_lr_warm(X64_tr, yf, inner_cv)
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

        for pkey, F_tr, F_va, F_ca, F_te in [
            ("probe_8pc", Z_tr[:, :8], Z_va[:, :8], Z_ca[:, :8], Z_te[:, :8]),
            ("probe_64pc", Z_tr[:, :64], Z_va[:, :64], Z_ca[:, :64], Z_te[:, :64]),
            ("probe_fulld", Es_tr, Es_va, Es_ca, Es_te),
        ]:
            pv, pcv, ptv, _ = fit_probe_warm(F_tr, yf, F_va, F_ca, F_te, probe_cv)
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
    meta = {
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


def worker_encoder(enc: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    t0 = time.time()
    df, E_1lead, _, num_cols, _, _, _, y_aki_col = load_cohort("mimic")
    ef = pd.read_parquet(R2_DIR / "mimic_5617_clean_echo_lvef.parquet")
    df_all = df.merge(ef, on="subject_id", how="left", validate="one_to_one")

    if enc == "ECGFounder_1Lead_LeadII":
        E_full = E_1lead.astype(np.float32)
    elif enc == "ECGFounder_12Lead":
        d12 = pd.read_parquet(R2_CACHE / "mimic_5617_ecgfounder_12lead_emb.parquet").set_index("hadm_id").loc[df_all["hadm_id"]]
        E_full = d12[[c for c in d12.columns if c.startswith("ef12_emb_")]].to_numpy(dtype=np.float32)
    elif enc == "CODE_12Lead_ResNet1d":
        dc = pd.read_parquet(R2_CACHE / "mimic_5617_code_resnet_emb.parquet").set_index("hadm_id").loc[df_all["hadm_id"]]
        E_full = dc[[c for c in dc.columns if c.startswith("code_emb_")]].to_numpy(dtype=np.float32)
    elif enc == "HuBERT_ECG_Small_12Lead":
        dh = pd.read_parquet(R2_CACHE / "mimic_5617_hubert_ecg_small_emb.parquet").set_index("hadm_id").loc[df_all["hadm_id"]]
        E_full = dh[[c for c in dh.columns if c.startswith("hubert_emb_")]].to_numpy(dtype=np.float32)
    else:
        raise ValueError(enc)

    mask_ef = df_all["lvef_pct"].notna().to_numpy()
    df_ef = df_all.loc[mask_ef].reset_index(drop=True)
    E_ef = E_full[mask_ef]
    X_tab72 = df_ef[num_cols].to_numpy(dtype=np.float64)
    y_ef40 = (df_ef["lvef_pct"].to_numpy() <= 40.0).astype(int)
    y_aki = df_ef[y_aki_col].to_numpy(dtype=int)

    tr_idx = np.where(df_ef["outer_split"].to_numpy() == "train")[0]
    ca_idx = np.where(df_ef["outer_split"].to_numpy() == "cal")[0]
    te_idx = np.where(df_ef["outer_split"].to_numpy() == "test")[0]
    y_ef_te, y_aki_te = y_ef40[te_idx], y_aki[te_idx]
    pos_tr = tr_idx[y_ef40[tr_idx] == 1]
    neg_tr = tr_idx[y_ef40[tr_idx] == 0]

    # Locked MAKE-30 predictions (94 train events)
    p_ak, _ = run_suite_warm(X_tab72, E_ef, y_aki, tr_idx, ca_idx, te_idx)
    ak_d864 = float(roc_auc_score(y_aki_te, p_ak["r1c_8pc_concat"]) - roc_auc_score(y_aki_te, p_ak["naive_fixed64"]))

    seeds = list(range(201, 211))
    regimes = [
        ("Matched94_AllNeg_1574", len(neg_tr)),
        ("Stratified94_NativePrev_621", int(round(94 * len(neg_tr) / len(pos_tr)))),
    ]
    per_seed_rows, summary_rows = [], []

    for reg_name, n_neg_keep in regimes:
        seed_d864, seed_dfull_tab, seed_dfull_8, seed_dbr, seed_did = [], [], [], [], []
        seed_auc_tab, seed_auc_8, seed_auc_64, seed_auc_fulld, seed_auc_8lf, seed_auc_br, seed_auc_iso64 = [], [], [], [], [], [], []
        seed_c_ecg_med = []
        mean_p = {k: np.zeros(len(te_idx), dtype=np.float64) for k in ["tab_fixed70_30", "r1c_8pc_concat", "naive_fixed64", "r1_8pc_gated_lf", "fulld_gated_lf", "naive_iso_lr64", "r3a_blockreg_lr_8cfg"]}

        for sd in seeds:
            rng = np.random.default_rng(sd)
            p_sub = rng.choice(pos_tr, size=94, replace=False)
            n_sub = neg_tr if n_neg_keep == len(neg_tr) else rng.choice(neg_tr, size=n_neg_keep, replace=False)
            sub_tr = np.sort(np.concatenate([p_sub, n_sub]))

            preds_ef, meta_ef = run_suite_warm(X_tab72, E_ef, y_ef40, sub_tr, ca_idx, te_idx)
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
            did_v = ak_d864 - d_8_64

            seed_auc_tab.append(a_tab); seed_auc_8.append(a_8); seed_auc_64.append(a_64)
            seed_auc_8lf.append(a_8lf); seed_auc_fulld.append(a_fd); seed_auc_iso64.append(a_i64); seed_auc_br.append(a_br)
            seed_d864.append(d_8_64); seed_dfull_tab.append(d_fd_tab); seed_dfull_8.append(d_fd_8lf)
            seed_dbr.append(d_br_i64); seed_did.append(did_v); seed_c_ecg_med.append(meta_ef["c_ecg_median"])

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

        boot_864 = paired_boot(y_ef_te, mean_p["r1c_8pc_concat"], mean_p["naive_fixed64"], n_boot=2000, seed=42)
        boot_fd_tab = paired_boot(y_ef_te, mean_p["fulld_gated_lf"], mean_p["tab_fixed70_30"], n_boot=2000, seed=42)
        boot_fd_8lf = paired_boot(y_ef_te, mean_p["fulld_gated_lf"], mean_p["r1_8pc_gated_lf"], n_boot=2000, seed=42)
        boot_br = paired_boot(y_ef_te, mean_p["r3a_blockreg_lr_8cfg"], mean_p["naive_iso_lr64"], n_boot=2000, seed=42)
        boot_did = paired_within_patient_did(
            y_aki_te, p_ak["r1c_8pc_concat"], p_ak["naive_fixed64"],
            y_ef_te, mean_p["r1c_8pc_concat"], mean_p["naive_fixed64"],
            n_boot=2000, seed=42,
        )
        summary_rows.append({
            "regime": reg_name, "encoder": enc,
            "n_train": 94 + n_neg_keep, "n_train_events": 94, "n_seeds": len(seeds),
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
        print(f"  [DONE] {enc} | {reg_name} | mean d(8-64)={np.mean(seed_d864):+.4f} (64>8: {sum(x<0 for x in seed_d864)}/10) | FullD vs Tab={np.mean(seed_dfull_tab):+.4f} | DiD={boot_did['did_auroc']:+.4f} (P={boot_did['did_auroc_p']}) [{time.time()-t0:.1f}s]", flush=True)
    return per_seed_rows, summary_rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    enc_order = ["ECGFounder_12Lead", "CODE_12Lead_ResNet1d", "ECGFounder_1Lead_LeadII", "HuBERT_ECG_Small_12Lead"]
    print("=== LAUNCHING 4-CORE PARALLEL LVEF 94-EVENT DOWNSAMPLING (4 Encoders x 2 Regimes x 10 Seeds) ===", flush=True)
    all_seed, all_sum = [], []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for ps, sm in ex.map(worker_encoder, enc_order):
            all_seed.extend(ps)
            all_sum.extend(sm)

    df_seed = pd.DataFrame(all_seed)
    df_sum = pd.DataFrame(all_sum)
    # Sort neatly by regime then enc_order
    df_sum["enc_rank"] = df_sum["encoder"].map({e: i for i, e in enumerate(enc_order)})
    df_sum = df_sum.sort_values(["regime", "enc_rank"]).drop(columns=["enc_rank"]).reset_index(drop=True)
    for reg_name in df_sum["regime"].unique():
        m = df_sum["regime"] == reg_name
        df_sum.loc[m, "ens_did_p_holm4"] = holm_adjust(df_sum.loc[m, "ens_did_p"].tolist())

    df_seed.to_csv(OUT / "v15_0_lvef_94event_downsampling_per_seed.csv", index=False)
    df_sum.to_csv(OUT / "v15_0_lvef_94event_downsampling_summary.csv", index=False)

    # Sync ALL 6 V15.0 Stage-0 CSVs into V15.0 master data_layers_csv
    for fname in [
        "v15_0_lvef_94event_downsampling_summary.csv",
        "v15_0_lvef_94event_downsampling_per_seed.csv",
        "v15_0_discovery_nonwhitened_pca_control.csv",
        "v15_0_lvef_whitening_vs_rawpca_sweep.csv",
        "v15_0_mover_included_vs_excluded_baseline.csv",
        "v15_0_external_table5_multiplicity.csv",
    ]:
        (V15_CSV_DIR / fname).write_bytes((OUT / fname).read_bytes())

    summary_json = {
        "benchmark_id": "STUDY43_V15_0_STAGE0_EMPIRICAL_CLOSURES",
        "lvef_94event_downsampling_summary": df_sum.to_dict(orient="records"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT / "v15_0_lvef_94event_downsampling_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    (V15_MASTER / "05_LOCKED_TABLES_AND_RESULTS" / "results_locked" / "v15_0_stage0_closures_receipt.json").write_text(
        json.dumps(summary_json, indent=2), encoding="utf-8"
    )
    print(f"\n=== ALL 4 ENCODERS COMPLETE in {time.time()-t0:.1f}s ===")
    print(df_sum[["regime", "encoder", "mean_delta_8_minus_64", "wins_64_over_8", "mean_delta_fulld_vs_tab", "mean_delta_fulld_vs_8lf", "mean_delta_blockreg_vs_iso64", "ens_did_auroc", "ens_did_p", "ens_did_p_holm4"]].to_string(index=False))


if __name__ == "__main__":
    main()
