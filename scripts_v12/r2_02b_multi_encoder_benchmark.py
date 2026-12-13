#!/usr/bin/env python3
"""
r2_02b_multi_encoder_benchmark.py
Route 2 Step 3: Head-to-head Multi-Encoder & 1-Lead vs 12-Lead Benchmark on ALL 5,617 Locked MIMIC-IV Patients.

Compares identically (same splits, same 5-fold patient GroupKFold, same Stage 2 baseline, same seed=42 2,000 bootstraps):
  1. 1-lead ECGFounder (Lead II, 1,024-dim, 1D-RegNet, 10M HEEDB — 0% MIMIC overlap)
  2. 12-lead ECGFounder (Native 12-lead, 1,024-dim, 1D-RegNet, 10M HEEDB — 0% MIMIC overlap)
  3. CODE-12lead-ResNet1d (Native 12-lead, 640-dim, ResNet1d, 1.56M Brazilian CODE — 0% MIMIC overlap) + ECG-Age Gap
  4. HuBERT-ECG-small (Native 12-lead, 512-dim, SSL Transformer, 9.1M ECGs incl. MIMIC unlabeled SSL — disclosed!)
  5. Free 12-lead Machine ECG Summary (reference from Route 1 Module 2)

For each encoder, evaluates:
  - Standalone 8-PC & Full-D Ridge probe AUROC on locked test
  - 8-PC Anchored Offset & Cal-Gated Late Fusion vs Stage 2 (paired bootstrap ΔAUROC & ΔLogLoss)
  - Full-D Ridge Late Fusion vs Stage 2
  - Direct Concatenation sweep k in {0, 4, 8, 16, 32, 64, 128, 256} under Fixed 70/30, Reg 70/30, and Tuned LR
  - Normotensive OOT Firth aOR (Stage 2 adj + Machine-ECG attenuated + ECHO-LVEF adjusted)
  - Cross-encoder 8-PC risk-score correlation matrix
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
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

STUDY43 = Path(os.environ.get("STUDY43_WORKSPACE_ROOT") or Path(__file__).resolve().parent.parent.parent.parent)
ADDON = STUDY43 / "Study43_Local_Recompute_Data_Addon"
R1_DIR = STUDY43 / "route1_v11_experiments_20261209"
R1_CACHE = R1_DIR / "cache"
V10_SCRIPTS = STUDY43 / "Study43_V10_CMPB_Submission_20261206" / "06_CODE_AND_WINDOWS_SCRIPTS" / "scripts_v10"
V10_PREDS = STUDY43 / "Study43_V10_CMPB_Submission_20261206" / "05_LOCKED_TABLES_AND_RESULTS" / "v10_predictions_local"
OUT = STUDY43 / "route2_v11_sprint_20261209"
CACHE = OUT / "cache"

sys.path.insert(0, str(R1_DIR))
sys.path.insert(0, str(V10_SCRIPTS))
from r1_01_equal_budget_dim_tuning import (  # noqa: E402
    LR_GRID,
    XGB_GRID,
    calc_metrics,
    clip_prob,
    load_cohort,
    make_xgb,
    paired_boot_contrasts,
    platt_calibrate,
    prep_tabular,
    safe_logit,
)
from r1_02_supervised_proj_and_pure8pc import fit_offset_late_fusion  # noqa: E402
from r1_03_machine_ecg_benchmark_and_mech import run_firth_block  # noqa: E402

K_SWEEP = [0, 4, 8, 16, 32, 64, 128, 256]


def fit_pure_8pc_and_fulld_probes(
    E_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray,
    E_ca: np.ndarray, E_te: np.ndarray, outer_splits,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    prior_l = float(safe_logit(np.array([np.mean(y_tr)]))[0])
    oof_8, ca_8, te_8 = np.zeros(len(y_tr)), [], []
    oof_f, ca_f, te_f = np.zeros(len(y_tr)), [], []

    for tr_i, va_i in outer_splits:
        yf = y_tr[tr_i]
        sc_e = StandardScaler().fit(E_tr[tr_i])
        S_tr = np.clip(sc_e.transform(E_tr[tr_i]), -8, 8)
        S_va = np.clip(sc_e.transform(E_tr[va_i]), -8, 8)
        S_ca = np.clip(sc_e.transform(E_ca), -8, 8)
        S_te = np.clip(sc_e.transform(E_te), -8, 8)
        in_sp = list(GroupKFold(n_splits=4).split(S_tr, yf, g_tr[tr_i]))

        # 1. Pure 8-PC probe
        pca8 = PCA(n_components=8, random_state=42, svd_solver="full").fit(S_tr)
        sc_z = StandardScaler().fit(pca8.transform(S_tr))
        Z_tr = np.clip(sc_z.transform(pca8.transform(S_tr)), -8, 8)
        Z_va = np.clip(sc_z.transform(pca8.transform(S_va)), -8, 8)
        Z_ca = np.clip(sc_z.transform(pca8.transform(S_ca)), -8, 8)
        Z_te = np.clip(sc_z.transform(pca8.transform(S_te)), -8, 8)
        bc8, bll8 = 0.01, float("inf")
        for cv in (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0):
            lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, max_iter=800).fit(Z_tr[itr], yf[itr]).predict_proba(Z_tr[iva])[:, 1])) for itr, iva in in_sp]
            if float(np.mean(lls)) < bll8:
                bll8, bc8 = float(np.mean(lls)), cv
        c8 = LogisticRegression(C=bc8, max_iter=1000).fit(Z_tr, yf)
        oof_8[va_i] = safe_logit(c8.predict_proba(Z_va)[:, 1]) - prior_l
        ca_8.append(safe_logit(c8.predict_proba(Z_ca)[:, 1]) - prior_l)
        te_8.append(safe_logit(c8.predict_proba(Z_te)[:, 1]) - prior_l)

        # 2. Full-D Ridge probe (zero PCA truncation!)
        bcf, bllf = 1e-3, float("inf")
        for cv in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1):
            lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, max_iter=800).fit(S_tr[itr], yf[itr]).predict_proba(S_tr[iva])[:, 1])) for itr, iva in in_sp]
            if float(np.mean(lls)) < bllf:
                bllf, bcf = float(np.mean(lls)), cv
        cf = LogisticRegression(C=bcf, max_iter=1000).fit(S_tr, yf)
        oof_f[va_i] = safe_logit(cf.predict_proba(S_va)[:, 1]) - prior_l
        ca_f.append(safe_logit(cf.predict_proba(S_ca)[:, 1]) - prior_l)
        te_f.append(safe_logit(cf.predict_proba(S_te)[:, 1]) - prior_l)

    return {
        "pure8pc": (oof_8, np.mean(ca_8, axis=0), np.mean(te_8, axis=0)),
        "fulld_ridge": (oof_f, np.mean(ca_f, axis=0), np.mean(te_f, axis=0)),
    }


def run_concat_sweep_for_encoder(
    fold_tab_cache: list[dict[str, Any]],
    E_tr: np.ndarray, E_ca: np.ndarray, E_te: np.ndarray,
    y_tr: np.ndarray, y_te: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    max_k = min(max(K_SWEEP), E_tr.shape[1])
    k_use = [k for k in K_SWEEP if k <= max_k]

    fold_z = []
    for fc in fold_tab_cache:
        tr_i, va_i = fc["tr_i"], fc["va_i"]
        sc_e = StandardScaler().fit(E_tr[tr_i])
        pca = PCA(n_components=max_k, random_state=42, svd_solver="full").fit(sc_e.transform(E_tr[tr_i]))
        Z_tr_r = pca.transform(sc_e.transform(E_tr[tr_i]))
        sc_z = StandardScaler().fit(Z_tr_r)
        fold_z.append({
            "Z_tr": np.clip(sc_z.transform(Z_tr_r), -8, 8).astype(np.float32),
            "Z_va": np.clip(sc_z.transform(pca.transform(sc_e.transform(E_tr[va_i]))), -8, 8).astype(np.float32),
            "Z_ca": np.clip(sc_z.transform(pca.transform(sc_e.transform(E_ca))), -8, 8).astype(np.float32),
            "Z_te": np.clip(sc_z.transform(pca.transform(sc_e.transform(E_te))), -8, 8).astype(np.float32),
        })

    rows = []
    preds_map = {}
    base_metrics = {}
    for k in k_use:
        oof_fx, ca_fx, te_fx = np.zeros(len(y_tr)), [], []
        oof_rx, ca_rx, te_rx = np.zeros(len(y_tr)), [], []
        oof_fl, ca_fl, te_fl = np.zeros(len(y_tr)), [], []
        oof_tl, ca_tl, te_tl = np.zeros(len(y_tr)), [], []

        for fc, fz in zip(fold_tab_cache, fold_z):
            tr_i, va_i = fc["tr_i"], fc["va_i"]
            yf = y_tr[tr_i]
            X_tr = fc["Xt_tr"] if k == 0 else np.hstack([fc["Xt_tr"], fz["Z_tr"][:, :k]])
            X_va = fc["Xt_va"] if k == 0 else np.hstack([fc["Xt_va"], fz["Z_va"][:, :k]])
            X_ca = fc["Xt_ca"] if k == 0 else np.hstack([fc["Xt_ca"], fz["Z_ca"][:, :k]])
            X_te = fc["Xt_te"] if k == 0 else np.hstack([fc["Xt_te"], fz["Z_te"][:, :k]])
            Xtr_c, Xva_c, Xca_c, Xte_c = np.clip(X_tr, -8, 8), np.clip(X_va, -8, 8), np.clip(X_ca, -8, 8), np.clip(X_te, -8, 8)

            # 3-seed Fixed XGB & Reg XGB
            pfx_v, pfx_c, pfx_t = [], [], []
            prx_v, prx_c, prx_t = [], [], []
            for s in (42, 43, 44):
                mx = make_xgb(XGB_GRID[0], s).fit(X_tr, yf)
                pfx_v.append(mx.predict_proba(X_va)[:, 1]); pfx_c.append(mx.predict_proba(X_ca)[:, 1]); pfx_t.append(mx.predict_proba(X_te)[:, 1])
                mr = make_xgb(XGB_GRID[2], s).fit(X_tr, yf)
                prx_v.append(mr.predict_proba(X_va)[:, 1]); prx_c.append(mr.predict_proba(X_ca)[:, 1]); prx_t.append(mr.predict_proba(X_te)[:, 1])
            oof_fx[va_i] = np.mean(pfx_v, axis=0); ca_fx.append(np.mean(pfx_c, axis=0)); te_fx.append(np.mean(pfx_t, axis=0))
            oof_rx[va_i] = np.mean(prx_v, axis=0); ca_rx.append(np.mean(prx_c, axis=0)); te_rx.append(np.mean(prx_t, axis=0))

            # Fixed LR (C=0.25)
            mfl = LogisticRegression(C=0.25, max_iter=800, random_state=42).fit(Xtr_c, yf)
            oof_fl[va_i] = mfl.predict_proba(Xva_c)[:, 1]; ca_fl.append(mfl.predict_proba(Xca_c)[:, 1]); te_fl.append(mfl.predict_proba(Xte_c)[:, 1])

            # Inner-3fold Tuned LR
            bc, bll = 0.01, float("inf")
            for cv in LR_GRID:
                lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, max_iter=600, random_state=42).fit(Xtr_c[itr], yf[itr]).predict_proba(Xtr_c[iva])[:, 1])) for itr, iva in fc["in_sp"]]
                if float(np.mean(lls)) < bll:
                    bll, bc = float(np.mean(lls)), cv
            mtl = LogisticRegression(C=bc, max_iter=800, random_state=42).fit(Xtr_c, yf)
            oof_tl[va_i] = mtl.predict_proba(Xva_c)[:, 1]; ca_tl.append(mtl.predict_proba(Xca_c)[:, 1]); te_tl.append(mtl.predict_proba(Xte_c)[:, 1])

        arms = {
            "Fixed_70_30": (0.7 * oof_fx + 0.3 * oof_fl, 0.7 * np.mean(ca_fx, axis=0) + 0.3 * np.mean(ca_fl, axis=0), 0.7 * np.mean(te_fx, axis=0) + 0.3 * np.mean(te_fl, axis=0)),
            "Reg_70_30":   (0.7 * oof_rx + 0.3 * oof_tl, 0.7 * np.mean(ca_rx, axis=0) + 0.3 * np.mean(ca_tl, axis=0), 0.7 * np.mean(te_rx, axis=0) + 0.3 * np.mean(te_tl, axis=0)),
            "Reg_XGB":     (oof_rx, np.mean(ca_rx, axis=0), np.mean(te_rx, axis=0)),
            "Tuned_LR":    (oof_tl, np.mean(ca_tl, axis=0), np.mean(te_tl, axis=0)),
        }
        for arm_name, (o_r, c_r, t_r) in arms.items():
            po, _, pt = platt_calibrate(o_r, y_tr, c_r, t_r)
            m = calc_metrics(y_te, pt)
            oof_auc = float(roc_auc_score(y_tr, po))
            if k == 0:
                base_metrics[arm_name] = (m["auroc"], m["log_loss"])
            rows.append({
                "arm": arm_name, "k_pca": k,
                "oof_auroc": round(oof_auc, 5),
                "test_auroc": round(m["auroc"], 5),
                "test_logloss": round(m["log_loss"], 5),
                "delta_auroc_vs_k0": round(m["auroc"] - base_metrics[arm_name][0], 5),
                "delta_ll_pos_better_vs_k0": round(base_metrics[arm_name][1] - m["log_loss"], 5),
            })
            if k in (0, 8, 64, 256):
                preds_map[f"{arm_name}__k{k}"] = pt
    return rows, preds_map


def main() -> None:
    t0 = time.time()
    print("\n================ ROUTE 2 STEP 3: MULTI-ENCODER & 12-LEAD BENCHMARK (MIMIC-IV) ================")
    df, E_1lead, _, num_cols, cat_cols, pid_col, id_col, y_col = load_cohort("mimic")
    df_vp = pd.read_parquet(V10_PREDS / "mimic_v10_primary_predictions.parquet", columns=["hadm_id", "p_M1", "p_M2", "p_M3", "s_waveform"])
    df = df.merge(df_vp, on="hadm_id", how="left", validate="one_to_one")

    # Merge machine ECG & ECHO LVEF for normotensive mechanistic comparison
    df_meta_t = pd.read_parquet(ADDON / "mimic" / "mimic_handover_clean_master.parquet", columns=["hadm_id", "ecg_time"])
    df = df.merge(df_meta_t, on="hadm_id", how="left", validate="one_to_one")
    df["ecg_time_key"] = pd.to_datetime(df["ecg_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    df_mm = pd.read_parquet(R1_CACHE / "mimic_machine_ecg_matched.parquet")
    df = df.merge(df_mm, on=["subject_id", "ecg_time_key"], how="left", validate="many_to_one")
    df["mm_matched"] = df["study_id"].notna().astype(int)
    if (OUT / "mimic_5617_clean_echo_lvef.parquet").exists():
        df_ef = pd.read_parquet(OUT / "mimic_5617_clean_echo_lvef.parquet", columns=["subject_id", "lvef_pct", "has_echo_180d"])
        df = df.merge(df_ef, on="subject_id", how="left", validate="one_to_one")

    tr_m = (df["outer_split"] == "train").to_numpy()
    ca_m = (df["outer_split"] == "cal").to_numpy()
    te_m = (df["outer_split"] == "test").to_numpy()
    df_tr, df_ca, df_te = df.loc[tr_m].reset_index(drop=True), df.loc[ca_m].reset_index(drop=True), df.loc[te_m].reset_index(drop=True)
    y_tr, y_ca, y_te = df_tr[y_col].to_numpy(dtype=int), df_ca[y_col].to_numpy(dtype=int), df_te[y_col].to_numpy(dtype=int)
    g_tr = df_tr[pid_col].astype(str).to_numpy()
    p2_tr, p2_ca, p2_te = df_tr["p_M2"].to_numpy(), df_ca["p_M2"].to_numpy(), df_te["p_M2"].to_numpy()

    outer_splits = list(GroupKFold(n_splits=5).split(df_tr, y_tr, g_tr))
    fold_tab_cache = []
    for tr_i, va_i in outer_splits:
        Xt_tr, Xt_va, Xt_ca, Xt_te = prep_tabular(df_tr.iloc[tr_i], df_tr.iloc[va_i], df_ca, df_te, num_cols, cat_cols)
        in_sp = list(GroupKFold(n_splits=3).split(Xt_tr, y_tr[tr_i], g_tr[tr_i]))
        fold_tab_cache.append({"tr_i": tr_i, "va_i": va_i, "in_sp": in_sp, "Xt_tr": Xt_tr, "Xt_va": Xt_va, "Xt_ca": Xt_ca, "Xt_te": Xt_te})

    # Discover available cached encoders
    encoders: list[tuple[str, str, np.ndarray]] = [
        ("ECGFounder_1Lead_LeadII", "1D-RegNet (10M HEEDB, 0% MIMIC overlap, Lead II, 1024-dim)", E_1lead),
    ]
    p_ef12 = CACHE / "mimic_5617_ecgfounder_12lead_emb.parquet"
    if p_ef12.exists():
        d12 = pd.read_parquet(p_ef12).set_index("hadm_id").loc[df["hadm_id"]]
        c12 = [c for c in d12.columns if c.startswith("ef12_emb_")]
        encoders.append(("ECGFounder_12Lead", "1D-RegNet (10M HEEDB, 0% MIMIC overlap, Native 12-lead, 1024-dim)", d12[c12].to_numpy(dtype=np.float32)))
    p_code = CACHE / "mimic_5617_code_resnet_emb.parquet"
    code_age_gap = None
    if p_code.exists():
        dc = pd.read_parquet(p_code).set_index("hadm_id").loc[df["hadm_id"]]
        cc = [c for c in dc.columns if c.startswith("code_emb_")]
        code_age_gap = dc["code_ecg_age_gap"].to_numpy(dtype=np.float64)
        encoders.append(("CODE_12Lead_ResNet1d", "ResNet1d (1.56M Brazilian CODE, 0% MIMIC overlap, Native 12-lead, 640-dim)", dc[cc].to_numpy(dtype=np.float32)))
    p_hub = CACHE / "mimic_5617_hubert_ecg_small_emb.parquet"
    if p_hub.exists():
        dh = pd.read_parquet(p_hub).set_index("hadm_id").loc[df["hadm_id"]]
        ch = [c for c in dh.columns if c.startswith("hubert_emb_")]
        encoders.append(("HuBERT_ECG_Small_12Lead", "SSL Transformer (9.1M ECGs incl. MIMIC unlabeled SSL [disclosed], Native 12-lead, 512-dim)", dh[ch].to_numpy(dtype=np.float32)))

    all_sweep_rows = []
    enc_summaries = {}
    oot_8pc_scores = {}
    te_preds_all = {"Stage2_Ref": p2_te}

    df_oot = pd.concat([df_ca, df_te], ignore_index=True)
    df_oot["stage2_logit"] = safe_logit(df_oot["p_M2"].to_numpy())
    normo_mask = (df_oot["twa_map_lt65"].notna() & (df_oot["twa_map_lt65"] <= 0.5) & df_oot["end6h_map_mean"].notna() & (df_oot["end6h_map_mean"] >= 65.0)).to_numpy()

    for enc_name, desc, E_mat in encoders:
        ts = time.time()
        print(f"\n  >>> Evaluating {enc_name} ({E_mat.shape}) ...")
        E_tr, E_ca, E_te = E_mat[tr_m], E_mat[ca_m], E_mat[te_m]

        probes = fit_pure_8pc_and_fulld_probes(E_tr, y_tr, g_tr, E_ca, E_te, outer_splits)
        s8_tr, s8_ca, s8_te = probes["pure8pc"]
        sf_tr, sf_ca, sf_te = probes["fulld_ridge"]

        lf8 = fit_offset_late_fusion(p2_tr, s8_tr, y_tr, p2_ca, s8_ca, y_ca, p2_te, s8_te)
        lff = fit_offset_late_fusion(p2_tr, sf_tr, y_tr, p2_ca, sf_ca, y_ca, p2_te, sf_te)

        # Concatenation sweep
        sw_rows, sw_preds = run_concat_sweep_for_encoder(fold_tab_cache, E_tr, E_ca, E_te, y_tr, y_te)
        for r in sw_rows:
            r["encoder"] = enc_name
        all_sweep_rows.extend(sw_rows)

        p_dict = {
            "Stage2_Ref": p2_te,
            "LF_8PC_Offset": lf8["p_offset_te"],
            "LF_8PC_CalGated": lf8["p_gated_te"],
            "LF_FullD_Offset": lff["p_offset_te"],
            "LF_FullD_CalGated": lff["p_gated_te"],
            "Concat_Fixed70_30_k0": sw_preds["Fixed_70_30__k0"],
            "Concat_Fixed70_30_k64": sw_preds["Fixed_70_30__k64"],
            "Concat_Reg70_30_k0": sw_preds["Reg_70_30__k0"],
            "Concat_Reg70_30_k64": sw_preds["Reg_70_30__k64"],
            "Concat_TunedLR_k0": sw_preds["Tuned_LR__k0"],
            "Concat_TunedLR_k64": sw_preds["Tuned_LR__k64"],
        }
        te_preds_all[f"{enc_name}__LF8"] = lf8["p_offset_te"]
        te_preds_all[f"{enc_name}__LFFullD"] = lff["p_offset_te"]
        te_preds_all[f"{enc_name}__Fix64"] = sw_preds["Fixed_70_30__k64"]

        pairs = [
            ("LF_8PC_Offset_vs_Stage2", "LF_8PC_Offset", "Stage2_Ref"),
            ("LF_8PC_CalGated_vs_Stage2", "LF_8PC_CalGated", "Stage2_Ref"),
            ("LF_FullD_Offset_vs_Stage2", "LF_FullD_Offset", "Stage2_Ref"),
            ("Concat_Fixed64_vs_k0", "Concat_Fixed70_30_k64", "Concat_Fixed70_30_k0"),
            ("Concat_Reg64_vs_k0", "Concat_Reg70_30_k64", "Concat_Reg70_30_k0"),
            ("Concat_TunedLR64_vs_k0", "Concat_TunedLR_k64", "Concat_TunedLR_k0"),
        ]
        boots = paired_boot_contrasts(y_te, df_te[pid_col].astype(str).to_numpy(), p_dict, pairs, n_boot=2000, seed=42)

        # Normotensive OOT Firth aOR (Stage 2 adj + Machine ECG adj + LVEF adj)
        mu_s, sd_s = float(np.mean(s8_tr)), max(float(np.std(s8_tr, ddof=1)), 1e-6)
        s8_oot_z = (np.concatenate([s8_ca, s8_te]) - mu_s) / sd_s
        oot_8pc_scores[enc_name] = s8_oot_z

        sub_n = df_oot.loc[normo_mask].reset_index(drop=True)
        wz_n = s8_oot_z[normo_mask]
        ys_n = sub_n[y_col].to_numpy(dtype=float)

        sub_nm = df_oot.loc[normo_mask & (df_oot["mm_matched"].to_numpy() == 1)].reset_index(drop=True)
        wz_nm = s8_oot_z[normo_mask & (df_oot["mm_matched"].to_numpy() == 1)]
        ys_nm = sub_nm[y_col].to_numpy(dtype=float)

        firth_res = {
            "OOT_Normo_Stage2Adj": run_firth_block(sub_n, ys_n, wz_n, ["stage2_logit"]),
            "OOT_Normo_Matched_Plus_AF_Paced": run_firth_block(sub_nm, ys_nm, wz_nm, ["stage2_logit", "mm_af_afl", "mm_paced"]),
            "OOT_Normo_Matched_Plus_FullMachine": run_firth_block(sub_nm, ys_nm, wz_nm, ["stage2_logit", "mm_af_afl", "mm_paced", "mm_qrs_ms", "mm_qtcf_ms", "mm_bbb_ivcd", "mm_stt_abn"]),
        }
        if "has_echo_180d" in df_oot.columns:
            em = normo_mask & (df_oot["has_echo_180d"].fillna(0).to_numpy() == 1)
            sub_ne = df_oot.loc[em].reset_index(drop=True)
            firth_res["OOT_Normo_Echo180d_Plus_LVEF"] = run_firth_block(sub_ne, sub_ne[y_col].to_numpy(dtype=float), s8_oot_z[em], ["stage2_logit", "lvef_pct"])

        enc_summaries[enc_name] = {
            "description": desc,
            "raw_dim": int(E_mat.shape[1]),
            "probe_only_test_auroc_8pc": round(float(roc_auc_score(y_te, s8_te)), 5),
            "probe_only_test_auroc_fulld": round(float(roc_auc_score(y_te, sf_te)), 5),
            "lf8_offset_bw": lf8["offset_bw"],
            "lf8_cal_gamma": lf8["stack_gamma"],
            "lff_offset_bw": lff["offset_bw"],
            "lff_cal_gamma": lff["stack_gamma"],
            "test_metrics": {k: {mk: round(mv, 5) for mk, mv in calc_metrics(y_te, v).items()} for k, v in p_dict.items()},
            "paired_bootstraps": boots,
            "normotensive_firth": firth_res,
            "elapsed_sec": round(time.time() - ts, 1),
        }
        print(
            f"    Probe8PC={enc_summaries[enc_name]['probe_only_test_auroc_8pc']:.4f} | ProbeFullD={enc_summaries[enc_name]['probe_only_test_auroc_fulld']:.4f} | "
            f"LF8={enc_summaries[enc_name]['test_metrics']['LF_8PC_Offset']['auroc']:.4f} | LFFullD={enc_summaries[enc_name]['test_metrics']['LF_FullD_Offset']['auroc']:.4f} | "
            f"Fix64={enc_summaries[enc_name]['test_metrics']['Concat_Fixed70_30_k64']['auroc']:.4f} (d={boots['Concat_Fixed64_vs_k0']['delta_auroc']['est']:+.4f}, P={boots['Concat_Fixed64_vs_k0']['delta_auroc']['p_boot']:.3f}) | "
            f"Reg64={enc_summaries[enc_name]['test_metrics']['Concat_Reg70_30_k64']['auroc']:.4f} (d={boots['Concat_Reg64_vs_k0']['delta_auroc']['est']:+.4f}) | "
            f"Normo_aOR={firth_res['OOT_Normo_Stage2Adj']['or']:.3f} (P={firth_res['OOT_Normo_Stage2Adj']['p_plrt']:.4f})",
            flush=True,
        )

    # Extra interpretable benchmark: CODE ECG-Age Gap (scalar)
    ecg_age_res = None
    if code_age_gap is not None:
        mu_g, sd_g = float(np.mean(code_age_gap[tr_m])), max(float(np.std(code_age_gap[tr_m], ddof=1)), 1e-6)
        gz_tr = (code_age_gap[tr_m] - mu_g) / sd_g
        gz_ca = (code_age_gap[ca_m] - mu_g) / sd_g
        gz_te = (code_age_gap[te_m] - mu_g) / sd_g
        lf_age = fit_offset_late_fusion(p2_tr, gz_tr, y_tr, p2_ca, gz_ca, y_ca, p2_te, gz_te)
        gz_oot = np.concatenate([gz_ca, gz_te])
        sub_n = df_oot.loc[normo_mask].reset_index(drop=True)
        ecg_age_res = {
            "probe_only_test_auroc": round(float(roc_auc_score(y_te, gz_te)), 5),
            "lf_offset_test_metrics": {k: round(v, 5) for k, v in calc_metrics(y_te, lf_age["p_offset_te"]).items()},
            "lf_cal_gamma": lf_age["stack_gamma"],
            "oot_normo_firth_stage2adj": run_firth_block(sub_n, sub_n[y_col].to_numpy(dtype=float), gz_oot[normo_mask], ["stage2_logit"]),
        }

    # Head-to-head paired bootstrap between encoders (e.g. 12-lead vs 1-lead ECGFounder)
    h2h_pairs = []
    enc_names = [e[0] for e in encoders]
    for en in enc_names[1:]:
        h2h_pairs.append((f"{en}_LF8_vs_1Lead_LF8", f"{en}__LF8", "ECGFounder_1Lead_LeadII__LF8"))
        h2h_pairs.append((f"{en}_LFFullD_vs_1Lead_LFFullD", f"{en}__LFFullD", "ECGFounder_1Lead_LeadII__LFFullD"))
    h2h_boot = paired_boot_contrasts(y_te, df_te[pid_col].astype(str).to_numpy(), te_preds_all, h2h_pairs, n_boot=2000, seed=42) if h2h_pairs else {}

    # Cross-encoder OOT 8-PC Spearman correlation matrix
    corr_mat = {}
    for a in enc_names:
        corr_mat[a] = {}
        for b in enc_names:
            r, _ = spearmanr(oot_8pc_scores[a], oot_8pc_scores[b])
            corr_mat[a][b] = round(float(r), 4)

    pd.DataFrame(all_sweep_rows).to_csv(OUT / "r2_02_multi_encoder_dim_sweep.csv", index=False)
    out_json = {
        "elapsed_sec": round(time.time() - t0, 1),
        "encoders_evaluated": enc_names,
        "encoder_summaries": enc_summaries,
        "code_ecg_age_gap_benchmark": ecg_age_res,
        "head_to_head_vs_1lead_ecgfounder": h2h_boot,
        "cross_encoder_oot_8pc_spearman_corr": corr_mat,
    }
    (OUT / "r2_02_multi_encoder_benchmark.json").write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")
    print(f"\n  [DONE] Multi-Encoder Benchmark finished in {out_json['elapsed_sec']}s!")


if __name__ == "__main__":
    main()
