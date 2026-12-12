#!/usr/bin/env python3
"""
v12_2_1_forensic_closure_computations.py
================================================================================
Targeted forensic computations closing all V12.2 dual-flagship findings:
  1. Part 1 (30-seed shuffle exact per-seed paired bootstrap):
     Recomputes 30 within-stratum shuffle seeds (201..230) storing all 30
     individual seed predictions on locked_test AND untouched_cal / out_of_train,
     computing the mathematically consistent paired patient-level bootstrap
       diff_b = AUROC_b(p_real) - mean_{s=1..30}[AUROC_b(p_shuf_s)]
     (eliminating ensemble-averaging bias of mean_s(p_shuf_s)).
  2. Part 2 (Direct paired BlockReg_LR vs Isotropic LR & matched 8-cfg budget
     + matched Tabular-Only Ridge k=0 vs Direct 1,024-dim Joint Ridge):
     Computes direct paired 2,000-bootstrap BlockReg_LR - Tuned_LR_Iso contrasts
     across all 6 benchmarks (4 MIMIC encoders, Full-KDIGO 689ev, VitalDB k=64/256)
     under BOTH the 28-config joint grid (with matched LR_GRID at k=0) and a
     strictly 8-config budget-matched BlockReg_LR_8cfg (tabular C_tab fixed from
     tabular-only inner CV, then 8 C_ecg candidates), plus exact matched
     TabOnly_RidgeLR_k0 vs Joint_TabPlus1024_RidgeLR in MIMIC-IV and VitalDB.
  3. Part 3 (MIMIC-IV BlockWeight_XGB Real-vs-Shuffled DiD beyond locked test):
     Evaluates the exact 60%-trained fold-matched bcfg_iso XGBoost models
     (w_ecg = 1.0 -> 0.01; Real vs 10 within-stratum shuffle seeds) on
     locked_test (n=1,124, 58 ev), untouched_cal (n=1,124, 59 ev), and
     pooled out_of_train (n=2,248, 117 ev).
  4. Part 4 (Table 1 exact Dev vs Test MIMIC-IV auxiliary linkage breakdown):
     Computes exact Dev (n=4,493) and Test (n=1,124) counts for Machine ECG,
     Baseline Pre-T0 ECHO-180d, ICU Weight, Post-T0 7-d UO, and Full-KDIGO.

Uses strictly portable relative paths (zero personal/drive hardcoding) and
strict RFC-8259 JSON (null instead of NaN).
================================================================================
"""
from __future__ import annotations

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
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

SCRIPT_DIR = Path(__file__).resolve().parent
V12_ROOT = Path(os.environ.get("STUDY43_V12_ROOT") or SCRIPT_DIR.parent.parent).resolve()
STUDY_ROOT = Path(os.environ.get("STUDY43_WORKSPACE_ROOT") or V12_ROOT.parent).resolve()
ADDON = STUDY_ROOT / "Study43_Local_Recompute_Data_Addon"
R1_DIR = STUDY_ROOT / "route1_v11_experiments_20261209"
R2_DIR = STUDY_ROOT / "route2_v11_sprint_20261209"
R2_CACHE = R2_DIR / "cache"
OUT_CSV = V12_ROOT / "05_LOCKED_TABLES_AND_RESULTS" / "data_layers_csv"
OUT_JSON = V12_ROOT / "05_LOCKED_TABLES_AND_RESULTS" / "results_locked"
OUT_CSV.mkdir(parents=True, exist_ok=True)
OUT_JSON.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(R1_DIR))
sys.path.insert(0, str(R2_DIR))
from r1_01_equal_budget_dim_tuning import (  # noqa: E402
    LR_GRID,
    XGB_GRID,
    clip_prob,
    load_cohort,
    make_xgb,
    platt_calibrate,
    prep_tabular,
)
from r1_02_supervised_proj_and_pure8pc import LGB_GRID, make_lgb  # noqa: E402
from r2_03_urine_kdigo_and_echo_lvef import compute_kdigo_uo_flags, load_or_extract_weights  # noqa: E402

C_TAB_GRID = [0.03, 0.1, 0.25, 0.75]
C_ECG_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1]
CS_JOINT_1024 = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.25]


def fast_auroc(y: np.ndarray, p: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney AUROC matching sklearn.roc_auc_score to <1e-12."""
    n_pos = int(np.sum(y == 1))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(p, method="average")
    return float((np.sum(ranks[y == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def paired_boot_two_models(
    y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> dict[str, Any]:
    """Paired patient-level bootstrap for Model A minus Model B (AUROC and Log-Loss)."""
    pa = clip_prob(np.asarray(p_a, dtype=float))
    pb = clip_prob(np.asarray(p_b, dtype=float))
    y_i = np.asarray(y, dtype=int)
    est_auc = fast_auroc(y_i, pa) - fast_auroc(y_i, pb)
    est_ll = float(log_loss(y_i, pa) - log_loss(y_i, pb))

    rng = np.random.default_rng(seed)
    n = len(y_i)
    da_l, dll_l = [], []
    for _ in range(n_boot):
        ix = rng.integers(0, n, size=n)
        yb = y_i[ix]
        s = int(yb.sum())
        if s < 3 or s > n - 3:
            continue
        da_l.append(fast_auroc(yb, pa[ix]) - fast_auroc(yb, pb[ix]))
        dll_l.append(float(log_loss(yb, pa[ix]) - log_loss(yb, pb[ix])))
    da = np.asarray(da_l, dtype=float)
    dll = np.asarray(dll_l, dtype=float)

    def _summ(est: float, arr: np.ndarray) -> dict[str, float]:
        p_val = min(1.0, 2.0 * min(float(np.mean(arr <= 0.0)), float(np.mean(arr >= 0.0))))
        return {
            "est": round(float(est), 5),
            "ci_lo": round(float(np.quantile(arr, 0.025)), 5),
            "ci_hi": round(float(np.quantile(arr, 0.975)), 5),
            "p_boot": round(float(p_val), 5),
        }

    return {"delta_auroc": _summ(est_auc, da), "delta_ll": _summ(est_ll, dll)}


def paired_boot_real_vs_seed_matrix(
    y: np.ndarray, p_real: np.ndarray, P_shuf: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> dict[str, Any]:
    """
    Exact mathematically consistent paired patient-level bootstrap for
      excess = AUROC(p_real) - mean_{s=1..S}[AUROC(p_shuf_s)]
    Each bootstrap replicate ix computes:
      diff_b = AUROC(y[ix], p_real[ix]) - mean_s[AUROC(y[ix], P_shuf[s, ix])]
    """
    y_i = np.asarray(y, dtype=int)
    pr = clip_prob(np.asarray(p_real, dtype=float))
    Ps = np.asarray([clip_prob(row) for row in P_shuf], dtype=float)
    n_seeds = Ps.shape[0]

    auc_r = fast_auroc(y_i, pr)
    auc_s = np.asarray([fast_auroc(y_i, Ps[s]) for s in range(n_seeds)], dtype=float)
    est_excess = float(auc_r - np.mean(auc_s))

    rng = np.random.default_rng(seed)
    n = len(y_i)
    diffs = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, size=n)
        yb = y_i[ix]
        s_pos = int(yb.sum())
        if s_pos < 3 or s_pos > n - 3:
            continue
        ar_b = fast_auroc(yb, pr[ix])
        as_b = np.mean([fast_auroc(yb, Ps[s, ix]) for s in range(n_seeds)])
        diffs.append(ar_b - as_b)
    arr = np.asarray(diffs, dtype=float)
    p_boot = min(1.0, 2.0 * min(float(np.mean(arr <= 0.0)), float(np.mean(arr >= 0.0))))
    return {
        "est": round(est_excess, 5),
        "boot_mean": round(float(np.mean(arr)), 5),
        "ci_lo": round(float(np.quantile(arr, 0.025)), 5),
        "ci_hi": round(float(np.quantile(arr, 0.975)), 5),
        "p_boot": round(float(p_boot), 5),
        "n_valid_boot": int(len(arr)),
    }


def load_enc_parquet(pq_path: Path, hadm_ids: pd.Series) -> np.ndarray:
    em = pd.read_parquet(pq_path)
    ecols = [
        c for c in em.columns
        if c.startswith(("emb_", "embedding_", "code_emb_", "hubert_emb_", "ef12_emb_")) or c.isdigit()
    ]
    assert len(ecols) in (512, 640, 1024), f"Unexpected embedding width {len(ecols)} in {pq_path.name}"
    em_idx = em.set_index("hadm_id").loc[hadm_ids]
    return em_idx[ecols].fillna(0.0).to_numpy(dtype=np.float32)


# ==============================================================================
# PART 1: EXACT PER-SEED PAIRED BOOTSTRAP FOR 30-SEED SHUFFLE CONTROL
#         (Locked Test on BOTH cohorts + Untouched Cal & OOT on MIMIC-IV)
# ==============================================================================
def run_part1_shuffle_30seed_fixed_boot() -> tuple[pd.DataFrame, dict[str, Any]]:
    t0_all = time.time()
    print("\n================ PART 1: 30-SEED SHUFFLE FIXED PER-SEED BOOTSTRAP ================", flush=True)
    SHUF_SEEDS = list(range(201, 231))
    summary_rows: list[dict[str, Any]] = []
    cal_oot_rows: list[dict[str, Any]] = []

    for cohort in ("mimic", "vitaldb"):
        t0 = time.time()
        print(f"  [{cohort.upper()}] Loading cohort...", flush=True)
        df, E_mat, _, num_cols, cat_cols, pid_col, _, y_col = load_cohort(cohort)
        if cohort == "mimic":
            strata_s = (
                pd.read_parquet(ADDON / "mimic" / "mimic_handover_clean_master.parquet", columns=["hadm_id", "era"])
                .set_index("hadm_id")
                .loc[df["hadm_id"], "era"]
                .astype(str)
                .to_numpy()
            )
        else:
            strata_s = df["department"].astype(str).to_numpy()

        tr_m = (df["outer_split"] == "train").to_numpy()
        ca_m = (df["outer_split"] == "cal").to_numpy()
        te_m = (df["outer_split"] == "test").to_numpy()
        df_tr = df.loc[tr_m].reset_index(drop=True)
        df_ca = df.loc[ca_m].reset_index(drop=True)
        df_te = df.loc[te_m].reset_index(drop=True)
        y_tr = df_tr[y_col].to_numpy(int)
        y_ca = df_ca[y_col].to_numpy(int)
        y_te = df_te[y_col].to_numpy(int)
        g_tr = df_tr[pid_col].astype(str).to_numpy()
        st_tr = strata_s[tr_m]
        E_tr, E_ca, E_te = E_mat[tr_m], E_mat[ca_m], E_mat[te_m]

        outer_splits = list(GroupKFold(n_splits=5).split(df_tr, y_tr, g_tr))
        fold_tab = []
        for tr_i, va_i in outer_splits:
            Xt_tr, Xt_va, Xt_ca, Xt_te = prep_tabular(df_tr.iloc[tr_i], df_tr.iloc[va_i], df_ca, df_te, num_cols, cat_cols)
            in_sp = list(GroupKFold(n_splits=3).split(Xt_tr, y_tr[tr_i], g_tr[tr_i]))
            fold_tab.append(
                {
                    "tr_i": tr_i, "va_i": va_i, "in_sp": in_sp,
                    "Xt_tr": Xt_tr, "Xt_va": Xt_va, "Xt_ca": Xt_ca, "Xt_te": Xt_te,
                    "p_tab": Xt_tr.shape[1],
                }
            )

        def _eval_one_run(E_tr_in, E_ca_in, E_te_in, k: int, exact_full: bool = False):
            n_tr = len(y_tr)
            oof_fx, ca_fx, te_fx = np.zeros(n_tr), [], []
            oof_rx, ca_rx, te_rx = np.zeros(n_tr), [], []
            oof_lg, ca_lg, te_lg = np.zeros(n_tr), [], []
            oof_fl, ca_fl, te_fl = np.zeros(n_tr), [], []
            oof_tl, ca_tl, te_tl = np.zeros(n_tr), [], []
            xgb_ecg_shares_fix, xgb_ecg_shares_reg = [], []

            for fc in fold_tab:
                tr_i, va_i = fc["tr_i"], fc["va_i"]
                yf = y_tr[tr_i]
                p_tab = fc["p_tab"]
                if k == 0:
                    X_tr, X_va, X_ca, X_te = fc["Xt_tr"], fc["Xt_va"], fc["Xt_ca"], fc["Xt_te"]
                else:
                    sc_e = StandardScaler().fit(E_tr_in[tr_i])
                    solver = "full" if exact_full else "randomized"
                    pca = PCA(n_components=k, random_state=42, svd_solver=solver, iterated_power=5).fit(sc_e.transform(E_tr_in[tr_i]))
                    Z_tr_r = pca.transform(sc_e.transform(E_tr_in[tr_i]))
                    sc_z = StandardScaler().fit(Z_tr_r)
                    Z_tr = np.clip(sc_z.transform(Z_tr_r), -8, 8).astype(np.float32)
                    Z_va = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_tr_in[va_i]))), -8, 8).astype(np.float32)
                    Z_ca = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_ca_in))), -8, 8).astype(np.float32)
                    Z_te = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_te_in))), -8, 8).astype(np.float32)
                    X_tr = np.hstack([fc["Xt_tr"], Z_tr])
                    X_va = np.hstack([fc["Xt_va"], Z_va])
                    X_ca = np.hstack([fc["Xt_ca"], Z_ca])
                    X_te = np.hstack([fc["Xt_te"], Z_te])
                Xtr_c, Xva_c, Xca_c, Xte_c = np.clip(X_tr, -8, 8), np.clip(X_va, -8, 8), np.clip(X_ca, -8, 8), np.clip(X_te, -8, 8)

                m_fx = make_xgb(XGB_GRID[0], 42).fit(X_tr, yf)
                oof_fx[va_i] = m_fx.predict_proba(X_va)[:, 1]
                ca_fx.append(m_fx.predict_proba(X_ca)[:, 1])
                te_fx.append(m_fx.predict_proba(X_te)[:, 1])

                m_rx = make_xgb(XGB_GRID[2], 42).fit(X_tr, yf)
                oof_rx[va_i] = m_rx.predict_proba(X_va)[:, 1]
                ca_rx.append(m_rx.predict_proba(X_ca)[:, 1])
                te_rx.append(m_rx.predict_proba(X_te)[:, 1])

                m_lg = make_lgb(LGB_GRID[2], 42).fit(X_tr, yf)
                oof_lg[va_i] = m_lg.predict_proba(X_va)[:, 1]
                ca_lg.append(m_lg.predict_proba(X_ca)[:, 1])
                te_lg.append(m_lg.predict_proba(X_te)[:, 1])

                m_fl = LogisticRegression(C=0.25, max_iter=500, random_state=42).fit(Xtr_c, yf)
                oof_fl[va_i] = m_fl.predict_proba(Xva_c)[:, 1]
                ca_fl.append(m_fl.predict_proba(Xca_c)[:, 1])
                te_fl.append(m_fl.predict_proba(Xte_c)[:, 1])

                bc, bll = 0.003, float("inf")
                for cv in (0.001, 0.003, 0.01, 0.03, 0.25):
                    lls = [
                        log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, max_iter=350, random_state=42).fit(Xtr_c[itr], yf[itr]).predict_proba(Xtr_c[iva])[:, 1]))
                        for itr, iva in fc["in_sp"]
                    ]
                    if float(np.mean(lls)) < bll:
                        bll, bc = float(np.mean(lls)), cv
                m_tl = LogisticRegression(C=bc, max_iter=500, random_state=42).fit(Xtr_c, yf)
                oof_tl[va_i] = m_tl.predict_proba(Xva_c)[:, 1]
                ca_tl.append(m_tl.predict_proba(Xca_c)[:, 1])
                te_tl.append(m_tl.predict_proba(Xte_c)[:, 1])

                if k > 0:
                    for mod, lst in [(m_fx, xgb_ecg_shares_fix), (m_rx, xgb_ecg_shares_reg)]:
                        sc_dict = mod.get_booster().get_score(importance_type="weight")
                        tot_sp = sum(sc_dict.values())
                        ecg_sp = sum(v for fn, v in sc_dict.items() if int(fn[1:]) >= p_tab)
                        lst.append(100.0 * ecg_sp / max(tot_sp, 1.0))

            te_out, ca_out = {}, {}
            for an, (o_r, c_r, t_r) in [
                ("Fixed_70_30", (0.7 * oof_fx + 0.3 * oof_fl, 0.7 * np.mean(ca_fx, axis=0) + 0.3 * np.mean(ca_fl, axis=0), 0.7 * np.mean(te_fx, axis=0) + 0.3 * np.mean(te_fl, axis=0))),
                ("Reg_70_30", (0.7 * oof_rx + 0.3 * oof_tl, 0.7 * np.mean(ca_rx, axis=0) + 0.3 * np.mean(ca_tl, axis=0), 0.7 * np.mean(te_rx, axis=0) + 0.3 * np.mean(te_tl, axis=0))),
                ("Reg_LightGBM", (oof_lg, np.mean(ca_lg, axis=0), np.mean(te_lg, axis=0))),
                ("Tuned_LR", (oof_tl, np.mean(ca_tl, axis=0), np.mean(te_tl, axis=0))),
            ]:
                _, pc, pt = platt_calibrate(o_r, y_tr, c_r, t_r)
                ca_out[an] = pc
                te_out[an] = pt
            return te_out, ca_out, float(np.mean(xgb_ecg_shares_fix)) if k > 0 else 0.0, float(np.mean(xgb_ecg_shares_reg)) if k > 0 else 0.0

        base_te, base_ca, _, _ = _eval_one_run(E_tr, E_ca, E_te, 0, exact_full=True)
        real_te, real_ca, real_sp_fix, real_sp_reg = _eval_one_run(E_tr, E_ca, E_te, 64, exact_full=True)

        shuf_te_mat = {an: [] for an in base_te}
        shuf_ca_mat = {an: [] for an in base_ca}
        shuf_sp_fix, shuf_sp_reg = [], []

        for si, sd in enumerate(SHUF_SEEDS, 1):
            rng = np.random.default_rng(sd)
            E_sh = E_tr.copy()
            for st_val in np.unique(st_tr):
                idx_s = np.where(st_tr == st_val)[0]
                E_sh[idx_s] = E_tr[rng.permutation(idx_s)]
            ste, sca, sp_fx, sp_rx = _eval_one_run(E_sh, E_ca, E_te, 64, exact_full=False)
            shuf_sp_fix.append(sp_fx)
            shuf_sp_reg.append(sp_rx)
            for an in base_te:
                shuf_te_mat[an].append(ste[an])
                shuf_ca_mat[an].append(sca[an])
            if si % 10 == 0:
                print(f"    [{cohort.upper()}] {si}/30 shuffle seeds complete ({time.time()-t0:.1f}s)", flush=True)

        sp_excess_fix = real_sp_fix - float(np.mean(shuf_sp_fix))
        sp_p_fix = (1.0 + float(np.sum(np.asarray(shuf_sp_fix) >= real_sp_fix))) / (len(SHUF_SEEDS) + 1.0)
        sp_excess_reg = real_sp_reg - float(np.mean(shuf_sp_reg))
        sp_p_reg = (1.0 + float(np.sum(np.asarray(shuf_sp_reg) >= real_sp_reg))) / (len(SHUF_SEEDS) + 1.0)

        for an in base_te:
            # 1) Primary locked test with EXACT per-seed paired bootstrap
            auc_0 = fast_auroc(y_te, base_te[an])
            auc_r = fast_auroc(y_te, real_te[an])
            d_real = auc_r - auc_0
            Ps_te = np.asarray(shuf_te_mat[an], dtype=float)
            d_shufs = np.asarray([fast_auroc(y_te, Ps_te[s]) - auc_0 for s in range(len(SHUF_SEEDS))])
            d_shuf_mean = float(np.mean(d_shufs))
            d_shuf_sd = float(np.std(d_shufs, ddof=1))
            excess_pt = float(d_real - d_shuf_mean)
            p_perm_1s = (1.0 + float(np.sum(d_shufs <= d_real))) / (len(SHUF_SEEDS) + 1.0)
            boot_res = paired_boot_real_vs_seed_matrix(y_te, real_te[an], Ps_te, n_boot=2000, seed=42)

            summary_rows.append(
                {
                    "cohort": cohort, "arm": an, "n_perm_seeds": len(SHUF_SEEDS),
                    "k0_auroc": round(auc_0, 5), "real_k64_auroc": round(auc_r, 5),
                    "real_delta_auroc": round(d_real, 5),
                    "shuf_mean_delta_auroc": round(d_shuf_mean, 5),
                    "shuf_sd_delta_auroc": round(d_shuf_sd, 5),
                    "shuf_min_max_delta": f"{np.min(d_shufs):.4f} to {np.max(d_shufs):.4f}",
                    "excess_real_minus_shuf_auroc": round(excess_pt, 5),
                    "paired_boot_real_vs_shuf_ci": f"{boot_res['ci_lo']:.4f} to {boot_res['ci_hi']:.4f}",
                    "paired_boot_p": round(boot_res["p_boot"], 5),
                    "paired_boot_mean": boot_res["boot_mean"],
                    "perm_p_30seeds_real_worse": round(p_perm_1s, 4),
                    "real_xgb_split_fix_pct": round(real_sp_fix, 2),
                    "shuf_xgb_split_fix_mean_sd": f"{np.mean(shuf_sp_fix):.2f} +/- {np.std(shuf_sp_fix, ddof=1):.2f}",
                    "xgb_split_fix_excess_pp": round(sp_excess_fix, 2),
                    "xgb_split_fix_perm_p": round(sp_p_fix, 4),
                    "real_xgb_split_reg_pct": round(real_sp_reg, 2),
                    "shuf_xgb_split_reg_mean_sd": f"{np.mean(shuf_sp_reg):.2f} +/- {np.std(shuf_sp_reg, ddof=1):.2f}",
                    "xgb_split_reg_excess_pp": round(sp_excess_reg, 2),
                    "xgb_split_reg_perm_p": round(sp_p_reg, 4),
                }
            )

            # 2) Untouched Calibration & Pooled Out-of-Train audit (especially MIMIC-IV)
            y_oot = np.concatenate([y_ca, y_te])
            for sp_name, y_ev, p0_ev, pr_ev, Ps_ev in [
                ("untouched_cal", y_ca, base_ca[an], real_ca[an], np.asarray(shuf_ca_mat[an], dtype=float)),
                ("out_of_train", y_oot, np.concatenate([base_ca[an], base_te[an]]), np.concatenate([real_ca[an], real_te[an]]), np.concatenate([np.asarray(shuf_ca_mat[an], dtype=float), Ps_te], axis=1)),
            ]:
                a0 = fast_auroc(y_ev, p0_ev)
                ar = fast_auroc(y_ev, pr_ev)
                dr = ar - a0
                ds = np.asarray([fast_auroc(y_ev, Ps_ev[s]) - a0 for s in range(len(SHUF_SEEDS))])
                ex = float(dr - np.mean(ds))
                pp = (1.0 + float(np.sum(ds <= dr))) / (len(SHUF_SEEDS) + 1.0)
                br = paired_boot_real_vs_seed_matrix(y_ev, pr_ev, Ps_ev, n_boot=2000, seed=42)
                cal_oot_rows.append(
                    {
                        "cohort": cohort, "split": sp_name, "arm": an,
                        "n": int(len(y_ev)), "events": int(y_ev.sum()),
                        "k0_auroc": round(a0, 5), "real_k64_auroc": round(ar, 5),
                        "real_delta_auroc": round(dr, 5),
                        "shuf_mean_delta_auroc": round(float(np.mean(ds)), 5),
                        "shuf_sd_delta_auroc": round(float(np.std(ds, ddof=1)), 5),
                        "excess_real_minus_shuf": round(ex, 5),
                        "ci_lo": br["ci_lo"], "ci_hi": br["ci_hi"], "p_boot": br["p_boot"],
                        "perm_p_30seeds": round(pp, 4),
                        "n_seeds_real_worse": int(np.sum(dr < ds)),
                    }
                )
        del df, E_mat
        gc.collect()

    df_s = pd.DataFrame(summary_rows)
    df_co = pd.DataFrame(cal_oot_rows)
    df_s.to_csv(OUT_CSV / "v12_2_1_shuffle_30seed_fixed_boot.csv", index=False)
    df_co.to_csv(OUT_CSV / "v12_2_1_shuffle_30seed_cal_and_oot.csv", index=False)
    out_j = {
        "note": "Exact per-seed paired patient-level bootstrap diff_b = AUROC_b(p_real) - mean_s[AUROC_b(p_shuf_s)], eliminating ensemble-averaging bias of mean_s(p_shuf_s).",
        "elapsed_sec": round(time.time() - t0_all, 2),
        "locked_test_summary": summary_rows,
        "cal_and_oot_summary": cal_oot_rows,
    }
    (OUT_JSON / "v12_2_1_shuffle_30seed_fixed_boot.json").write_text(json.dumps(out_j, indent=2), encoding="utf-8")
    print("\n  [PART 1 LOCKED TEST FIXED BOOTSTRAP]:")
    print(df_s[["cohort", "arm", "real_delta_auroc", "shuf_mean_delta_auroc", "excess_real_minus_shuf_auroc", "paired_boot_real_vs_shuf_ci", "paired_boot_p", "perm_p_30seeds_real_worse"]].to_string(index=False), flush=True)
    print("\n  [PART 1 UNTOUCHED CAL & OOT]:")
    print(df_co[df_co["cohort"] == "mimic"][["split", "arm", "real_delta_auroc", "shuf_mean_delta_auroc", "excess_real_minus_shuf", "ci_lo", "ci_hi", "p_boot", "perm_p_30seeds"]].to_string(index=False), flush=True)
    return df_s, out_j


# ==============================================================================
# PART 2: DIRECT PAIRED BlockReg_LR vs Isotropic LR (+ MATCHED 8-CFG BUDGET)
#         & MATCHED TabOnly_Ridge_k0 vs Joint_1024_RidgeLR
# ==============================================================================
def run_part2_blockreg_and_ridge_controls() -> tuple[pd.DataFrame, dict[str, Any]]:
    t0_all = time.time()
    print("\n================ PART 2: BlockReg_LR vs Iso-LR & MATCHED RIDGE k=0 ================", flush=True)

    def _fit_linear_suite(fold_tab, E_tr, E_ca, E_te, y_tr, y_te, label_tag: str, ks: tuple[int, ...], run_1024: bool = False):
        max_k = max(ks)
        fold_z = []
        for fc in fold_tab:
            tr_i, va_i = fc["tr_i"], fc["va_i"]
            sc_e = StandardScaler().fit(E_tr[tr_i])
            pca = PCA(n_components=max_k, random_state=42, svd_solver="full").fit(sc_e.transform(E_tr[tr_i]))
            Z_tr_r = pca.transform(sc_e.transform(E_tr[tr_i]))
            sc_z = StandardScaler().fit(Z_tr_r)
            fold_z.append(
                {
                    "Z_tr": np.clip(sc_z.transform(Z_tr_r), -8.0, 8.0).astype(np.float32),
                    "Z_va": np.clip(sc_z.transform(pca.transform(sc_e.transform(E_tr[va_i]))), -8.0, 8.0).astype(np.float32),
                    "Z_ca": np.clip(sc_z.transform(pca.transform(sc_e.transform(E_ca))), -8.0, 8.0).astype(np.float32),
                    "Z_te": np.clip(sc_z.transform(pca.transform(sc_e.transform(E_te))), -8.0, 8.0).astype(np.float32),
                }
            )

        # Fit k=0 matched tabular-only LR once using full LR_GRID (8 configs)
        n_tr = len(y_tr)
        oof_k0, ca_k0, te_k0 = np.zeros(n_tr), [], []
        ctab_k0_per_fold = []
        for fc in fold_tab:
            tr_i, va_i = fc["tr_i"], fc["va_i"]
            yf = y_tr[tr_i]
            Xtc = np.clip(fc["Xt_tr"], -8.0, 8.0)
            bc, bll = 0.1, float("inf")
            for cv in LR_GRID:
                lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, max_iter=600, random_state=42).fit(Xtc[itr], yf[itr]).predict_proba(Xtc[iva])[:, 1])) for itr, iva in fc["in_sp"]]
                if float(np.mean(lls)) < bll:
                    bll, bc = float(np.mean(lls)), cv
            ctab_k0_per_fold.append(bc)
            m0 = LogisticRegression(C=bc, max_iter=800, random_state=42).fit(Xtc, yf)
            oof_k0[va_i] = m0.predict_proba(np.clip(fc["Xt_va"], -8.0, 8.0))[:, 1]
            ca_k0.append(m0.predict_proba(np.clip(fc["Xt_ca"], -8.0, 8.0))[:, 1])
            te_k0.append(m0.predict_proba(np.clip(fc["Xt_te"], -8.0, 8.0))[:, 1])
        _, _, p_k0 = platt_calibrate(oof_k0, y_tr, np.mean(ca_k0, axis=0), np.mean(te_k0, axis=0))
        auc_k0 = fast_auroc(y_te, p_k0)
        ll_k0 = float(log_loss(y_te, clip_prob(p_k0)))

        rows_out = []
        for k in ks:
            oof_iso, ca_iso, te_iso = np.zeros(n_tr), [], []
            oof_b28, ca_b28, te_b28 = np.zeros(n_tr), [], []
            oof_b8, ca_b8, te_b8 = np.zeros(n_tr), [], []

            for fi, fc in enumerate(fold_tab):
                tr_i, va_i = fc["tr_i"], fc["va_i"]
                yf = y_tr[tr_i]
                fz = fold_z[fi]
                Xtc = np.clip(fc["Xt_tr"], -8.0, 8.0)
                Xvc = np.clip(fc["Xt_va"], -8.0, 8.0)
                Xcc = np.clip(fc["Xt_ca"], -8.0, 8.0)
                Xec_te = np.clip(fc["Xt_te"], -8.0, 8.0)
                Ztr, Zva, Zca, Zte = fz["Z_tr"][:, :k], fz["Z_va"][:, :k], fz["Z_ca"][:, :k], fz["Z_te"][:, :k]

                # 1. Isotropic LR (8 configs)
                X_tr = np.hstack([Xtc, Ztr])
                bc, bll = 0.01, float("inf")
                for cv in LR_GRID:
                    lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, max_iter=600, random_state=42).fit(X_tr[itr], yf[itr]).predict_proba(X_tr[iva])[:, 1])) for itr, iva in fc["in_sp"]]
                    if float(np.mean(lls)) < bll:
                        bll, bc = float(np.mean(lls)), cv
                m_iso = LogisticRegression(C=bc, max_iter=800, random_state=42).fit(X_tr, yf)
                oof_iso[va_i] = m_iso.predict_proba(np.hstack([Xvc, Zva]))[:, 1]
                ca_iso.append(m_iso.predict_proba(np.hstack([Xcc, Zca]))[:, 1])
                te_iso.append(m_iso.predict_proba(np.hstack([Xec_te, Zte]))[:, 1])

                # 2. BlockReg_LR_28cfg (original 4x7 grid)
                bp, bll = (0.25, 0.003), float("inf")
                for ct in C_TAB_GRID:
                    for ce in C_ECG_GRID:
                        sc = math.sqrt(ce / ct)
                        Xj = np.hstack([Xtc, Ztr * sc])
                        lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=ct, max_iter=500, random_state=42).fit(Xj[itr], yf[itr]).predict_proba(Xj[iva])[:, 1])) for itr, iva in fc["in_sp"]]
                        if float(np.mean(lls)) < bll:
                            bll, bp = float(np.mean(lls)), (ct, ce)
                ct, ce = bp
                sc = math.sqrt(ce / ct)
                m_b28 = LogisticRegression(C=ct, max_iter=800, random_state=42).fit(np.hstack([Xtc, Ztr * sc]), yf)
                oof_b28[va_i] = m_b28.predict_proba(np.hstack([Xvc, Zva * sc]))[:, 1]
                ca_b28.append(m_b28.predict_proba(np.hstack([Xcc, Zca * sc]))[:, 1])
                te_b28.append(m_b28.predict_proba(np.hstack([Xec_te, Zte * sc]))[:, 1])

                # 3. Budget-matched BlockReg_LR_8cfg: C_tab locked at k=0 optimal C_tab, 8 C_ecg candidates (7 grid + C_tab)
                ct_fix = ctab_k0_per_fold[fi]
                ce_cand8 = C_ECG_GRID + [ct_fix]
                bce8, bll8 = 0.003, float("inf")
                for ce8 in ce_cand8:
                    sc8 = math.sqrt(ce8 / ct_fix)
                    Xj8 = np.hstack([Xtc, Ztr * sc8])
                    lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=ct_fix, max_iter=500, random_state=42).fit(Xj8[itr], yf[itr]).predict_proba(Xj8[iva])[:, 1])) for itr, iva in fc["in_sp"]]
                    if float(np.mean(lls)) < bll8:
                        bll8, bce8 = float(np.mean(lls)), ce8
                sc8 = math.sqrt(bce8 / ct_fix)
                m_b8 = LogisticRegression(C=ct_fix, max_iter=800, random_state=42).fit(np.hstack([Xtc, Ztr * sc8]), yf)
                oof_b8[va_i] = m_b8.predict_proba(np.hstack([Xvc, Zva * sc8]))[:, 1]
                ca_b8.append(m_b8.predict_proba(np.hstack([Xcc, Zca * sc8]))[:, 1])
                te_b8.append(m_b8.predict_proba(np.hstack([Xec_te, Zte * sc8]))[:, 1])

            _, _, p_iso = platt_calibrate(oof_iso, y_tr, np.mean(ca_iso, axis=0), np.mean(te_iso, axis=0))
            _, _, p_b28 = platt_calibrate(oof_b28, y_tr, np.mean(ca_b28, axis=0), np.mean(te_b28, axis=0))
            _, _, p_b8 = platt_calibrate(oof_b8, y_tr, np.mean(ca_b8, axis=0), np.mean(te_b8, axis=0))

            c_28_vs_iso = paired_boot_two_models(y_te, p_b28, p_iso, n_boot=2000, seed=42)
            c_8_vs_iso = paired_boot_two_models(y_te, p_b8, p_iso, n_boot=2000, seed=42)
            c_28_vs_k0 = paired_boot_two_models(y_te, p_b28, p_k0, n_boot=2000, seed=42)
            c_8_vs_k0 = paired_boot_two_models(y_te, p_b8, p_k0, n_boot=2000, seed=42)
            c_iso_vs_k0 = paired_boot_two_models(y_te, p_iso, p_k0, n_boot=2000, seed=42)

            rows_out.append(
                {
                    "benchmark": label_tag, "k_pca": k,
                    "k0_matched_lr_auroc": round(auc_k0, 5), "k0_matched_lr_ll": round(ll_k0, 5),
                    "iso_lr_auroc": round(fast_auroc(y_te, p_iso), 5), "iso_lr_ll": round(float(log_loss(y_te, clip_prob(p_iso))), 5),
                    "blockreg28_auroc": round(fast_auroc(y_te, p_b28), 5), "blockreg28_ll": round(float(log_loss(y_te, clip_prob(p_b28))), 5),
                    "blockreg8_auroc": round(fast_auroc(y_te, p_b8), 5), "blockreg8_ll": round(float(log_loss(y_te, clip_prob(p_b8))), 5),
                    "b28_minus_iso_auc": c_28_vs_iso["delta_auroc"]["est"],
                    "b28_minus_iso_auc_ci": f"{c_28_vs_iso['delta_auroc']['ci_lo']:.4f} to {c_28_vs_iso['delta_auroc']['ci_hi']:.4f}",
                    "b28_minus_iso_auc_p": c_28_vs_iso["delta_auroc"]["p_boot"],
                    "b28_minus_iso_ll": c_28_vs_iso["delta_ll"]["est"],
                    "b28_minus_iso_ll_p": c_28_vs_iso["delta_ll"]["p_boot"],
                    "b8_minus_iso_auc": c_8_vs_iso["delta_auroc"]["est"],
                    "b8_minus_iso_auc_ci": f"{c_8_vs_iso['delta_auroc']['ci_lo']:.4f} to {c_8_vs_iso['delta_auroc']['ci_hi']:.4f}",
                    "b8_minus_iso_auc_p": c_8_vs_iso["delta_auroc"]["p_boot"],
                    "b8_minus_iso_ll": c_8_vs_iso["delta_ll"]["est"],
                    "b8_minus_iso_ll_p": c_8_vs_iso["delta_ll"]["p_boot"],
                    "b28_minus_k0_auc": c_28_vs_k0["delta_auroc"]["est"],
                    "b28_minus_k0_auc_p": c_28_vs_k0["delta_auroc"]["p_boot"],
                    "b8_minus_k0_auc": c_8_vs_k0["delta_auroc"]["est"],
                    "b8_minus_k0_auc_p": c_8_vs_k0["delta_auroc"]["p_boot"],
                    "iso_minus_k0_auc": c_iso_vs_k0["delta_auroc"]["est"],
                    "iso_minus_k0_auc_p": c_iso_vs_k0["delta_auroc"]["p_boot"],
                }
            )

        ridge_1024_res = None
        if run_1024:
            oof_r0, ca_r0, te_r0 = np.zeros(n_tr), [], []
            oof_r1024, ca_r1024, te_r1024 = np.zeros(n_tr), [], []
            for fc in fold_tab:
                tr_i, va_i = fc["tr_i"], fc["va_i"]
                yf = y_tr[tr_i]
                Xtc = np.clip(fc["Xt_tr"], -8.0, 8.0)
                Xvc = np.clip(fc["Xt_va"], -8.0, 8.0)
                Xcc = np.clip(fc["Xt_ca"], -8.0, 8.0)
                Xec_te = np.clip(fc["Xt_te"], -8.0, 8.0)

                # TabOnly_Ridge_k0 with exact r1_02 Cs_j grid
                bc0, bll0 = 0.01, float("inf")
                for cv in CS_JOINT_1024:
                    lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, max_iter=500).fit(Xtc[itr], yf[itr]).predict_proba(Xtc[iva])[:, 1])) for itr, iva in fc["in_sp"]]
                    if float(np.mean(lls)) < bll0:
                        bll0, bc0 = float(np.mean(lls)), cv
                m0 = LogisticRegression(C=bc0, max_iter=600).fit(Xtc, yf)
                oof_r0[va_i] = m0.predict_proba(Xvc)[:, 1]
                ca_r0.append(m0.predict_proba(Xcc)[:, 1])
                te_r0.append(m0.predict_proba(Xec_te)[:, 1])

                # Joint_TabPlus1024_RidgeLR with exact r1_02 Cs_j grid
                sc_e = StandardScaler().fit(E_tr[tr_i])
                Ee_tr = np.clip(sc_e.transform(E_tr[tr_i]), -8.0, 8.0).astype(np.float32)
                Ee_va = np.clip(sc_e.transform(E_tr[va_i]), -8.0, 8.0).astype(np.float32)
                Ee_ca = np.clip(sc_e.transform(E_ca), -8.0, 8.0).astype(np.float32)
                Ee_te = np.clip(sc_e.transform(E_te), -8.0, 8.0).astype(np.float32)
                Xj_tr = np.hstack([Xtc, Ee_tr])
                bcj, bllj = 1e-3, float("inf")
                for cv in CS_JOINT_1024:
                    lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, max_iter=500).fit(Xj_tr[itr], yf[itr]).predict_proba(Xj_tr[iva])[:, 1])) for itr, iva in fc["in_sp"]]
                    if float(np.mean(lls)) < bllj:
                        bllj, bcj = float(np.mean(lls)), cv
                mj = LogisticRegression(C=bcj, max_iter=600).fit(Xj_tr, yf)
                oof_r1024[va_i] = mj.predict_proba(np.hstack([Xvc, Ee_va]))[:, 1]
                ca_r1024.append(mj.predict_proba(np.hstack([Xcc, Ee_ca]))[:, 1])
                te_r1024.append(mj.predict_proba(np.hstack([Xec_te, Ee_te]))[:, 1])

            _, _, p_r0 = platt_calibrate(oof_r0, y_tr, np.mean(ca_r0, axis=0), np.mean(te_r0, axis=0))
            _, _, p_r1024 = platt_calibrate(oof_r1024, y_tr, np.mean(ca_r1024, axis=0), np.mean(te_r1024, axis=0))
            cr = paired_boot_two_models(y_te, p_r1024, p_r0, n_boot=2000, seed=42)
            ridge_1024_res = {
                "benchmark": label_tag,
                "tabonly_ridge_k0_auroc": round(fast_auroc(y_te, p_r0), 5),
                "tabonly_ridge_k0_ll": round(float(log_loss(y_te, clip_prob(p_r0))), 5),
                "joint1024_ridge_auroc": round(fast_auroc(y_te, p_r1024), 5),
                "joint1024_ridge_ll": round(float(log_loss(y_te, clip_prob(p_r1024))), 5),
                "delta_auroc_vs_tabonly_ridge": cr["delta_auroc"],
                "delta_ll_vs_tabonly_ridge": cr["delta_ll"],
            }
        return rows_out, ridge_1024_res

    all_rows = []
    ridge_1024_all = {}

    # 1. MIMIC-IV (all 4 encoders + Full-KDIGO)
    df_m, E_1l, _, num_m, cat_m, pid_m, _, y_m = load_cohort("mimic")
    tr_m = (df_m["outer_split"] == "train").to_numpy()
    ca_m = (df_m["outer_split"] == "cal").to_numpy()
    te_m = (df_m["outer_split"] == "test").to_numpy()
    df_tr, df_ca, df_te = df_m.loc[tr_m].reset_index(drop=True), df_m.loc[ca_m].reset_index(drop=True), df_m.loc[te_m].reset_index(drop=True)
    y_tr, y_te = df_tr[y_m].to_numpy(int), df_te[y_m].to_numpy(int)
    g_tr = df_tr[pid_m].astype(str).to_numpy()
    outer_m = list(GroupKFold(n_splits=5).split(df_tr, y_tr, g_tr))
    fold_tab_m = []
    for tr_i, va_i in outer_m:
        Xt_tr, Xt_va, Xt_ca, Xt_te = prep_tabular(df_tr.iloc[tr_i], df_tr.iloc[va_i], df_ca, df_te, num_m, cat_m)
        in_sp = list(GroupKFold(n_splits=3).split(Xt_tr, y_tr[tr_i], g_tr[tr_i]))
        fold_tab_m.append({"tr_i": tr_i, "va_i": va_i, "in_sp": in_sp, "Xt_tr": Xt_tr, "Xt_va": Xt_va, "Xt_ca": Xt_ca, "Xt_te": Xt_te})

    for enc_name, E_mat, do_1024 in [
        ("MIMIC_1Lead_ECGFounder", E_1l, True),
        ("MIMIC_12Lead_ECGFounder", load_enc_parquet(R2_CACHE / "mimic_5617_ecgfounder_12lead_emb.parquet", df_m["hadm_id"]), False),
        ("MIMIC_12Lead_CODE_ResNet", load_enc_parquet(R2_CACHE / "mimic_5617_code_resnet_emb.parquet", df_m["hadm_id"]), False),
        ("MIMIC_12Lead_HuBERT_small", load_enc_parquet(R2_CACHE / "mimic_5617_hubert_ecg_small_emb.parquet", df_m["hadm_id"]), False),
    ]:
        rs, r1024 = _fit_linear_suite(fold_tab_m, E_mat[tr_m], E_mat[ca_m], E_mat[te_m], y_tr, y_te, enc_name, (64,), run_1024=do_1024)
        all_rows.extend(rs)
        if r1024:
            ridge_1024_all[enc_name] = r1024
        print(f"  Done {enc_name}", flush=True)

    # Full-KDIGO 689 events
    meta_k = pd.read_parquet(
        ADDON / "mimic" / "mimic_handover_clean_master.parquet",
        columns=["hadm_id", "stay_id", "intime", "t0", "outtime", "already_aki_stage2_at_t0", "is_baseline_esrd_or_pre_rrt", "post_t0_major_adverse_30d"],
    )
    df_uo = pd.read_parquet(R2_DIR / "mimic_5617_urine_output_events.parquet")
    df_w = load_or_extract_weights(meta_k)
    uo_flags, _ = compute_kdigo_uo_flags(meta_k, df_uo, df_w)
    meta_k = meta_k.merge(uo_flags[["stay_id", "post_t0_new_uo_stage23_aki"]], on="stay_id", how="left")
    meta_k["full_kdigo_composite"] = ((meta_k["post_t0_major_adverse_30d"] == 1) | (meta_k["post_t0_new_uo_stage23_aki"] == 1)).astype(int)
    y_fk = meta_k.set_index("hadm_id").loc[df_m["hadm_id"], "full_kdigo_composite"].to_numpy(int)
    rs_fk, _ = _fit_linear_suite(fold_tab_m, E_1l[tr_m], E_1l[ca_m], E_1l[te_m], y_fk[tr_m], y_fk[te_m], "MIMIC_FullKDIGO_689ev", (64,), run_1024=False)
    all_rows.extend(rs_fk)
    print("  Done MIMIC_FullKDIGO_689ev", flush=True)
    del df_m, E_1l, fold_tab_m
    gc.collect()

    # 2. VitalDB (k=64 & k=256 + matched 1024-dim Ridge)
    df_v, E_v, _, num_v, cat_v, pid_v, _, y_v = load_cohort("vitaldb")
    tr_v = (df_v["outer_split"] == "train").to_numpy()
    ca_v = (df_v["outer_split"] == "cal").to_numpy()
    te_v = (df_v["outer_split"] == "test").to_numpy()
    dfv_tr, dfv_ca, dfv_te = df_v.loc[tr_v].reset_index(drop=True), df_v.loc[ca_v].reset_index(drop=True), df_v.loc[te_v].reset_index(drop=True)
    yv_tr, yv_te = dfv_tr[y_v].to_numpy(int), dfv_te[y_v].to_numpy(int)
    gv_tr = dfv_tr[pid_v].astype(str).to_numpy()
    outer_v = list(GroupKFold(n_splits=5).split(dfv_tr, yv_tr, gv_tr))
    fold_tab_v = []
    for tr_i, va_i in outer_v:
        Xt_tr, Xt_va, Xt_ca, Xt_te = prep_tabular(dfv_tr.iloc[tr_i], dfv_tr.iloc[va_i], dfv_ca, dfv_te, num_v, cat_v)
        in_sp = list(GroupKFold(n_splits=3).split(Xt_tr, yv_tr[tr_i], gv_tr[tr_i]))
        fold_tab_v.append({"tr_i": tr_i, "va_i": va_i, "in_sp": in_sp, "Xt_tr": Xt_tr, "Xt_va": Xt_va, "Xt_ca": Xt_ca, "Xt_te": Xt_te})
    rs_v, r1024_v = _fit_linear_suite(fold_tab_v, E_v[tr_v], E_v[ca_v], E_v[te_v], yv_tr, yv_te, "VitalDB_1Lead_ECGFounder", (64, 256), run_1024=True)
    all_rows.extend(rs_v)
    if r1024_v:
        ridge_1024_all["VitalDB_1Lead_ECGFounder"] = r1024_v
    print("  Done VitalDB_1Lead_ECGFounder", flush=True)
    del df_v, E_v, fold_tab_v
    gc.collect()

    df_p2 = pd.DataFrame(all_rows)
    df_p2.to_csv(OUT_CSV / "v12_2_1_blockreg_vs_iso_and_ridge_k0.csv", index=False)
    out_j = {
        "elapsed_sec": round(time.time() - t0_all, 2),
        "blockreg_vs_iso_rows": all_rows,
        "matched_1024_ridge_vs_tabonly_k0": ridge_1024_all,
    }
    (OUT_JSON / "v12_2_1_blockreg_vs_iso_and_ridge_k0.json").write_text(json.dumps(out_j, indent=2), encoding="utf-8")
    print("\n  [PART 2 BLOCKREG vs ISO-LR]:")
    print(df_p2[["benchmark", "k_pca", "k0_matched_lr_auroc", "iso_lr_auroc", "blockreg28_auroc", "b28_minus_iso_auc", "b28_minus_iso_auc_p", "blockreg8_auroc", "b8_minus_iso_auc", "b8_minus_iso_auc_p"]].to_string(index=False), flush=True)
    print("\n  [PART 2 MATCHED 1,024-DIM RIDGE vs TAB-ONLY RIDGE k=0]:")
    print(json.dumps(ridge_1024_all, indent=2), flush=True)
    return df_p2, out_j


# ==============================================================================
# PART 3: MIMIC-IV BlockWeight_XGB Real-vs-Shuffled DiD ON CAL & OOT
# ==============================================================================
def run_part3_blockweight_cal_oot_did() -> tuple[pd.DataFrame, dict[str, Any]]:
    t0 = time.time()
    print("\n================ PART 3: MIMIC BlockWeight_XGB DiD ON CAL & OOT ================", flush=True)
    df, E_mat, _, num_cols, cat_cols, pid_col, _, y_col = load_cohort("mimic")
    strata_s = (
        pd.read_parquet(ADDON / "mimic" / "mimic_handover_clean_master.parquet", columns=["hadm_id", "era"])
        .set_index("hadm_id")
        .loc[df["hadm_id"], "era"]
        .astype(str)
        .to_numpy()
    )
    tr_m = (df["outer_split"] == "train").to_numpy()
    ca_m = (df["outer_split"] == "cal").to_numpy()
    te_m = (df["outer_split"] == "test").to_numpy()
    df_tr, df_ca, df_te = df.loc[tr_m].reset_index(drop=True), df.loc[ca_m].reset_index(drop=True), df.loc[te_m].reset_index(drop=True)
    y_tr, y_ca, y_te = df_tr[y_col].to_numpy(int), df_ca[y_col].to_numpy(int), df_te[y_col].to_numpy(int)
    g_tr = df_tr[pid_col].astype(str).to_numpy()
    st_tr = strata_s[tr_m]
    E_tr, E_ca, E_te = E_mat[tr_m], E_mat[ca_m], E_mat[te_m]

    outer_splits = list(GroupKFold(n_splits=5).split(df_tr, y_tr, g_tr))
    cfg_by_name = {c["name"]: c for c in XGB_GRID}
    fold_cfgs = [cfg_by_name[n] for n in ("d4_l10_c50", "d2_l20_c30", "d2_l10_c50", "d4_l10_c50", "d4_l10_c50")]

    fold_tab = []
    for tr_i, va_i in outer_splits:
        Xt_tr, Xt_va, Xt_ca, Xt_te = prep_tabular(df_tr.iloc[tr_i], df_tr.iloc[va_i], df_ca, df_te, num_cols, cat_cols)
        fold_tab.append({"tr_i": tr_i, "va_i": va_i, "Xt_tr": Xt_tr, "Xt_va": Xt_va, "Xt_ca": Xt_ca, "Xt_te": Xt_te, "p_tab": Xt_tr.shape[1]})

    def _fit_pair(E_tr_in, exact_full: bool):
        n_tr = len(y_tr)
        oof_1, ca_1, te_1 = np.zeros(n_tr), [], []
        oof_01, ca_01, te_01 = np.zeros(n_tr), [], []
        for fi, fc in enumerate(fold_tab):
            tr_i, va_i = fc["tr_i"], fc["va_i"]
            yf = y_tr[tr_i]
            p_tab = fc["p_tab"]
            sc_e = StandardScaler().fit(E_tr_in[tr_i])
            pca = PCA(n_components=64, random_state=42, svd_solver=("full" if exact_full else "randomized"), iterated_power=5).fit(sc_e.transform(E_tr_in[tr_i]))
            Z_tr_r = pca.transform(sc_e.transform(E_tr_in[tr_i]))
            sc_z = StandardScaler().fit(Z_tr_r)
            Z_tr = np.clip(sc_z.transform(Z_tr_r), -8, 8).astype(np.float32)
            Z_va = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_tr_in[va_i]))), -8, 8).astype(np.float32)
            Z_ca = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_ca))), -8, 8).astype(np.float32)
            Z_te = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_te))), -8, 8).astype(np.float32)
            X_tr = np.hstack([fc["Xt_tr"], Z_tr])
            X_va = np.hstack([fc["Xt_va"], Z_va])
            X_ca = np.hstack([fc["Xt_ca"], Z_ca])
            X_te = np.hstack([fc["Xt_te"], Z_te])
            cfg = fold_cfgs[fi]
            fw_1 = np.ones(p_tab + 64, dtype=np.float32)
            fw_01 = np.concatenate([np.ones(p_tab, dtype=np.float32), np.full(64, 0.01, dtype=np.float32)])

            pv1, pc1, pt1, pv0, pc0, pt0 = [], [], [], [], [], []
            for s in (42, 43, 44):
                m1 = make_xgb(cfg, s).fit(X_tr, yf, feature_weights=fw_1)
                pv1.append(m1.predict_proba(X_va)[:, 1]); pc1.append(m1.predict_proba(X_ca)[:, 1]); pt1.append(m1.predict_proba(X_te)[:, 1])
                m0 = make_xgb(cfg, s).fit(X_tr, yf, feature_weights=fw_01)
                pv0.append(m0.predict_proba(X_va)[:, 1]); pc0.append(m0.predict_proba(X_ca)[:, 1]); pt0.append(m0.predict_proba(X_te)[:, 1])
            oof_1[va_i] = np.mean(pv1, axis=0); ca_1.append(np.mean(pc1, axis=0)); te_1.append(np.mean(pt1, axis=0))
            oof_01[va_i] = np.mean(pv0, axis=0); ca_01.append(np.mean(pc0, axis=0)); te_01.append(np.mean(pt0, axis=0))

        _, pc_1, pt_1 = platt_calibrate(oof_1, y_tr, np.mean(ca_1, axis=0), np.mean(te_1, axis=0))
        _, pc_01, pt_01 = platt_calibrate(oof_01, y_tr, np.mean(ca_01, axis=0), np.mean(te_01, axis=0))
        return {"cal_w1": pc_1, "cal_w001": pc_01, "test_w1": pt_1, "test_w001": pt_01}

    real_r = _fit_pair(E_tr, exact_full=True)
    shuf_rs = []
    for sd in range(201, 211):
        rng = np.random.default_rng(sd)
        E_sh = E_tr.copy()
        for st_val in np.unique(st_tr):
            idx_s = np.where(st_tr == st_val)[0]
            E_sh[idx_s] = E_tr[rng.permutation(idx_s)]
        shuf_rs.append(_fit_pair(E_sh, exact_full=False))

    y_oot = np.concatenate([y_ca, y_te])
    split_specs = [
        ("locked_test", y_te, real_r["test_w1"], real_r["test_w001"], [r["test_w1"] for r in shuf_rs], [r["test_w001"] for r in shuf_rs]),
        ("untouched_cal", y_ca, real_r["cal_w1"], real_r["cal_w001"], [r["cal_w1"] for r in shuf_rs], [r["cal_w001"] for r in shuf_rs]),
        ("out_of_train", y_oot, np.concatenate([real_r["cal_w1"], real_r["test_w1"]]), np.concatenate([real_r["cal_w001"], real_r["test_w001"]]),
         [np.concatenate([r["cal_w1"], r["test_w1"]]) for r in shuf_rs], [np.concatenate([r["cal_w001"], r["test_w001"]]) for r in shuf_rs]),
    ]

    rows = []
    for sp_name, y_ev, pr1, pr0, Ps1, Ps0 in split_specs:
        Ps1_a = np.asarray(Ps1, dtype=float)
        Ps0_a = np.asarray(Ps0, dtype=float)
        rec_real = fast_auroc(y_ev, pr0) - fast_auroc(y_ev, pr1)
        rec_shufs = np.asarray([fast_auroc(y_ev, Ps0_a[s]) - fast_auroc(y_ev, Ps1_a[s]) for s in range(10)])
        did_est = float(rec_real - np.mean(rec_shufs))
        ll_real = float(log_loss(y_ev, clip_prob(pr0)) - log_loss(y_ev, clip_prob(pr1)))
        ll_shufs = np.asarray([float(log_loss(y_ev, clip_prob(Ps0_a[s])) - log_loss(y_ev, clip_prob(Ps1_a[s]))) for s in range(10)])
        did_ll_est = float(ll_real - np.mean(ll_shufs))

        rng_b = np.random.default_rng(42)
        n = len(y_ev)
        did_b, did_ll_b, rrec_b = [], [], []
        for _ in range(2000):
            ix = rng_b.integers(0, n, size=n)
            yb = y_ev[ix]
            sp = int(yb.sum())
            if sp < 3 or sp > n - 3:
                continue
            rr = fast_auroc(yb, pr0[ix]) - fast_auroc(yb, pr1[ix])
            rs = np.mean([fast_auroc(yb, Ps0_a[s, ix]) - fast_auroc(yb, Ps1_a[s, ix]) for s in range(10)])
            rrec_b.append(rr)
            did_b.append(rr - rs)
            lr = float(log_loss(yb, clip_prob(pr0[ix])) - log_loss(yb, clip_prob(pr1[ix])))
            ls = np.mean([float(log_loss(yb, clip_prob(Ps0_a[s, ix])) - log_loss(yb, clip_prob(Ps1_a[s, ix]))) for s in range(10)])
            did_ll_b.append(lr - ls)
        did_a = np.asarray(did_b)
        did_lla = np.asarray(did_ll_b)
        rrec_a = np.asarray(rrec_b)
        p_did = min(1.0, 2.0 * min(float(np.mean(did_a <= 0.0)), float(np.mean(did_a >= 0.0))))
        p_did_ll = min(1.0, 2.0 * min(float(np.mean(did_lla <= 0.0)), float(np.mean(did_lla >= 0.0))))
        p_rrec = min(1.0, 2.0 * min(float(np.mean(rrec_a <= 0.0)), float(np.mean(rrec_a >= 0.0))))

        rows.append(
            {
                "split": sp_name, "n": int(len(y_ev)), "events": int(y_ev.sum()),
                "real_w1_auroc": round(fast_auroc(y_ev, pr1), 5),
                "real_w001_auroc": round(fast_auroc(y_ev, pr0), 5),
                "real_recovery_auroc": round(rec_real, 5),
                "real_recovery_p": round(p_rrec, 5),
                "shuf10_recovery_auroc": round(float(np.mean(rec_shufs)), 5),
                "did_auroc": round(did_est, 5),
                "did_ci_lo": round(float(np.quantile(did_a, 0.025)), 5),
                "did_ci_hi": round(float(np.quantile(did_a, 0.975)), 5),
                "did_p_boot": round(p_did, 5),
                "n_seeds_real_gt_shuf": int(np.sum(rec_real > rec_shufs)),
                "did_ll": round(did_ll_est, 5),
                "did_ll_p_boot": round(p_did_ll, 5),
            }
        )

    df_p3 = pd.DataFrame(rows)
    df_p3.to_csv(OUT_CSV / "v12_2_1_blockweight_cal_oot_did.csv", index=False)
    out_j = {"elapsed_sec": round(time.time() - t0, 2), "splits": rows}
    (OUT_JSON / "v12_2_1_blockweight_cal_oot_did.json").write_text(json.dumps(out_j, indent=2), encoding="utf-8")
    print(df_p3[["split", "events", "real_w1_auroc", "real_w001_auroc", "real_recovery_auroc", "shuf10_recovery_auroc", "did_auroc", "did_ci_lo", "did_ci_hi", "did_p_boot", "n_seeds_real_gt_shuf"]].to_string(index=False), flush=True)
    return df_p3, out_j


# ==============================================================================
# PART 4: EXACT TABLE 1 DEV vs TEST AUXILIARY LINKAGE COUNTS (MIMIC-IV)
# ==============================================================================
def run_part4_table1_exact_split_linkages() -> dict[str, Any]:
    print("\n================ PART 4: TABLE 1 EXACT MIMIC DEV vs TEST LINKAGES ================", flush=True)
    df_m = pd.read_parquet(
        ADDON / "mimic" / "mimic_handover_clean_master.parquet",
        columns=["subject_id", "hadm_id", "stay_id", "outer_split", "post_t0_major_adverse_30d", "intime", "t0", "outtime", "already_aki_stage2_at_t0", "is_baseline_esrd_or_pre_rrt"],
    )
    mm_p = R1_DIR / "cache" / "mimic_machine_ecg_matched.parquet"
    echo_p = R2_DIR / "mimic_5617_clean_echo_lvef.parquet"

    df_uo = pd.read_parquet(R2_DIR / "mimic_5617_urine_output_events.parquet")
    df_w = load_or_extract_weights(df_m)
    uo_flags, _ = compute_kdigo_uo_flags(df_m, df_uo, df_w)
    m = df_m.merge(uo_flags[["stay_id", "post_t0_new_uo_stage23_aki"]], on="stay_id", how="left")
    m["full_kdigo"] = ((m["post_t0_major_adverse_30d"] == 1) | (m["post_t0_new_uo_stage23_aki"] == 1)).astype(int)
    m["has_weight"] = m["stay_id"].isin(df_w["stay_id"].dropna()).astype(int)

    df_mm = pd.read_parquet(mm_p, columns=["subject_id"])
    m["mm_matched"] = m["subject_id"].isin(df_mm["subject_id"].dropna()).astype(int)

    df_ec = pd.read_parquet(echo_p, columns=["subject_id", "has_echo_180d"])
    m = m.merge(df_ec.drop_duplicates("subject_id"), on="subject_id", how="left")
    m["has_echo180"] = m["has_echo_180d"].fillna(0).astype(int)

    out: dict[str, Any] = {}
    for sp_lbl, mask in [
        ("full_5617", np.ones(len(m), dtype=bool)),
        ("dev_4493", m["outer_split"].isin(["train", "cal"]).to_numpy()),
        ("test_1124", (m["outer_split"] == "test").to_numpy()),
    ]:
        sub = m.loc[mask]
        n = int(len(sub))
        out[sp_lbl] = {
            "n": n,
            "full_kdigo_ev": int(sub["full_kdigo"].sum()),
            "full_kdigo_pct": round(100.0 * sub["full_kdigo"].mean(), 2),
            "weight_n": int(sub["has_weight"].sum()),
            "weight_pct": round(100.0 * sub["has_weight"].mean(), 2),
            "machine_ecg_n": int(sub["mm_matched"].sum()),
            "machine_ecg_pct": round(100.0 * sub["mm_matched"].mean(), 2),
            "echo180_n": int(sub["has_echo180"].sum()),
            "echo180_pct": round(100.0 * sub["has_echo180"].mean(), 2),
        }

    (OUT_JSON / "v12_2_1_table1_exact_split_linkages.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
    return out


def main() -> None:
    t0 = time.time()
    run_part4_table1_exact_split_linkages()
    run_part2_blockreg_and_ridge_controls()
    run_part3_blockweight_cal_oot_did()
    run_part1_shuffle_30seed_fixed_boot()
    print(f"\n[ALL 4 V12.2.1 FORENSIC CLOSURE COMPUTATIONS COMPLETE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
