#!/usr/bin/env python3
"""
v12_4_forensic_recomputations.py
================================================================================
Complete reproducible forensic closure for Study43 V12.4 (GitHub release v3.3.0):
  - Part 1: Unified 10-seed BlockWeight_XGB Real-vs-Shuffled DiD (eliminating
    the V12.3 Table S13B two-script splice AND mixed full/randomized PCA!).
    Uses svd_solver='full' for BOTH Real and all 10 Shuffled seeds (201..210),
    train-only within-stratum permutation (era in MIMIC-IV; department in VitalDB)
    keeping cal/test paired identically to real, and exports locked_test,
    untouched_cal, and pooled out_of_train from the EXACT SAME predictions!
  - Part 2: Deterministic deduplicated 8-distinct-candidate BlockReg_LR_8cfg
    ([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.25]) across all 6 benchmarks
    (4 MIMIC encoders, MIMIC Full-KDIGO 689 ev, VitalDB k=64/256) PLUS full
    per-fold selected hyperparameter logs (eliminating the V12.3 duplicate-0.03
    7-candidate bug) and matched 1,024-dim Ridge parity.
  - Part 3: MIMIC-IV anchor_year_group calendar-boundary audit (streaming
    patients.csv.gz strictly read-only) + Strict Non-Crossing Calendar-Bound
    Temporal Sensitivity (Train t0_hi<=2013 [n=2,405, 133 ev] -> Adapt t0_hi<=2016
    [n=1,477, 65 ev] -> Eval t0_lo>=2017 [n=906, 37 ev], plus Eval t0_hi<=2019
    [n=878, 37 ev]), reported side-by-side with the primary anchor-year-group
    split (3,043 -> 1,668 -> 906).
  - Part 4: MIMIC-IV-ECG device clock-skew boundary exclusion sensitivity
    (excluding ecg_lead_time_hr < 1 h [n=28] and < 2 h [n=70] before T0: both
    locked-test evaluation AND full retrain-and-evaluate excluding < 2 h across
    all splits).
  - Part 5: Closer 8-PC comparators consolidation for Main Table 2 (including
    exact MIMIC Pure 8-PC without the 2 waveform metadata covariates), VitalDB
    paired SCr & death outcome observability audit, MIMIC Full-KDIGO UO
    observability audit, and High 8-PC quartile mm_sinus == 0 machine-report
    breakdown.

Strictly portable relative paths (zero hardcoded personal paths) & RFC-8259 JSON.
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
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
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
V10_PRED = STUDY_ROOT / "Study43_V10_CMPB_Submission_20261206" / "05_LOCKED_TABLES_AND_RESULTS" / "v10_predictions_local"
OUT_CSV = V12_ROOT / "05_LOCKED_TABLES_AND_RESULTS" / "data_layers_csv"
OUT_JSON = V12_ROOT / "05_LOCKED_TABLES_AND_RESULTS" / "results_locked"
OUT_CSV.mkdir(parents=True, exist_ok=True)
OUT_JSON.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(R1_DIR))
sys.path.insert(0, str(R2_DIR))
from v12_stats_helpers import sanitize_json  # noqa: E402
from r1_01_equal_budget_dim_tuning import (  # noqa: E402
    XGB_GRID,
    calc_metrics,
    clip_prob,
    load_cohort,
    make_xgb,
    platt_calibrate,
    prep_tabular,
    safe_logit,
)
from r1_02_supervised_proj_and_pure8pc import fit_offset_late_fusion, fit_pure8pc_probe  # noqa: E402
from r1_04b_temporal_recalibration_rescue import compute_dca_nb, fit_recal_arms, fit_stage2_and_8pc  # noqa: E402
from r2_03_urine_kdigo_and_echo_lvef import compute_kdigo_uo_flags, load_or_extract_weights  # noqa: E402

SEEDS = (42, 43, 44)
LR_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.25, 0.75, 2.0]
C_TAB_GRID = [0.03, 0.1, 0.25, 0.75]
C_ECG_GRID_7 = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1]
C_ECG_GRID_8 = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.25]
CS_JOINT_1024 = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1]
assert len(set(C_ECG_GRID_8)) == 8, "BlockReg_LR_8cfg must have exactly 8 distinct candidates"


def fast_auroc(y: np.ndarray, p: np.ndarray) -> float:
    n_pos = int(np.sum(y == 1))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(p, method="average")
    return float((np.sum(ranks[y == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def boot_summary(arr: np.ndarray, pt: float, digits: int = 5) -> dict[str, float]:
    lo = float(np.quantile(arr, 0.025))
    hi = float(np.quantile(arr, 0.975))
    p_val = min(1.0, 2.0 * min(float(np.mean(arr <= 0.0)), float(np.mean(arr >= 0.0))))
    return {
        "est": round(float(pt), digits),
        "ci_lo": round(lo, digits),
        "ci_hi": round(hi, digits),
        "p_boot": round(p_val, 5),
    }


def paired_boot_two_models(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    y_i = np.asarray(y, dtype=int)
    pa = clip_prob(np.asarray(p_a, dtype=float))
    pb = clip_prob(np.asarray(p_b, dtype=float))
    pt_da = fast_auroc(y_i, pa) - fast_auroc(y_i, pb)
    pt_dl = float(log_loss(y_i, pa) - log_loss(y_i, pb))
    rng = np.random.default_rng(seed)
    n = len(y_i)
    da, dl = [], []
    for _ in range(n_boot):
        ix = rng.integers(0, n, size=n)
        yb = y_i[ix]
        s = int(yb.sum())
        if s < 3 or s > n - 3:
            continue
        da.append(fast_auroc(yb, pa[ix]) - fast_auroc(yb, pb[ix]))
        dl.append(float(log_loss(yb, pa[ix]) - log_loss(yb, pb[ix])))
    return {
        "delta_auroc": boot_summary(np.asarray(da), pt_da, 5),
        "delta_ll": boot_summary(np.asarray(dl), pt_dl, 6),
    }


def ecg_split_share(model, p_tab: int) -> float:
    sc = model.get_booster().get_score(importance_type="weight")
    tot = float(sum(sc.values()))
    if tot <= 0:
        return 0.0
    ecg = float(sum(v for fn, v in sc.items() if int(fn[1:]) >= p_tab))
    return 100.0 * ecg / tot


def load_enc_parquet(path: Path, hadm_order: pd.Series) -> np.ndarray:
    d = pd.read_parquet(path)
    ecols = [
        c for c in d.columns
        if c.startswith(("emb_", "embedding_", "code_emb_", "hubert_emb_", "ef12_emb_")) or c.isdigit()
    ]
    assert len(ecols) in (512, 640, 1024), f"Unexpected embedding width {len(ecols)} in {path.name}"
    d = d.set_index("hadm_id").loc[hadm_order]
    return d[ecols].fillna(0.0).to_numpy(dtype=np.float32)


# ==============================================================================
# PART 1: UNIFIED FULL-PCA 10-SEED BlockWeight_XGB DiD (TEST + CAL + OOT)
# ==============================================================================
def run_part1_unified_blockweight_did() -> dict[str, Any]:
    t0 = time.time()
    print("\n================ PART 1: UNIFIED FULL-PCA 10-SEED BlockWeight_XGB DiD ================", flush=True)
    SHUF_SEEDS = list(range(201, 211))
    cfg_by_name = {c["name"]: c for c in XGB_GRID}
    mimic_cfgs = [cfg_by_name[n] for n in ("d4_l10_c50", "d2_l20_c30", "d2_l10_c50", "d4_l10_c50", "d4_l10_c50")]
    vital_cfgs = [cfg_by_name["d2_l10_c50"]] * 5

    def _did_boot(y: np.ndarray, r1: np.ndarray, r01: np.ndarray, s1s: list[np.ndarray], s01s: list[np.ndarray], n_boot: int = 2000, seed: int = 42):
        y_i = np.asarray(y, dtype=int)
        pr1, pr01 = clip_prob(r1), clip_prob(r01)
        ps1 = [clip_prob(x) for x in s1s]
        ps01 = [clip_prob(x) for x in s01s]

        def _eval(idx):
            yb = y_i[idx]
            dr_a = fast_auroc(yb, pr01[idx]) - fast_auroc(yb, pr1[idx])
            ds_a = float(np.mean([fast_auroc(yb, a01[idx]) - fast_auroc(yb, a1[idx]) for a1, a01 in zip(ps1, ps01)]))
            dr_l = float(log_loss(yb, pr01[idx]) - log_loss(yb, pr1[idx]))
            ds_l = float(np.mean([float(log_loss(yb, a01[idx]) - log_loss(yb, a1[idx])) for a1, a01 in zip(ps1, ps01)]))
            return dr_a, ds_a, dr_a - ds_a, dr_l, ds_l, dr_l - ds_l

        full = np.arange(len(y_i))
        pt = _eval(full)
        rng = np.random.default_rng(seed)
        n = len(y_i)
        boots = []
        for _ in range(n_boot):
            ix = rng.integers(0, n, size=n)
            s = int(y_i[ix].sum())
            if s < 3 or s > n - 3:
                continue
            boots.append(_eval(ix))
        B = np.asarray(boots, dtype=float)
        names = ["real_recovery_auroc", "shuf_mean_recovery_auroc", "did_auroc", "real_recovery_ll", "shuf_mean_recovery_ll", "did_ll"]
        out = {}
        for j, nm in enumerate(names):
            out[nm] = boot_summary(B[:, j], pt[j], 5)
        return out

    all_rows = []
    out_json: dict[str, Any] = {
        "protocol": "Unified svd_solver='full' for BOTH Real and all 10 Shuffled seeds (201..210); train-only within-stratum permutation (era in MIMIC-IV, department in VitalDB); evaluation splits (cal, test) remain paired identically to real.",
        "shuffle_seeds": SHUF_SEEDS,
        "benchmarks": {},
    }

    for cohort, cfg_label, fold_cfgs in [
        ("mimic", "fold_matched_bcfg_iso", mimic_cfgs),
        ("vitaldb", "matched_colsample50_d2_l10_c50", vital_cfgs),
    ]:
        tc = time.time()
        print(f"  [{cohort.upper()}] Loading cohort...", flush=True)
        df, E_mat, _, num_c, cat_c, pid_c, _, y_c = load_cohort(cohort)
        if cohort == "mimic":
            strata_s = (
                pd.read_parquet(ADDON / "mimic" / "mimic_handover_clean_master.parquet", columns=["hadm_id", "era"])
                .set_index("hadm_id")
                .loc[df["hadm_id"], "era"]
                .astype(str)
                .to_numpy()
            )
            strata_desc = "era"
        else:
            strata_s = df["department"].astype(str).to_numpy()
            strata_desc = "department"

        tr_m = (df["outer_split"] == "train").to_numpy()
        ca_m = (df["outer_split"] == "cal").to_numpy()
        te_m = (df["outer_split"] == "test").to_numpy()
        df_tr = df.loc[tr_m].reset_index(drop=True)
        df_ca = df.loc[ca_m].reset_index(drop=True)
        df_te = df.loc[te_m].reset_index(drop=True)
        y_tr, y_ca, y_te = df_tr[y_c].to_numpy(int), df_ca[y_c].to_numpy(int), df_te[y_c].to_numpy(int)
        g_tr = df_tr[pid_c].astype(str).to_numpy()
        st_tr = strata_s[tr_m]
        E_tr, E_ca, E_te = E_mat[tr_m], E_mat[ca_m], E_mat[te_m]
        del E_mat, df
        gc.collect()

        outer_splits = list(GroupKFold(n_splits=5).split(df_tr, y_tr, g_tr))
        fold_tab = []
        for tr_i, va_i in outer_splits:
            Xt_tr, Xt_va, Xt_ca, Xt_te = prep_tabular(df_tr.iloc[tr_i], df_tr.iloc[va_i], df_ca, df_te, num_c, cat_c)
            fold_tab.append({"tr_i": tr_i, "va_i": va_i, "Xt_tr": Xt_tr, "Xt_va": Xt_va, "Xt_ca": Xt_ca, "Xt_te": Xt_te, "p_tab": Xt_tr.shape[1]})

        def _fit_pair_fullpca(E_tr_in: np.ndarray) -> dict[str, Any]:
            n_tr = len(y_tr)
            oof_1, ca_1, te_1, sp_1 = np.zeros(n_tr), [], [], []
            oof_01, ca_01, te_01, sp_01 = np.zeros(n_tr), [], [], []
            for fi, fc in enumerate(fold_tab):
                tr_i, va_i = fc["tr_i"], fc["va_i"]
                yf = y_tr[tr_i]
                p_tab = fc["p_tab"]
                sc_e = StandardScaler().fit(E_tr_in[tr_i])
                # UNIFIED svd_solver='full' for BOTH Real and ALL 10 Shuffled seeds!
                pca = PCA(n_components=64, random_state=42, svd_solver="full").fit(sc_e.transform(E_tr_in[tr_i]))
                Z_tr_r = pca.transform(sc_e.transform(E_tr_in[tr_i]))
                sc_z = StandardScaler().fit(Z_tr_r)
                Z_tr = np.clip(sc_z.transform(Z_tr_r), -8.0, 8.0).astype(np.float32)
                Z_va = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_tr_in[va_i]))), -8.0, 8.0).astype(np.float32)
                Z_ca = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_ca))), -8.0, 8.0).astype(np.float32)
                Z_te = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_te))), -8.0, 8.0).astype(np.float32)
                X_tr = np.hstack([fc["Xt_tr"], Z_tr])
                X_va = np.hstack([fc["Xt_va"], Z_va])
                X_ca = np.hstack([fc["Xt_ca"], Z_ca])
                X_te = np.hstack([fc["Xt_te"], Z_te])
                cfg = fold_cfgs[fi]
                fw_1 = np.ones(p_tab + 64, dtype=np.float32)
                fw_01 = np.concatenate([np.ones(p_tab, dtype=np.float32), np.full(64, 0.01, dtype=np.float32)])

                pv1, pc1, pt1, ss1 = [], [], [], []
                pv0, pc0, pt0, ss0 = [], [], [], []
                for s in SEEDS:
                    m1 = make_xgb(cfg, s).fit(X_tr, yf, feature_weights=fw_1)
                    pv1.append(m1.predict_proba(X_va)[:, 1]); pc1.append(m1.predict_proba(X_ca)[:, 1]); pt1.append(m1.predict_proba(X_te)[:, 1])
                    ss1.append(ecg_split_share(m1, p_tab))
                    m0 = make_xgb(cfg, s).fit(X_tr, yf, feature_weights=fw_01)
                    pv0.append(m0.predict_proba(X_va)[:, 1]); pc0.append(m0.predict_proba(X_ca)[:, 1]); pt0.append(m0.predict_proba(X_te)[:, 1])
                    ss0.append(ecg_split_share(m0, p_tab))
                oof_1[va_i] = np.mean(pv1, axis=0); ca_1.append(np.mean(pc1, axis=0)); te_1.append(np.mean(pt1, axis=0)); sp_1.append(float(np.mean(ss1)))
                oof_01[va_i] = np.mean(pv0, axis=0); ca_01.append(np.mean(pc0, axis=0)); te_01.append(np.mean(pt0, axis=0)); sp_01.append(float(np.mean(ss0)))

            _, pc_1, pt_1 = platt_calibrate(oof_1, y_tr, np.mean(ca_1, axis=0), np.mean(te_1, axis=0))
            _, pc_01, pt_01 = platt_calibrate(oof_01, y_tr, np.mean(ca_01, axis=0), np.mean(te_01, axis=0))
            return {
                "cal_w1": pc_1, "cal_w001": pc_01,
                "test_w1": pt_1, "test_w001": pt_01,
                "split_share_w1_pct": round(float(np.mean(sp_1)), 2),
                "split_share_w001_pct": round(float(np.mean(sp_01)), 2),
            }

        print(f"  [{cohort.upper()}] Fitting Real (svd_solver='full')...", flush=True)
        real_r = _fit_pair_fullpca(E_tr)
        shuf_rs = []
        for idx_s, sd in enumerate(SHUF_SEEDS, 1):
            rng = np.random.default_rng(sd)
            E_sh = E_tr.copy()
            for st_val in np.unique(st_tr):
                pos = np.where(st_tr == st_val)[0]
                E_sh[pos] = E_tr[rng.permutation(pos)]
            shuf_rs.append(_fit_pair_fullpca(E_sh))
            if idx_s in (5, 10):
                print(f"    [{cohort.upper()}] Shuffled {idx_s}/10 done ({time.time() - tc:.1f}s)", flush=True)

        y_oot = np.concatenate([y_ca, y_te])
        splits = [
            ("locked_test", y_te, real_r["test_w1"], real_r["test_w001"], [r["test_w1"] for r in shuf_rs], [r["test_w001"] for r in shuf_rs]),
            ("untouched_cal", y_ca, real_r["cal_w1"], real_r["cal_w001"], [r["cal_w1"] for r in shuf_rs], [r["cal_w001"] for r in shuf_rs]),
            ("out_of_train", y_oot, np.concatenate([real_r["cal_w1"], real_r["test_w1"]]), np.concatenate([real_r["cal_w001"], real_r["test_w001"]]),
             [np.concatenate([r["cal_w1"], r["test_w1"]]) for r in shuf_rs],
             [np.concatenate([r["cal_w001"], r["test_w001"]]) for r in shuf_rs]),
        ]
        c_dict = {
            "cfg_mode": cfg_label,
            "strata": strata_desc,
            "svd_solver_real": "full",
            "svd_solver_shuf": "full",
            "real_split_share_w1_pct": real_r["split_share_w1_pct"],
            "real_split_share_w001_pct": real_r["split_share_w001_pct"],
            "shuf_mean_split_share_w1_pct": round(float(np.mean([r["split_share_w1_pct"] for r in shuf_rs])), 2),
            "shuf_mean_split_share_w001_pct": round(float(np.mean([r["split_share_w001_pct"] for r in shuf_rs])), 2),
            "splits": {},
        }
        for sp_name, yv, pr1, pr01, ps1, ps01 in splits:
            bt = _did_boot(yv, pr1, pr01, ps1, ps01, n_boot=2000, seed=42)
            row = {
                "cohort": cohort,
                "cfg_mode": cfg_label,
                "split": sp_name,
                "n": int(len(yv)),
                "events": int(yv.sum()),
                "svd_solver": "full_both",
                "perm_protocol": f"train_only_within_{strata_desc}",
                "n_shuf_seeds": len(SHUF_SEEDS),
                "real_w1_auroc": round(fast_auroc(yv, pr1), 5),
                "real_w001_auroc": round(fast_auroc(yv, pr01), 5),
                "shuf_w1_mean_auroc": round(float(np.mean([fast_auroc(yv, a) for a in ps1])), 5),
                "shuf_w001_mean_auroc": round(float(np.mean([fast_auroc(yv, a) for a in ps01])), 5),
                "real_rec_auroc": bt["real_recovery_auroc"]["est"],
                "real_rec_ci_lo": bt["real_recovery_auroc"]["ci_lo"],
                "real_rec_ci_hi": bt["real_recovery_auroc"]["ci_hi"],
                "real_rec_p": bt["real_recovery_auroc"]["p_boot"],
                "shuf_rec_auroc": bt["shuf_mean_recovery_auroc"]["est"],
                "shuf_rec_ci_lo": bt["shuf_mean_recovery_auroc"]["ci_lo"],
                "shuf_rec_ci_hi": bt["shuf_mean_recovery_auroc"]["ci_hi"],
                "did_auroc": bt["did_auroc"]["est"],
                "did_auroc_ci_lo": bt["did_auroc"]["ci_lo"],
                "did_auroc_ci_hi": bt["did_auroc"]["ci_hi"],
                "did_auroc_p": bt["did_auroc"]["p_boot"],
                "real_rec_ll": bt["real_recovery_ll"]["est"],
                "shuf_rec_ll": bt["shuf_mean_recovery_ll"]["est"],
                "did_ll": bt["did_ll"]["est"],
                "did_ll_ci_lo": bt["did_ll"]["ci_lo"],
                "did_ll_ci_hi": bt["did_ll"]["ci_hi"],
                "did_ll_p": bt["did_ll"]["p_boot"],
                "real_split_share_w1_pct": real_r["split_share_w1_pct"],
                "real_split_share_w001_pct": real_r["split_share_w001_pct"],
                "shuf_split_share_w1_pct": c_dict["shuf_mean_split_share_w1_pct"],
                "shuf_split_share_w001_pct": c_dict["shuf_mean_split_share_w001_pct"],
            }
            all_rows.append(row)
            c_dict["splits"][sp_name] = row
        out_json["benchmarks"][cohort] = c_dict
        del fold_tab, E_tr, E_ca, E_te, shuf_rs
        gc.collect()

    out_json["elapsed_sec"] = round(time.time() - t0, 2)
    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(OUT_CSV / "v12_4_unified_blockweight_did_fullpca.csv", index=False)
    (OUT_JSON / "v12_4_unified_blockweight_did_fullpca.json").write_text(json.dumps(sanitize_json(out_json), indent=2) + "\n", encoding="utf-8")
    print("\n  [PART 1 UNIFIED FULL-PCA DiD SUMMARY]:")
    print(df_out[["cohort", "split", "real_rec_auroc", "shuf_rec_auroc", "did_auroc", "did_auroc_ci_lo", "did_auroc_ci_hi", "did_auroc_p", "did_ll", "did_ll_p"]].to_string(index=False), flush=True)
    return out_json


# ==============================================================================
# PART 2: DEDUPLICATED 8-CANDIDATE BlockReg_LR_8cfg + PER-FOLD SELECTION LOGS
# ==============================================================================
def run_part2_blockreg_8distinct_and_logs() -> dict[str, Any]:
    t0 = time.time()
    print("\n================ PART 2: DEDUPLICATED 8-CANDIDATE BlockReg_LR_8cfg & FOLD LOGS ================", flush=True)
    all_rows = []
    fold_logs = []
    ridge_1024_all = {}

    def _fit_suite(fold_tab, E_tr, E_ca, E_te, y_tr, y_te, label_tag: str, ks: tuple[int, ...], run_1024: bool = False):
        n_tr = len(y_tr)
        max_k = max(ks)
        fold_z = []
        for fc in fold_tab:
            tr_i, va_i = fc["tr_i"], fc["va_i"]
            sc_e = StandardScaler().fit(E_tr[tr_i])
            pca = PCA(n_components=max_k, random_state=42, svd_solver="full").fit(sc_e.transform(E_tr[tr_i]))
            Z_tr_r = pca.transform(sc_e.transform(E_tr[tr_i]))
            sc_z = StandardScaler().fit(Z_tr_r)
            fold_z.append({
                "Z_tr": np.clip(sc_z.transform(Z_tr_r), -8.0, 8.0).astype(np.float32),
                "Z_va": np.clip(sc_z.transform(pca.transform(sc_e.transform(E_tr[va_i]))), -8.0, 8.0).astype(np.float32),
                "Z_ca": np.clip(sc_z.transform(pca.transform(sc_e.transform(E_ca))), -8.0, 8.0).astype(np.float32),
                "Z_te": np.clip(sc_z.transform(pca.transform(sc_e.transform(E_te))), -8.0, 8.0).astype(np.float32),
            })

        # Matched k=0 tabular-only tuned LR (8 configs)
        oof_k0, ca_k0, te_k0 = np.zeros(n_tr), [], []
        ctab_k0_per_fold = []
        for fi, fc in enumerate(fold_tab):
            tr_i, va_i = fc["tr_i"], fc["va_i"]
            yf = y_tr[tr_i]
            Xtc = np.clip(fc["Xt_tr"], -8.0, 8.0)
            bc, bll = 0.01, float("inf")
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

                # 1. Isotropic LR (8 distinct configs)
                X_tr = np.hstack([Xtc, Ztr])
                bc_iso, bll = 0.01, float("inf")
                for cv in LR_GRID:
                    lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, max_iter=600, random_state=42).fit(X_tr[itr], yf[itr]).predict_proba(X_tr[iva])[:, 1])) for itr, iva in fc["in_sp"]]
                    if float(np.mean(lls)) < bll:
                        bll, bc_iso = float(np.mean(lls)), cv
                m_iso = LogisticRegression(C=bc_iso, max_iter=800, random_state=42).fit(X_tr, yf)
                oof_iso[va_i] = m_iso.predict_proba(np.hstack([Xvc, Zva]))[:, 1]
                ca_iso.append(m_iso.predict_proba(np.hstack([Xcc, Zca]))[:, 1])
                te_iso.append(m_iso.predict_proba(np.hstack([Xec_te, Zte]))[:, 1])

                # 2. BlockReg_LR_28cfg (4x7)
                bp, bll = (0.25, 0.003), float("inf")
                for ct in C_TAB_GRID:
                    for ce in C_ECG_GRID_7:
                        sc = math.sqrt(ce / ct)
                        Xj = np.hstack([Xtc, Ztr * sc])
                        lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=ct, max_iter=500, random_state=42).fit(Xj[itr], yf[itr]).predict_proba(Xj[iva])[:, 1])) for itr, iva in fc["in_sp"]]
                        if float(np.mean(lls)) < bll:
                            bll, bp = float(np.mean(lls)), (ct, ce)
                ct28, ce28 = bp
                sc28 = math.sqrt(ce28 / ct28)
                m_b28 = LogisticRegression(C=ct28, max_iter=800, random_state=42).fit(np.hstack([Xtc, Ztr * sc28]), yf)
                oof_b28[va_i] = m_b28.predict_proba(np.hstack([Xvc, Zva * sc28]))[:, 1]
                ca_b28.append(m_b28.predict_proba(np.hstack([Xcc, Zca * sc28]))[:, 1])
                te_b28.append(m_b28.predict_proba(np.hstack([Xec_te, Zte * sc28]))[:, 1])

                # 3. Strictly Deduplicated 8-Candidate BlockReg_LR_8cfg: C_tab locked at k=0 optimal C_tab;
                #    C_ecg searches deterministic 8 distinct values [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.25]
                ct_fix = ctab_k0_per_fold[fi]
                bce8, bll8 = 0.003, float("inf")
                for ce8 in C_ECG_GRID_8:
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

                fold_logs.append({
                    "benchmark": label_tag,
                    "k_pca": k,
                    "fold": fi + 1,
                    "ct_k0_locked": ct_fix,
                    "c_iso_chosen": bc_iso,
                    "ct_b28_chosen": ct28,
                    "ce_b28_chosen": ce28,
                    "n_distinct_b8_candidates": len(set(C_ECG_GRID_8)),
                    "ce_b8_chosen": bce8,
                    "b8_ratio_ce_over_ct": round(bce8 / ct_fix, 6),
                })

            _, _, p_iso = platt_calibrate(oof_iso, y_tr, np.mean(ca_iso, axis=0), np.mean(te_iso, axis=0))
            _, _, p_b28 = platt_calibrate(oof_b28, y_tr, np.mean(ca_b28, axis=0), np.mean(te_b28, axis=0))
            _, _, p_b8 = platt_calibrate(oof_b8, y_tr, np.mean(ca_b8, axis=0), np.mean(te_b8, axis=0))

            c_28_iso = paired_boot_two_models(y_te, p_b28, p_iso)
            c_8_iso = paired_boot_two_models(y_te, p_b8, p_iso)
            c_28_k0 = paired_boot_two_models(y_te, p_b28, p_k0)
            c_8_k0 = paired_boot_two_models(y_te, p_b8, p_k0)
            c_iso_k0 = paired_boot_two_models(y_te, p_iso, p_k0)

            rows_out.append({
                "benchmark": label_tag, "k_pca": k, "n_distinct_b8_grid": 8,
                "k0_matched_lr_auroc": round(auc_k0, 5), "k0_matched_lr_ll": round(ll_k0, 5),
                "iso_lr_auroc": round(fast_auroc(y_te, p_iso), 5), "iso_lr_ll": round(float(log_loss(y_te, clip_prob(p_iso))), 5),
                "blockreg28_auroc": round(fast_auroc(y_te, p_b28), 5), "blockreg28_ll": round(float(log_loss(y_te, clip_prob(p_b28))), 5),
                "blockreg8_auroc": round(fast_auroc(y_te, p_b8), 5), "blockreg8_ll": round(float(log_loss(y_te, clip_prob(p_b8))), 5),
                "b28_minus_iso_auc": c_28_iso["delta_auroc"]["est"],
                "b28_minus_iso_auc_ci": f"{c_28_iso['delta_auroc']['ci_lo']:.4f} to {c_28_iso['delta_auroc']['ci_hi']:.4f}",
                "b28_minus_iso_auc_p": c_28_iso["delta_auroc"]["p_boot"],
                "b28_minus_iso_ll": c_28_iso["delta_ll"]["est"],
                "b28_minus_iso_ll_p": c_28_iso["delta_ll"]["p_boot"],
                "b8_minus_iso_auc": c_8_iso["delta_auroc"]["est"],
                "b8_minus_iso_auc_ci": f"{c_8_iso['delta_auroc']['ci_lo']:.4f} to {c_8_iso['delta_auroc']['ci_hi']:.4f}",
                "b8_minus_iso_auc_p": c_8_iso["delta_auroc"]["p_boot"],
                "b8_minus_iso_ll": c_8_iso["delta_ll"]["est"],
                "b8_minus_iso_ll_p": c_8_iso["delta_ll"]["p_boot"],
                "b28_minus_k0_auc": c_28_k0["delta_auroc"]["est"], "b28_minus_k0_auc_p": c_28_k0["delta_auroc"]["p_boot"],
                "b8_minus_k0_auc": c_8_k0["delta_auroc"]["est"], "b8_minus_k0_auc_p": c_8_k0["delta_auroc"]["p_boot"],
                "iso_minus_k0_auc": c_iso_k0["delta_auroc"]["est"], "iso_minus_k0_auc_p": c_iso_k0["delta_auroc"]["p_boot"],
            })

        ridge_res = None
        if run_1024:
            oof_r0, ca_r0, te_r0 = np.zeros(n_tr), [], []
            oof_r1024, ca_r1024, te_r1024 = np.zeros(n_tr), [], []
            for fc in fold_tab:
                tr_i, va_i = fc["tr_i"], fc["va_i"]
                yf = y_tr[tr_i]
                Xtc, Xvc, Xcc, Xec_te = np.clip(fc["Xt_tr"], -8, 8), np.clip(fc["Xt_va"], -8, 8), np.clip(fc["Xt_ca"], -8, 8), np.clip(fc["Xt_te"], -8, 8)
                bc0, bll0 = 0.01, float("inf")
                for cv in CS_JOINT_1024:
                    lls = [log_loss(yf[iva], clip_prob(LogisticRegression(C=cv, max_iter=500).fit(Xtc[itr], yf[itr]).predict_proba(Xtc[iva])[:, 1])) for itr, iva in fc["in_sp"]]
                    if float(np.mean(lls)) < bll0:
                        bll0, bc0 = float(np.mean(lls)), cv
                m0 = LogisticRegression(C=bc0, max_iter=600).fit(Xtc, yf)
                oof_r0[va_i] = m0.predict_proba(Xvc)[:, 1]; ca_r0.append(m0.predict_proba(Xcc)[:, 1]); te_r0.append(m0.predict_proba(Xec_te)[:, 1])

                sc_e = StandardScaler().fit(E_tr[tr_i])
                Ee_tr = np.clip(sc_e.transform(E_tr[tr_i]), -8, 8).astype(np.float32)
                Ee_va = np.clip(sc_e.transform(E_tr[va_i]), -8, 8).astype(np.float32)
                Ee_ca = np.clip(sc_e.transform(E_ca), -8, 8).astype(np.float32)
                Ee_te = np.clip(sc_e.transform(E_te), -8, 8).astype(np.float32)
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
            cr = paired_boot_two_models(y_te, p_r1024, p_r0)
            ridge_res = {
                "benchmark": label_tag,
                "tabonly_ridge_k0_auroc": round(fast_auroc(y_te, p_r0), 5),
                "tabonly_ridge_k0_ll": round(float(log_loss(y_te, clip_prob(p_r0))), 5),
                "joint1024_ridge_auroc": round(fast_auroc(y_te, p_r1024), 5),
                "joint1024_ridge_ll": round(float(log_loss(y_te, clip_prob(p_r1024))), 5),
                "delta_auroc_vs_tabonly_ridge": cr["delta_auroc"],
                "delta_ll_vs_tabonly_ridge": cr["delta_ll"],
            }
        return rows_out, ridge_res

    # MIMIC-IV (4 encoders + Full-KDIGO)
    df_m, E_1l, _, num_m, cat_m, pid_m, _, y_m = load_cohort("mimic")
    tr_m, ca_m, te_m = (df_m["outer_split"] == "train").to_numpy(), (df_m["outer_split"] == "cal").to_numpy(), (df_m["outer_split"] == "test").to_numpy()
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
        rs, r1024 = _fit_suite(fold_tab_m, E_mat[tr_m], E_mat[ca_m], E_mat[te_m], y_tr, y_te, enc_name, (64,), run_1024=do_1024)
        all_rows.extend(rs)
        if r1024:
            ridge_1024_all[enc_name] = r1024
        print(f"  Done {enc_name}", flush=True)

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
    rs_fk, _ = _fit_suite(fold_tab_m, E_1l[tr_m], E_1l[ca_m], E_1l[te_m], y_fk[tr_m], y_fk[te_m], "MIMIC_FullKDIGO_689ev", (64,), run_1024=False)
    all_rows.extend(rs_fk)
    print("  Done MIMIC_FullKDIGO_689ev", flush=True)
    del df_m, E_1l, fold_tab_m
    gc.collect()

    # VitalDB
    df_v, E_v, _, num_v, cat_v, pid_v, _, y_v = load_cohort("vitaldb")
    tr_v, ca_v, te_v = (df_v["outer_split"] == "train").to_numpy(), (df_v["outer_split"] == "cal").to_numpy(), (df_v["outer_split"] == "test").to_numpy()
    dfv_tr, dfv_ca, dfv_te = df_v.loc[tr_v].reset_index(drop=True), df_v.loc[ca_v].reset_index(drop=True), df_v.loc[te_v].reset_index(drop=True)
    yv_tr, yv_te = dfv_tr[y_v].to_numpy(int), dfv_te[y_v].to_numpy(int)
    gv_tr = dfv_tr[pid_v].astype(str).to_numpy()
    outer_v = list(GroupKFold(n_splits=5).split(dfv_tr, yv_tr, gv_tr))
    fold_tab_v = []
    for tr_i, va_i in outer_v:
        Xt_tr, Xt_va, Xt_ca, Xt_te = prep_tabular(dfv_tr.iloc[tr_i], dfv_tr.iloc[va_i], dfv_ca, dfv_te, num_v, cat_v)
        in_sp = list(GroupKFold(n_splits=3).split(Xt_tr, yv_tr[tr_i], gv_tr[tr_i]))
        fold_tab_v.append({"tr_i": tr_i, "va_i": va_i, "in_sp": in_sp, "Xt_tr": Xt_tr, "Xt_va": Xt_va, "Xt_ca": Xt_ca, "Xt_te": Xt_te})
    rs_v, r1024_v = _fit_suite(fold_tab_v, E_v[tr_v], E_v[ca_v], E_v[te_v], yv_tr, yv_te, "VitalDB_1Lead_ECGFounder", (64, 256), run_1024=True)
    all_rows.extend(rs_v)
    if r1024_v:
        ridge_1024_all["VitalDB_1Lead_ECGFounder"] = r1024_v
    print("  Done VitalDB_1Lead_ECGFounder", flush=True)
    del df_v, E_v, fold_tab_v
    gc.collect()

    df_sum = pd.DataFrame(all_rows)
    df_log = pd.DataFrame(fold_logs)
    df_sum.to_csv(OUT_CSV / "v12_4_blockreg_8distinct_summary.csv", index=False)
    df_log.to_csv(OUT_CSV / "v12_4_blockreg_per_fold_logs.csv", index=False)
    # Also update the canonical filename read by R figures so charts reflect exact deduplicated 8-candidate run!
    df_sum.to_csv(OUT_CSV / "v12_2_1_blockreg_vs_iso_and_ridge_k0.csv", index=False)
    out_j = sanitize_json({
        "elapsed_sec": round(time.time() - t0, 2),
        "c_ecg_grid_8_distinct": C_ECG_GRID_8,
        "blockreg_vs_iso_rows": all_rows,
        "matched_1024_ridge_vs_tabonly_k0": ridge_1024_all,
        "per_fold_selection_logs": fold_logs,
    })
    (OUT_JSON / "v12_4_blockreg_8distinct_summary.json").write_text(json.dumps(out_j, indent=2) + "\n", encoding="utf-8")
    (OUT_JSON / "v12_2_1_blockreg_vs_iso_and_ridge_k0.json").write_text(json.dumps(out_j, indent=2) + "\n", encoding="utf-8")
    print("\n  [PART 2 DEDUPLICATED 8-CANDIDATE BlockReg_LR]:")
    print(df_sum[["benchmark", "k_pca", "iso_lr_auroc", "blockreg28_auroc", "b28_minus_iso_auc", "b28_minus_iso_auc_p", "blockreg8_auroc", "b8_minus_iso_auc", "b8_minus_iso_auc_p"]].to_string(index=False), flush=True)
    return out_j


# ==============================================================================
# PART 3: MIMIC-IV ANCHOR-YEAR AUDIT & STRICT NON-CROSSING CALENDAR SENSITIVITY
# ==============================================================================
def run_part3_mimic_temporal_noncrossing() -> dict[str, Any]:
    t0 = time.time()
    print("\n================ PART 3: MIMIC ANCHOR-YEAR AUDIT & STRICT NON-CROSSING SENSITIVITY ================", flush=True)
    df, E_mat, _, num_cols, _, pid_col, _, y_col = load_cohort("mimic")
    meta = pd.read_parquet(
        ADDON / "mimic" / "mimic_handover_clean_master.parquet",
        columns=["hadm_id", "subject_id", "anchor_year_group", "t0", "embedding_l2_norm", "ecg_lead_i_fallback"],
    )
    extra = [c for c in meta.columns if c not in df.columns]
    df = df.merge(meta[["hadm_id", *extra]], on="hadm_id", how="left", validate="one_to_one")

    # Strictly read-only stream of MIMIC-IV patients.csv.gz (anchor_year; configure via MIMIC_PATIENTS_GZ)
    pat_gz = Path(os.environ.get("MIMIC_PATIENTS_GZ", "mimic-iv-3.1/hosp/patients.csv.gz"))
    pat_df = pd.read_csv(pat_gz, usecols=["subject_id", "anchor_year", "anchor_year_group"], compression="gzip")
    df = df.merge(pat_df[["subject_id", "anchor_year"]], on="subject_id", how="left", validate="one_to_one")
    assert df["anchor_year"].isna().sum() == 0, "Missing anchor_year!"

    t0_dt = pd.to_datetime(df["t0"])
    df["t0_shifted_year"] = t0_dt.dt.year.astype(int)
    df["offset_yr"] = (df["t0_shifted_year"] - df["anchor_year"].astype(int)).astype(int)
    grp_lo = df["anchor_year_group"].str.slice(0, 4).astype(int)
    grp_hi = df["anchor_year_group"].str.slice(-4).astype(int)
    df["t0_cal_lo"] = grp_lo + df["offset_yr"]
    df["t0_cal_hi"] = grp_hi + df["offset_yr"]

    m_tr_anc = df["anchor_year_group"].isin(["2008 - 2010", "2011 - 2013"]).to_numpy()
    m_ad_anc = (df["anchor_year_group"] == "2014 - 2016").to_numpy()
    m_ev_anc = (df["anchor_year_group"] == "2017 - 2019").to_numpy()
    y_all = df[y_col].to_numpy(int)

    boundary_audit = {
        "total_n": int(len(df)),
        "offset_eq_0_n": int((df["offset_yr"] == 0).sum()),
        "offset_eq_0_pct": round(100.0 * float((df["offset_yr"] == 0).mean()), 2),
        "offset_gt_0_n": int((df["offset_yr"] > 0).sum()),
        "offset_gt_0_pct": round(100.0 * float((df["offset_yr"] > 0).mean()), 2),
        "offset_max_yr": int(df["offset_yr"].max()),
        "train_anchor_n": int(m_tr_anc.sum()),
        "train_anchor_events": int(y_all[m_tr_anc].sum()),
        "train_cross_gt_2013_n": int((m_tr_anc & (df["t0_cal_hi"] > 2013)).sum()),
        "train_cross_gt_2013_events": int(y_all[m_tr_anc & (df["t0_cal_hi"] > 2013)].sum()),
        "train_cross_ge_2017_n": int((m_tr_anc & (df["t0_cal_hi"] >= 2017)).sum()),
        "train_cross_ge_2017_events": int(y_all[m_tr_anc & (df["t0_cal_hi"] >= 2017)].sum()),
        "adapt_anchor_n": int(m_ad_anc.sum()),
        "adapt_anchor_events": int(y_all[m_ad_anc].sum()),
        "adapt_cross_gt_2016_n": int((m_ad_anc & (df["t0_cal_hi"] > 2016)).sum()),
        "adapt_cross_gt_2016_events": int(y_all[m_ad_anc & (df["t0_cal_hi"] > 2016)].sum()),
        "eval_anchor_n": int(m_ev_anc.sum()),
        "eval_anchor_events": int(y_all[m_ev_anc].sum()),
        "eval_cross_lt_2017_n": int((m_ev_anc & (df["t0_cal_lo"] < 2017)).sum()),
        "eval_cross_gt_2019_n": int((m_ev_anc & (df["t0_cal_hi"] > 2019)).sum()),
        "eval_cross_gt_2019_events": int(y_all[m_ev_anc & (df["t0_cal_hi"] > 2019)].sum()),
    }
    print("  Boundary crosser audit:", json.dumps(boundary_audit, indent=2), flush=True)

    aux_mat = df[["embedding_l2_norm", "ecg_lead_i_fallback"]].to_numpy(dtype=np.float64)

    def _run_temporal_design(design_name: str, m_tr: np.ndarray, m_ad: np.ndarray, m_ev: np.ndarray) -> tuple[list[dict], list[dict]]:
        df_tr, df_ad, df_ev = df.loc[m_tr].reset_index(drop=True), df.loc[m_ad].reset_index(drop=True), df.loc[m_ev].reset_index(drop=True)
        y_tr, y_ad, y_ev = df_tr[y_col].to_numpy(int), df_ad[y_col].to_numpy(int), df_ev[y_col].to_numpy(int)
        g_tr = df_tr[pid_col].astype(str).to_numpy()
        p2_tr, p2_ad, p2_ev, sw_tr, sw_ad, sw_ev = fit_stage2_and_8pc(
            df_tr, E_mat[m_tr], aux_mat[m_tr], y_tr, g_tr,
            df_ad, E_mat[m_ad], aux_mat[m_ad],
            df_ev, E_mat[m_ev], aux_mat[m_ev],
            num_cols,
        )
        arms = fit_recal_arms(p2_ad, sw_ad, y_ad, p2_ev, sw_ev)
        arm_rows = []
        for an, (pv, params) in arms.items():
            mc = calc_metrics(y_ev, pv)
            oe = float(y_ev.sum() / np.sum(pv))
            arm_rows.append({
                "design": design_name,
                "n_train": int(len(y_tr)), "ev_train": int(y_tr.sum()),
                "n_adapt": int(len(y_ad)), "ev_adapt": int(y_ad.sum()),
                "n_eval": int(len(y_ev)), "ev_eval": int(y_ev.sum()),
                "arm": an,
                "params": json.dumps(params),
                "auroc": round(mc["auroc"], 5),
                "log_loss": round(mc["log_loss"], 5),
                "brier": round(mc["brier"], 5),
                "oe_ratio": round(oe, 4),
                "citl": round(mc["citl"], 4),
                "cal_slope": round(mc["cal_slope"], 4),
                "nb_5pct": round(compute_dca_nb(y_ev, pv, 0.05), 5),
                "nb_10pct": round(compute_dca_nb(y_ev, pv, 0.10), 5),
            })

        # Paired contrasts (2000-rep bootstrap)
        contrast_specs = [
            ("InterceptRecal_vs_Unadapted", "intercept_only", "unadapted"),
            ("InterceptRecal_vs_UncalECG", "intercept_only", "ecg_only_additive"),
            ("JointRecalECG_vs_InterceptRecal", "joint_recal_plus_ecg", "intercept_only"),
            ("LogisticRecal_vs_Unadapted", "logistic_recal", "unadapted"),
        ]
        c_rows = []
        for clbl, a1, a0 in contrast_specs:
            p1, p0 = arms[a1][0], arms[a0][0]
            bt = paired_boot_two_models(y_ev, p1, p0, n_boot=2000, seed=42)
            # Paired NB@10%
            rng = np.random.default_rng(42)
            n_ev_i = len(y_ev)
            dnb = []
            pt_nb = compute_dca_nb(y_ev, p1, 0.10) - compute_dca_nb(y_ev, p0, 0.10)
            for _ in range(2000):
                ix = rng.integers(0, n_ev_i, size=n_ev_i)
                if 3 <= int(y_ev[ix].sum()) <= n_ev_i - 3:
                    dnb.append(compute_dca_nb(y_ev[ix], p1[ix], 0.10) - compute_dca_nb(y_ev[ix], p0[ix], 0.10))
            nb_s = boot_summary(np.asarray(dnb), pt_nb, 5)
            c_rows.append({
                "design": design_name,
                "contrast": clbl,
                "delta_ll": bt["delta_ll"]["est"],
                "delta_ll_ci_lo": bt["delta_ll"]["ci_lo"],
                "delta_ll_ci_hi": bt["delta_ll"]["ci_hi"],
                "delta_ll_p": bt["delta_ll"]["p_boot"],
                "delta_auroc": bt["delta_auroc"]["est"],
                "delta_auroc_p": bt["delta_auroc"]["p_boot"],
                "delta_nb_10pct": nb_s["est"],
                "delta_nb_10pct_ci_lo": nb_s["ci_lo"],
                "delta_nb_10pct_ci_hi": nb_s["ci_hi"],
                "delta_nb_10pct_p": nb_s["p_boot"],
            })
        return arm_rows, c_rows

    m_tr_nc = m_tr_anc & (df["t0_cal_hi"].to_numpy() <= 2013)
    m_ad_nc = m_ad_anc & (df["t0_cal_hi"].to_numpy() <= 2016)
    m_ev_nc2019 = m_ev_anc & (df["t0_cal_hi"].to_numpy() <= 2019)

    arm_all, con_all = [], []
    for dname, mt, ma, me in [
        ("Primary_AnchorYearGroup_3043_1668_906", m_tr_anc, m_ad_anc, m_ev_anc),
        ("Strict_NonCrossing_2405_1477_906", m_tr_nc, m_ad_nc, m_ev_anc),
        ("Strict_NonCrossing_EvalLe2019_2405_1477_878", m_tr_nc, m_ad_nc, m_ev_nc2019),
    ]:
        ar, cr = _run_temporal_design(dname, mt, ma, me)
        arm_all.extend(ar)
        con_all.extend(cr)

    df_arms = pd.DataFrame(arm_all)
    df_cons = pd.DataFrame(con_all)
    df_arms.to_csv(OUT_CSV / "v12_4_temporal_noncrossing_arms.csv", index=False)
    df_cons.to_csv(OUT_CSV / "v12_4_temporal_noncrossing_contrasts.csv", index=False)
    out_j = sanitize_json({
        "elapsed_sec": round(time.time() - t0, 2),
        "boundary_audit": boundary_audit,
        "arms": arm_all,
        "contrasts": con_all,
    })
    (OUT_JSON / "v12_4_temporal_noncrossing_sensitivity.json").write_text(json.dumps(out_j, indent=2) + "\n", encoding="utf-8")
    print("\n  [PART 3 TEMPORAL ARMS (ANCHOR vs STRICT NON-CROSSING)]:")
    print(df_arms[["design", "arm", "auroc", "log_loss", "oe_ratio", "citl", "nb_10pct"]].to_string(index=False))
    print("\n  [PART 3 TEMPORAL CONTRASTS]:")
    print(df_cons[["design", "contrast", "delta_ll", "delta_ll_ci_lo", "delta_ll_ci_hi", "delta_ll_p", "delta_nb_10pct_p"]].to_string(index=False), flush=True)
    del E_mat
    gc.collect()
    return out_j


# ==============================================================================
# PART 4: MIMIC-IV-ECG DEVICE CLOCK-SKEW BOUNDARY EXCLUSION SENSITIVITY
# ==============================================================================
def run_part4_ecg_clock_skew_sensitivity() -> dict[str, Any]:
    t0 = time.time()
    print("\n================ PART 4: MIMIC-IV-ECG CLOCK-SKEW SENSITIVITY (<1h & <2h) ================", flush=True)
    df_m, E_mat, _, num_cols, cat_cols, pid_col, _, y_col = load_cohort("mimic")
    mp = pd.read_parquet(ADDON / "data_layers" / "mimic_primary_predictions.parquet")
    mast = pd.read_parquet(ADDON / "mimic" / "mimic_handover_clean_master.parquet", columns=["hadm_id", "ecg_time", "t0", "embedding_l2_norm", "ecg_lead_i_fallback"])
    mast["lead_hr"] = (pd.to_datetime(mast["t0"]) - pd.to_datetime(mast["ecg_time"])).dt.total_seconds() / 3600.0
    df_m = df_m.merge(mast[["hadm_id", "lead_hr", "embedding_l2_norm", "ecg_lead_i_fallback"]], on="hadm_id", how="left", validate="one_to_one")
    mp = mp.merge(mast[["hadm_id", "lead_hr"]], on="hadm_id", how="left", validate="one_to_one")

    counts = {
        "min_lead_hr": round(float(df_m["lead_hr"].min()), 4),
        "n_post_t0_db_record": int((df_m["lead_hr"] < 0).sum()),
        "lt_1h_total": int((df_m["lead_hr"] < 1.0).sum()),
        "lt_1h_by_split": df_m[df_m["lead_hr"] < 1.0].groupby("outer_split")[y_col].agg(["count", "sum"]).to_dict("index"),
        "lt_2h_total": int((df_m["lead_hr"] < 2.0).sum()),
        "lt_2h_by_split": df_m[df_m["lead_hr"] < 2.0].groupby("outer_split")[y_col].agg(["count", "sum"]).to_dict("index"),
    }
    print("  Clock-skew boundary counts:", json.dumps(counts, indent=2), flush=True)

    # 4A. Locked-test evaluation excluding <1h and <2h
    te_mp = mp[mp["outer_split"] == "test"].reset_index(drop=True)
    rows = []
    for lbl, thresh in [("Full_Locked_Test", 0.0), ("Exclude_lt_1h_LockedTest", 1.0), ("Exclude_lt_2h_LockedTest", 2.0)]:
        sub = te_mp[te_mp["lead_hr"] >= thresh].reset_index(drop=True)
        yv = sub[y_col].to_numpy(int)
        p2, p3, p64 = sub["p_M2"].to_numpy(), sub["p_M3"].to_numpy(), sub["p_M_naive64"].to_numpy()
        p8u, p8c = sub["p_M_8pc_ungated"].to_numpy(), sub["p_M_8pc_xgb"].to_numpy()
        c_3_2 = paired_boot_two_models(yv, p3, p2)
        c_3_64 = paired_boot_two_models(yv, p3, p64)
        c_3_8c = paired_boot_two_models(yv, p3, p8c)
        c_3_8u = paired_boot_two_models(yv, p3, p8u)
        rows.append({
            "mode": lbl, "n_test": int(len(yv)), "ev_test": int(yv.sum()),
            "auroc_stage2": round(fast_auroc(yv, p2), 5),
            "auroc_stage3": round(fast_auroc(yv, p3), 5),
            "auroc_fixed64": round(fast_auroc(yv, p64), 5),
            "dAUC_s3_vs_s2": c_3_2["delta_auroc"]["est"], "p_s3_vs_s2": c_3_2["delta_auroc"]["p_boot"],
            "dAUC_s3_vs_64pc": c_3_64["delta_auroc"]["est"], "p_s3_vs_64pc": c_3_64["delta_auroc"]["p_boot"],
            "dAUC_s3_vs_8pc_concat": c_3_8c["delta_auroc"]["est"], "p_s3_vs_8pc_concat": c_3_8c["delta_auroc"]["p_boot"],
            "dAUC_s3_vs_8pc_ungated": c_3_8u["delta_auroc"]["est"], "p_s3_vs_8pc_ungated": c_3_8u["delta_auroc"]["p_boot"],
        })

    # 4B. Full retrain-and-evaluate excluding <2h across ALL splits (Train/Cal/Test)
    keep = (df_m["lead_hr"] >= 2.0).to_numpy()
    df_k = df_m.loc[keep].reset_index(drop=True)
    E_k = E_mat[keep]
    aux_k = df_k[["embedding_l2_norm", "ecg_lead_i_fallback"]].to_numpy(dtype=np.float64)
    tr_k, ca_k, te_k = (df_k["outer_split"] == "train").to_numpy(), (df_k["outer_split"] == "cal").to_numpy(), (df_k["outer_split"] == "test").to_numpy()
    df_tr, df_ca, df_te = df_k.loc[tr_k].reset_index(drop=True), df_k.loc[ca_k].reset_index(drop=True), df_k.loc[te_k].reset_index(drop=True)
    y_tr, y_ca, y_te = df_tr[y_col].to_numpy(int), df_ca[y_col].to_numpy(int), df_te[y_col].to_numpy(int)
    g_tr = df_tr[pid_col].astype(str).to_numpy()

    p2_tr, p2_ca, p2_te, sw_tr, sw_ca, sw_te = fit_stage2_and_8pc(
        df_tr, E_k[tr_k], aux_k[tr_k], y_tr, g_tr,
        df_ca, E_k[ca_k], aux_k[ca_k],
        df_te, E_k[te_k], aux_k[te_k],
        num_cols,
    )
    lf = fit_offset_late_fusion(p2_tr, sw_tr, y_tr, p2_ca, sw_ca, y_ca, p2_te, sw_te)
    p3_te = lf["p_gated_te"]
    p8u_te = lf["p_ungated_te"]

    # Also refit Fixed 64-PC 70/30 direct concat on >=2h cohort
    outer_k = list(GroupKFold(n_splits=5).split(df_tr, y_tr, g_tr))
    oof_64, ca_64, te_64 = np.zeros(len(y_tr)), [], []
    for tr_i, va_i in outer_k:
        Xt_tr, Xt_va, Xt_ca, Xt_te = prep_tabular(df_tr.iloc[tr_i], df_tr.iloc[va_i], df_ca, df_te, num_cols, cat_cols)
        sc_e = StandardScaler().fit(E_k[tr_k][tr_i])
        pca = PCA(n_components=64, random_state=42, svd_solver="full").fit(sc_e.transform(E_k[tr_k][tr_i]))
        Z_tr_r = pca.transform(sc_e.transform(E_k[tr_k][tr_i]))
        sc_z = StandardScaler().fit(Z_tr_r)
        Z_tr = np.clip(sc_z.transform(Z_tr_r), -8, 8).astype(np.float32)
        Z_va = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_k[tr_k][va_i]))), -8, 8).astype(np.float32)
        Z_ca = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_k[ca_k]))), -8, 8).astype(np.float32)
        Z_te = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_k[te_k]))), -8, 8).astype(np.float32)
        Xtr, Xva, Xca, Xte = np.hstack([Xt_tr, Z_tr]), np.hstack([Xt_va, Z_va]), np.hstack([Xt_ca, Z_ca]), np.hstack([Xt_te, Z_te])
        pv, pc, pt = [], [], []
        for s in SEEDS:
            cx = make_xgb(XGB_GRID[0], s).fit(Xtr, y_tr[tr_i])
            cl = LogisticRegression(C=0.25, max_iter=800, random_state=s).fit(np.clip(Xtr, -8, 8), y_tr[tr_i])
            pv.append(0.7 * cx.predict_proba(Xva)[:, 1] + 0.3 * cl.predict_proba(np.clip(Xva, -8, 8))[:, 1])
            pc.append(0.7 * cx.predict_proba(Xca)[:, 1] + 0.3 * cl.predict_proba(np.clip(Xca, -8, 8))[:, 1])
            pt.append(0.7 * cx.predict_proba(Xte)[:, 1] + 0.3 * cl.predict_proba(np.clip(Xte, -8, 8))[:, 1])
        oof_64[va_i] = np.mean(pv, axis=0); ca_64.append(np.mean(pc, axis=0)); te_64.append(np.mean(pt, axis=0))
    _, _, p64_te = platt_calibrate(oof_64, y_tr, np.mean(ca_64, axis=0), np.mean(te_64, axis=0))

    c_r_32 = paired_boot_two_models(y_te, p3_te, p2_te)
    c_r_364 = paired_boot_two_models(y_te, p3_te, p64_te)
    c_r_38u = paired_boot_two_models(y_te, p3_te, p8u_te)
    rows.append({
        "mode": "Full_Retrain_Exclude_lt_2h_AllSplits",
        "n_test": int(len(y_te)), "ev_test": int(y_te.sum()),
        "auroc_stage2": round(fast_auroc(y_te, p2_te), 5),
        "auroc_stage3": round(fast_auroc(y_te, p3_te), 5),
        "auroc_fixed64": round(fast_auroc(y_te, p64_te), 5),
        "dAUC_s3_vs_s2": c_r_32["delta_auroc"]["est"], "p_s3_vs_s2": c_r_32["delta_auroc"]["p_boot"],
        "dAUC_s3_vs_64pc": c_r_364["delta_auroc"]["est"], "p_s3_vs_64pc": c_r_364["delta_auroc"]["p_boot"],
        "dAUC_s3_vs_8pc_concat": None, "p_s3_vs_8pc_concat": None,
        "dAUC_s3_vs_8pc_ungated": c_r_38u["delta_auroc"]["est"], "p_s3_vs_8pc_ungated": c_r_38u["delta_auroc"]["p_boot"],
    })

    df_clk = pd.DataFrame(rows)
    df_clk.to_csv(OUT_CSV / "v12_4_ecg_clock_skew_sensitivity.csv", index=False)
    out_j = sanitize_json({"elapsed_sec": round(time.time() - t0, 2), "counts": counts, "rows": rows})
    (OUT_JSON / "v12_4_ecg_clock_skew_sensitivity.json").write_text(json.dumps(out_j, indent=2) + "\n", encoding="utf-8")
    print("\n  [PART 4 ECG CLOCK-SKEW SENSITIVITY]:")
    print(df_clk[["mode", "n_test", "ev_test", "auroc_stage2", "auroc_stage3", "auroc_fixed64", "dAUC_s3_vs_s2", "p_s3_vs_s2", "dAUC_s3_vs_64pc", "p_s3_vs_64pc"]].to_string(index=False), flush=True)
    del E_mat, E_k
    gc.collect()
    return out_j


# ==============================================================================
# PART 5: MIMIC PURE 8-PC STAGE 3 + CLOSER COMPARATORS + OBSERVABILITY & SINUS AUDITS
# ==============================================================================
def run_part5_pure8pc_and_observability_audits() -> dict[str, Any]:
    t0 = time.time()
    print("\n================ PART 5: MIMIC PURE 8-PC STAGE 3 & OBSERVABILITY/SINUS AUDITS ================", flush=True)

    # 5A. Exact MIMIC Pure 8-PC (excluding embedding_l2_norm & ecg_lead_i_fallback) Stage 3
    df_m, E_m, _, _, _, pid_m, id_m, y_m = load_cohort("mimic")
    mp = pd.read_parquet(ADDON / "data_layers" / "mimic_primary_predictions.parquet")
    df_m = df_m.merge(mp[[id_m, "p_M2", "p_M3", "p_M_naive64", "p_M_8pc_ungated", "p_M_8pc_xgb", "s_waveform"]], on=id_m, how="left", validate="one_to_one")
    tr_m, ca_m, te_m = (df_m["outer_split"] == "train").to_numpy(), (df_m["outer_split"] == "cal").to_numpy(), (df_m["outer_split"] == "test").to_numpy()
    y_tr, y_ca, y_te = df_m.loc[tr_m, y_m].to_numpy(int), df_m.loc[ca_m, y_m].to_numpy(int), df_m.loc[te_m, y_m].to_numpy(int)
    g_tr = df_m.loc[tr_m, pid_m].astype(str).to_numpy()
    outer_m = list(GroupKFold(n_splits=5).split(df_m.loc[tr_m], y_tr, g_tr))

    s_p8_tr, s_p8_ca, s_p8_te = fit_pure8pc_probe(E_m[tr_m], y_tr, g_tr, E_m[ca_m], E_m[te_m], outer_m)
    lf_p8 = fit_offset_late_fusion(
        df_m.loc[tr_m, "p_M2"].to_numpy(), s_p8_tr, y_tr,
        df_m.loc[ca_m, "p_M2"].to_numpy(), s_p8_ca, y_ca,
        df_m.loc[te_m, "p_M2"].to_numpy(), s_p8_te,
    )
    p2_te = df_m.loc[te_m, "p_M2"].to_numpy()
    p3_te = df_m.loc[te_m, "p_M3"].to_numpy()
    p64_te = df_m.loc[te_m, "p_M_naive64"].to_numpy()
    p8_cg_te = lf_p8["p_gated_te"]
    p8_ug_te = lf_p8["p_ungated_te"]

    c_p8_s2 = paired_boot_two_models(y_te, p8_cg_te, p2_te)
    c_p8_s3 = paired_boot_two_models(y_te, p8_cg_te, p3_te)
    c_p8_64 = paired_boot_two_models(y_te, p8_cg_te, p64_te)
    c_p8_ug = paired_boot_two_models(y_te, p8_cg_te, p8_ug_te)
    mimic_pure8pc_s3 = {
        "corr_s_pure8pc_vs_primary_oot": round(float(np.corrcoef(np.concatenate([s_p8_ca, s_p8_te]), np.concatenate([df_m.loc[ca_m, "s_waveform"], df_m.loc[te_m, "s_waveform"]]))[0, 1]), 5),
        "best_gamma": lf_p8["stack_gamma"],
        "pure8pc_cal_gated_auroc": round(fast_auroc(y_te, p8_cg_te), 5),
        "pure8pc_cal_gated_ll": round(float(log_loss(y_te, clip_prob(p8_cg_te))), 5),
        "pure8pc_ungated_auroc": round(fast_auroc(y_te, p8_ug_te), 5),
        "pure8pc_vs_stage2": c_p8_s2,
        "pure8pc_vs_primary_stage3": c_p8_s3,
        "pure8pc_vs_fixed64": c_p8_64,
        "pure8pc_gated_vs_ungated": c_p8_ug,
    }
    print("  MIMIC Pure 8-PC (zero metadata) Stage 3:", json.dumps(mimic_pure8pc_s3, indent=2), flush=True)

    # 5B. Consolidated Main Table 2 Closer Comparators CSV
    master = json.loads((OUT_JSON / "MASTER_V10_PURE8PC_LOCKED.json").read_text(encoding="utf-8"))
    t2_rows = []
    for cohort, mkey in [("MIMIC-IV", "mimic_primary_v10"), ("VitalDB", "vitaldb_primary_pure8pc")]:
        bt = master[mkey]["bootstrap_locked_test"]
        for ckey, label, tier in [
            ("M3_vs_M2_isolated_ecg_gain", "Stage 3 minus Stage 2 (Clinical-only)", "Primary_Holm4"),
            ("M3_vs_M_naive64_concat64_contrast", "Stage 3 minus Fixed 64-PC Direct Concat", "Primary_Holm4"),
            ("M3_vs_M_8pc_xgb_concat8_contrast", "Stage 3 minus 8-PC Direct Concat (same k=8)", "Secondary_Closer_Comparator"),
            ("M3_vs_M_8pc_ungated_gating_contrast", "Stage 3 minus 8-PC Fixed gamma=1 Late Fusion (gating isolation)", "Secondary_Closer_Comparator"),
        ]:
            d = bt[ckey]
            t2_rows.append({
                "cohort": cohort, "tier": tier, "contrast": label,
                "delta_auroc": round(d["delta_auroc"]["est"], 5),
                "ci_lo": round(d["delta_auroc"]["ci_lo"], 5),
                "ci_hi": round(d["delta_auroc"]["ci_hi"], 5),
                "p_unadjusted": round(d["delta_auroc"]["p_boot"], 5),
                "delta_ll": round(-d["rpv_nats"]["est"], 6),
                "p_ll_unadjusted": round(d["rpv_nats"]["p_boot"], 5),
            })
    t2_rows.append({
        "cohort": "MIMIC-IV", "tier": "Secondary_Pure8PC_NoMeta",
        "contrast": "Pure 8-PC Stage 3 (no 2 meta vars) minus Stage 2",
        "delta_auroc": c_p8_s2["delta_auroc"]["est"], "ci_lo": c_p8_s2["delta_auroc"]["ci_lo"],
        "ci_hi": c_p8_s2["delta_auroc"]["ci_hi"], "p_unadjusted": c_p8_s2["delta_auroc"]["p_boot"],
        "delta_ll": c_p8_s2["delta_ll"]["est"], "p_ll_unadjusted": c_p8_s2["delta_ll"]["p_boot"],
    })
    t2_rows.append({
        "cohort": "MIMIC-IV", "tier": "Secondary_Pure8PC_NoMeta",
        "contrast": "Pure 8-PC Stage 3 (no 2 meta vars) minus Primary Stage 3 (8-PC+2meta)",
        "delta_auroc": c_p8_s3["delta_auroc"]["est"], "ci_lo": c_p8_s3["delta_auroc"]["ci_lo"],
        "ci_hi": c_p8_s3["delta_auroc"]["ci_hi"], "p_unadjusted": c_p8_s3["delta_auroc"]["p_boot"],
        "delta_ll": c_p8_s3["delta_ll"]["est"], "p_ll_unadjusted": c_p8_s3["delta_ll"]["p_boot"],
    })
    pd.DataFrame(t2_rows).to_csv(OUT_CSV / "v12_4_table2_closer_comparators.csv", index=False)

    # 5C. VitalDB outcome observability audit
    dv = pd.read_parquet(ADDON / "vitaldb" / "vitaldb_handover_clinical_hemo_hrv.parquet")
    v_obs = {
        "n_total": int(len(dv)),
        "has_postop_cr_7d_n": int((dv["has_postop_cr_7d"] == 1).sum()),
        "has_postop_cr_7d_pct": round(100.0 * float((dv["has_postop_cr_7d"] == 1).mean()), 2),
        "no_postop_cr_7d_n": int((dv["has_postop_cr_7d"] == 0).sum()),
        "preop_cr_nonmissing_n": int(dv["preop_cr"].notna().sum()),
        "t0_cr_nonmissing_n": int(dv["t0_cr"].notna().sum()),
        "primary_events_total": int(dv["post_opend_de_novo_organ_injury"].sum()),
        "primary_events_among_cr_tested": int(dv.loc[dv["has_postop_cr_7d"] == 1, "post_opend_de_novo_organ_injury"].sum()),
        "primary_events_among_no_postop_cr": int(dv.loc[dv["has_postop_cr_7d"] == 0, "post_opend_de_novo_organ_injury"].sum()),
        "inhosp_deaths_total": int(dv["inhosp_death"].sum()),
        "inhosp_deaths_among_cr_tested": int(dv.loc[dv["has_postop_cr_7d"] == 1, "inhosp_death"].sum()),
        "inhosp_deaths_among_no_postop_cr": int(dv.loc[dv["has_postop_cr_7d"] == 0, "inhosp_death"].sum()),
        "aki_7d_total": int(dv["postop_aki_7d"].sum()),
        "aki_7d_and_death_overlap": int(((dv["postop_aki_7d"] == 1) & (dv["inhosp_death"] == 1)).sum()),
        "no_cr_coded_0_not_confirmed_negative_n": int(((dv["has_postop_cr_7d"] == 0) & (dv["inhosp_death"] == 0)).sum()),
    }
    print("  VitalDB observability audit:", json.dumps(v_obs, indent=2), flush=True)

    # 5D. MIMIC Full-KDIGO UO observability audit
    j_kdigo = json.loads((OUT_JSON / "r2_03_urine_kdigo_and_echo_lvef.json").read_text(encoding="utf-8"))
    k_obs = j_kdigo.get("urine_kdigo_summary", j_kdigo.get("uo_summary", {}))

    # 5E. High 8-PC Normotensive quartile mm_sinus == 0 exact breakdown
    mm = pd.read_parquet(R1_DIR / "cache" / "mimic_machine_ecg_matched.parquet")
    mast_n = pd.read_parquet(
        ADDON / "mimic" / "mimic_handover_clean_master.parquet",
        columns=["hadm_id", "subject_id", "outer_split", "twa_map_lt65", "end6h_map_mean"],
    ).merge(mp[["hadm_id", "s_waveform"]], on="hadm_id", how="left")
    normo = mast_n[
        (mast_n["outer_split"] != "train")
        & mast_n["twa_map_lt65"].notna() & (mast_n["twa_map_lt65"] <= 0.5)
        & mast_n["end6h_map_mean"].notna() & (mast_n["end6h_map_mean"] >= 65.0)
    ].merge(mm, on="subject_id", how="inner")
    q75 = float(master["mimic_primary_v10"]["locked_thresholds_from_train"]["waveform_q75_score"])
    hi = normo[normo["s_waveform"] >= q75].copy()
    unlab = hi[hi["mm_sinus"] == 0]
    sinus_audit = {
        "oot_normo_with_machine_ecg_n": int(len(normo)),
        "high_q4_n": int(len(hi)),
        "q75_threshold": round(q75, 5),
        "mm_sinus_1_n": int((hi["mm_sinus"] == 1).sum()),
        "mm_sinus_0_unlabeled_n": int(len(unlab)),
        "mm_sinus_0_unlabeled_pct": round(100.0 * float(len(unlab) / max(len(hi), 1)), 2),
        "high_q4_mm_paced_n": int((hi["mm_paced"] == 1).sum()),
        "high_q4_mm_af_afl_n": int((hi["mm_af_afl"] == 1).sum()),
        "unlabeled_paced_only_n": int(((unlab["mm_paced"] == 1) & (unlab["mm_af_afl"] == 0)).sum()),
        "unlabeled_af_only_n": int(((unlab["mm_paced"] == 0) & (unlab["mm_af_afl"] == 1)).sum()),
        "unlabeled_both_paced_and_af_n": int(((unlab["mm_paced"] == 1) & (unlab["mm_af_afl"] == 1)).sum()),
        "unlabeled_neither_paced_nor_af_n": int(((unlab["mm_paced"] == 0) & (unlab["mm_af_afl"] == 0)).sum()),
        "unlabeled_normal_ecg_n": int((unlab["mm_normal_ecg"] == 1).sum()),
    }
    print("  High-Q4 mm_sinus audit:", json.dumps(sinus_audit, indent=2), flush=True)

    out_j = sanitize_json({
        "elapsed_sec": round(time.time() - t0, 2),
        "mimic_pure8pc_stage3": mimic_pure8pc_s3,
        "table2_closer_comparators": t2_rows,
        "vitaldb_observability": v_obs,
        "mimic_kdigo_uo_summary": k_obs,
        "high_q4_sinus_audit": sinus_audit,
    })
    (OUT_JSON / "v12_4_pure8pc_and_observability_audits.json").write_text(json.dumps(out_j, indent=2) + "\n", encoding="utf-8")
    del E_m
    gc.collect()
    return out_j


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Study43 V12.4 complete forensic recomputation suite")
    ap.add_argument("--parts", type=str, default="5,4,3,2,1", help="Comma-separated part numbers to run (default: 5,4,3,2,1)")
    args = ap.parse_args()
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    runners = {
        "5": run_part5_pure8pc_and_observability_audits,
        "4": run_part4_ecg_clock_skew_sensitivity,
        "3": run_part3_mimic_temporal_noncrossing,
        "2": run_part2_blockreg_8distinct_and_logs,
        "1": run_part1_unified_blockweight_did,
    }
    t0 = time.time()
    print(f"=== STUDY43 V12.4 COMPLETE FORENSIC RECOMPUTATION SUITE (parts={parts}) ===", flush=True)
    for p in parts:
        runners[p]()
    print(f"\n=== REQUESTED V12.4 FORENSIC RECOMPUTATIONS COMPLETE IN {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
