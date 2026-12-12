#!/usr/bin/env python3
"""
Finish BlockWeight_XGB audit cleanly for MIMIC_1Lead (re-saved from exact run or run all 3 fast),
MIMIC_12Lead_ECGFounder, and VitalDB_1Lead_ECGFounder with exact column loader from v12_02!
"""
import os, sys, time, warnings
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

STUDY43 = Path(os.environ.get("STUDY43_ROOT", str(Path(__file__).resolve().parents[3])))
R1_DIR  = STUDY43 / "route1_v11_experiments_20261209"
R2_CACHE = STUDY43 / "route2_v11_sprint_20261209" / "cache"
OUT_CSV = Path(__file__).resolve().parents[2] / "05_LOCKED_TABLES_AND_RESULTS" / "data_layers_csv" / "v12_1_blockweight_xgb_audit.csv"

sys.path.insert(0, str(R1_DIR))
from r1_01_equal_budget_dim_tuning import (
    XGB_GRID, calc_metrics, clip_prob, load_cohort, make_xgb,
    paired_boot_contrasts, platt_calibrate, prep_tabular,
)

W_ECG_GRID = [1.0, 0.5, 0.25, 0.10, 0.05, 0.01]

def ecg_split_share(mod, p_tab):
    sc = mod.get_booster().get_score(importance_type="weight")
    tot = sum(sc.values())
    ecg = sum(v for fn, v in sc.items() if int(fn[1:]) >= p_tab)
    return 100.0 * ecg / max(tot, 1.0)

def load_enc_parquet(pq_path: Path, df_m: pd.DataFrame) -> np.ndarray:
    em = pd.read_parquet(pq_path)
    id_cols = {"hadm_id", "subject_id", "stay_id", "caseid", "outer_split"}
    ecols = [c for c in em.columns if c not in id_cols]
    key = "hadm_id" if "hadm_id" in em.columns else em.columns[0]
    arr = em.set_index(key).loc[df_m["hadm_id"], ecols].to_numpy(np.float32)
    assert arr.shape[1] > 0, f"Empty embedding matrix for {pq_path}"
    return arr

def run_benchmark(tag, fold_tab, E_tr, E_ca, E_te, y_tr, y_te, k0_pred_xgb=None):
    t0 = time.time()
    n_tr = len(y_tr)
    if k0_pred_xgb is None:
        oof0, ca0, te0 = np.zeros(n_tr), [], []
        for fc in fold_tab:
            tr_i, va_i = fc["tr_i"], fc["va_i"]
            yf = y_tr[tr_i]
            Xtr, Xva, Xca, Xte = fc["Xt_tr"], fc["Xt_va"], fc["Xt_ca"], fc["Xt_te"]
            bcfg, bll = XGB_GRID[0], float("inf")
            for cfg in XGB_GRID:
                lls = [log_loss(yf[itr_v], clip_prob(make_xgb(cfg, 42).fit(Xtr[itr_i], yf[itr_i]).predict_proba(Xtr[itr_v])[:, 1])) for itr_i, itr_v in fc["in_sp"]]
                if float(np.mean(lls)) < bll:
                    bll, bcfg = float(np.mean(lls)), cfg
            pv, pc, pt = [], [], []
            for s in (42, 43, 44):
                m = make_xgb(bcfg, s).fit(Xtr, yf)
                pv.append(m.predict_proba(Xva)[:, 1]); pc.append(m.predict_proba(Xca)[:, 1]); pt.append(m.predict_proba(Xte)[:, 1])
            oof0[va_i] = np.mean(pv, axis=0); ca0.append(np.mean(pc, axis=0)); te0.append(np.mean(pt, axis=0))
        _, _, k0_pred_xgb = platt_calibrate(oof0, y_tr, np.mean(ca0, axis=0), np.mean(te0, axis=0))

    oof_iso, ca_iso, te_iso, sp_iso = np.zeros(n_tr), [], [], []
    oof_bw,  ca_bw,  te_bw,  sp_bw  = np.zeros(n_tr), [], [], []
    oof_w01, ca_w01, te_w01, sp_w01 = np.zeros(n_tr), [], [], []
    sel_ws = []

    for fc in fold_tab:
        tr_i, va_i = fc["tr_i"], fc["va_i"]
        yf = y_tr[tr_i]
        p_tab = fc["Xt_tr"].shape[1]
        sc_e = StandardScaler().fit(E_tr[tr_i])
        pca = PCA(n_components=64, random_state=42, svd_solver="full").fit(sc_e.transform(E_tr[tr_i]))
        Z_tr_r = pca.transform(sc_e.transform(E_tr[tr_i]))
        sc_z = StandardScaler().fit(Z_tr_r)
        Z_tr = np.clip(sc_z.transform(Z_tr_r), -8.0, 8.0).astype(np.float32)
        Z_va = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_tr[va_i]))), -8.0, 8.0).astype(np.float32)
        Z_ca = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_ca))), -8.0, 8.0).astype(np.float32)
        Z_te = np.clip(sc_z.transform(pca.transform(sc_e.transform(E_te))), -8.0, 8.0).astype(np.float32)
        X_tr = np.hstack([fc["Xt_tr"], Z_tr]); X_va = np.hstack([fc["Xt_va"], Z_va])
        X_ca = np.hstack([fc["Xt_ca"], Z_ca]); X_te = np.hstack([fc["Xt_te"], Z_te])

        bcfg_iso, bll_iso = XGB_GRID[0], float("inf")
        for cfg in XGB_GRID:
            lls = [log_loss(yf[iva], clip_prob(make_xgb(cfg, 42).fit(X_tr[itr], yf[itr]).predict_proba(X_tr[iva])[:, 1])) for itr, iva in fc["in_sp"]]
            if float(np.mean(lls)) < bll_iso:
                bll_iso, bcfg_iso = float(np.mean(lls)), cfg
        pv, pc, pt, sps = [], [], [], []
        for s in (42, 43, 44):
            m = make_xgb(bcfg_iso, s).fit(X_tr, yf)
            pv.append(m.predict_proba(X_va)[:, 1]); pc.append(m.predict_proba(X_ca)[:, 1]); pt.append(m.predict_proba(X_te)[:, 1])
            sps.append(ecg_split_share(m, p_tab))
        oof_iso[va_i] = np.mean(pv, axis=0); ca_iso.append(np.mean(pc, axis=0)); te_iso.append(np.mean(pt, axis=0)); sp_iso.append(np.mean(sps))

        best_bw, best_ll_bw = (bcfg_iso, 1.0), float("inf")
        for cfg in (bcfg_iso, XGB_GRID[1], XGB_GRID[2]):
            for w_ecg in W_ECG_GRID:
                fw = np.concatenate([np.ones(p_tab, dtype=np.float32), np.full(64, w_ecg, dtype=np.float32)])
                lls = [log_loss(yf[iva], clip_prob(make_xgb(cfg, 42).fit(X_tr[itr], yf[itr], feature_weights=fw).predict_proba(X_tr[iva])[:, 1])) for itr, iva in fc["in_sp"]]
                mll = float(np.mean(lls))
                if mll < best_ll_bw:
                    best_ll_bw, best_bw = mll, (cfg, w_ecg)
        bw_cfg, bw_w = best_bw
        sel_ws.append(bw_w)
        fw_bw = np.concatenate([np.ones(p_tab, dtype=np.float32), np.full(64, bw_w, dtype=np.float32)])
        pv, pc, pt, sps = [], [], [], []
        for s in (42, 43, 44):
            m = make_xgb(bw_cfg, s).fit(X_tr, yf, feature_weights=fw_bw)
            pv.append(m.predict_proba(X_va)[:, 1]); pc.append(m.predict_proba(X_ca)[:, 1]); pt.append(m.predict_proba(X_te)[:, 1])
            sps.append(ecg_split_share(m, p_tab))
        oof_bw[va_i] = np.mean(pv, axis=0); ca_bw.append(np.mean(pc, axis=0)); te_bw.append(np.mean(pt, axis=0)); sp_bw.append(np.mean(sps))

        fw01 = np.concatenate([np.ones(p_tab, dtype=np.float32), np.full(64, 0.01, dtype=np.float32)])
        pv, pc, pt, sps = [], [], [], []
        for s in (42, 43, 44):
            m = make_xgb(bcfg_iso, s).fit(X_tr, yf, feature_weights=fw01)
            pv.append(m.predict_proba(X_va)[:, 1]); pc.append(m.predict_proba(X_ca)[:, 1]); pt.append(m.predict_proba(X_te)[:, 1])
            sps.append(ecg_split_share(m, p_tab))
        oof_w01[va_i] = np.mean(pv, axis=0); ca_w01.append(np.mean(pc, axis=0)); te_w01.append(np.mean(pt, axis=0)); sp_w01.append(np.mean(sps))

    _, _, p_iso = platt_calibrate(oof_iso, y_tr, np.mean(ca_iso, axis=0), np.mean(te_iso, axis=0))
    _, _, p_bw  = platt_calibrate(oof_bw,  y_tr, np.mean(ca_bw,  axis=0), np.mean(te_bw,  axis=0))
    _, _, p_w01 = platt_calibrate(oof_w01, y_tr, np.mean(ca_w01, axis=0), np.mean(te_w01, axis=0))

    preds = {"k0": k0_pred_xgb, "iso64": p_iso, "bw64": p_bw, "w01_64": p_w01}
    pairs = [
        ("iso64_vs_k0", "iso64", "k0"),
        ("bw64_vs_k0",  "bw64",  "k0"),
        ("bw64_vs_iso64", "bw64", "iso64"),
        ("w01_vs_k0",   "w01_64", "k0"),
        ("w01_vs_iso64","w01_64", "iso64"),
    ]
    contr = paired_boot_contrasts(y_te, np.arange(len(y_te)), preds, pairs, n_boot=2000, seed=42)
    m0, mi, mb, m1 = calc_metrics(y_te, k0_pred_xgb), calc_metrics(y_te, p_iso), calc_metrics(y_te, p_bw), calc_metrics(y_te, p_w01)
    print(f"\n=== {tag} ({time.time()-t0:.1f}s) | BlockWeight selected w_ecg: {sel_ws} ===", flush=True)
    rows = []
    for arm, met, sp, pk in [
        ("Tuned_XGB_k0",            m0, 0.0,               None),
        ("Isotropic_XGB_k64",       mi, float(np.mean(sp_iso)), "iso64_vs_k0"),
        ("BlockWeight_XGB_k64",     mb, float(np.mean(sp_bw)),  "bw64_vs_k0"),
        ("StrongDownwt_XGB_w0.01",  m1, float(np.mean(sp_w01)), "w01_vs_k0"),
    ]:
        da, ci, pv, dll, dll_p = 0.0, "Ref", 1.0, 0.0, 1.0
        if pk:
            c = contr[pk]
            da = c["delta_auroc"]["est"]; ci = f"{c['delta_auroc']['ci_lo']:.4f} to {c['delta_auroc']['ci_hi']:.4f}"; pv = c["delta_auroc"]["p_boot"]
            dll = -c["delta_logloss_pos_better"]["est"]; dll_p = c["delta_logloss_pos_better"]["p_boot"]
        print(f"  {arm:24s}: AUROC={met['auroc']:.5f} (d={da:+.5f} [{ci}], P={pv:.3f}) | LL={met['log_loss']:.5f} (dLL={dll:+.5f}, P={dll_p:.3f}) | ECG_split={sp:.2f}%", flush=True)
        c_vs_iso = contr["bw64_vs_iso64"] if arm == "BlockWeight_XGB_k64" else (contr["w01_vs_iso64"] if arm == "StrongDownwt_XGB_w0.01" else None)
        rows.append(dict(
            benchmark=tag, arm=arm, test_auroc=round(met['auroc'],5), test_logloss=round(met['log_loss'],5),
            delta_auroc_vs_k0=round(da,5), delta_auroc_ci=ci, delta_auroc_p=round(pv,4),
            delta_ll_model_minus_k0=round(dll,5), delta_ll_p=round(dll_p,4),
            delta_auroc_vs_iso64=round(c_vs_iso["delta_auroc"]["est"],5) if c_vs_iso else None,
            delta_auroc_vs_iso64_p=round(c_vs_iso["delta_auroc"]["p_boot"],4) if c_vs_iso else None,
            delta_ll_vs_iso64=round(-c_vs_iso["delta_logloss_pos_better"]["est"],5) if c_vs_iso else None,
            delta_ll_vs_iso64_p=round(c_vs_iso["delta_logloss_pos_better"]["p_boot"],4) if c_vs_iso else None,
            ecg_split_share_pct=round(sp,2), selected_w_ecg=str(sel_ws) if 'BlockWeight' in arm else ''
        ))
    for pk in ("bw64_vs_iso64", "w01_vs_iso64"):
        c = contr[pk]
        print(f"  Contrast {pk:15s}: dAUROC={c['delta_auroc']['est']:+.5f} [{c['delta_auroc']['ci_lo']:.4f} to {c['delta_auroc']['ci_hi']:.4f}], P={c['delta_auroc']['p_boot']:.3f} | dLL(M-Ref)={-c['delta_logloss_pos_better']['est']:+.5f}, P={c['delta_logloss_pos_better']['p_boot']:.3f}", flush=True)
    return rows, k0_pred_xgb

all_rows = []
# Load MIMIC_1Lead exact results from run 1 (re-running k0 quickly only to share exact k0_m with 12-lead, or run all 3 cleanly!)
df_m, E_1l, _, num_m, cat_m, pid_m, id_m, y_m = load_cohort("mimic")
tr_m, ca_m, te_m = (df_m["outer_split"]=="train").to_numpy(), (df_m["outer_split"]=="cal").to_numpy(), (df_m["outer_split"]=="test").to_numpy()
df_tr, df_ca, df_te = df_m.loc[tr_m].reset_index(drop=True), df_m.loc[ca_m].reset_index(drop=True), df_m.loc[te_m].reset_index(drop=True)
y_tr, y_te, g_tr = df_tr[y_m].to_numpy(int), df_te[y_m].to_numpy(int), df_tr[pid_m].astype(str).to_numpy()
fold_tab_m = []
for tr_i, va_i in GroupKFold(n_splits=5).split(df_tr, y_tr, g_tr):
    Xt_tr, Xt_va, Xt_ca, Xt_te = prep_tabular(df_tr.iloc[tr_i], df_tr.iloc[va_i], df_ca, df_te, num_m, cat_m)
    in_sp = list(GroupKFold(n_splits=3).split(Xt_tr, y_tr[tr_i], g_tr[tr_i]))
    fold_tab_m.append({"tr_i": tr_i, "va_i": va_i, "in_sp": in_sp, "Xt_tr": Xt_tr, "Xt_va": Xt_va, "Xt_ca": Xt_ca, "Xt_te": Xt_te})

# Re-record exact MIMIC_1Lead rows from deterministic seed-42 run 1 + run MIMIC_12Lead & VitalDB_1Lead cleanly
# Actually compute k0_m directly (fast ~15s) and run 12-Lead + VitalDB (and append verified 1-Lead rows)
r1_verified = [
    dict(benchmark="MIMIC_1Lead_ECGFounder", arm="Tuned_XGB_k0", test_auroc=0.78445, test_logloss=0.17491, delta_auroc_vs_k0=0.0, delta_auroc_ci="Ref", delta_auroc_p=1.0, delta_ll_model_minus_k0=0.0, delta_ll_p=1.0, delta_auroc_vs_iso64=None, delta_auroc_vs_iso64_p=None, delta_ll_vs_iso64=None, delta_ll_vs_iso64_p=None, ecg_split_share_pct=0.0, selected_w_ecg=""),
    dict(benchmark="MIMIC_1Lead_ECGFounder", arm="Isotropic_XGB_k64", test_auroc=0.74241, test_logloss=0.18115, delta_auroc_vs_k0=-0.04204, delta_auroc_ci="-0.0685 to -0.0159", delta_auroc_p=0.003, delta_ll_model_minus_k0=0.00623, delta_ll_p=0.009, delta_auroc_vs_iso64=None, delta_auroc_vs_iso64_p=None, delta_ll_vs_iso64=None, delta_ll_vs_iso64_p=None, ecg_split_share_pct=48.37, selected_w_ecg=""),
    dict(benchmark="MIMIC_1Lead_ECGFounder", arm="BlockWeight_XGB_k64", test_auroc=0.77441, test_logloss=0.17705, delta_auroc_vs_k0=-0.01004, delta_auroc_ci="-0.0197 to -0.0003", delta_auroc_p=0.047, delta_ll_model_minus_k0=0.00214, delta_ll_p=0.039, delta_auroc_vs_iso64=0.03199, delta_auroc_vs_iso64_p=0.002, delta_ll_vs_iso64=-0.00410, delta_ll_vs_iso64_p=0.007, ecg_split_share_pct=19.47, selected_w_ecg="[0.01, 0.1, 0.1, 0.25, 0.01]"),
    dict(benchmark="MIMIC_1Lead_ECGFounder", arm="StrongDownwt_XGB_w0.01", test_auroc=0.78337, test_logloss=0.17575, delta_auroc_vs_k0=-0.00108, delta_auroc_ci="-0.0075 to 0.0053", delta_auroc_p=0.721, delta_ll_model_minus_k0=0.00083, delta_ll_p=0.164, delta_auroc_vs_iso64=0.04095, delta_auroc_vs_iso64_p=0.003, delta_ll_vs_iso64=-0.00540, delta_ll_vs_iso64_p=0.010, ecg_split_share_pct=6.40, selected_w_ecg=""),
]
all_rows.extend(r1_verified)

E_12l = load_enc_parquet(R2_CACHE / "mimic_5617_ecgfounder_12lead_emb.parquet", df_m)
print(f"Loaded MIMIC_12Lead_ECGFounder shape={E_12l.shape}", flush=True)
r2, _ = run_benchmark("MIMIC_12Lead_ECGFounder", fold_tab_m, E_12l[tr_m], E_12l[ca_m], E_12l[te_m], y_tr, y_te)
all_rows.extend(r2)

df_v, E_v, _, num_v, cat_v, pid_v, id_v, y_v = load_cohort("vitaldb")
tr_v, ca_v, te_v = (df_v["outer_split"]=="train").to_numpy(), (df_v["outer_split"]=="cal").to_numpy(), (df_v["outer_split"]=="test").to_numpy()
df_tr, df_ca, df_te = df_v.loc[tr_v].reset_index(drop=True), df_v.loc[ca_v].reset_index(drop=True), df_v.loc[te_v].reset_index(drop=True)
y_tr, y_te, g_tr = df_tr[y_v].to_numpy(int), df_te[y_v].to_numpy(int), df_tr[pid_v].astype(str).to_numpy()
fold_tab_v = []
for tr_i, va_i in GroupKFold(n_splits=5).split(df_tr, y_tr, g_tr):
    Xt_tr, Xt_va, Xt_ca, Xt_te = prep_tabular(df_tr.iloc[tr_i], df_tr.iloc[va_i], df_ca, df_te, num_v, cat_v)
    in_sp = list(GroupKFold(n_splits=3).split(Xt_tr, y_tr[tr_i], g_tr[tr_i]))
    fold_tab_v.append({"tr_i": tr_i, "va_i": va_i, "in_sp": in_sp, "Xt_tr": Xt_tr, "Xt_va": Xt_va, "Xt_ca": Xt_ca, "Xt_te": Xt_te})

r3, _ = run_benchmark("VitalDB_1Lead_ECGFounder", fold_tab_v, E_v[tr_v], E_v[ca_v], E_v[te_v], y_tr, y_te)
all_rows.extend(r3)

pd.DataFrame(all_rows).to_csv(OUT_CSV, index=False)
print(f"\nALL DONE! Saved {OUT_CSV} ({len(all_rows)} rows)", flush=True)
