#!/usr/bin/env python3
"""04_check_discovery_30500_delta.py: Exact impact of removing 6 ICD-9 30500 patients on Discovery CVICU locked test."""
from __future__ import annotations
import importlib, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(r".")
OUT_DIR = ROOT / "Study43_External_Confirmatory_V13" / "04_V14_FORENSIC_REAUDIT"
MIMIC_DIR = Path(r"E:\01_Clinical_ICU_Perioperative\03_MIMIC_IV_v3.1")
sys.path.insert(0, str(ROOT / "github_repo_sync" / "scripts_v12"))
m1 = importlib.import_module("r1_01_equal_budget_dim_tuning")

df, E_mat, valid_ecg, num_cols, cat_cols, pid_col, id_col, y_col = m1.load_cohort("mimic")
# Identify exact 6 30500-only hadm_ids
dsids = set(df["subject_id"].unique())
disc_t = pd.read_parquet(ROOT / "Study43_Local_Recompute_Data_Addon" / "mimic" / "mimic_handover_clean_master.parquet", columns=["subject_id", "hadm_id", "admittime"])
diag = pd.read_csv(MIMIC_DIR / "hosp/diagnoses_icd.csv.gz", usecols=["subject_id", "hadm_id", "icd_code", "icd_version"], dtype={"subject_id": "int64", "hadm_id": "int64", "icd_code": "string", "icd_version": "int8"})
diag = diag[diag["subject_id"].isin(dsids)].copy()
diag["clean_code"] = diag["icd_code"].fillna("").str.upper().str.replace(".", "", regex=False)
adm = pd.read_csv(MIMIC_DIR / "hosp/admissions.csv.gz", usecols=["subject_id", "hadm_id", "admittime"], parse_dates=["admittime"])
adm = adm[adm["subject_id"].isin(dsids)].copy()
diag = diag.merge(adm.rename(columns={"admittime": "dx_admit"}), on=["subject_id", "hadm_id"], how="left")
prior = diag.merge(disc_t.rename(columns={"hadm_id": "index_hadm", "admittime": "index_admit"}), on="subject_id", how="inner")
prior["index_admit"] = pd.to_datetime(prior["index_admit"])
prior = prior[prior["dx_admit"] < prior["index_admit"]].copy()
m_clean = ((prior["icd_version"] == 9) & prior["clean_code"].str.startswith(("3051", "V1582"))) | ((prior["icd_version"] == 10) & prior["clean_code"].str.startswith(("F17", "Z720")))
clean_h = set(prior.loc[m_clean, "index_hadm"].unique())

def eval_fixed70_30(df_in: pd.DataFrame) -> dict[str, float]:
    tr_m = (df_in["outer_split"] == "train").to_numpy()
    ca_m = (df_in["outer_split"] == "cal").to_numpy()
    te_m = (df_in["outer_split"] == "test").to_numpy()
    df_tr, df_ca, df_te = df_in.loc[tr_m].reset_index(drop=True), df_in.loc[ca_m].reset_index(drop=True), df_in.loc[te_m].reset_index(drop=True)
    y_tr, y_te = df_tr[y_col].to_numpy(int), df_te[y_col].to_numpy(int)
    g_tr = df_tr[pid_col].astype(str).to_numpy()
    E_tr, E_ca, E_te = E_mat[tr_m], E_mat[ca_m], E_mat[te_m]
    v_tr, v_ca, v_te = valid_ecg[tr_m], valid_ecg[ca_m], valid_ecg[te_m]
    gkf = GroupKFold(n_splits=5)
    out = {}
    for k in (0, 8, 64):
        oof_p = np.zeros(len(y_tr)); te_p = np.zeros(len(y_te))
        for fi, (ti, vi) in enumerate(gkf.split(df_tr, y_tr, g_tr)):
            Xt_tr, Xt_va, Xt_ca, Xt_te = m1.prep_tabular(df_tr.iloc[ti], df_tr.iloc[vi], df_ca, df_te, num_cols, cat_cols)
            if k == 0:
                X1, Xv, Xe = Xt_tr, Xt_va, Xt_te
            else:
                mok = v_tr[ti] == 1
                sce = StandardScaler().fit(E_tr[ti][mok])
                pca = PCA(n_components=64, random_state=42, svd_solver="full").fit(sce.transform(E_tr[ti][mok]))
                scz = StandardScaler().fit(pca.transform(sce.transform(E_tr[ti][mok])))
                def _p(Es, vs):
                    z = np.zeros((len(Es), k), dtype=np.float32)
                    if (vs == 1).any():
                        z[vs == 1] = np.clip(scz.transform(pca.transform(sce.transform(Es[vs == 1])))[:, :k], -8, 8)
                    return z
                X1, Xv, Xe = np.hstack([Xt_tr, _p(E_tr[ti], v_tr[ti])]), np.hstack([Xt_va, _p(E_tr[vi], v_tr[vi])]), np.hstack([Xt_te, _p(E_te, v_te)])
            X1c, Xvc, Xec = np.clip(X1, -8, 8), np.clip(Xv, -8, 8), np.clip(Xe, -8, 8)
            yf = y_tr[ti]
            px_v = np.zeros(len(vi)); px_e = np.zeros(len(y_te))
            for sd in (42, 43, 44):
                xm = m1.make_xgb(m1.XGB_GRID[0], sd + 10 * fi)
                xm.fit(X1, yf)
                px_v += xm.predict_proba(Xv)[:, 1] / 3.0
                px_e += xm.predict_proba(Xe)[:, 1] / 3.0
            lm = LogisticRegression(C=0.25, solver="lbfgs", max_iter=1000).fit(X1c, yf)
            oof_p[vi] = 0.7 * px_v + 0.3 * lm.predict_proba(Xvc)[:, 1]
            te_p += (0.7 * px_e + 0.3 * lm.predict_proba(Xec)[:, 1]) / 5.0
        _, _, cal_te = m1.platt_calibrate(oof_p, y_tr, te_p, te_p)
        out[f"k{k}_auroc"] = round(float(roc_auc_score(y_te, cal_te)), 5)
        out[f"k{k}_ll"] = round(float(log_loss(y_te, cal_te)), 5)
    return out

res_old = eval_fixed70_30(df)
df_clean = df.copy()
df_clean["smoking"] = df_clean["hadm_id"].isin(clean_h).astype(int)
res_clean = eval_fixed70_30(df_clean)
print("DISCOVERY CVICU OLD (with 6x 30500):", res_old)
print("DISCOVERY CVICU CLEAN (no 30500)   :", res_clean)
print("DELTA (CLEAN - OLD)                :", {k: round(res_clean[k] - res_old[k], 5) for k in res_old})
