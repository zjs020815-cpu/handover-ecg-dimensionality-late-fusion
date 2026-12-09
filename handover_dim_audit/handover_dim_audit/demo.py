"""Synthetic handover cohort generator for self-contained verification & CLI demos."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


def generate_synthetic_handover_cohort(
    n_train: int = 900,
    n_cal: int = 300,
    n_test: int = 400,
    d_tab: int = 12,
    d_emb: int = 128,
    modality_signal_strength: float = 0.0,
    test_intercept_shift: float = -0.35,
    qc_fail_rate: float = 0.08,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a realistic clinical handover dataset with:
      - Strong tabular clinical predictors (`X_tab`)
      - High-dimensional correlated foundation-model embeddings (`E_mod`) with configurable true signal
      - Optional temporal calibration shift on cal/test
      - Realistic modality QC missingness (`modality_qc == 0`)
    """
    rng = np.random.default_rng(seed)
    n_tot = n_train + n_cal + n_test
    splits = np.array(["train"] * n_train + ["cal"] * n_cal + ["test"] * n_test)
    group_ids = np.arange(n_tot)

    X_tab = rng.normal(0.0, 1.0, size=(n_tot, d_tab))
    w_tab = np.linspace(0.65, 0.15, d_tab)

    # Correlated low-rank + isotropic embedding spectrum (realistic pretrained foundation encoder geometry)
    latent = rng.normal(0.0, 1.0, size=(n_tot, 8))
    loadings = rng.normal(0.0, 0.5, size=(8, d_emb))
    E_mod = latent @ loadings + rng.normal(0.0, 1.0, size=(n_tot, d_emb))

    shift = np.where(splits == "train", 0.0, test_intercept_shift)
    lin = -2.3 + X_tab @ w_tab + modality_signal_strength * (0.8 * latent[:, 0] - 0.5 * latent[:, 1]) + shift
    y = rng.binomial(1, expit(lin)).astype(np.int64)

    qc = (rng.uniform(0.0, 1.0, size=n_tot) >= qc_fail_rate).astype(np.int64)
    sex = np.where(rng.uniform(0.0, 1.0, size=n_tot) < 0.65, "Male", "Female")
    age_group = np.where(X_tab[:, 0] < -0.3, "<65", np.where(X_tab[:, 0] < 0.6, "65-74", ">=75"))
    # Include a tiny race stratum to demonstrate automatic NE (<10 ev) suppression
    race = rng.choice(["GroupA", "GroupB", "RareGroup"], size=n_tot, p=[0.78, 0.18, 0.04])

    base_t = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(n_tot), unit="h")
    feat_t = base_t - pd.to_timedelta(rng.integers(1, 24, size=n_tot), unit="h")

    # Fit cross-fitted tabular baseline probability p_base strictly inside training split
    tr_m = splits == "train"
    p_base = np.zeros(n_tot, dtype=np.float64)
    gkf = GroupKFold(n_splits=5)
    p_oth_l = []
    for ti, vi in gkf.split(X_tab[tr_m], y[tr_m], group_ids[tr_m]):
        clf = LogisticRegression(C=0.5, max_iter=1000).fit(X_tab[tr_m][ti], y[tr_m][ti])
        p_base[np.flatnonzero(tr_m)[vi]] = clf.predict_proba(X_tab[tr_m][vi])[:, 1]
        p_oth_l.append(clf.predict_proba(X_tab[~tr_m])[:, 1])
    p_base[~tr_m] = np.mean(p_oth_l, axis=0)

    df_meta = pd.DataFrame({
        "group_id": group_ids,
        "split": splits,
        "y": y,
        "modality_qc": qc,
        "sex": sex,
        "age_group": age_group,
        "race": race,
        "index_time": base_t,
        "feature_time": feat_t,
    })
    return df_meta, X_tab, E_mod, p_base
