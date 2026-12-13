"""Strict pytest -W error unit & property test suite for handover_dim_audit."""
from __future__ import annotations

import numpy as np
import pandas as pd

from handover_dim_audit import (
    audit_dimensionality_and_shuffle,
    audit_gated_late_fusion_and_fallback,
    audit_split_isolation,
    audit_subgroup_fairness,
    audit_temporal_recalibration_roi,
    paired_cluster_bootstrap,
)
from handover_dim_audit.cli import main as cli_main
from handover_dim_audit.demo import generate_synthetic_handover_cohort


def test_gate1_detects_patient_and_timestamp_leakage() -> None:
    splits = np.array(["train", "train", "cal", "test"])
    ok_groups = np.array([1, 2, 3, 4])
    t_idx = pd.to_datetime(["2025-01-01 10:00"] * 4)
    t_ok = pd.to_datetime(["2025-01-01 09:00"] * 4)
    r_pass = audit_split_isolation(splits, ok_groups, feature_times=t_ok, index_times=t_idx)
    assert r_pass["status"] == "PASS"

    # Inject cross-split patient overlap
    leak_groups = np.array([1, 2, 2, 4])
    r_leak_g = audit_split_isolation(splits, leak_groups, feature_times=t_ok, index_times=t_idx)
    assert r_leak_g["status"] == "FAIL"
    assert r_leak_g["cross_split_group_overlaps"]["cal_train"] == 1

    # Inject overlap involving non-standard split name (e.g., test_temporal)
    ext_splits = np.array(["train", "cal", "test_temporal"])
    ext_groups = np.array([10, 20, 10])
    r_ext = audit_split_isolation(ext_splits, ext_groups)
    assert r_ext["status"] == "FAIL"
    assert r_ext["cross_split_group_overlaps"]["test_temporal_train"] == 1

    # Inject post-index feature timestamp leak
    t_bad = pd.to_datetime(["2025-01-01 09:00", "2025-01-01 11:00", "2025-01-01 09:00", "2025-01-01 09:00"])
    r_leak_t = audit_split_isolation(splits, ok_groups, feature_times=t_bad, index_times=t_idx)
    assert r_leak_t["status"] == "FAIL"
    assert r_leak_t["post_index_timestamp_violations"] == 1

    # Inject NaT / missing timestamp (must fail by default)
    t_nat = pd.to_datetime(["2025-01-01 09:00", "2025-01-01 09:00", "2025-01-01 09:00", None])
    r_nat = audit_split_isolation(splits, ok_groups, feature_times=t_nat, index_times=t_idx)
    assert r_nat["status"] == "FAIL"
    assert r_nat["missing_timestamp_violations"] == 1


def test_gate2_separates_null_complexity_tax_from_strong_signal() -> None:
    df_n, Xt_n, Em_n, _ = generate_synthetic_handover_cohort(
        n_train=700, n_cal=200, n_test=350, d_tab=10, d_emb=96,
        modality_signal_strength=0.0, test_intercept_shift=0.0, seed=11,
    )
    sp = df_n["split"].to_numpy()
    tr, ca, te = sp == "train", sp == "cal", sp == "test"
    r_null = audit_dimensionality_and_shuffle(
        Xt_n[tr], Em_n[tr], df_n["y"].to_numpy()[tr], df_n["group_id"].to_numpy()[tr],
        Xt_n[ca], Em_n[ca], Xt_n[te], Em_n[te], df_n["y"].to_numpy()[te],
        k_grid=(0, 8, 32, 64), n_splits=4, shuffle_seeds=(1, 2),
    )
    # High-dimensional pure noise under fixed L2 must degrade performance
    assert r_null["worst_fixed_delta_auroc"] < -0.01

    df_s, Xt_s, Em_s, _ = generate_synthetic_handover_cohort(
        n_train=700, n_cal=200, n_test=350, d_tab=10, d_emb=64,
        modality_signal_strength=1.5, test_intercept_shift=0.0, seed=12,
    )
    sp2 = df_s["split"].to_numpy()
    tr2, ca2, te2 = sp2 == "train", sp2 == "cal", sp2 == "test"
    r_sig = audit_dimensionality_and_shuffle(
        Xt_s[tr2], Em_s[tr2], df_s["y"].to_numpy()[tr2], df_s["group_id"].to_numpy()[tr2],
        Xt_s[ca2], Em_s[ca2], Xt_s[te2], Em_s[te2], df_s["y"].to_numpy()[te2],
        k_grid=(0, 8, 32), n_splits=4, shuffle_seeds=(1, 2),
    )
    # Strong true modality signal must beat within-stratum shuffled negative control
    assert r_sig["max_real_minus_shuffle_tuned_auroc"] > 0.03


def test_gate3_exact_fallback_identity_and_signal_activation() -> None:
    df, _, Em, pb = generate_synthetic_handover_cohort(
        n_train=700, n_cal=250, n_test=350, d_emb=64,
        modality_signal_strength=1.4, test_intercept_shift=0.0, qc_fail_rate=0.15, seed=21,
    )
    sp = df["split"].to_numpy()
    tr, ca, te = sp == "train", sp == "cal", sp == "test"
    y = df["y"].to_numpy()
    g = df["group_id"].to_numpy()
    qc = df["modality_qc"].to_numpy()

    # Set QC-failed embeddings to NaN to verify exact fallback never crashes PCA/scaler
    Em_nan = Em.copy()
    Em_nan[qc == 0] = np.nan

    r = audit_gated_late_fusion_and_fallback(
        pb[tr], Em_nan[tr], qc[tr], y[tr], g[tr],
        pb[ca], Em_nan[ca], qc[ca], y[ca],
        pb[te], Em_nan[te], qc[te], y[te],
        n_pcs=8, n_splits=4,
    )
    assert r["status"] == "PASS"
    assert r["fallback_identity_exact"] is True
    assert r["fallback_max_abs_diff"] == 0.0
    assert r["fallback_n_test_qc0"] > 10
    assert r["cal_gate_activated"] is True
    assert r["test_metrics_cal_gated"]["auroc"] > r["test_metrics_base"]["auroc"] + 0.02


def test_gate4_prospective_recalibration_rescues_temporal_drift() -> None:
    rng = np.random.default_rng(7)
    n_adapt, n_eval = 500, 500
    lp_a = rng.normal(-1.8, 1.0, size=n_adapt)
    lp_e = rng.normal(-1.8, 1.0, size=n_eval)
    from scipy.special import expit

    # True incidence dropped markedly (-0.8 logit) in new temporal era
    ya = rng.binomial(1, expit(lp_a - 0.8))
    ye = rng.binomial(1, expit(lp_e - 0.8))
    pb_a = expit(lp_a)
    pb_e = expit(lp_e)
    # Uncalibrated noisy fused model (no recalibration)
    pf_e = expit(lp_e + rng.normal(0.0, 0.15, size=n_eval))

    r = audit_temporal_recalibration_roi(pb_a, ya, pb_e, pf_e, ye)
    assert r["status"] == "RECAL_PRIORITY"
    assert r["delta_ll_recal_minus_base"] < -0.005
    assert abs(r["eval_recal_tabular_only"]["citl"]) < abs(r["eval_base"]["citl"])


def test_gate5_low_event_suppression_and_paired_bootstrap() -> None:
    rng = np.random.default_rng(9)
    n = 300
    y = rng.binomial(1, 0.2, size=n)
    p1 = np.clip(0.15 + 0.25 * y + rng.normal(0, 0.08, size=n), 0.01, 0.99)
    p0 = np.clip(0.20 + 0.05 * y + rng.normal(0, 0.08, size=n), 0.01, 0.99)
    race = np.array(["Majority"] * 285 + ["TinyMinority"] * 15)

    r5 = audit_subgroup_fairness(y, p1, {"race": race}, min_events=10)
    tiny = [row for row in r5["rows"] if row["stratum"] == "TinyMinority"][0]
    assert tiny["status"] == "NE (<10 ev)"
    assert tiny["auroc"] is None

    boot = paired_cluster_bootstrap(y, np.arange(n), p1, p0, n_boot=200, seed=42)
    assert boot["delta_auroc"] > 0.10
    assert boot["delta_auroc_p"] < 0.05


def test_cli_demo_end_to_end(tmp_path) -> None:
    rc = cli_main(["--demo", "--out-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "demo_null_signal_audit.json").exists()
    assert (tmp_path / "demo_strong_signal_audit.md").exists()


def test_full_five_gate_orchestrator_forwards_strata() -> None:
    from handover_dim_audit.gates import run_full_five_gate_audit

    df, Xt, Em, pb = generate_synthetic_handover_cohort(
        n_train=300, n_cal=100, n_test=150, d_tab=8, d_emb=32,
        modality_signal_strength=0.0, test_intercept_shift=-0.3, qc_fail_rate=0.1, seed=99,
    )
    Em[df["modality_qc"].to_numpy() == 0] = np.nan
    res = run_full_five_gate_audit(
        df, Xt, Em, pb, k_grid=(0, 8, 16), n_pcs=4,
        subgroup_cols=("sex",), strata_col="sex", shuffle_seeds=(1, 2),
    )
    assert res["Gate1"]["status"] == "PASS"
    assert res["Gate3"]["fallback_identity_exact"] is True


def test_orchestrator_uses_test_temporal_split_for_gate4() -> None:
    from handover_dim_audit.gates import run_full_five_gate_audit

    df, Xt, Em, pb = generate_synthetic_handover_cohort(
        n_train=300, n_cal=100, n_test=150, d_tab=8, d_emb=32,
        modality_signal_strength=0.0, test_intercept_shift=-0.4, qc_fail_rate=0.05, seed=105,
    )
    # Carve out a dedicated 40-patient test_temporal split from the tail of test (zero patient overlap)
    te_idx = np.flatnonzero(df["split"].to_numpy() == "test")
    df_t = df.copy()
    df_t.loc[te_idx[-40:], "split"] = "test_temporal"

    res = run_full_five_gate_audit(
        df_t, Xt, Em, pb, k_grid=(0, 8, 16), n_pcs=4,
        subgroup_cols=("sex",), shuffle_seeds=(1, 2),
    )
    assert res["Gate1"]["status"] == "PASS"
    assert res["Gate4"]["eval_split_used"] == "test_temporal"
    assert res["Gate4"]["eval_n"] == 40
    assert res["Gate4"]["delta_ll_recal_minus_base"] is not None


def test_orchestrator_blocks_gate4_when_gate1_fails() -> None:
    from handover_dim_audit.gates import run_full_five_gate_audit

    df, Xt, Em, pb = generate_synthetic_handover_cohort(
        n_train=300, n_cal=100, n_test=150, d_tab=8, d_emb=32,
        modality_signal_strength=0.0, test_intercept_shift=-0.4, qc_fail_rate=0.05, seed=106,
    )
    te_idx = np.flatnonzero(df["split"].to_numpy() == "test")
    tr_idx = np.flatnonzero(df["split"].to_numpy() == "train")
    df_leak = df.copy()
    df_leak.loc[te_idx[-40:], "split"] = "test_temporal"
    # Inject 1 overlapping patient between train and test_temporal
    df_leak.loc[te_idx[-1], "group_id"] = df_leak.loc[tr_idx[0], "group_id"]

    res = run_full_five_gate_audit(
        df_leak, Xt, Em, pb, k_grid=(0, 8, 16), n_pcs=4,
        subgroup_cols=("sex",), shuffle_seeds=(1, 2),
    )
    assert res["Gate1"]["status"] == "FAIL"
    assert res["Gate1"]["cross_split_group_overlaps"]["test_temporal_train"] == 1
    assert res["Gate4"]["status"] == "BLOCKED_BY_GATE1_LEAKAGE"
    assert res["Gate4"]["delta_ll_recal_minus_base"] is None
    assert res["overall_status"] == "BLOCKED_BY_GATE1_LEAKAGE"


def test_gate5_returns_not_evaluated_when_subgroup_cols_missing() -> None:
    from handover_dim_audit.gates import run_full_five_gate_audit

    rng = np.random.default_rng(107)
    y = rng.binomial(1, 0.2, size=100)
    p = np.clip(0.2 + 0.1 * y, 0.05, 0.95)
    r5_empty = audit_subgroup_fairness(y, p, {})
    assert r5_empty["status"] == "NOT_EVALUATED"

    df, Xt, Em, pb = generate_synthetic_handover_cohort(
        n_train=250, n_cal=80, n_test=100, d_tab=8, d_emb=32,
        modality_signal_strength=0.0, seed=108,
    )
    res = run_full_five_gate_audit(
        df, Xt, Em, pb, k_grid=(0, 8), n_pcs=4,
        subgroup_cols=("missing_col_a", "missing_col_b"), shuffle_seeds=(1,),
    )
    assert res["Gate5"]["status"] == "NOT_EVALUATED"
    assert res["Gate5"]["missing_subgroup_cols"] == ["missing_col_a", "missing_col_b"]
