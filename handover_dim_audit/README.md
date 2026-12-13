# `handover_dim_audit` (v1.1.0)

**A Lightweight 5-Gate Governance & Dimensionality Audit Toolkit for Multimodal Clinical Foundation-Model Fusion**

`handover_dim_audit` operationalizes the methodological safeguards introduced in our two-cohort perioperative/cardiac ICU handover study (MIMIC-IV & VitalDB):

1. **Gate 1 — Split & Timestamp Leakage Isolation**: Asserts zero patient-level overlap across ALL outer splits (including custom splits such as `test_temporal`), plus optional pre-index (`feature_time <= index_time`) timestamp enforcement (missing `NaT` timestamps fail by default). If Gate 1 fails, downstream Gate 4 recommendations are automatically blocked (`BLOCKED_BY_GATE1_LEAKAGE`).
2. **Gate 2 — Dimensionality-vs-Events Stress Test & Shuffled-Modality Negative Control**: Sweeps concatenated embedding dimensions `k` alongside `r = k / N_events,train` and a within-stratum shuffled-modality negative control (`svd_solver="full"` for both real and shuffled) to separate true predictive signal from the high-dimensional **complexity tax**.
3. **Gate 3 — Calibration-Gated Offset Late Fusion & Exact Fallback Identity**: Fits fold-internal cross-fitted low-dimensional modality scalar scores (`s_mod`), applies a fixed-slope anchored logistic offset `a + logit(p_base) + gamma * s_mod` with a binary calibration-split gate (`ΔLogLoss > threshold`), and enforces exact bit-for-bit fallback (`p_fused == p_base`, even when failed-QC embeddings are `NaN`).
4. **Gate 4 — Temporal Recalibration ROI Benchmark**: Benchmarks 1-parameter tabular intercept recalibration (zero new sensors) against uncalibrated multimodal addition. When a `test_temporal` split (or custom `temporal_split`) is present, Gate 4 evaluates strictly on that temporal split and is blocked if Gate 1 failed.
5. **Gate 5 — TRIPOD+AI Subgroup Fairness & Low-Event Suppression**: Audits subgroup AUROC, O/E ratio, calibration-in-the-large (CITL), and calibration slope while suppressing low-event strata (`< 10 events`) as `NE (<10 ev)` and returning `NOT_EVALUATED` (never `PASS`) when requested subgroup columns are absent.

## Scope Boundary vs. Full Paper Benchmark Scripts

To keep `handover_dim_audit` fast and dependency-light (`numpy`, `pandas`, `scipy`, `scikit-learn` only), its standalone implementation intentionally differs from the full manuscript benchmark suite (`scripts_v12/`):

- **Gate 2 learner**: The standalone toolkit fits fixed and inner-CV L2 logistic regression across `k` (no gradient-boosted tree split-share telemetry). The full paper scripts (`r1_01_equal_budget_dim_tuning.py`, `v12_3_forensic_code_audit_closure.py`, `v12_4_forensic_recomputations.py`) additionally evaluate XGBoost, LightGBM, OptBlend, BlockReg-LR, BlockWeight-XGB (with exact tree split-share logging), and 30-seed shuffle negative controls.
- **Gate 3 gating rule**: The standalone toolkit fits an anchored fixed-slope offset (`b_base = 1`) with a binary calibration-split on/off gate (`ΔLogLoss > eps`). The full paper scripts (`r1_02_supervised_proj_and_pure8pc.py`, `v12_3_forensic_code_audit_closure.py`) evaluate the recalibrated 7-point (`gamma in [0, 1.25]`) and extended 14-point (`gamma in [0, 5.0]`) calibration-multiplier grids.

## Quick Start

```bash
# Install in editable mode
pip install -e .

# Run self-contained synthetic audit demo (null-signal complexity-tax regime + strong-signal positive regime)
python -m handover_dim_audit --demo --out-dir ./demo_audit_out

# Run all 10 unit & regression tests with warnings promoted to errors
pytest -W error
```
