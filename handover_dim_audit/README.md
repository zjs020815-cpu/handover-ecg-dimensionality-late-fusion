# `handover_dim_audit`

**A 5-Gate Governance & Dimensionality Audit Toolkit for Multimodal Clinical Foundation-Model Fusion**

`handover_dim_audit` operationalizes the methodological safeguards introduced in our two-cohort perioperative/cardiac ICU handover study (MIMIC-IV & VitalDB):

1. **Gate 1 — Split & Timestamp Leakage Isolation**: Asserts zero patient-level overlap across outer splits (`train`/`cal`/`test`) and inner CV folds, plus optional pre-index (`feature_time <= index_time`) timestamp enforcement.
2. **Gate 2 — Dimensionality-vs-Events Stress Test & Shuffled-Modality Negative Control**: Sweeps concatenated foundation-model embedding dimensions `k` alongside `r = k / N_events,train` and a within-stratum shuffled-modality negative control to separate true predictive signal from the high-dimensional **complexity tax** (which is often invisible in training-fold OOF CV).
3. **Gate 3 — Calibration-Gated Offset Late Fusion & Exact Fallback Identity**: Fits fold-internal cross-fitted modality scalar scores (`s_mod`), applies an anchored logistic offset `logit(p_base) + gamma * s_mod` gated strictly on an independent calibration split (`ΔLogLoss > threshold`), and enforces exact bit-for-bit fallback (`p_fused == p_base`) whenever modality QC fails or the modality is missing.
4. **Gate 4 — Prospective Recalibration ROI Benchmark**: Benchmarks 1-parameter tabular intercept recalibration (zero new sensors) against adding an uncalibrated new modality under temporal drift.
5. **Gate 5 — TRIPOD+AI Subgroup Fairness & Low-Event Suppression**: Audits subgroup AUROC, O/E ratio, calibration-in-the-large (CITL), and calibration slope while automatically flagging low-event strata (`< 10 events`) as `NE (<10 ev)`.

## Quick Start

```bash
# Run self-contained synthetic audit demo (weak-signal complexity-tax regime + strong-signal positive regime)
python -m handover_dim_audit --demo --out-dir ./demo_audit_out

# Run unit & property tests with warnings as errors
pytest -W error
```
