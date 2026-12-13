# When and Why Frozen High-Dimensional ECG Foundation Embeddings Degrade Surgical Handover Models: Multi-Encoder Evidence, Mitigation, and Five-Gate Governance

Dependency-closed analysis code, upstream cohort/cache construction scripts, four-encoder multi-architecture benchmarking (`1-lead` and `native 12-lead ECGFounder`, Brazilian `CODE 12-lead ResNet1d`, `HuBERT-ECG-small` Transformer), closer 8-PC comparators (`8-PC Direct Concatenation`, `8-PC Fixed γ = 1`, `MIMIC-IV Pure 8-PC`), equal-budget per-dimension retuning (`k = 0–256` & `1,024`-dim Ridge vs matched tabular-only Ridge `k = 0` across `XGBoost`, `LightGBM`, isotropic `L2-LR`, differential `BlockReg_LR` under both `28-cfg` and deduplicated 8-distinct-candidate `BlockReg_LR_8cfg` with per-fold selection logs, and `OptBlend`), modality-differential `XGBoost` `feature_weights` split-reallocation intervention (`BlockWeight_XGB`) with **unified full-PCA (`svd_solver="full"`) 10-seed real-vs-shuffled difference-in-differences (DiD)** exported identically across locked test, untouched calibration, and pooled out-of-train splits, unconstrained calibration-split stacking sensitivity, repeated 5×5 outer-split stability audit, events-vs-capacity scaling with unified full-PCA per-seed 30-seed within-stratum shuffled-ECG negative controls, MIMIC-IV ECG lead-time stratification and **device clock-skew (`<1 h`, `<2 h` test & full retrain) boundary sensitivities**, **strict non-crossing calendar-bound temporal recalibration sensitivity**, same-ECG 12-lead machine summary and `MIMIC-IV-Echo` LVEF exploratory normotensive dissection, full-KDIGO (`SCr + UO`) sensitivity analyses, portable 8-figure R publication pipeline built exclusively from strictly aggregate non-patient CSVs (max 320 rows, zero patient records), and the standalone MIT-licensed **`handover_dim_audit` v1.1.0** five-gate diagnostic toolkit accompanying:

> **When and Why Frozen High-Dimensional ECG Foundation Embeddings Degrade Surgical Handover Models: Multi-Encoder Evidence, Mitigation, and Five-Gate Governance**

## Authors, Affiliation & Funding

Zhijie Shan† (ORCID: [0009-0000-1058-196X](https://orcid.org/0009-0000-1058-196X)), Xiaoyu Hu†, Jiabei Wu, Jiuxiu Hu, Leilei Chen\* (ORCID: [0009-0002-7196-7895](https://orcid.org/0009-0002-7196-7895))  
Department of Cardiology, The First Affiliated Hospital of Nanjing Medical University (Jiangsu Province Hospital), No. 300 Guangzhou Road, Gulou District, Nanjing 210029, Jiangsu, China  
*Corresponding author: Leilei Chen, MD, PhD (`leileichen@njmu.edu.cn`)*  
*Funding: National Natural Science Foundation of China (Grant No. 82370341 to Leilei Chen).*

## Quickstart: `handover_dim_audit` v1.1.0 Five-Gate Governance Toolkit (`v3.3.0`)

The installable, dependency-light (`numpy`, `pandas`, `scipy`, `scikit-learn`) Python package in [`handover_dim_audit/`](handover_dim_audit/) enforces five automated pre-deployment governance gates for multimodal clinical tabular + embedding models:

1. **Gate 1 — Split Isolation & Pre-T0 Leakage Audit** (`audit_split_isolation`) — pairwise overlap across all unique splits (including `test_temporal`), post-T0 timestamp checks, missing/`NaT` timestamp enforcement, and automatic blocking of Gate 4 recommendations (`BLOCKED_BY_GATE1_LEAKAGE`) whenever Gate 1 fails.
2. **Gate 2 — Fold-Internal Imputation, Full-SVD Dimensionality Sweep & Configurable Within-Stratum Shuffled-Modality Negative Control** (`audit_dimensionality_and_shuffle`) — lightweight L2-logistic dimensionality & shuffle audit catching overload hidden from training CV (see `scripts_v12/` for full XGBoost/LightGBM/BlockReg/BlockWeight-XGB and 30-seed benchmarks).
3. **Gate 3 — Calibration-Gated Low-Dim Late Fusion & Bit-for-Bit QC-Fail Fallback Identity** (`audit_gated_late_fusion_and_fallback`) — fits strictly on `qc == 1` rows so `NaN` QC-fail embeddings never crash and revert with exact `max|p_fused − p_base| == 0.0`.
4. **Gate 4 — Out-of-Time Temporal Recalibration ROI vs Uncalibrated Multimodal Addition** (`audit_temporal_recalibration_roi`) — explicitly routes to `test_temporal` when present and enforces unified `Model − Reference` ΔLog-Loss sign convention.
5. **Gate 5 — TRIPOD+AI 2024 Subgroup Calibration Fairness** (`audit_subgroup_fairness`) — outputs exact Garwood 95% Poisson `O/E` CIs, suppresses `<10`-event strata as `NE`, and returns `NOT_EVALUATED` (never `PASS`) when requested subgroup columns are missing.

```bash
# Install locally or run directly from repository root
pip install -e ./handover_dim_audit

# Run self-contained deterministic synthetic demo (null-signal tax vs strong-signal pass)
python -W error -m handover_dim_audit --demo

# Run full zero-warning verification & regression test suite (10/10 tests pass under -W error)
python -W error -m pytest -W error handover_dim_audit/tests

# Rebuild all 8 publication figures directly from non-patient aggregate CSVs (zero patient data required)
Rscript scripts_v12/v12_02_build_all_8_figures_v12.R --out-dir=./rebuilt_figures
```

## Repository Contents (`v3.3.0`)

- `handover_dim_audit/` — Standalone MIT-licensed v1.1.0 five-gate diagnostic package, CLI runner, and `pytest -W error` test suite (`10/10` passed, zero warnings).
- `REPRODUCIBILITY.md` & `requirements.txt` — Complete step-by-step reproduction guide, dependency pins, and environment variable documentation.
- `scripts/` — Core cohort construction (`VitalDB N = 5,149`, `MIMIC-IV N = 5,617`), strict pre-T0 boundary verification, CPU replay latency benchmark (`46.66 ms` median across 200 MIMIC-IV WFDB records), and nested baseline modeling.
- `scripts_v12/` — Complete dependency-closed reproduction suite (`release v3.3.0`; internal manuscript/ZIP build tools excluded):
  - `r1_00_audit_lineage_and_joins.py`, `r1_01_equal_budget_dim_tuning.py`, `r1_02_supervised_proj_and_pure8pc.py`, `r1_03_machine_ecg_benchmark_and_mech.py`, `r1_04b_temporal_recalibration_rescue.py`, `r2_02a_extract_code_and_12lead_embeddings.py`, `r2_02b_multi_encoder_benchmark.py`, `r2_03_urine_kdigo_and_echo_lvef.py` — Upstream cohort/cache loaders, equal-budget sweeps, multi-encoder embedding extraction & benchmarking, full-KDIGO (`SCr + UO`), machine-ECG/ECHO linkage, and temporal recalibration scripts.
  - `v12_4_forensic_recomputations.py` — Unified full-PCA (`svd_solver="full"`) 10-seed `BlockWeight_XGB` real-vs-shuffled DiD across Test/Calibration/OOT, deduplicated 8-distinct-candidate `BlockReg_LR_8cfg` with per-fold logs, MIMIC-IV `patients.csv.gz` anchor-year audit & strict non-crossing calendar sensitivity, MIMIC-IV-ECG clock-skew (`<1 h`, `<2 h` test & full retrain) sensitivity, closer 8-PC comparators (`8-PC Direct Concat`, `8-PC Fixed γ = 1`, `MIMIC Pure 8-PC`), and VitalDB/`mm_sinus` observability audits.
  - `v12_3_forensic_code_audit_closure.py`, `v12_2_1_forensic_closure_computations.py`, `v12_2_targeted_s2_computations.py`, `v12_1_blockweight_xgb_audit.py`, `v12_1_leadtime_stratified_audit.py`, `v12_stats_helpers.py` — Unified full-PCA 30-seed shuffle & `OOF − Test` audit, locked Pure 8-PC `γ` boundary sensitivity, unconstrained stacking, 5×5 outer CV stability, ECG lead-time stratification, and analytic Jeffreys-prior Firth penalized logistic regression helpers.
  - `v12_02_build_all_8_figures_v12.R` — Portable R (`ggplot2`/`patchwork`/`ragg`/`svglite`) builder for Graphical Abstract, Figures 1–4, and Supplementary Figures S1–S3 (auto-detects `aggregate_results/` or accepts `--data-dir=`/`--out-dir=`; zero missing-glyph symbols, zero Type 3 fonts).
  - `v12_verified_references.json` — Live-API verified 52-reference bibliography metadata (PubMed / CrossRef / DataCite).
- `configs/` — Frozen hyperparameter, CV, and gating configuration.
- `aggregate_results/` — Strictly non-patient aggregate CSV tables (`max 320` rows, zero individual patient records) and RFC-8259 JSON outputs covering every table, sensitivity, and figure in the manuscript, plus `V12_SUBMISSION_COMPLIANCE_RECEIPT.json`.

## Data Access & Governance (Zero Patient Data Distributed)

In strict compliance with the PhysioNet Credentialed Health Data Use Agreement (DUA) and VitalDB terms of use, **zero individual-level patient records, per-patient feature matrices, or raw waveforms are distributed in this repository**:

1. **MIMIC-IV v3.1, MIMIC-IV-ECG v1.0 & MIMIC-IV-Echo v1.0.1**: Accessible to CITI-credentialed investigators at <https://physionet.org> (DOIs `10.13026/kpb9-mt58`, `10.13026/4nqg-sb35`, and `10.13026/307c-mr50`).
2. **VitalDB**: De-identified surgical biosignal and clinical registry (Seoul National University Hospital IRB H-1408-101-605) at <https://vitaldb.net>.
3. **Pretrained Frozen ECG Encoders**: 1-lead & native 12-lead `ECGFounder` (Li et al., *NEJM AI* 2025), Brazilian `CODE 12-lead ResNet1d` (Lima et al., *Nat Commun* 2021; Zenodo `10.5281/zenodo.4892365`), and `HuBERT-ECG-small` (Coppola et al., *npj Digit Med* 2025; MIMIC-IV-ECG unlabeled SSL pretraining exposure transparently disclosed).

## Archival Release

Tagged release **`v3.3.0`** matches the finalized V12.4 manuscript, 8 figures (Graphical Abstract, Figures 1–4, Supplementary Figures S1–S3), strictly aggregate summary tables (zero patient rows), dependency-closed scripts, and MIT-licensed `handover_dim_audit` v1.1.0 toolkit verbatim, with `CITATION.cff` configured for archival DOI minting.
