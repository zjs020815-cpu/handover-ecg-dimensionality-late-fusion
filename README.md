# Validating Dimensionality Control for Frozen ECG Foundation Embeddings Across Three Hospital Systems

Dependency-closed analysis code, upstream cohort/cache construction scripts, four-encoder multi-architecture benchmarking (`1-lead` and `native 12-lead ECGFounder`, Brazilian `CODE 12-lead ResNet1d`, `HuBERT-ECG-small` Transformer), **SHA-256 hash-locked five-cohort external confirmatory validation across three independent hospital systems (`N = 19,886` untouched patients, `3,272` events; four zero-overlap MIMIC-IV non-CVICU services [`12,899`] + UCI Medical Center MOVER third-hospital surgical handovers [`6,987`]; DerSimonian–Laird random-effects meta-analysis with cohort weights & leave-one-out sensitivity + `130` repeated patient-isolated splits)**, closer 8-PC comparators (`8-PC Direct Concatenation`, `8-PC Fixed γ = 1`, `MIMIC-IV Pure 8-PC`), equal-budget per-dimension retuning (`k = 0–256` & `1,024`-dim Ridge vs matched tabular-only Ridge `k = 0`), deduplicated 8-distinct-candidate `BlockReg_LR_8cfg` with per-fold logs, modality-differential `XGBoost` `feature_weights` (`BlockWeight_XGB`) with unified full-PCA (`svd_solver="full"`) 10-seed real-vs-shuffled DiD, 30-seed within-stratum shuffled-ECG negative controls, strict non-crossing calendar-bound temporal recalibration and MIMIC-IV-ECG clock-skew sensitivities, full-KDIGO (`SCr + UO`) and pre-T0 `MIMIC-IV-Echo` LVEF audits, portable 10-figure R publication pipeline built exclusively from strictly aggregate non-patient CSVs (`max 336` rows, zero patient records), and the standalone MIT-licensed **`handover_dim_audit` v1.1.0** five-gate diagnostic toolkit accompanying:

> **Validating Dimensionality Control for Frozen ECG Foundation Embeddings Across Three Hospital Systems**

## Authors, Affiliation & Funding

Zhijie Shan† (ORCID: [0009-0000-1058-196X](https://orcid.org/0009-0000-1058-196X)), Xiaoyu Hu†, Jiabei Wu, Jiuxiu Hu, Leilei Chen\* (ORCID: [0009-0002-7196-7895](https://orcid.org/0009-0002-7196-7895))  
Department of Cardiology, The First Affiliated Hospital of Nanjing Medical University (Jiangsu Province Hospital), No. 300 Guangzhou Road, Gulou District, Nanjing 210029, Jiangsu, China  
*Corresponding author: Leilei Chen, MD, PhD (`leileichen@njmu.edu.cn`)*  
*Funding: National Natural Science Foundation of China (Grant No. 82370341 to Leilei Chen).*

## Quickstart: Zero-Credential Verification & `handover_dim_audit` v1.1.0 (`v4.0.0`)

The installable, dependency-light (`numpy`, `pandas`, `scipy`, `scikit-learn`) Python package in [`handover_dim_audit/`](handover_dim_audit/) enforces five automated pre-deployment governance gates for multimodal clinical tabular + embedding models:

1. **Gate 1 — Split Isolation & Pre-T0 Leakage Audit** (`audit_split_isolation`) — pairwise overlap across all splits (including `test_temporal`), post-T0 timestamp checks, missing/`NaT` enforcement, and automatic blocking of Gate 4 (`BLOCKED_BY_GATE1_LEAKAGE`) whenever Gate 1 fails.
2. **Gate 2 — Fold-Internal Imputation, Full-SVD Dimensionality Sweep & Within-Stratum Shuffled-Modality Control** (`audit_dimensionality_and_shuffle`) — automatically flagged `FAIL_COMPLEXITY_TAX` in 3/5 untouched external cohorts including UCI Medical Center MOVER (`k = 0: 0.8366 -> k = 8: 0.8371 -> k = 64: 0.7888 [-0.0478]`).
3. **Gate 3 — Calibration-Gated Low-Dim Late Fusion & Bit-for-Bit QC-Fail Fallback Identity** (`audit_gated_late_fusion_and_fallback`) — fits strictly on `qc == 1` rows so `NaN` QC-fail embeddings never crash and revert with exact `max|p_fused - p_base| == 0.0`.
4. **Gate 4 — Out-of-Time Temporal Recalibration ROI vs Uncalibrated Multimodal Addition** (`audit_temporal_recalibration_roi`) — routes explicitly to `test_temporal` and enforces unified `Model - Reference` ΔLog-Loss sign convention.
5. **Gate 5 — TRIPOD+AI 2024 Subgroup Calibration Fairness** (`audit_subgroup_fairness`) — outputs exact Garwood 95% Poisson `O/E` CIs, suppresses `<10`-event strata as `NE`, and returns `NOT_EVALUATED` (never `PASS`) when subgroup columns are absent.

```bash
# Install locally or run directly from repository root
pip install -e ./handover_dim_audit

# 1. Run self-contained deterministic synthetic demo
python -W error -m handover_dim_audit --demo

# 2. Run full zero-warning test suite (10/10 tests pass under -W error)
python -W error -m pytest -W error handover_dim_audit/tests

# 3. Verify all locked aggregate tables and external protocol SHA-256 locks
python scripts_v12/v13_00_verify_all_aggregate_tables.py

# 4. Rebuild all 10 publication figures directly from non-patient aggregate CSVs (zero patient data required)
Rscript scripts_v12/v13_02_build_all_10_figures_v13.R --out-dir=./rebuilt_figures
```

## Pre-Registered SHA-256 Hash-Locked External Confirmatory Protocols (`N = 19,886`)

Both JSON validation protocols were cryptographically SHA-256 stamped **prior** to extracting any external cohorts, computing outcomes, or generating embeddings, and are archived verbatim under `aggregate_results/results_locked/`:
- `FROZEN_EXTERNAL_PROTOCOL.json` (`SHA-256 = 3f736e2c2676f3fe364ada4fdf53508e2fa7ad40f6fc0e955397761003c8fadb`): Four zero-overlap MIMIC-IV non-CVICU services (`E1–E4`, `N = 12,899`, `2,827` MAKE-30 events) × three frozen 12-lead encoders (`12-Lead ECGFounder`, `CODE 12-Lead ResNet1d`, `HuBERT-ECG-small`).
- `FROZEN_ROUTE2_MOVER_PROTOCOL.json` (`SHA-256 = e28d56390c6fe9e0af099e6e4907b7f7cdb643815157f6c5d3ca0b442d7a025c`): UCI Medical Center MOVER third-hospital surgical handover cohort (`E5`, `N = 6,987`, `445` primary AKI/death events; median ECG lead `2.54 min` pre-`OUT_OR_DTTM`, `1-Lead ECGFounder`, `0%` pretraining overlap).

## Repository Contents (`v4.0.0`)

- `handover_dim_audit/` — Standalone MIT-licensed v1.1.0 five-gate diagnostic package, CLI runner, and `pytest -W error` test suite (`10/10` passed).
- `REPRODUCIBILITY.md` & `requirements.txt` — Complete step-by-step reproduction guide and dependency pins.
- `scripts/` — Core discovery cohort construction (`VitalDB N = 5,149`, `MIMIC-IV CVICU N = 5,617`), strict pre-T0 boundary verification, and nested baseline modeling.
- `scripts_v12/` — Complete dependency-closed discovery & external confirmatory reproduction suite (`release v4.0.0`):
  - `external_confirmatory/` — Parameterized Python pipeline for building the 4 zero-overlap MIMIC-IV non-CVICU cohorts, streaming UCI MOVER 307-GB waveform archives with physical Nyquist/flatline QC filtering, executing blind confirmatory tests, and computing 5-cohort DerSimonian–Laird meta-analysis with cohort weights and complete leave-one-out sensitivity.
  - `v13_00_verify_all_aggregate_tables.py` — Zero-credential verification script checking privacy caps (`<= 400` rows), protocol SHA-256 locks, meta-analysis totals, and RFC-8259 JSON compliance.
  - `v13_02_build_all_10_figures_v13.R` — Portable R (`ggplot2`/`patchwork`/`ragg`/`svglite`) builder for Graphical Abstract, Main Figures 1–5, and Supplementary Figures S1–S4 (zero Type 3 fonts, zero missing glyphs).
  - `v13_verified_references.json` — Live-API verified 54-reference bibliography metadata (PubMed / CrossRef / DataCite / OpenAlex).
- `aggregate_results/` — Strictly non-patient aggregate CSV tables (`max 336` rows, zero individual patient records), frozen SHA-256 protocols, RFC-8259 JSON outputs, and `V13_SUBMISSION_COMPLIANCE_RECEIPT.json`.

## Data Access & Governance (Zero Patient Data Distributed)

In strict compliance with the PhysioNet Credentialed Health Data Use Agreement (DUA), VitalDB terms of use, and the UCI MOVER Data Use Agreement, **zero individual-level patient records, per-patient feature matrices, or raw waveforms are distributed in this repository**:

1. **MIMIC-IV v3.1, MIMIC-IV-ECG v1.0 & MIMIC-IV-Echo v1.0.1**: Accessible to CITI-credentialed investigators at <https://physionet.org> (DOIs `10.13026/kpb9-mt58`, `10.13026/4nqg-sb35`, and `10.13026/307c-mr50`).
2. **VitalDB**: De-identified surgical biosignal and clinical registry (Seoul National University Hospital IRB H-1408-101-605) at <https://vitaldb.net>.
3. **UCI Medical Center MOVER**: De-identified perioperative EHR and waveform repository (Samad et al., *JAMIA Open* 2023; `10.1093/jamiaopen/ooad084`) accessible under institutional DUA at <https://mover.ics.uci.edu>.
4. **Pretrained Frozen ECG Encoders**: 1-lead & native 12-lead `ECGFounder` (Li et al., *NEJM AI* 2025), Brazilian `CODE 12-lead ResNet1d` (Lima et al., *Nat Commun* 2021; Zenodo `10.5281/zenodo.4892365`), and `HuBERT-ECG-small` (Coppola et al., *medRxiv* 2024; `10.1101/2024.11.14.24317328`; MIMIC-IV-ECG unlabeled SSL pretraining exposure transparently disclosed).

## Archival Release

Tagged release **`v4.0.0`** matches the finalized V13 manuscript (*npj Digital Medicine* primary & CMPB synced backup), 10 figures (Graphical Abstract, Main Figures 1–5, Supplementary Figures S1–S4), strictly aggregate summary tables (zero patient rows), SHA-256 hash-locked external protocols, dependency-closed scripts, and MIT-licensed `handover_dim_audit` v1.1.0 toolkit verbatim, with `CITATION.cff` configured for archival DOI minting.
