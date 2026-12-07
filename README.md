# ECG Embedding Dimensionality and Late Fusion in Surgical Handover Risk Prediction

Reproducible analysis code, harmonized pure 8-PC ECGFounder probe pipeline, locked hyperparameter/gating configurations, Firth penalized-likelihood & R `sandwich` HC3 verification scripts, extended calibration-gate (`gamma in [0, 5.0]`) boundary audits, dimensionality sensitivity sweeps (`k = 4–64`), 7-figure R publication pipeline, and strictly non-patient aggregate results accompanying:

> **ECG Embedding Dimensionality and Late Fusion in Surgical Handover Risk Prediction: A Dual-Cohort Benchmark**

## Authors & Affiliation

Zhijie Shan† (ORCID: [0009-0000-1058-196X](https://orcid.org/0009-0000-1058-196X)), Xiaoyu Hu†, Jiabei Wu, Jiuxiu Hu, Leilei Chen* (ORCID: [0009-0002-7196-7895](https://orcid.org/0009-0002-7196-7895))  
Department of Cardiology, The First Affiliated Hospital of Nanjing Medical University (Jiangsu Province Hospital), No. 300 Guangzhou Road, Gulou District, Nanjing 210029, Jiangsu, China  
*Corresponding author: Leilei Chen, MD, PhD (`leileichen@njmu.edu.cn`)*

## Repository Contents (`v2.0.2`)

### 1. Cohort Construction & Base Modeling (`scripts/`)
- `scripts/01_build_clean_mimic_handover_cohort.py` — MIMIC-IV v3.1 + MIMIC-IV-ECG v1.0 open cardiac-surgery 24-h ICU handover cohort purification (`N = 5,617` unique patients; 44-code ICD-9 open allowlist + ICD-10-PCS `02*` open-approach `'0'`; strict `charttime <= T0` & `storetime <= T0`; strictly in-ICU `[intime, T0]` ECGs).
- `scripts/02_build_clean_vitaldb_handover_cohort.py` — VitalDB noncardiac emergence cohort purification (`N = 5,149` primary 500-Hz ECG / `5,167` all-comers; complete ESRD/dialysis/kidney-transplant exclusion; strict `opend - 1.0 s` Lead-II ECG truncation).
- `scripts/03_run_dual_cohort_handover_modeling.py` — Nested Stages 0–3, hyperparameter-matched comparators (`4–64 PC`, `64-PC XGB-only`, `Ungated 8-PC`), and late stacking.
- `scripts/10_run_ab_strengthening_audits.py` — Locked 5-fold single-thread CPU latency replay (`46.66 ms` median across 200 raw MIMIC-IV WFDB strips, zero GPU, zero runtime errors), vasopressor stratification, and paired decision-curve net-benefit bootstraps.
- `scripts/17_run_b1_b2_revisions.py` — Hyperparameter-matched PCA dimensionality sweep (`k in {4, 8, 16, 32, 64}`) and interpretability profiling.

### 2. Harmonized Pure 8-PC SSOT, Sparse-Data Verification & Figure Pipeline (`scripts_v10/`)
- `scripts_v10/v10_01_recompute_pure8pc_ssot.py` — Harmonized pure 8-PC ECGFounder probe (zero explicit HRV/drift in VitalDB; outer 5-fold cross-fitting with nested inner 4-fold `C` tuning), unified-seed (`seed = 42`) 2,000-replicate cluster bootstraps with 4-contrast Holm–Bonferroni correction, extended `gamma in [0, 5.0]` 200-bootstrap gate audit, 4-arm VitalDB HR/HRV ablation, external HRV descriptor audit, and exact Firth penalized logistic regression (profile 95% CIs & chi-square PLRTs) with all-covariate sensitivity checks.
- `scripts_v10/v10_stats_helpers.py` — Exact analytic Jeffreys-prior Firth solver (verified against finite differences to `< 6e-9`), profile penalized-likelihood CIs, MLE HC3 variance, and unified-seed paired cluster bootstrap routines.
- `scripts_v10/v10_01b_verify_hc3_in_R.R` — Independent R 4.5.1 `sandwich::vcovHC(..., type="HC3")` cross-verification across all four pooled out-of-training normotensive strata (`±HR`; max CI discrepancy `< 1e-4`).
- `scripts_v10/v10_01c_print_ssot_digest.py` — Compact SSOT digest verifier printing locked headline statistics.
- `scripts_v10/v10_02_build_all_7_figures_v10.R` & `v10_02b_build_contact_sheets.py` — Reproducible R (`ggplot2`/`patchwork`/`ragg`/`svglite`) generation of Graphical Abstract, Figures 1–4, and Supplementary Figures S1–S2 (`.pdf`, `.svg`, `_600dpi.png`) plus color/grayscale contact sheets.
- `scripts_v10/v10_04_build_docx_and_verify.py` & `v10_verified_references.json` — Automated sequential Vancouver citation compiler (`1..47`), clean-room compliance gate, and self-consistent SHA-256 manifest builder.
- `run_v10_windows_recompute.bat` — Single-threaded (`OMP/OPENBLAS/MKL_NUM_THREADS=1`) Windows end-to-end reproduction runner.

### 3. Locked Configurations & Non-Patient Aggregate Results
- `configs/locked_hyperparameters_and_gating.json` — Frozen hyperparameters, CV protocol, and gating configuration.
- `aggregate_results/` — Strictly non-patient aggregate tables, locked JSON SSOT (`MASTER_V10_PURE8PC_LOCKED.json`), R `sandwich` HC3 verification receipt (`V10_R_SANDWICH_HC3_CROSSCHECK.json`), compliance gate receipt (`V10_SUBMISSION_COMPLIANCE_RECEIPT.json`), and pure-aggregate figure summary CSV layers (`figure_summary_layers/`).

## Software Environment (Primary Recompute)

- **Python 3.11.13**: `numpy 2.1.3`, `pandas 2.2.3`, `scipy 1.15.3`, `scikit-learn 1.6.1`, `statsmodels 0.14.6` (single-threaded BLAS)
- **R 4.5.1**: `sandwich`, `lmtest`, `ggplot2`, `patchwork`, `ragg`, `svglite`, `scales`, `jsonlite`
- **CPU Latency Replay**: arm64 CPU, `PyTorch 2.9.0`, zero GPU

## Data Access & Governance (Zero Patient Data Included)

In strict compliance with the PhysioNet Credentialed Health Data Use Agreement (DUA) and VitalDB terms of use, **zero individual-level patient records, per-patient feature matrices, or raw waveforms are distributed in this repository**:

1. **MIMIC-IV v3.1 & MIMIC-IV-ECG v1.0**: Credentialed researchers with Collaborative Institutional Training Initiative (CITI) authorization and a signed PhysioNet DUA may obtain both datasets at <https://physionet.org> (DOIs `10.13026/kpb9-mt58` and `10.13026/4nqg-sb35`).
2. **VitalDB**: De-identified surgical biosignal and clinical tables (Seoul National University Hospital IRB H-1408-101-605) are publicly accessible at <https://vitaldb.net>.
3. **ECGFounder**: Frozen 1D-ResNet pretrained weights are obtained from the original authors (Li et al., *NEJM AI* 2025; doi:10.1056/aioa2401033).

## Archival Release

Tagged release `v2.0.2` aligns the public repository verbatim with the finalized submission package and is configured with `CITATION.cff` for archival DOI minting.
