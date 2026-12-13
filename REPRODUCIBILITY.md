# Reproducibility & Clean-Environment Execution Guide (Study43 V12.4 / `v3.3.0`)

## 1. Two-Tier Reproducibility Scope

- **Tier A — Fully Open, Zero-Credential Verification (No Patient Data Needed)**:
  1. **Standalone 5-Gate Governance Toolkit (`handover_dim_audit` v1.1.0)**: Runs end-to-end synthetic null-signal and strong-signal audits and passes all `10/10` strict `pytest -W error` unit/regression tests.
  2. **Publication Figure Rebuild (`scripts_v12/v12_02_build_all_8_figures_v12.R`)**: Rebuilds all 8 manuscript figures (Graphical Abstract, Figures 1–4, Supplementary Figures S1–S3) in PDF, SVG, and 600-DPI PNG directly from the de-identified, strictly aggregate CSV/JSON files (`max_rows <= 400`, zero patient-level rows).
- **Tier B — Credentialed Full Patient-Level Recomputation (PhysioNet MIMIC-IV v3.1 + MIMIC-IV-ECG v1.0 + MIMIC-IV-ECHO v0.1 + VitalDB Open Dataset)**:
  - Individual-level EHR records, waveforms, and per-patient predictions are NEVER redistributed (per PhysioNet Data Use Agreement).
  - Researchers with approved PhysioNet credentials can regenerate all intermediate cohort tables, machine-ECG metadata caches, 4-encoder embeddings, and locked aggregate JSON/CSVs using the complete dependency-closed script suite in `scripts_v12/` (and `scripts/` in GitHub).

## 2. Environment Setup

```bash
# Python >= 3.10 (verified on Python 3.11.13)
pip install -r requirements.txt
pip install -e ./handover_dim_audit

# Run all 10 toolkit tests with warnings promoted to errors
pytest -W error handover_dim_audit/tests/test_handover_dim_audit.py

# Run synthetic 5-gate CLI demonstration
python -m handover_dim_audit --demo --out-dir ./demo_audit_out
```

**R packages required for figure reproduction (verified on R 4.5.1)**:
`ggplot2`, `patchwork`, `dplyr`, `tidyr`, `readr`, `scales`, `jsonlite`, `ragg`, `svglite`, `grid`.

## 3. Clean-Directory Figure Reproduction (One Command)

`v12_02_build_all_8_figures_v12.R` automatically detects `Source_Data_Locked_Aggregates/` (submission ZIP), `aggregate_results/` (GitHub repo), or `05_LOCKED_TABLES_AND_RESULTS/` (internal workspace), and also accepts explicit CLI arguments or environment variables (`STUDY43_DATA_DIR`, `STUDY43_FIG_OUT_DIR`):

```bash
# From an unzipped submission package or GitHub clone root:
Rscript Reproducibility_Scripts/v12_02_build_all_8_figures_v12.R \
  --data-dir=./Source_Data_Locked_Aggregates \
  --out-dir=./rebuilt_figures_clean
```

## 4. Upstream Cohort & Cache Generation (Credentialed Environment)

Set environment variables pointing to your local credentialed dataset mounts (no drive letters are hardcoded):
- `STUDY43_WORKSPACE_ROOT`: root working directory containing `Study43_Local_Recompute_Data_Addon/`
- `MIMIC_PATIENTS_GZ`: path to `mimic-iv-3.1/hosp/patients.csv.gz` (read-only)
- `MIMIC_INPUTEVENTS_GZ`: path to `mimic-iv-3.1/icu/inputevents.csv.gz` (read-only)
- `STUDY43_MODELS_DIR`: path to downloaded frozen pretrained ECG checkpoints (ECGFounder 1-lead/12-lead, CODE 12-lead ResNet1d, HuBERT-ECG-small)

Pipeline order:
1. Cohort assembly: `scripts/01_build_clean_mimic_handover_cohort.py`, `scripts/02_build_clean_vitaldb_handover_cohort.py`, `scripts/03_run_dual_cohort_handover_modeling.py`
2. Machine-ECG cache & 4-encoder embeddings: `scripts_v12/r1_00_audit_lineage_and_joins.py`, `scripts_v12/r2_02a_extract_code_and_12lead_embeddings.py`, `scripts_v12/r2_02b_multi_encoder_benchmark.py`
3. Core dimensionality, supervised projection, machine-ECG, temporal & KDIGO/ECHO modules: `r1_01_equal_budget_dim_tuning.py`, `r1_02_supervised_proj_and_pure8pc.py`, `r1_03_machine_ecg_benchmark_and_mech.py`, `r1_04b_temporal_recalibration_rescue.py`, `r2_03_urine_kdigo_and_echo_lvef.py`
4. V12.x forensic recomputation suites: `v12_1_blockweight_xgb_audit.py`, `v12_1_leadtime_stratified_audit.py`, `v12_2_targeted_s2_computations.py`, `v12_2_1_forensic_closure_computations.py`, `v12_3_forensic_code_audit_closure.py`, `v12_4_forensic_recomputations.py`

## 5. Boundary Between `handover_dim_audit` and Full Manuscript Benchmarks

- `handover_dim_audit` is a lightweight, dependency-minimal audit package: Gate 2 fits fixed and tuned L2 logistic regression (no tree split-share telemetry) and Gate 3 fits a fixed-slope anchored logistic offset with a binary calibration-split on/off gate (`ΔLogLoss > eps`).
- Full manuscript benchmarks in `scripts_v12/` additionally evaluate XGBoost, LightGBM, OptBlend, BlockReg-LR, BlockWeight-XGB (with tree split-share tracking), 7-point/14-point `gamma` calibration grids, and 30-seed shuffle negative controls.
