# Reproducibility Guide — Study43 V14.2 (`v4.2.0`)

This repository distributes **zero patient-level rows** (`max_csv_rows <= 400` across all aggregate CSVs). Every published aggregate table, meta-analysis estimate, and multi-panel publication figure can be verified or rebuilt locally without clinical database credentials.

## 1. Environment Setup (Python 3.11+ & R 4.4+)

```bash
pip install -r requirements.txt
pip install -e ./handover_dim_audit
```

Required R packages for figure regeneration: `ggplot2`, `dplyr`, `tidyr`, `readr`, `patchwork`, `scales`, `stringr`, `grid`.

## 2. Automated Verification & Unit Tests (Zero Credentials Required)

```bash
# Run bundled pre-deployment audit toolkit tests (strict zero-warning mode)
pytest -W error handover_dim_audit/tests

# Run portable static + LIVE RECOMPUTATION verifier (independently recomputes
# DerSimonian-Laird, Modified Knapp-Hartung df=k-1, t_{df=k-2} prediction intervals,
# 4-cohort Holm-adjusted P values, and LVEF <= 40% cardiac positive-control 10-split stability)
python scripts_v12/v14_00_verify_all_aggregate_tables.py

# Regenerate all 11 publication figures (PDF, SVG, 600-DPI PNG)
Rscript scripts_v12/v14_02_build_all_10_figures_v14.R
```

## 3. End-to-End Clinical Cohort Rebuilds (Credentialed Data Access)

- **Discovery cohorts** (`N = 10,766`): VitalDB (`https://vitaldb.net`) and MIMIC-IV v3.1 + MIMIC-IV-ECG v1.0 (`PhysioNet`, credentialed access; ICD-9 `30500` alcohol-abuse coding fix applied in `01_build_clean_mimic_handover_cohort.py`).
- **External modeling-rule validation cohorts** (`N = 19,886`):
  - Four non-CVICU MIMIC-IV v3.1 services (`E1–E4`, `N = 12,899`, zero subject overlap with CVICU; clean prior-admission comorbidity extraction in `external_confirmatory/01_build_route1_noncvicu_cohorts.py`).
  - Independent external hospital UCI Medical Center MOVER cohort (`E5`, `N = 6,987`; `https://mover.ics.uci.edu`, signed DUA; all 10 undated `patient_history.csv` comorbidities excluded from primary modeling; unified discovery-matched post-PCA z-standardization clipped to ±8 in `external_confirmatory/v14_02_test_unified_scaling_and_clean_e5.py`).
- **Concurrent high-signal cardiac positive control** (`n = 2,930`, `419` events with `LVEF <= 40%`): MIMIC-IV discovery linked to resting pre-handover MIMIC-IV-Echo v1.0.1 (`scripts_v12/v14_2_01_cardiac_positive_control_lvef.py`).
