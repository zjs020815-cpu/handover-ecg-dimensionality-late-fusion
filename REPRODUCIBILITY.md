# Reproducibility Guide — Release `v5.0.0`

This repository distributes **zero patient-level rows** (`max_csv_rows <= 400` across all 97 aggregate CSVs; maximum 364 rows). Every published aggregate table, meta-analysis estimate, and multi-panel publication figure can be verified or rebuilt locally without clinical database credentials.

## 1. Environment Setup (Python 3.11+ & R 4.4+)

```bash
pip install -r requirements.txt
pip install -e ./handover_dim_audit
```

Required R packages for figure regeneration: `ggplot2`, `dplyr`, `tidyr`, `readr`, `patchwork`, `scales`, `stringr`, `grid`, `ragg`, `svglite`.

## 2. Automated Verification & Unit Tests (Zero Credentials Required)

```bash
# Run bundled pre-deployment audit toolkit tests (strict zero-warning mode)
pytest -W error handover_dim_audit/tests

# Run portable static + LIVE RECOMPUTATION verifier (independently recomputes
# DerSimonian-Laird, Modified Knapp-Hartung df=k-1, t_{df=k-2} prediction intervals,
# 4-cohort Holm-adjusted P values, 62 unrounded-SE external meta rows with SE=0 flags,
# exact unrounded 5-cohort g=1 delta log-loss meta, raw MOVER unit & per-LOINC audit,
# same-cohort n=2,930 paired two-task DiD, 50-split Full-D LF stability, and 18-model ICD-9 30500 audit)
python scripts_v12/v14_00_verify_all_aggregate_tables.py

# Regenerate all 12 publication figures (Graphical Abstract + Main Figs 1-6 + Supp Figs S1-S5; PDF, SVG, 600-DPI PNG)
Rscript scripts_v12/v14_3_04_build_all_12_figures_v14_3.R
```

## 3. End-to-End Clinical Cohort Rebuilds (Credentialed Data Access)

- **Discovery cohorts** (`N = 10,766`): VitalDB (`https://vitaldb.net`) and MIMIC-IV v3.1 + MIMIC-IV-ECG v1.0 (`PhysioNet`, credentialed access; ICD-9 `30500` alcohol-abuse coding fix audited across all 18 primary models in `scripts_v12/v14_3_03_mover_65_281_waveform_and_30500_audit.py`).
- **External modeling-rule validation cohorts** (`N = 19,901`, `3,262` events):
  - Four non-CVICU MIMIC-IV v3.1 services (`E1–E4`, `N = 12,899`, zero subject overlap with CVICU; clean prior-admission comorbidity extraction in `scripts_v12/external_confirmatory/01_build_route1_noncvicu_cohorts.py`).
  - Independent external hospital blood-only UCI Medical Center MOVER cohort (`E5`, `N = 7,002`, `435` primary and `70` severe events; `https://mover.ics.uci.edu`, signed DUA):
    - Strict Regenstrief blood-only LOINCs across all 11 laboratories (pre-OUT_OR and pre-IN_OR labs plus serum/plasma `2160-0`-only outcomes; zero name-substring fallbacks; `[0.1, 25.0]` mg/dL filter applied before aggregation) implemented in `scripts_v12/external_confirmatory/v14_4_01b_rebuild_clean_blood_mover_clinical.py` (with unified cohort spec in `03_build_mover_clinical_cohort.py`).
    - Read-only 3-shard waveform recovery of `15/72` newly eligible surgical patients across the `286.1-GiB` archive: `scripts_v12/external_confirmatory/v14_4_01a_scan_newly_eligible_waveforms.py`.
    - All 7 clean blood-only E5 modeling branches (including `E5_Clean_NoHist_PreInORLabs` and `E5_Clean_NoHist_Serum2160Only`) and downstream 5-cohort synthesis: `scripts_v12/external_confirmatory/v14_4_02_recompute_clean_e5_and_meta.py`.
    - Strictly non-patient `Measurement Units` audit (`6,893,638` all-MOVER / `820,685` E5 rows, 100.0% uniform units), per-LOINC event attribution (`7` urine `2161-8` + `6` body-fluid `12190-5` primary; `13` + `2` severe), S18B provenance, and exact unrounded `g = 1` Δlog-loss inputs archived in `results_locked/v14_4_1_mover_specimen_unit_and_event_attribution_audit.json`.
  - External Full-D Ridge calibration-gated late fusion (including 50-split Regimes A/B stability) and pure single-factor post-PCA z-standardization (`±8` clipping) isolation (identical `±8` tabular clip, 9-point grid, 4-fold inner CV): `scripts_v12/v14_3_02_external_fulld_and_singlefactor_scaling.py`.
- **Same-cohort paired two-task reversal, matched 94-event LVEF downsampling, discovery non-whitened PCA & block-variance scaling controls, MOVER attrition audit, and Table 5 multiplicity audit** (`n = 2,930`, `419` LVEF events, `157` AKI/MAKE events): Upstream MIMIC-IV-Echo v1.0.1 extraction (`scripts_v12/r2_00_feasibility_probe.py`), unified 9-point Ridge probe / paired within-patient DiD evaluation (`scripts_v12/v14_3_01_same_cohort_paired_and_unified_lvef.py`), discovery 3-arm scaling & MOVER `7,002 vs 25,727` attrition & BH/Holm audit (`scripts_v12/v15_0_01_stage0_empirical_closures.py`), and 4-core parallel matched 94-event LVEF downsampling across all 4 frozen encoders (`scripts_v12/v15_0_01b_lvef_94event_downsampling_fast.py`).
