# Reproducibility & Clean-Environment Execution Guide (`v4.0.0`)

## 1. Two-Tier Reproducibility Scope

- **Tier A — Fully Open, Zero-Credential Verification (No Patient Data Needed)**:
  1. **Standalone 5-Gate Governance Toolkit (`handover_dim_audit` v1.1.0)**: Runs end-to-end synthetic null-signal and strong-signal audits and passes all `10/10` strict `pytest -W error` unit/regression tests.
  2. **Locked Aggregate & Hash-Lock Verification (`Reproducibility_Scripts/v13_00_verify_all_aggregate_tables.py`)**: Verifies SHA-256 cryptographic locks of both pre-registered external confirmatory protocols (`FROZEN_EXTERNAL_PROTOCOL.json`, `FROZEN_ROUTE2_MOVER_PROTOCOL.json`), strict privacy caps (`max_rows <= 400`, zero patient rows), RFC-8259 JSON compliance, and exact 5-cohort cross-hospital meta-analysis and 130-split stability metrics.
  3. **Publication Figure Rebuild (`Reproducibility_Scripts/v13_02_build_all_10_figures_v13.R`)**: Rebuilds all 10 manuscript figures (Graphical Abstract, Main Figures 1–5, Supplementary Figures S1–S4) in PDF, SVG, and 600-DPI PNG directly from de-identified, strictly aggregate CSV/JSON files (`max_rows <= 400`, zero patient-level rows).
- **Tier B — Credentialed Full Patient-Level Recomputation (VitalDB + PhysioNet MIMIC-IV v3.1 / ECG v1.0 / Echo v1.0.1 + UCI Medical Center MOVER)**:
  - Individual-level EHR records, waveforms, and per-patient predictions are NEVER redistributed (strict compliance with PhysioNet and UCI MOVER Data Use Agreements).
  - Qualified investigators with approved dataset credentials can regenerate all discovery (`N = 10,766`) and five-cohort external confirmatory (`N = 19,886`) cohorts, 4-encoder embeddings, and locked aggregate JSON/CSVs using the dependency-closed scripts in `Reproducibility_Scripts/` and `Reproducibility_Scripts/external_confirmatory/`.

## 2. Environment Setup & Zero-Credential Checks

```bash
# Python >= 3.10 (verified on Python 3.11.13)
pip install -r Reproducibility_Scripts/requirements.txt
pip install -e ./Software_Toolkit_handover_dim_audit

# 1. Run all 10 toolkit tests with warnings promoted to errors
pytest -W error Software_Toolkit_handover_dim_audit/tests/test_handover_dim_audit.py

# 2. Verify locked aggregate tables and external protocol SHA-256 locks
python Reproducibility_Scripts/v13_00_verify_all_aggregate_tables.py

# 3. Rebuild all 10 publication figures cleanly in-place (R >= 4.4; verified on R 4.5.1)
Rscript Reproducibility_Scripts/v13_02_build_all_10_figures_v13.R \
  --data-dir=./Source_Data_Locked_Aggregates \
  --out-dir=./rebuilt_figures_clean
```

**R packages required for figure reproduction**:
`ggplot2`, `patchwork`, `dplyr`, `tidyr`, `readr`, `scales`, `jsonlite`, `ragg`, `svglite`, `grid`.

## 3. Pre-Registered Hash-Locked External Confirmatory Protocols (`N = 19,886`)

Archived verbatim under `Source_Data_Locked_Aggregates/results_locked/` (or `aggregate_results/results_locked/`):
- `FROZEN_EXTERNAL_PROTOCOL.json` (`SHA-256 = 3f736e2c2676f3fe364ada4fdf53508e2fa7ad40f6fc0e955397761003c8fadb`): Four zero-overlap MIMIC-IV non-CVICU services (`E1–E4`, `N = 12,899`, `2,827` events) × three frozen 12-lead encoders (`12-Lead ECGFounder`, `CODE 12-Lead ResNet1d`, `HuBERT-ECG-small`).
- `FROZEN_ROUTE2_MOVER_PROTOCOL.json` (`SHA-256 = e28d56390c6fe9e0af099e6e4907b7f7cdb643815157f6c5d3ca0b442d7a025c`): UCI Medical Center MOVER third-hospital surgical handover cohort (`E5`, `N = 6,987`, `445` events; median ECG lead `2.54 min` pre-`OUT_OR_DTTM`, `1-Lead ECGFounder`).
