# When and Why Frozen High-Dimensional ECG Foundation Embeddings Degrade Surgical Handover Models: Multi-Encoder Evidence, Mechanism Dissection, and Five-Gate Governance

Reproducible analysis code, four-encoder multi-architecture benchmarking (`1-lead` and `native 12-lead ECGFounder`, Brazilian `CODE 12-lead ResNet1d`, `HuBERT-ECG-small` Transformer), equal-budget per-dimension retuning (`k = 0–256` & `1,024`-dim Ridge vs matched tabular-only Ridge `k = 0` across `XGBoost`, `LightGBM`, isotropic `L2-LR`, differential `BlockReg_LR` under both `28-cfg` and strict `8-cfg` budgets, and `OptBlend`), modality-differential `XGBoost` `feature_weights` split-reallocation intervention (`BlockWeight_XGB`) with matched real-vs-shuffled difference-in-differences (DiD) control across locked test, untouched calibration, and pooled out-of-train splits, unconstrained calibration-split stacking sensitivity, repeated 5×5 outer-split stability audit, events-vs-capacity scaling with unified full-PCA (`svd_solver="full"`) per-seed 30-seed within-stratum shuffled-ECG negative controls, MIMIC-IV ECG lead-time stratification, same-ECG 12-lead machine summary and `MIMIC-IV-Echo` LVEF mechanism dissections, converged 2017–2019 temporal normotensive Firth (`n = 523, 20 ev`) and VitalDB IPOW score-squared sandwich + 500-bootstrap variance audits, full-KDIGO (`SCr + UO`) sensitivity analyses, 8-figure R publication pipeline built exclusively from strictly aggregate non-patient CSVs (max 320 rows, zero patient records), and the standalone MIT-licensed **`handover_dim_audit`** five-gate diagnostic toolkit accompanying:

> **When and Why Frozen High-Dimensional ECG Foundation Embeddings Degrade Surgical Handover Models: Multi-Encoder Evidence, Mechanism Dissection, and Five-Gate Governance**

## Authors, Affiliation & Funding

Zhijie Shan† (ORCID: [0009-0000-1058-196X](https://orcid.org/0009-0000-1058-196X)), Xiaoyu Hu†, Jiabei Wu, Jiuxiu Hu, Leilei Chen\* (ORCID: [0009-0002-7196-7895](https://orcid.org/0009-0002-7196-7895))  
Department of Cardiology, The First Affiliated Hospital of Nanjing Medical University (Jiangsu Province Hospital), No. 300 Guangzhou Road, Gulou District, Nanjing 210029, Jiangsu, China  
*Corresponding author: Leilei Chen, MD, PhD (`leileichen@njmu.edu.cn`)*  
*Funding: National Natural Science Foundation of China (Grant No. 82370341 to Leilei Chen).*

## Quickstart: `handover_dim_audit` Five-Gate Governance Toolkit (`v3.2.0`)

The installable, dependency-light (`numpy`, `pandas`, `scipy`, `scikit-learn`) Python package in [`handover_dim_audit/`](handover_dim_audit/) enforces five automated pre-deployment governance gates for multimodal clinical tabular + embedding models:

1. **Gate 1 — Split Isolation & Pre-T0 Leakage Audit** (`audit_split_isolation`) — pairwise overlap across all unique splits (including `test_temporal`), post-T0 timestamp checks, and missing/`NaT` timestamp enforcement
2. **Gate 2 — Fold-Internal Imputation, Dimensionality Sweep & Configurable Within-Stratum Shuffled-Modality Negative Control** (`audit_dimensionality_and_shuffle`) — catches tree split reallocation invisible to training CV while preserving evaluation-split pairing by default
3. **Gate 3 — Calibration-Gated Low-Dim Late Fusion & Bit-for-Bit QC-Fail Fallback Identity** (`audit_gated_late_fusion_and_fallback`) — fits strictly on `qc == 1` rows so `NaN` QC-fail embeddings never crash and revert with exact `max|p_fused − p_base| == 0.0`
4. **Gate 4 — Out-of-Time Temporal Recalibration ROI vs Uncalibrated Multimodal Addition** (`audit_temporal_recalibration_roi`) — unified `Model − Reference` ΔLog-Loss convention
5. **Gate 5 — TRIPOD+AI 2024 Subgroup Calibration Fairness with `<10`-Event `NE` Display Suppression** (`audit_subgroup_fairness`)

```bash
# Install locally or run directly from repository root
pip install -e ./handover_dim_audit

# Run self-contained deterministic synthetic demo (weak-signal tax vs strong-signal pass)
python -W error -m handover_dim_audit --demo

# Run full zero-warning verification test suite (7/7 tests pass under -W error)
python -W error -m pytest -W error handover_dim_audit/tests
```

## Repository Contents (`v3.2.0`)

- `handover_dim_audit/` — Standalone MIT-licensed five-gate diagnostic package, CLI runner, and `pytest -W error` test suite (`7/7` passed, zero warnings).
- `scripts/` — Core cohort construction (`VitalDB N = 5,149`, `MIMIC-IV N = 5,617`), strict pre-T0 boundary verification, CPU replay latency benchmark (`46.66 ms` median across 200 MIMIC-IV WFDB records: 198 valid + 2 QC fallback, 0 runtime errors), and nested baseline modeling.
- `scripts_v12/` — Final forensic-audited submission reproduction pipeline (`release v3.2.0`):
  - `v12_3_forensic_code_audit_closure.py` — Unified `svd_solver="full"` 30-seed within-stratum shuffle + true 30-seed `OOF − Test` gap, locked Pure 8-PC VitalDB `γ ∈ [0, 5.0]` boundary sensitivity (14-point grid, parity `< 1e-6`), exact `3,043 → 1,668 → 906` temporal O/E & converged `2017–2019` normotensive Firth (`n = 523, 20 ev`), VitalDB IPOW patient-level score-squared sandwich + 500-bootstrap variance audit, and strictly aggregate figure data layers (zero patient rows).
  - `v12_02_build_all_8_figures_v12.R` — Reproducible R (`ggplot2`/`patchwork`/`ragg`/`svglite`) generation of Graphical Abstract, Figures 1–5, and Supplementary Figures S1–S2 (`.pdf`, `.svg`, `_600dpi.png`) consuming exclusively non-patient aggregate CSVs (zero patient rows, zero hardcoded estimates).
  - `v12_1_blockweight_xgb_audit.py` — Modality-differential `XGBoost` `feature_weights` split-reallocation intervention across MIMIC-IV 1-lead, MIMIC-IV 12-lead, and VitalDB 1-lead (`k = 64`).
  - `v12_1_leadtime_stratified_audit.py` — Post-hoc MIMIC-IV pre-handover ECG lead-time stratification (`<12 h`, `12–18 h`, `<18 h`, `18–24 h`) across locked test and out-of-train splits.
  - `v12_2_targeted_s2_computations.py` — Unconstrained calibration-split & unpenalized train-OOF late-fusion stacking sensitivity, matched real-vs-shuffled `BlockWeight_XGB` DiD interaction (10 seeds), repeated 5×5 outer-split stability across all 5,617 MIMIC-IV patients, and exact Garwood 95% Poisson O/E confidence intervals.
  - `v12_2_1_forensic_closure_computations.py` — Direct paired `BlockReg_LR vs Isotropic LR` (`28-cfg` and strict `8-cfg` budget) across all 6 benchmarks, matched tabular-only Ridge `k = 0` vs direct `1,024`-dim Joint Ridge, calibration/out-of-train `BlockWeight_XGB` DiD, and exact MIMIC-IV Table 1 split linkage audit.
  - `v12_04_build_docx_and_verify.py` & `v12_verified_references.json` — Sequential Vancouver citation compiler (`1..52`, all 52 live-API verified via PubMed/CrossRef/DataCite), zero-whitelist 6-gate compliance engine + hard row-level CSV privacy gate (`max_rows <= 400`), native-font PDF audit, and SHA-256 manifest generator.
  - `v12_05_build_3way_release_zips.py` — Gate-6 strictly isolated release packager with automated zero-patient-row readback verification.
  - `v12_stats_helpers.py` — Analytic Jeffreys-prior Firth penalized logistic regression, profile 95% CIs, PLRTs, and paired patient-level bootstrap utilities.
- `configs/` — Frozen hyperparameter, CV, and gating configuration.
- `aggregate_results/` — Strictly non-patient aggregate CSV tables (`max 320` rows, zero individual patient records) and RFC-8259 JSON outputs covering equal-budget retuning, direct `BlockReg_LR vs Isotropic LR` (`28-cfg` & strict `8-cfg`), matched tabular-only Ridge `k = 0`, `BlockWeight_XGB`, matched real-vs-shuffled `BlockWeight_XGB` DiD interaction (test/calibration/out-of-train), unconstrained calibration stacking, repeated 5×5 outer-split stability, unified full-PCA per-seed 30-seed within-stratum shuffled-ECG negative controls, ECG lead-time stratification, supervised projections, events-vs-capacity scaling, four-encoder head-to-head benchmarks, 12-lead machine ECG & ECHO LVEF attenuation ladders, converged `2017–2019` temporal normotensive Firth (`n = 523, 20 ev`), VitalDB IPOW score-squared sandwich + 500-bootstrap audit, full-KDIGO (`SCr + UO`) sensitivities, out-of-time 2017–2019 recalibration rescue (`3,043 → 1,668 → 906`), dual-cohort TRIPOD+AI fairness audits with exact Garwood 95% Poisson O/E CIs, aggregate figure summary layers, and the 6-gate compliance receipt.

## Data Access & Governance (Zero Patient Data Distributed)

In strict compliance with the PhysioNet Credentialed Health Data Use Agreement (DUA) and VitalDB terms of use, **zero individual-level patient records, per-patient feature matrices, or raw waveforms are distributed in this repository**:

1. **MIMIC-IV v3.1, MIMIC-IV-ECG v1.0 & MIMIC-IV-Echo v1.0.1**: Accessible to CITI-credentialed investigators at <https://physionet.org> (DOIs `10.13026/kpb9-mt58`, `10.13026/4nqg-sb35`, and `10.13026/307c-mr50`).
2. **VitalDB**: De-identified surgical biosignal and clinical registry (Seoul National University Hospital IRB H-1408-101-605) at <https://vitaldb.net>.
3. **Pretrained Frozen ECG Encoders**: 1-lead & native 12-lead `ECGFounder` (Li et al., *NEJM AI* 2025), Brazilian `CODE 12-lead ResNet1d` (Lima et al., *Nat Commun* 2021; Zenodo `10.5281/zenodo.4892365`), and `HuBERT-ECG-small` (Coppola et al., *npj Digit Med* 2025; MIMIC-IV-ECG unlabeled SSL pretraining exposure transparently disclosed).

## Archival Release

Tagged release **`v3.2.0`** matches the finalized forensic-audited manuscript, figures, strictly aggregate summary tables (zero patient rows), and MIT-licensed `handover_dim_audit` toolkit verbatim, with `CITATION.cff` configured for archival DOI minting.
