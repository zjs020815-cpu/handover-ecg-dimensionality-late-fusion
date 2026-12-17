# Adaptive fusion and block regularization mitigate degradation from frozen electrocardiographic embeddings in clinical models

Dependency-closed analysis code, upstream cohort construction and echocardiography extraction scripts, four-encoder multi-architecture discovery benchmarking (`1-lead` and `native 12-lead ECGFounder`, Brazilian `CODE 12-lead ResNet1d`, `HuBERT-ECG-small` Transformer; `N = 10,766`), **three-arm discovery non-whitened raw-PCA & block-total-variance scaling control** (`MIMIC-IV 1L/12L`, `VitalDB`, plus `LVEF k = 8..256` sweep), **five-cohort external cross-cohort modeling-rule validation across two external hospital systems (`N = 19,901` untouched patients, `3,983` held-out test, `654` test events, `3,262` total events; three independent hospital systems overall: four zero-overlap MIMIC-IV non-CVICU services [`12,899`] + clean blood-only time-verifiable UCI Medical Center MOVER surgical handovers [`7,002` included vs `25,727` excluded eligible patients, `max |SMD| = 0.108`; `435` primary and `70` severe events under strict Regenstrief blood-only LOINCs and zero undated historical comorbidities]; pure single-factor post-PCA z-standardization with `±8` clipping audit across 65 folds; external full-dimensional Ridge calibration-gated late fusion beating fixed 64-PC in 5/5 primary and 13/13 total external cohort-encoder pairs [`+0.0105`, Modified Knapp–Hartung `P = 0.026`, `BH-FDR q = 0.044`, `ΔLL −0.0072`, `P = 0.012`, `40/50` natural / `47/50` low-event splits]; exact unrounded-SE DerSimonian–Laird + Modified Knapp–Hartung `df = k − 1` inference + `t`-distribution 95% prediction intervals + 7-contrast BH-FDR/Holm multiplicity audit + 50 unique / 130 correlated repeated splits)**, **same-cohort within-patient two-task directional reversal (`n = 2,930`, identical 622 test patients & 72 clinical features: prospective 30-day major adverse kidney event composite vs previously documented `LVEF <= 40%`, paired within-patient DiD `+0.0718` to `+0.1173`, `P <= 0.001` across 4/4 encoders; matched 94-event LVEF training downsampling control across 4 encoders × 2 regimes × 10 seeds = 80 runs preserving reversal across all 4 encoders, all Holm `P <= 0.004`)**, closer 8-PC comparators, matched-budget per-dimension retuning (`k = 0–256` & `1,024`-dim Ridge vs tabular-only Ridge `k = 0`), deduplicated 8-candidate `BlockReg_LR_8cfg`, modality-weighted `XGBoost` (`BlockWeight_XGB`) with unified full-PCA 10-seed real-vs-shuffled DiD, 30-seed within-stratum shuffled-ECG negative controls, strict non-crossing calendar temporal recalibration and MIMIC-IV-ECG clock-skew sensitivities, full-KDIGO (`SCr + UO`) and 18-model ICD-9 `30500` audits, portable 12-figure R publication pipeline built exclusively from strictly non-patient aggregate CSVs (`97` CSVs, `max 364` rows, zero patient records), and the MIT-licensed **`handover_dim_audit` v1.1.0** five-gate diagnostic package accompanying:

> **Adaptive fusion and block regularization mitigate degradation from frozen electrocardiographic embeddings in clinical models**

## Authors, Affiliation & Funding

Zhijie Shan† (ORCID: [0009-0000-1058-196X](https://orcid.org/0009-0000-1058-196X))¹, Xiaoyu Hu†¹, Jiabei Wu¹, Jiuxiu Hu¹, Ruijinlin Hao\*², Leilei Chen\*¹ (ORCID: [0009-0002-7196-7895](https://orcid.org/0009-0002-7196-7895))  
¹Department of Cardiology, The First Affiliated Hospital of Nanjing Medical University (Jiangsu Province Hospital), No. 300 Guangzhou Road, Gulou District, Nanjing 210029, Jiangsu, China  
²Department of Anesthesiology and Perioperative Medicine, The First Affiliated Hospital of Nanjing Medical University (Jiangsu Province Hospital), No. 300 Guangzhou Road, Gulou District, Nanjing 210029, Jiangsu, China  
*†Co-first authors. \*Co-corresponding authors: Leilei Chen, MD, PhD (`leileichen@njmu.edu.cn`, primary corresponding author) and Ruijinlin Hao, PhD (`outro.hao@stu.njmu.edu.cn`, co-corresponding author).*  
*Funding: National Natural Science Foundation of China (Grant No. 82370341 to Leilei Chen).*

## Quickstart: Zero-Credential Verification & `handover_dim_audit` v1.1.0 (`v5.0.1`)

The installable, dependency-light (`numpy`, `pandas`, `scipy`, `scikit-learn`) Python package in [`handover_dim_audit/`](handover_dim_audit/) automates five pre-deployment checks for multimodal tabular + embedding clinical models:

1. **Gate 1 — Split Isolation & Pre-T0 Leakage Audit** (`audit_split_isolation`) — pairwise overlap across all splits (including `test_temporal`), post-T0 timestamp checks, missing/`NaT` enforcement, and automatic blocking of Gate 4 (`BLOCKED_BY_GATE1_LEAKAGE`) whenever Gate 1 fails.
2. **Gate 2 — Fold-Internal Imputation, Full-SVD Dimensionality Sweep & Within-Stratum Shuffled Control** (`audit_dimensionality_and_shuffle`) — detected 64-PC AUROC drops in 5/5 clean external cohorts (`−0.0060` to `−0.0455`), flagging `FAIL_COMPLEXITY_TAX` (`> 0.015`) in 2/5 primary cohorts (E4 CCU `−0.0237`, Clean Blood-Only UCI MOVER `−0.0455`, plus E5 KnownBaseCr `−0.0343`; E1 SICU at `−0.0149` adjacent to threshold).
3. **Gate 3 — Calibration-Gated Low-Dim Late Fusion & Exact QC-Fail Fallback** (`audit_gated_late_fusion_and_fallback`) — fits strictly on `qc == 1` rows so `NaN` QC-fail embeddings never crash and revert identically (`max|p_fused - p_base| == 0.0`).
4. **Gate 4 — Out-of-Time Temporal Recalibration ROI vs Uncalibrated Multimodal Addition** (`audit_temporal_recalibration_roi`) — routes explicitly to `test_temporal` with unified `Model - Reference` ΔLog-Loss sign convention.
5. **Gate 5 — TRIPOD+AI 2024 Subgroup Calibration Fairness** (`audit_subgroup_fairness`) — outputs exact Garwood 95% Poisson `O/E` CIs, suppresses `<10`-event strata as `NE`, and returns `NOT_EVALUATED` (never `PASS`) when subgroup columns are absent.

```bash
# Install locally or run directly from repository root
pip install -e ./handover_dim_audit

# 1. Run self-contained deterministic synthetic demo
python -W error -m handover_dim_audit --demo

# 2. Run full zero-warning test suite (10/10 tests pass under -W error)
python -W error -m pytest -W error handover_dim_audit/tests

# 3. Run live-recomputation aggregate verifier (recomputes Parts A-E: 97 CSVs <= 364 rows, 88 unrounded-SE DL/KH/PI meta rows, 7-contrast BH-FDR/Holm multiplicity, 39 4-cohort Holm families, MOVER 7,002 vs 25,727 attrition audit, discovery non-whitened/block-var control, LVEF k=8..256 sweep & 80-seed matched 94-event LVEF downsampling control)
python scripts_v12/v14_00_verify_all_aggregate_tables.py

# 4. Rebuild all 12 publication figures directly from non-patient aggregate CSVs (zero patient data required)
Rscript scripts_v12/v14_3_04_build_all_12_figures_v14_3.R --out-dir=./rebuilt_figures
```

## External Cross-Cohort Modeling-Rule Protocols (`N = 19,901`)

Neither phase was prospectively registered on an external clinical trial registry prior to extraction; two local SHA-256 hash-locked JSON protocol files were generated before external modeling and archived verbatim under `aggregate_results/results_locked/` alongside documented post-hoc hygiene and scaling refinements (removing ICD-9 `30500` from MIMIC smoking history, excluding all 10 undated `patient_history` comorbidities and enforcing strict blood-specimen LOINC curation in UCI MOVER, and unifying discovery-matched post-PCA z-standardization with `±8` clipping):
- `FROZEN_EXTERNAL_PROTOCOL.json` (`SHA-256 = 3f736e2c2676f3fe364ada4fdf53508e2fa7ad40f6fc0e955397761003c8fadb`): Four zero-overlap MIMIC-IV general ICU services (`E1–E4`, `N = 12,899`, `2,827` MAKE-30 events) × three frozen 12-lead encoders (`12-Lead ECGFounder`, `CODE 12-Lead ResNet1d`, `HuBERT-ECG-small`).
- `FROZEN_ROUTE2_MOVER_PROTOCOL.json` (`SHA-256 = e28d56390c6fe9e0af099e6e4907b7f7cdb643815157f6c5d3ca0b442d7a025c`): Clean blood-only time-verifiable UCI Medical Center MOVER surgical handover cohort (`E5`, `N = 7,002`, `435` primary blood-SCr AKI/death events, `70` severe events; median ECG lead `2.54 min` pre-`OUT_OR_DTTM`, `1-Lead ECGFounder`, `0%` pretraining overlap; 7 clean sensitivities including strict serum LOINC `2160-0`-only). The MOVER protocol named `2160-0`; we also accepted blood creatinine coded `38483-4` and evaluated `2160-0` alone in a sensitivity analysis, while additional analyses examined full-dimensional Ridge fusion and post-PCA standardization with clipping.

## Repository Contents (`v5.0.1`)

- `handover_dim_audit/` — Standalone MIT-licensed v1.1.0 five-gate diagnostic package, CLI runner, and `pytest -W error` test suite (`10/10` passed).
- `REPRODUCIBILITY.md` & `requirements.txt` — Complete step-by-step reproduction guide (`v5.0.1`) and pinned dependencies.
- `scripts/` — Core discovery cohort construction (`VitalDB N = 5,149`, `MIMIC-IV CVICU N = 5,617` with ICD-9 `30500` fix), strict pre-T0 boundary verification, and nested baseline modeling.
- `scripts_v12/` — Complete discovery, five-cohort external rule-validation, same-cohort two-task reversal, and Stage-0 empirical closure suite (`release v5.0.1`):
  - `external_confirmatory/` — Parameterized Python pipelines for building the 4 zero-overlap MIMIC-IV non-CVICU cohorts (clean smoking), curating strict blood-specimen LOINC UCI MOVER clinical labs (`03_build_mover_clinical_cohort.py`, `v14_4_01b_rebuild_clean_blood_mover_clinical.py`), streaming UCI MOVER 286.1-GiB waveform archives with physical Nyquist/flatline QC (`04_stream_mover_waveforms_and_embed.py`, `v14_4_01a_scan_newly_eligible_waveforms.py`), executing all 7 clean blood-only MOVER sensitivities including `Pre-IN_OR` blood-only labs and `Serum 2160-0`-only (`v14_4_02_recompute_clean_e5_and_meta.py`), and computing Modified Knapp–Hartung (`df = k − 1`) + `t`-distribution 95% prediction interval meta-analyses.
  - `r2_00_feasibility_probe.py` — Upstream `MIMIC-IV-Echo v1.0.1` echocardiography LVEF linkage and pre-handover timing extractor (`n = 2,930`; `89.2%` TTE, `6.0%` TEE, `4.7%` resting-phase stress).
  - `v14_3_01_same_cohort_paired_and_unified_lvef.py` — Same-cohort (`n = 2,930`, `622` test) paired within-patient two-task reversal (`kidney composite` vs previously documented `LVEF <= 40%`), unified 9-point Ridge probe grid (zero pre-PCA clipping), 4-encoder Holm tests, 10-split stability, and `k = 0..256 + Full-D` sweep.
  - `v14_3_02_external_fulld_and_singlefactor_scaling.py` — External `E1–E5` Full-D Ridge calibration-gated late fusion (including 50-split Regimes A/B stability) and pure single-factor post-PCA z-standardization (`±8` clipping) audit (65 folds, identical `±8` tabular clip, 9-point grid, 4-fold inner CV) with exact unrounded-SE meta-analysis and `SE = 0` fallback flagging.
  - `v14_3_03_mover_65_281_waveform_and_30500_audit.py` — Forensic MOVER lab-filter and undated-history exclusion reconciliation, packet-level timing audit, and discovery 18-model ICD-9 `30500` invariance audit.
  - `v15_0_01_stage0_empirical_closures.py` & `v15_0_01b_lvef_94event_downsampling_fast.py` — Stage-0 empirical closure suite: (1) 4-encoder × 2-regime × 10-seed (`80` runs) matched 94-event LVEF training downsampling control, (2) 3-arm discovery non-whitened PCA & block-total-variance control plus `LVEF k = 8..256` whitening-vs-raw sweep, (3) MOVER `7,002` included vs `25,727` excluded eligible baseline/SMD attrition audit (`max |SMD| = 0.108`), and (4) 7-contrast BH-FDR / Holm multiplicity audit.
  - `v14_00_verify_all_aggregate_tables.py` — Portable live-recomputation verifier independently recomputing Parts A–E (97 aggregate CSVs `<= 364` rows, 88 DL/KH/PI meta rows, 7-contrast BH-FDR/Holm multiplicity, 39 4-cohort Holm families, 11-lab raw MOVER unit & per-LOINC attribution audit, MOVER attrition audit, discovery non-whitened scaling control, 80-seed matched 94-event LVEF control, 8/8 paired DiD rows, 50-split Full-D LF stability, and 18-model ICD-9 `30500` bounds) while enforcing privacy caps (`<= 400` rows) and RFC-8259 JSON compliance.
  - `v14_3_04_build_all_12_figures_v14_3.R` — Portable R (`ggplot2`/`patchwork`/`ragg`/`svglite`) builder for all 12 publication figures (Graphical Abstract, Main Figures 1–6, and Supplementary Figures S1–S5; zero Type 3 fonts, zero missing glyphs).
  - `v15_verified_references.json` — Live-API verified 70-reference Vancouver bibliography (PubMed / CrossRef / DataCite / PMLR / OpenAlex / FDA).
- `aggregate_results/` — Strictly non-patient aggregate CSV tables (`97` CSVs, `max 364` rows, zero individual patient records), local SHA-256 protocols, RFC-8259 JSON outputs (including `v15_0_stage0_closures_receipt.json`, `v14_4_mover_blood_only_recompute_summary.json`, and `v14_4_1_mover_specimen_unit_and_event_attribution_audit.json`), and `V15_0_1_SUBMISSION_COMPLIANCE_RECEIPT.json`.

## Data Access & Governance (Zero Patient Data Distributed)

In strict compliance with the PhysioNet Credentialed Health Data Use Agreement (DUA), VitalDB terms of use, and the UCI MOVER Data Use Agreement, **zero individual-level patient records, per-patient feature matrices, or raw waveforms are distributed in this repository**:

1. **MIMIC-IV v3.1, MIMIC-IV-ECG v1.0 & MIMIC-IV-Echo v1.0.1**: Accessible to CITI-credentialed investigators at <https://physionet.org> (DOIs `10.13026/kpb9-mt58`, `10.13026/4nqg-sb35`, and `10.13026/307c-mr50`).
2. **VitalDB**: De-identified surgical biosignal and clinical registry (Seoul National University Hospital IRB H-1408-101-605) at <https://vitaldb.net>.
3. **UCI Medical Center MOVER**: De-identified perioperative EHR and waveform repository (Samad et al., *JAMIA Open* 2023; `10.1093/jamiaopen/ooad084`) accessible under institutional DUA at <https://mover.ics.uci.edu>.
4. **Pretrained Frozen ECG Encoders**: 1-lead & native 12-lead `ECGFounder` (Li et al., *NEJM AI* 2025), Brazilian `CODE 12-lead ResNet1d` (Lima et al., *Nat Commun* 2021; Zenodo `10.5281/zenodo.4892365`), and `HuBERT-ECG-small` (Coppola et al., *medRxiv* 2024; `10.1101/2024.11.14.24317328`; MIMIC-IV-ECG unlabeled SSL pretraining exposure transparently disclosed).

## Archival Release

Tagged release **`v5.0.1`** matches the finalized manuscript (*npj Digital Medicine* primary & CMPB synced backup), all 12 publication figures (Graphical Abstract, Main Figures 1–6, Supplementary Figures S1–S5), strictly aggregate summary tables (`97` CSVs, `max 364` rows, zero patient rows), local SHA-256 protocol files, Stage-0 empirical closure scripts (matched 94-event LVEF downsampling, discovery non-whitened/block-var scaling, MOVER 32,729-patient attrition audit, and BH-FDR/Holm multiplicity audit), archived blood-only MOVER clinical/modeling scripts and raw laboratory unit/event-attribution audit logs, live-recomputation verification scripts, live-API verified 70-reference bibliography, and MIT-licensed `handover_dim_audit` v1.1.0 toolkit verbatim, with `CITATION.cff` configured for archival DOI minting.
