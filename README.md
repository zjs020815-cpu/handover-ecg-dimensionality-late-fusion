# Why High-Dimensional ECG Foundation Embeddings Degrade Surgical Handover Models: Multi-Encoder Evidence, Mechanism Dissection, and Five-Gate Governance

Reproducible analysis code, four-encoder multi-architecture benchmarking (`1-lead` and `native 12-lead ECGFounder`, Brazilian `CODE 12-lead ResNet1d`, `HuBERT-ECG-small` Transformer), equal-budget per-dimension retuning (`k = 0–256` & `1,024`-dim Ridge across `XGBoost`, `LightGBM`, `L2-LR`, `OptBlend`), events-vs-capacity scaling with within-stratum shuffled-ECG negative controls, empirical split-cannibalization proofs, same-ECG 12-lead machine summary and `MIMIC-IV-Echo` LVEF mechanism dissections, full-KDIGO (`SCr + UO`) sensitivity analyses, 8-figure R publication pipeline, strictly non-patient aggregate results, and the standalone MIT-licensed **`handover_dim_audit`** five-gate diagnostic toolkit accompanying:

> **Why High-Dimensional ECG Foundation Embeddings Degrade Surgical Handover Models: Multi-Encoder Evidence, Mechanism Dissection, and Five-Gate Governance**

## Authors, Affiliation & Funding

Zhijie Shan† (ORCID: [0009-0000-1058-196X](https://orcid.org/0009-0000-1058-196X)), Xiaoyu Hu†, Jiabei Wu, Jiuxiu Hu, Leilei Chen\* (ORCID: [0009-0002-7196-7895](https://orcid.org/0009-0002-7196-7895))  
Department of Cardiology, The First Affiliated Hospital of Nanjing Medical University (Jiangsu Province Hospital), No. 300 Guangzhou Road, Gulou District, Nanjing 210029, Jiangsu, China  
*Corresponding author: Leilei Chen, MD, PhD (`leileichen@njmu.edu.cn`)*  
*Funding: National Natural Science Foundation of China (Grant No. 82370341 to Leilei Chen).*

## Quickstart: `handover_dim_audit` Five-Gate Governance Toolkit (`v3.0.0`)

The installable, dependency-light (`numpy`, `pandas`, `scipy`, `scikit-learn`) Python package in [`handover_dim_audit/`](handover_dim_audit/) enforces five automated pre-deployment governance gates for multimodal clinical tabular + embedding models:

1. **Gate 1 — Split Isolation & Pre-T0 Leakage Audit** (`audit_split_isolation`)
2. **Gate 2 — Fold-Internal Dimensionality Sweep & Within-Stratum Shuffled-Modality Negative Control** (`audit_dimensionality_and_shuffle`) — catches split cannibalization invisible to training CV
3. **Gate 3 — Calibration-Gated Low-Dim Late Fusion & Bit-for-Bit QC-Fail Fallback Identity** (`audit_gated_late_fusion_and_fallback`)
4. **Gate 4 — Prospective Temporal Recalibration ROI vs Uncalibrated Multimodal Addition** (`audit_temporal_recalibration_roi`)
5. **Gate 5 — TRIPOD+AI 2024 Subgroup Calibration Fairness with `<10`-Event `NE` Suppression** (`audit_subgroup_fairness`)

```bash
# Install locally or run directly from repository root
pip install -e ./handover_dim_audit

# Run self-contained deterministic synthetic demo (weak-signal tax vs strong-signal pass)
python -W error -m handover_dim_audit --demo

# Run full zero-warning verification test suite (6/6 tests pass under -W error)
python -W error -m pytest -W error handover_dim_audit/tests
```

## Repository Contents (`v3.0.0`)

- `handover_dim_audit/` — Standalone MIT-licensed five-gate diagnostic package, CLI runner, and `pytest -W error` test suite (`6/6` passed, zero warnings).
- `scripts/` — Core cohort construction (`VitalDB N = 5,149`, `MIMIC-IV N = 5,617`), strict pre-T0 boundary verification, CPU replay latency benchmark (`46.66 ms` median across 200 raw MIMIC-IV WFDB strips), and nested baseline modeling.
- `scripts_v11/` — Final submission reproduction pipeline:
  - `v11_02_build_all_8_figures_v11.R` & `v11_02b_build_contact_sheets.py` — Reproducible R (`ggplot2`/`patchwork`/`ragg`/`svglite`) generation of Graphical Abstract, Figures 1–5, and Supplementary Figures S1–S2 (`.pdf`, `.svg`, `_600dpi.png`).
  - `v11_04_build_docx_and_verify.py` & `v11_verified_references.json` — Sequential Vancouver citation compiler (`1..52`, all 52 live-API verified via PubMed/CrossRef/DataCite), zero-whitelist 6-gate compliance engine, native-font PDF audit, and SHA-256 manifest generator.
  - `v10_stats_helpers.py` & `v10_01b_verify_hc3_in_R.R` — Analytic Jeffreys-prior Firth penalized logistic regression, profile 95% CIs, PLRTs, and independent R `sandwich::vcovHC(..., type="HC3")` verification.
- `configs/` — Frozen hyperparameter, CV, and gating configuration.
- `aggregate_results/` — Strictly non-patient aggregate CSV tables and RFC-8259 JSON outputs covering equal-budget retuning, supervised projections, events-vs-capacity scaling, split-cannibalization diagnostics, four-encoder head-to-head benchmarks, 12-lead machine ECG & ECHO LVEF attenuation ladders, full-KDIGO (`SCr + UO`) sensitivities, prospective 2017–2019 recalibration rescue, TRIPOD+AI fairness audits, and the V11 6-gate compliance receipt.

## Data Access & Governance (Zero Patient Data Distributed)

In strict compliance with the PhysioNet Credentialed Health Data Use Agreement (DUA) and VitalDB terms of use, **zero individual-level patient records, per-patient feature matrices, or raw waveforms are distributed in this repository**:

1. **MIMIC-IV v3.1, MIMIC-IV-ECG v1.0 & MIMIC-IV-Echo v1.0.1**: Accessible to CITI-credentialed investigators at <https://physionet.org> (DOIs `10.13026/kpb9-mt58`, `10.13026/4nqg-sb35`, and `10.13026/307c-mr50`).
2. **VitalDB**: De-identified surgical biosignal and clinical registry (Seoul National University Hospital IRB H-1408-101-605) at <https://vitaldb.net>.
3. **Pretrained Frozen ECG Encoders**: 1-lead & native 12-lead `ECGFounder` (Li et al., *NEJM AI* 2025), Brazilian `CODE 12-lead ResNet1d` (Lima et al., *Nat Commun* 2021; Zenodo `10.5281/zenodo.4892365`), and `HuBERT-ECG-small` (Coppola et al., *npj Digit Med* 2025; MIMIC-IV-ECG unlabeled SSL pretraining exposure transparently disclosed).

## Archival Release

Tagged release **`v3.0.0`** matches the finalized manuscript, figures, locked aggregate tables, and MIT-licensed `handover_dim_audit` toolkit verbatim, with `CITATION.cff` configured for archival DOI minting.
