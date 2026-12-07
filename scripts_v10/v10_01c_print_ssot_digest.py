#!/usr/bin/env python3
"""Print a clean, complete digest of MASTER_V10_PURE8PC_LOCKED.json & R HC3 cross-check."""
from __future__ import annotations

import json
import os
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_DEFAULT_ROOT = _SCRIPT_DIR.parent.parent
V10_ROOT = Path(os.environ.get("STUDY43_V10_ROOT", str(_DEFAULT_ROOT)))

def _resolve_locked(fname: str) -> Path:
    candidates = [
        V10_ROOT / "05_LOCKED_TABLES_AND_RESULTS" / "results_locked" / fname,
        _SCRIPT_DIR.parent / "aggregate_results" / fname,
        V10_ROOT / "aggregate_results" / fname,
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Could not locate {fname} in {[str(c) for c in candidates]}")

m = json.loads(_resolve_locked("MASTER_V10_PURE8PC_LOCKED.json").read_text(encoding="utf-8"))
try:
    rchk = json.loads(_resolve_locked("V10_R_SANDWICH_HC3_CROSSCHECK.json").read_text(encoding="utf-8"))
except FileNotFoundError:
    rchk = {}

print("=== 1. PRIMARY STAGE METRICS (LOCKED TEST) & COEFFICIENTS ===")
for key, lbl in [
    ("vitaldb_primary_pure8pc", "VitalDB Primary (Pure 8-PC)"),
    ("mimic_primary_v10", "MIMIC-IV Primary"),
    ("vitaldb_coprimary_severe_pure8pc", "VitalDB Severe (Pure 8-PC)"),
    ("vitaldb_allcomers_fallback_pure8pc", "VitalDB AllComers (Pure 8-PC)"),
    ("mimic_coprimary_mortality30d_v10", "MIMIC 30d Mortality"),
]:
    obj = m[key]
    print(f"\n--- {lbl} (train={obj['n_train']}, cal={obj['n_cal']}, test={obj['n_test']}) ---")
    print("  coef_m3:", obj["fusion_coefficients_m3"])
    print("  max_diff M3 vs M2:", obj["max_test_abs_diff_M3_vs_M2"])
    st = obj["stage_metrics"]["locked_test"]
    for mod in ["M0", "M1", "M2", "M3", "M_8pc_ungated", "M_8pc_xgb", "M_naive64", "M_64pc_xgb_only"]:
        r = st[mod]
        print(f"  {mod:16s}: AUROC={r['auroc']:.4f} AUPRC={r['auprc']:.4f} LL={r['log_loss']:.4f} Brier={r['brier']:.4f} CITL={r['citl']:+.4f} Slope={r['cal_slope']:.3f}")
    bc = obj["bootstrap_locked_test"]
    for ck in ["M2_vs_M1_continuous_hemodynamic_gain", "M3_vs_M1_full_handover_gain", "M3_vs_M2_isolated_ecg_gain", "M3_vs_M_naive64_concat64_contrast", "M3_vs_M_8pc_ungated_gating_contrast", "M3_vs_M_8pc_xgb_concat8_contrast", "M3_vs_M_64pc_xgb_only"]:
        b = bc[ck]
        da = b["delta_auroc"]
        rpv = b["rpv_entropy_norm"]
        inb = b["delta_inb_10_20_per1000"]
        print(f"  Boot {ck:38s}: dAUC={da['est']:+.4f} ({da['ci_lo']:+.4f}..{da['ci_hi']:+.4f}, P={da['p_boot']:.4f}) | RPV={100*rpv['est']:+.2f}% (P={rpv['p_boot']:.4f}) | diNB={inb['est']:+.2f}/1k (P={inb['p_boot']:.4f}) [ref={b['inb_10_20_ref_per100']:.3f}, new={b['inb_10_20_new_per100']:.3f}]")

print("\n=== 2. HOLM-BONFERRONI 4 PRIMARY CONTRASTS ===")
print(json.dumps(m["holm_4_primary_contrasts"], indent=2))

print("\n=== 3. EXACT INTEGER TRIAGE (TOP 10/15/20%) ===")
for key in ["vitaldb_primary_pure8pc", "mimic_primary_v10"]:
    print(f"\n[{key}]")
    for cap, mods in m[key]["triage_locked_test"].items():
        print(f"  {cap}: " + " | ".join(f"{mk}: {mv['tp']}/{mv['n_flagged']} ({mv['sensitivity_pct']:.1f}%, PPV {mv['ppv_pct']:.1f}%, NNE {mv['nne']:.2f}, /1k={mv['events_captured_per_1000']:.1f})" for mk, mv in mods.items() if mk in ("M1", "M2", "M3", "M_naive64")))

print("\n=== 4. NORMOTENSIVE PRIMARY & TEST-ALONE (FIRTH + TRUE HC3 + STAGE 2 + DAG) ===")
for sk, blk in m["normotensive_primary_and_test_alone"].items():
    f_j = blk["joint_retained"]["firth"]
    f_jhr = blk["joint_plus_hr"]["firth"]
    f_m2 = blk["adj_m2"]["firth"]
    f_m1 = blk["adj_m1"]["firth"]
    f_dag = blk["dag_8cov_plus_hr"]["firth"]
    h3 = blk["joint_retained"]["mle_sandwiches"].get("hc3_true", {})
    h3hr = blk["joint_plus_hr"]["mle_sandwiches"].get("hc3_true", {})
    print(f"\n[{sk}] n={blk['n']}, ev={blk['events']}, EPV={blk['epv_joint_retained']} | Hi={blk['rate_wave_high_pct']}% ({blk['events_wave_high']}/{blk['n_wave_high']}) vs Lo={blk['rate_wave_low_pct']}% ({blk['events_wave_low']}/{blk['n_wave_low']}) RR={blk['risk_ratio']} FisherP={blk['p_fisher']:.4g}")
    print(f"  Adj-M1 Firth:    {f_m1['or']:.3f} ({f_m1['pl_ci_lo']:.3f}-{f_m1['pl_ci_hi']:.3f}, P={f_m1['p_plrt']:.4f})")
    print(f"  Adj-M2 Firth:    {f_m2['or']:.3f} ({f_m2['pl_ci_lo']:.3f}-{f_m2['pl_ci_hi']:.3f}, P={f_m2['p_plrt']:.4f})")
    print(f"  DAG+HR Firth:    {f_dag['or']:.3f} ({f_dag['pl_ci_lo']:.3f}-{f_dag['pl_ci_hi']:.3f}, P={f_dag['p_plrt']:.4f})")
    print(f"  Joint Firth:     {f_j['or']:.3f} ({f_j['pl_ci_lo']:.3f}-{f_j['pl_ci_hi']:.3f}, P={f_j['p_plrt']:.4f}) [dropped={blk['dropped_joint_covs']}]")
    print(f"  Joint+HR Firth:  {f_jhr['or']:.3f} ({f_jhr['pl_ci_lo']:.3f}-{f_jhr['pl_ci_hi']:.3f}, P={f_jhr['p_plrt']:.4f})")
    if h3:
        print(f"  Joint True HC3:  {h3['or']:.3f} ({h3['ci_lo']:.3f}-{h3['ci_hi']:.3f}, P={h3['p']:.4f}) | +HR HC3: {h3hr.get('or',0):.3f} (P={h3hr.get('p',1):.4f})")

print("\n=== 5. R SANDWICH HC3 CROSS-CHECK ===")
for tag, rv in rchk.items():
    print(f"  R {tag:30s}: OR={rv['or']:.4f} | HC3=({rv['hc3']['ci_lo']:.4f}-{rv['hc3']['ci_hi']:.4f}, P={rv['hc3']['p']:.5f}) | HC0 P={rv['hc0']['p']:.5f}")

print("\n=== 6. FORMAL INTERACTIONS ===")
for ik, iv in m["normotension_x_waveform_interactions"].items():
    for st in ("adj_m1", "adj_m2"):
        b = iv[st]
        print(f"  {ik} [{st}]: Normo={b['normo_firth']['or']:.3f} (P={b['normo_firth']['p_plrt']:.4f}) vs NonNormo={b['non_normo_firth']['or']:.3f} (P={b['non_normo_firth']['p_plrt']:.4f}) | Int Firth={b['interaction_firth']['or']:.3f} ({b['interaction_firth']['pl_ci_lo']:.3f}-{b['interaction_firth']['pl_ci_hi']:.3f}, PLRT P={b['interaction_firth']['p_plrt']:.4f}, HC3 P={b['interaction_mle']['hc3_true']['p']:.4f})")

print("\n=== 7. VITALDB SURVEILLANCE / IPOW / ZERO-VASO ===")
vs = m["vitaldb_surveillance_ipow_vasopressor"]
print(f"  SCr tested: Hi={vs['scr_testing_rate_high_pct']}% ({vs['scr_testing_n_high']}) vs Lo={vs['scr_testing_rate_low_pct']}% ({vs['scr_testing_n_low']}), Fisher P={vs['scr_testing_fisher_p']:.4f}")
for tk in ("tested_only_all_normo", "tested_only_strict_normo", "zero_vasopressor_normo"):
    b = vs[tk]
    print(f"  {tk:26s}: n={b['n']} ev={b['events']} | Hi {b['rate_wave_high_pct']}% vs Lo {b['rate_wave_low_pct']}% (P={b['p_fisher']:.4f}) | Adj-M2 Firth={b['adj_m2']['firth']['or']:.3f} (P={b['adj_m2']['firth']['p_plrt']:.4f}) | Joint+HR Firth={b['joint_plus_hr']['firth']['or']:.3f} (P={b['joint_plus_hr']['firth']['p_plrt']:.4f})")
for ipk in ("ipow_all_normo_joint", "ipow_all_normo_joint_hr", "ipow_all_normo_adj_m2", "ipow_strict_normo_joint", "ipow_strict_normo_adj_m2"):
    r = vs[ipk]
    print(f"  {ipk:26s}: OR={r['or']:.3f} ({r['ci_lo']:.3f}-{r['ci_hi']:.3f}, P={r['p']:.4f})")

print("\n=== 8. VITALDB 4-ARM FEATURE ABLATION & HRV FRAGMENTATION ===")
for arm in m["vitaldb_4arm_feature_ablation"]:
    print(f"  {arm['arm_id']:20s}: testAUC={arm['standalone_test_auroc']:.4f} rhoHR={arm['spearman_rho_end15m_hr']:+.3f} rawBw={arm['raw_train_beta_wave']:.4f} | All+HR Firth={arm['all_normo_firth_plus_hr_or']:.3f} (P={arm['all_normo_firth_plus_hr_p']:.4f}) | Strict+HR Firth={arm['strict_firth_plus_hr_or']:.3f} (P={arm['strict_firth_plus_hr_p']:.4f}) | All HC3 P={arm['all_normo_hc3_joint_p']:.4f}, Strict HC3 P={arm['strict_hc3_joint_p']:.4f}")

print("\n=== 9. MIMIC CONFOUNDING / TIMING / VASOPRESSOR STRESS ===")
for sk, b in m["mimic_confounding_rhythm_timing_stress"].items():
    print(f"  {sk:25s}: n={b['n']:4d} ev={b['events']:2d} | {b['rate_wave_high_pct']:5.2f}% vs {b['rate_wave_low_pct']:5.2f}% (P={b['p_fisher']:.4f}) | Adj-M2 Firth={b['adj_m2']['firth']['or']:.3f} (P={b['adj_m2']['firth']['p_plrt']:.4f}) | DAG+HR Firth={b['dag_8cov_plus_hr']['firth']['or']:.3f} (P={b['dag_8cov_plus_hr']['firth']['p_plrt']:.4f}) | Joint Firth={b['joint_retained']['firth']['or']:.3f} (P={b['joint_retained']['firth']['p_plrt']:.4f})")

print("\n=== 10. GAMMA EXTENDED GRID [0, 5.0] ===")
for ck, gd in m["gamma_extended_grid_0_to_5"].items():
    print(f"  {ck}: raw_bw={gd['raw_train_beta_wave']:.5f}, hit_1.25={gd['pct_hit_upper_125']}%, hit_5.0={gd['pct_hit_upper_500']}%, zero={gd['pct_zero_orig']}%")

print("\n=== 11. WAVEFORM DISTRIBUTION STATS (LOCKED TEST) ===")
print(json.dumps(m["waveform_score_distributions_stats"], indent=2))
