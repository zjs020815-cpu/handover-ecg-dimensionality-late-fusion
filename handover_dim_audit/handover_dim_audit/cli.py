"""Command-line interface for handover_dim_audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .demo import generate_synthetic_handover_cohort
from .gates import run_full_five_gate_audit


def _format_markdown_report(title: str, res: dict[str, Any]) -> str:
    lines = [f"# {title}", ""]
    lines.append("## Executive 5-Gate Summary")
    lines.append("| Gate | Status | Key Metric |")
    lines.append("|---|---|---|")
    g1, g2, g3, g4, g5 = res["Gate1"], res["Gate2"], res["Gate3"], res["Gate4"], res["Gate5"]
    lines.append(f"| Gate 1: Split & Timestamp Isolation | **{g1['status']}** | Overlaps={sum(g1['cross_split_group_overlaps'].values())}, Post-T0={g1['post_index_timestamp_violations']}, MissingTS={g1['missing_timestamp_violations']} |")
    lines.append(f"| Gate 2: Dimensionality & Shuffle | **{g2['status']}** | Worst Tuned ΔAUROC={g2['worst_tuned_delta_auroc']:+.4f}, Max(Real-Shuf)={g2['max_real_minus_shuffle_tuned_auroc']:+.4f} |")
    lines.append(f"| Gate 3: Gated Late Fusion & Fallback | **{g3['status']}** | Cal Gate={g3['cal_gate_activated']} (ΔLL={g3['cal_delta_logloss_model_minus_ref']:+.5f}), Exact Fallback={g3['fallback_identity_exact']} |")
    if g4["delta_ll_recal_minus_base"] is None:
        g4_metric = f"Blocked ({g4.get('blocked_reason', 'Gate 1 failed')})"
    else:
        g4_metric = f"Split={g4.get('eval_split_used', 'test')} (n={g4.get('eval_n', 'NA')}), Recal ΔLL={g4['delta_ll_recal_minus_base']:+.5f}, ΔNB(Recal−Fused)={g4['delta_nb_recal_vs_fused']:+.3f}/100"
    lines.append(f"| Gate 4: Prospective Recalibration ROI | **{g4['status']}** | {g4_metric} |")
    lines.append(f"| Gate 5: TRIPOD+AI Subgroup Fairness | **{g5['status']}** | Flagged Drift Strata={len(g5['flagged_drift_strata'])} |")
    lines.append("")
    lines.append("## Gate 2 Dimensionality Curve (Real vs Within-Stratum Shuffled Control)")
    lines.append("| k | r = k/Events | Fixed ΔAUROC | Tuned ΔAUROC | Shuffled Tuned ΔAUROC | Real − Shuffled |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for r in g2["curve"]:
        lines.append(
            f"| {r['k']} | {r['r_k_over_events']:.3f} | {r['fixed_delta_auroc_vs_k0']:+.4f} | "
            f"{r['tuned_delta_auroc_vs_k0']:+.4f} | {r['shuffle_tuned_delta_auroc_vs_k0']:+.4f} | "
            f"{r['real_minus_shuffle_tuned_auroc']:+.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="handover_dim_audit: 5-Gate Multimodal Clinical Fusion Audit CLI")
    ap.add_argument("--demo", action="store_true", help="Run self-contained synthetic demo across null-signal and strong-signal regimes")
    ap.add_argument("--out-dir", type=str, default="./handover_dim_audit_out", help="Output directory for JSON & Markdown reports")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.demo:
        # Scenario A: Null/weak modality signal (reproduces complexity tax + recalibration priority)
        df_a, Xt_a, Em_a, pb_a = generate_synthetic_handover_cohort(modality_signal_strength=0.0, test_intercept_shift=-0.45, seed=42)
        res_a = run_full_five_gate_audit(df_a, Xt_a, Em_a, pb_a, subgroup_cols=("sex", "age_group", "race"))
        (out_dir / "demo_null_signal_audit.json").write_text(json.dumps(res_a, indent=2) + "\n", encoding="utf-8")
        (out_dir / "demo_null_signal_audit.md").write_text(_format_markdown_report("Demo A: Weak/Null Modality Regime", res_a), encoding="utf-8")

        # Scenario B: Strong true modality signal (verifies late-fusion gate activation & real > shuffle)
        df_b, Xt_b, Em_b, pb_b = generate_synthetic_handover_cohort(modality_signal_strength=1.4, test_intercept_shift=0.0, seed=43)
        res_b = run_full_five_gate_audit(df_b, Xt_b, Em_b, pb_b, subgroup_cols=("sex", "age_group", "race"))
        (out_dir / "demo_strong_signal_audit.json").write_text(json.dumps(res_b, indent=2) + "\n", encoding="utf-8")
        (out_dir / "demo_strong_signal_audit.md").write_text(_format_markdown_report("Demo B: Strong Modality Signal Regime", res_b), encoding="utf-8")

        print(f"[handover_dim_audit] Demo complete -> {out_dir}")
        print(f"  Null-signal regime:   Gate2={res_a['Gate2']['status']} | Gate3_CalAct={res_a['Gate3']['cal_gate_activated']} | Gate4={res_a['Gate4']['status']}")
        print(f"  Strong-signal regime: Gate2={res_b['Gate2']['status']} | Gate3_CalAct={res_b['Gate3']['cal_gate_activated']} | Real-Shuf={res_b['Gate2']['max_real_minus_shuffle_tuned_auroc']:+.4f}")
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
