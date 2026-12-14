#!/usr/bin/env python3
"""
v13_00_verify_all_aggregate_tables.py

Portable, zero-credential stranger verification script that checks every locked
discovery and five-cohort external confirmatory aggregate table in-place after
unpacking the submission package or cloning the GitHub v4.0.0 repository.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd


def find_data_dir(script_dir: Path) -> Path:
    candidates = [
        script_dir.parent.parent / "05_LOCKED_TABLES_AND_RESULTS",
        script_dir.parent / "Source_Data_Locked_Aggregates",
        script_dir.parent / "aggregate_results",
        Path.cwd() / "Source_Data_Locked_Aggregates",
        Path.cwd() / "aggregate_results",
        Path.cwd() / "05_LOCKED_TABLES_AND_RESULTS",
    ]
    for c in candidates:
        if (c / "data_layers_csv").is_dir() and (c / "results_locked").is_dir():
            return c.resolve()
    raise FileNotFoundError("Could not locate aggregate data directory (data_layers_csv/ and results_locked/).")


def main() -> None:
    sdir = Path(__file__).resolve().parent
    data_dir = find_data_dir(sdir)
    dl = data_dir / "data_layers_csv"
    rl = data_dir / "results_locked"
    print(f"[V13 AGGREGATE VERIFY] Data dir: {data_dir}")

    # 1. Verify strict privacy cap across all distributed CSVs (zero patient rows; <= 400 rows)
    max_rows = 0
    csvs = sorted(data_dir.rglob("*.csv"))
    for p in csvs:
        nr = max(0, sum(1 for _ in p.open("r", encoding="utf-8", errors="ignore")) - 1)
        max_rows = max(max_rows, nr)
        assert nr <= 400, f"Privacy cap exceeded: {p.name} has {nr} rows"
    print(f"  [PASS] {len(csvs)} aggregate CSVs verified | max_rows={max_rows} (<= 400)")

    # 2. Verify SHA-256 hashes of both frozen external confirmatory protocols
    for proto_name in ("FROZEN_EXTERNAL_PROTOCOL.json", "FROZEN_ROUTE2_MOVER_PROTOCOL.json"):
        pp = rl / proto_name
        sp = rl / (proto_name + ".sha256")
        assert pp.exists() and sp.exists(), f"Missing frozen protocol or sidecar: {proto_name}"
        actual = hashlib.sha256(pp.read_bytes()).hexdigest()
        expected = sp.read_text(encoding="utf-8").splitlines()[0].split()[0]
        assert actual == expected, f"Protocol SHA-256 mismatch for {proto_name}: {actual} != {expected}"
        print(f"  [PASS] Protocol SHA-256 lock intact: {proto_name} ({actual[:16]}...)")

    # 3. Verify 5-cohort external cohort totals & random-effects meta-analysis numbers
    coh = pd.read_csv(dl / "v13_ext_cohort_characteristics.csv")
    assert len(coh) == 5 and int(coh["n_total"].sum()) == 19886 and int(coh["events_total"].sum()) == 3272
    meta5 = pd.read_csv(dl / "v13_ext_5cohort_meta_and_loo.csv")
    r1_opt = meta5[(meta5["contrast"] == "R1_8PC_Gated_LF_vs_Naive_TunedOptBlend64") & (meta5["metric"] == "delta_auroc")].iloc[0]
    r3a_lr = meta5[(meta5["contrast"] == "R3a_BlockReg_LR8_vs_Naive_IsoLR64") & (meta5["metric"] == "delta_auroc")].iloc[0]
    assert abs(float(r1_opt["pooled_est"]) - 0.01413) < 1e-5 and float(r1_opt["I2_pct"]) == 0.0
    assert abs(float(r3a_lr["pooled_est"]) - 0.02219) < 1e-5 and float(r3a_lr["I2_pct"]) == 0.0
    print(f"  [PASS] 5-cohort external meta verified: N={int(coh['n_total'].sum()):,}, events={int(coh['events_total'].sum()):,}, R1_vs_TunOpt64={r1_opt['pooled_est']:+.5f} (I2=0%), BlockReg_LR8={r3a_lr['pooled_est']:+.5f} (I2=0%)")

    # 4. Verify 130-split pooled stability & 5-cohort toolkit ledger
    stab = pd.read_csv(dl / "v13_ext_pooled_50_and_130_split_stability.csv")
    s130_b = stab[(stab["pool_group"] == "All_4_Encoders_5Cohorts_130splits") & (stab["regime"] == "Regime_B_LowEvent_175") & (stab["contrast_metric"] == "R1_8LF_vs_Fix64_dLL")].iloc[0]
    assert int(s130_b["total_splits"]) == 130 and int(s130_b["total_wins"]) == 118
    tk5 = pd.read_csv(dl / "v13_ext_5cohort_toolkit_gates.csv")
    assert len(tk5) == 5 and (tk5["gate2_status"] == "FAIL_COMPLEXITY_TAX").sum() == 3
    print(f"  [PASS] 130-split stability ({int(s130_b['total_wins'])}/130 LL wins) & 5-cohort toolkit ledger (3/5 FAIL_COMPLEXITY_TAX) verified")

    # 5. Verify strict RFC-8259 JSON across all results_locked JSONs
    for jp in sorted(rl.glob("*.json")):
        json.loads(jp.read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Non-RFC8259: {x}")))
    print("[ALL V13 AGGREGATE VERIFICATION CHECKS PASSED]")


if __name__ == "__main__":
    main()
