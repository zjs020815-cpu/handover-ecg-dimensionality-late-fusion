import os, pathlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss

STUDY_ROOT = pathlib.Path(os.environ.get("STUDY43_ROOT", str(pathlib.Path(__file__).resolve().parents[3])))
ADDON = STUDY_ROOT / "Study43_Local_Recompute_Data_Addon"
OUT_CSV = pathlib.Path(__file__).resolve().parents[2] / "05_LOCKED_TABLES_AND_RESULTS" / "data_layers_csv" / "v12_1_leadtime_stratified.csv"
df_mp = pd.read_parquet(ADDON / "data_layers" / "mimic_primary_predictions.parquet")

y_col = "post_t0_major_adverse_30d"
print(f"Using primary outcome: {y_col} | total={int(df_mp[y_col].sum())}/{len(df_mp)}")
print("outer_split counts:\n", df_mp.groupby("outer_split")[y_col].agg(["count", "sum"]))

rows = []
for split_name, mask in [
    ("Locked_Test", df_mp["outer_split"] == "test"),
    ("Out_of_Train", df_mp["outer_split"].isin(["cal", "calibration", "test"])),
]:
    sub = df_mp[mask].copy()
    bins = [
        ("<12h (recent)", sub["ecg_lead_time_hr"] < 12.0),
        ("12-18h", (sub["ecg_lead_time_hr"] >= 12.0) & (sub["ecg_lead_time_hr"] < 18.0)),
        ("18-24h (early-ICU)", sub["ecg_lead_time_hr"] >= 18.0),
        ("<18h combined", sub["ecg_lead_time_hr"] < 18.0),
        ("All", np.ones(len(sub), dtype=bool)),
    ]
    print(f"\n=== {split_name} (n={len(sub)}, ev={int(sub[y_col].sum())}) ===")
    for bname, bmask in bins:
        d = sub[bmask]
        y = d[y_col].to_numpy().astype(int)
        n, ev = len(d), int(y.sum())
        if ev >= 2 and ev < n:
            a2 = roc_auc_score(y, d["p_M2"])
            a3 = roc_auc_score(y, d["p_M3"])
            a64 = roc_auc_score(y, d["p_M_naive64"])
            sw = roc_auc_score(y, d["s_waveform"])
            ll2 = log_loss(y, np.clip(d["p_M2"], 1e-6, 1-1e-6))
            ll3 = log_loss(y, np.clip(d["p_M3"], 1e-6, 1-1e-6))
            ll64 = log_loss(y, np.clip(d["p_M_naive64"], 1e-6, 1-1e-6))
            rng = np.random.default_rng(42)
            p2, p3, p64 = d["p_M2"].to_numpy(), d["p_M3"].to_numpy(), d["p_M_naive64"].to_numpy()
            d32, d642 = [], []
            for _ in range(2000):
                idx = rng.integers(0, n, size=n)
                yb = y[idx]
                if yb.sum() == 0 or yb.sum() == n:
                    continue
                b2 = roc_auc_score(yb, p2[idx])
                d32.append(roc_auc_score(yb, p3[idx]) - b2)
                d642.append(roc_auc_score(yb, p64[idx]) - b2)
            d32, d642 = np.array(d32), np.array(d642)
            p32 = min(1.0, 2 * min((d32 <= 0).mean(), (d32 >= 0).mean()))
            p642 = min(1.0, 2 * min((d642 <= 0).mean(), (d642 >= 0).mean()))
            ci32 = f"{np.percentile(d32,2.5):+.4f} to {np.percentile(d32,97.5):+.4f}"
            ci64 = f"{np.percentile(d642,2.5):+.4f} to {np.percentile(d642,97.5):+.4f}"
            print(f"  {bname:18s}: n={n:4d}, ev={ev:3d} ({100*ev/n:4.1f}%) | probe={sw:.4f} | Stg2={a2:.4f} Stg3={a3:.4f} (d={a3-a2:+.4f} [{ci32}], P={p32:.3f}; dLL={ll3-ll2:+.4f}) | Fix64={a64:.4f} (d={a64-a2:+.4f} [{ci64}], P={p642:.3f})")
            rows.append(dict(split=split_name, stratum=bname, n=n, events=ev, event_rate_pct=round(100*ev/n,2),
                             probe_8pc_auroc=round(sw,5), stage2_auroc=round(a2,5), stage3_auroc=round(a3,5),
                             delta_s3_vs_s2=round(a3-a2,5), delta_s3_ci=ci32, delta_s3_p=round(p32,4),
                             delta_ll_s3_minus_s2=round(ll3-ll2,5),
                             fixed64_auroc=round(a64,5), delta_f64_vs_s2=round(a64-a2,5), delta_f64_ci=ci64, delta_f64_p=round(p642,4)))
pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
print(f"\nSaved {OUT_CSV}")
