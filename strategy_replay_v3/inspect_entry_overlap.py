# -*- coding: utf-8 -*-
"""Descriptive analysis only: compare entry features by realized exit reason."""
import argparse
from pathlib import Path
import pandas as pd

FEATURES = ["distance_to_mst_pct", "macd_hist_pct_prev", "return_3bars_pct",
            "return_5bars_pct", "return_15bars_pct", "prev_volume_vs_20bar_mean"]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--report", required=True)
    a = p.parse_args()
    folder = Path(a.report)
    d = pd.read_csv(folder / "entry_features.csv", encoding="utf-8-sig")
    missing = set(FEATURES + ["trade_id", "entry_time", "exit_reason", "net_pnl"]) - set(d.columns)
    if missing:
        raise SystemExit(f"Missing columns: {sorted(missing)}")
    if d.empty:
        raise SystemExit("No trades")
    for f in FEATURES:
        d[f] = pd.to_numeric(d[f], errors="coerce")
    d = d.sort_values("entry_time").copy()
    print("ALL CLOSED TRADES (entry features; exit reason known only afterwards)")
    cols = ["trade_id", "entry_time", "exit_reason", "net_pnl"] + FEATURES
    print(d[cols].round(4).to_string(index=False))
    rows = []
    for f in FEATURES:
        for reason, g in d.groupby("exit_reason"):
            v = g[f].dropna()
            rows.append({"feature": f, "exit_reason": reason, "n": len(v),
                         "min": v.min(), "q25": v.quantile(.25),
                         "median": v.median(), "q75": v.quantile(.75), "max": v.max()})
    ranges = pd.DataFrame(rows)
    print("\nGROUP RANGES")
    print(ranges.round(4).to_string(index=False))
    ranges.to_csv(folder / "entry_overlap_ranges.csv", index=False, encoding="utf-8-sig")
    pairs = []
    for f in FEATURES:
        for left, right in [("initial_stop", "trailing"), ("initial_stop", "breakeven"),
                            ("breakeven", "trailing")]:
            x = d.loc[d.exit_reason.eq(left), f].dropna()
            y = d.loc[d.exit_reason.eq(right), f].dropna()
            if x.empty or y.empty:
                continue
            lo, hi = max(x.min(), y.min()), min(x.max(), y.max())
            pairs.append({"feature": f, "group_a": left, "group_b": right,
                          "n_a": len(x), "n_b": len(y),
                          "overlap_min": lo if lo <= hi else float("nan"),
                          "overlap_max": hi if lo <= hi else float("nan"),
                          "a_in_overlap": int(x.between(lo, hi).sum()) if lo <= hi else 0,
                          "b_in_overlap": int(y.between(lo, hi).sum()) if lo <= hi else 0,
                          "prob_b_gt_a": float(((y.to_numpy()[:, None] > x.to_numpy()).sum()
                              + .5 * (y.to_numpy()[:, None] == x.to_numpy()).sum()) / (len(x)*len(y)))})
    overlap = pd.DataFrame(pairs)
    print("\nPAIRWISE OVERLAP (prob_b_gt_a: ties count half; 0.5 = no rank separation)")
    print(overlap.round(4).to_string(index=False))
    overlap.to_csv(folder / "entry_overlap_pairs.csv", index=False, encoding="utf-8-sig")
    print("\nSaved entry_overlap_ranges.csv and entry_overlap_pairs.csv")
    print("Exploratory only: 25 or fewer trades cannot validate a filter. No strategy changes.")

if __name__ == "__main__":
    main()
