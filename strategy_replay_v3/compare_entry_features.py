# -*- coding: utf-8 -*-
"""Exploratory entry features for BST_OPEN; no strategy changes or orders."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from core.config import load_profile
from core.data import load_candles
from run_backtest import compute_indicators


def local_time(x):
    t = pd.Timestamp(x)
    return t.tz_convert("Europe/Moscow").tz_localize(None) if t.tzinfo else t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--data")
    a = p.parse_args()
    cfg = load_profile(a.config)
    df = load_candles(a.data or cfg["data_csv"])
    times = [local_time(t) for t in df["begin"]]
    lookup = {t: i for i, t in enumerate(times)}
    ind = compute_indicators(df, cfg)
    folder = Path(a.report)
    trades = pd.read_csv(folder / "trades.csv", encoding="utf-8-sig")
    rows = []
    for _, r in trades.iterrows():
        if pd.isna(r["exit_time"]):
            continue
        if r["execution_mode"] != "BST_OPEN":
            raise ValueError("Expected BST_OPEN report")
        t = local_time(r["entry_time"])
        if t not in lookup:
            raise ValueError(f"Entry missing from candles: {t}")
        i = lookup[t]
        if i < 1:
            raise ValueError("No previous closed candle")
        prev = i - 1
        op = float(df["open"].iloc[i])
        slow = float(ind["st_slow_line"][prev])
        ml = float(ind["macd_line"][prev])
        ms = float(ind["macd_signal"][prev])
        def ret(n):
            return (op / float(df["close"].iloc[i-n]) - 1) * 100 if i >= n else np.nan
        def volume_ratio():
            if i < 20:
                return np.nan
            avg = float(df["volume"].iloc[i-20:i].mean())
            return float(df["volume"].iloc[prev]) / avg if avg > 0 else np.nan
        rows.append({
            "trade_id": r["trade_id"], "entry_time": str(t),
            "exit_reason": r["exit_reason"], "net_pnl": r["net_pnl"],
            "open": op, "slow_line_prev": slow,
            "distance_to_mst_pct": (op / slow - 1) * 100 if slow > 0 else np.nan,
            "macd_hist_prev": ml - ms,
            "macd_hist_pct_prev": (ml - ms) / op * 100,
            "return_3bars_pct": ret(3), "return_5bars_pct": ret(5),
            "return_15bars_pct": ret(15),
            "prev_volume_vs_20bar_mean": volume_ratio(),
        })
    if not rows:
        raise SystemExit("No closed trades")
    out = pd.DataFrame(rows)
    out.to_csv(folder / "entry_features.csv", index=False, encoding="utf-8-sig")
    features = ["distance_to_mst_pct", "macd_hist_pct_prev", "return_3bars_pct",
                "return_5bars_pct", "return_15bars_pct", "prev_volume_vs_20bar_mean"]
    summary = []
    for reason, g in out.groupby("exit_reason", dropna=False):
        for f in features:
            v = g[f].dropna()
            summary.append({"exit_reason": reason, "trades": len(g), "feature": f,
                            "valid": len(v), "mean": v.mean(), "median": v.median()})
    s = pd.DataFrame(summary)
    s.to_csv(folder / "entry_features_summary.csv", index=False, encoding="utf-8-sig")
    print(s.round(4).to_string(index=False))
    print("Saved:", folder / "entry_features.csv")
    print("Saved:", folder / "entry_features_summary.csv")
    print("Exploratory groups by future exit; not entry signals. No current-bar HLC used.")


if __name__ == "__main__":
    main()
