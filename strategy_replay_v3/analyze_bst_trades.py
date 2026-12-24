# -*- coding: utf-8 -*-
"""Post-trade diagnostics for BST_OPEN. Historical analysis only; no orders."""
import argparse
from pathlib import Path
import pandas as pd
from core.config import load_profile
from core.data import load_candles

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--report", required=True, help="directory containing trades.csv")
    p.add_argument("--data", help="override candle CSV")
    a = p.parse_args()
    cfg = load_profile(a.config)
    df = load_candles(a.data or cfg["data_csv"])
    times = pd.to_datetime(df["begin"]).dt.tz_localize(None)
    lookup = {t: i for i, t in enumerate(times)}
    folder = Path(a.report)
    trades = pd.read_csv(folder / "trades.csv", encoding="utf-8-sig")
    rows = []
    def ts(v):
        return pd.Timestamp(v).tz_localize(None)
    for _, r in trades.iterrows():
        if pd.isna(r["exit_time"]):
            continue
        et, xt = ts(r["entry_time"]), ts(r["exit_time"])
        if et not in lookup or xt not in lookup:
            raise ValueError(f"Trade time missing in candles: {et}, {xt}")
        i, j = lookup[et], lookup[xt]
        if j < i:
            raise ValueError("Exit before entry")
        entry = float(r["entry_exec_price"])
        qty = float(r["quantity"])
        fees = float(r["buy_commission"]) + float(r["sell_commission"])
        slip = float(r["buy_slippage"]) + float(r["sell_slippage"])
        net = float(r["net_pnl"])
        row = dict(trade_id=r["trade_id"], entry_time=str(et), exit_time=str(xt),
                   exit_reason=r["exit_reason"], exit_kind=r["exit_kind"],
                   entry_exec=entry, exit_exec=r["exit_exec_price"], qty=qty,
                   bars_held=j-i+1, net=net, commissions=fees, slippage=slip,
                   pnl_before_costs=net+fees+slip,
                   initial_risk_rub=(entry-float(r["initial_stop"]))*qty,
                   recorded_max_pct=(float(r["max_price"])/entry-1)*100)
        # Exit candle's high/low may occur after exit; exclude it.
        held = df.iloc[i:j]
        row["mfe_complete_bars_pct"] = (float(held.high.max())/entry-1)*100 if len(held) else None
        row["mae_complete_bars_pct"] = (float(held.low.min())/entry-1)*100 if len(held) else None
        # Next available candles after exit, same calendar day; no exit candle.
        # These are observed price excursions, not executable profits.
        for horizon in (5, 15, 30):
            after = df.iloc[j+1:j+1+horizon]
            after = after.loc[times.iloc[j+1:j+1+horizon].dt.date.values == xt.date()]
            row[f"post_{horizon}_bars"] = len(after)
            ref = float(r["exit_reference_price"])
            row[f"post_{horizon}_max_pct"] = (float(after.high.max())/ref-1)*100 if len(after) else None
            row[f"post_{horizon}_min_pct"] = (float(after.low.min())/ref-1)*100 if len(after) else None
        rows.append(row)
    if not rows:
        raise SystemExit("No closed trades")
    out = pd.DataFrame(rows)
    out.to_csv(folder / "trade_diagnostics.csv", index=False, encoding="utf-8-sig")
    def stats(g):
        return pd.Series({"trades":len(g), "net":g.net.sum(),
                          "before_costs":g.pnl_before_costs.sum(),
                          "commissions":g.commissions.sum(), "slippage":g.slippage.sum(),
                          "wins":int((g.net>0).sum()),
                          "mean_bars":g.bars_held.mean(),
                          "mean_recorded_max_pct":g.recorded_max_pct.mean(),
                          "post_15_max_pct_mean":g.post_15_max_pct.mean(),
                          "post_15_min_pct_mean":g.post_15_min_pct.mean()})
    groups = []
    for reason, g in out.groupby("exit_reason", dropna=False):
        s = stats(g).to_dict()
        groups.append({"exit_reason":reason, **s})
    total = {"exit_reason":"ALL", **stats(out).to_dict()}
    summary = pd.DataFrame([total]+groups)
    summary.to_csv(folder / "trade_diagnostics_summary.csv", index=False, encoding="utf-8-sig")
    print(summary.round(3).to_string(index=False))
    print("Saved:", folder / "trade_diagnostics.csv")
    print("Saved:", folder / "trade_diagnostics_summary.csv")
    print("Post-exit: next available bars on same day, excluding exit bar; not tradable PnL.")

if __name__ == "__main__":
    main()
