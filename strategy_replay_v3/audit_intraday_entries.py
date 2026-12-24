"""Audit intraday entries against the same candle data and indicator implementation.
Run after the backtest from strategy_replay_v3 directory.
"""
import argparse
from pathlib import Path
import pandas as pd
from core.config import load_profile
from core.data import load_candles
from run_backtest import compute_indicators, resolve_config_path
from diagnose_bst_open import opening_states

def stamp(x):
    t = pd.Timestamp(x)
    return t.tz_localize(None) if t.tzinfo is not None else t

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="B.yaml")
    p.add_argument("--trades", default="reports/strategy_replay_v3_B/BST_OPEN_INTRADAY/trades.csv")
    args = p.parse_args()
    cfg = load_profile(resolve_config_path(args.config))
    df = load_candles(cfg["data_csv"])
    ind = compute_indicators(df, cfg)
    _, op = opening_states(*(df[k].to_numpy(dtype=float) for k in ("high","low","close","open")),
                           int(cfg["st_fast_atr_length"]), float(cfg["st_fast_factor"]))
    idx = {stamp(t): i for i,t in enumerate(df["begin"])}
    trades = pd.read_csv(args.trades)
    rows = []
    for _, tr in trades.iterrows():
        if pd.isna(tr.get("entry_time")) or tr.get("exit_reason") == "open_position":
            continue
        t = stamp(tr["entry_time"])
        i = idx.get(t)
        if i is None or i == 0:
            rows.append({"trade_id":tr["trade_id"], "entry_time":str(t), "audit":"NO_CANDLE"})
            continue
        mt, mc, bt = (stamp(tr[k]) for k in ("mst_signal_time","macd_cross_time","bst_signal_time"))
        same_day = all(x.date() == t.date() for x in (mt,mc,bt))
        mst = ind["st_slow_dir"][i-1]
        macd = ind["macd_line"][i-1] > ind["macd_signal"][i-1]
        bst = ind["st_fast_dir"][i-1] == "down" and op[i] == "up"
        ok = same_day and max(mt, mc) <= bt == t and mst == "up" and macd and bst
        rows.append({"trade_id":tr["trade_id"], "entry_time":str(t),
            "mst_signal_time":str(mt),"macd_cross_time":str(mc),"bst_signal_time":str(bt),
            "entry_ref":tr["entry_reference_price"], "net_pnl":tr["net_pnl"],
            "mst_prev":mst,"macd_above_prev":bool(macd),
            "bst_prev_close":ind["st_fast_dir"][i-1],"bst_at_open":op[i],
            "bst_at_close":ind["st_fast_dir"][i],"same_day":same_day,
            "audit":"PASS" if ok else "FAIL"})
    out = Path(args.trades).with_name("entry_audit.csv")
    pd.DataFrame(rows).to_csv(out,index=False,encoding="utf-8-sig")
    print("Audit:", out)
    for r in sorted(rows,key=lambda x:float(x.get("net_pnl",0))):
        print(r)
    if any(r["audit"] != "PASS" for r in rows):
        raise SystemExit("FAIL: entry audit failed")
    print("PASS:",len(rows),"entries (internal consistency only; not terminal parity)")
if __name__ == "__main__":
    main()
