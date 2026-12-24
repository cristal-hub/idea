"""Convert T-Bank historical trades gzip to INTRABAR CSV (MSK)."""
import argparse
from pathlib import Path
import pandas as pd

def main():
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("--out", default="data/ticks/VKCO_TQBR_2026-11-19.csv")
    a = p.parse_args()
    d = pd.read_csv(a.source, compression="infer")
    required = {"TRADE_TS","TICKER_CC","PRICE","QUANTITY"}
    if not required.issubset(d.columns):
        raise SystemExit("Missing columns: " + str(required-set(d.columns)))
    if not d["TICKER_CC"].eq("VKCO_TQBR").all():
        raise SystemExit("Unexpected instrument")
    ts = pd.to_datetime(d["TRADE_TS"], utc=True, errors="raise")
    d = d.assign(_ts=ts, _row=range(len(d))).sort_values(["_ts","_row"], kind="stable")
    out = pd.DataFrame({"time":d["_ts"].dt.tz_convert("Europe/Moscow").dt.tz_localize(None),
                        "price":pd.to_numeric(d["PRICE"],errors="raise"),
                        "volume":pd.to_numeric(d["QUANTITY"],errors="raise"),
                        "tradeno":d["_row"]})
    if out.empty or out.isna().any().any() or (out["price"]<=0).any() or (out["volume"]<=0).any():
        raise SystemExit("Invalid trades")
    path=Path(a.out)
    path.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(path,index=False)
    print("Saved:",path,"rows:",len(out),"MSK:",out.time.min(),"..",out.time.max())
    print("Same timestamp ties use original file order; no exchange trade ID supplied.")
if __name__=="__main__":
    main()
