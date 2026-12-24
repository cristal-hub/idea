"""Verify BST opening direction against existing batch indicator on causal prefixes."""
import argparse
from pathlib import Path
import numpy as np
from core.config import load_profile
from core.data import load_candles
from core.indicators import supertrend
from diagnose_bst_open import opening_states

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="A.yaml")
    p.add_argument("--samples", type=int, default=100)
    args = p.parse_args()
    cfg = load_profile(args.config)
    df = load_candles(cfg["data_csv"])
    h,l,c,o = (df[k].to_numpy(dtype=float) for k in ("high","low","close","open"))
    length, factor = int(cfg["st_fast_atr_length"]), float(cfg["st_fast_factor"])
    dirs, opening = opening_states(h,l,c,o,length,factor)
    # Include all opening flips and a spread of other valid observations.
    valid = [i for i in range(1,len(c)) if dirs[i-1] in ("up","down") and opening[i] in ("up","down")]
    flips = [i for i in valid if dirs[i-1]=="down" and opening[i]=="up"]
    sample = set(flips)
    if valid and args.samples > 0:
        sample.update(valid[j] for j in np.linspace(0,len(valid)-1,min(args.samples,len(valid)),dtype=int))
    errors = []
    for i in sorted(sample):
        # Replace current candle with its opening tick; no future OHLC is supplied.
        _, ref = supertrend(np.append(h[:i],o[i]),np.append(l[:i],o[i]),
                            np.append(c[:i],o[i]),length,factor)
        if ref[-1] != opening[i]:
            errors.append((str(df["begin"].iloc[i]),str(opening[i]),str(ref[-1])))
    print("Проверено точек:",len(sample))
    print("Расхождений:",len(errors))
    for e in errors[:20]: print(e)
    print("PASS" if not errors else "FAIL")
    if errors: raise SystemExit(1)

if __name__ == "__main__":
    main()
