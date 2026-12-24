"""Диагностика БСТ на открытии и закрытии минуты. Не торговый бэктест."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from core.config import load_profile
from core.data import load_candles
from core.indicators import wilder_atr, supertrend

def opening_states(h, l, c, o, length, factor):
    # Воспроизводим закрытые полосы; на открытии текущая свеча имеет H=L=C=O.
    atr = wilder_atr(h, l, c, length)
    _, dirs = supertrend(h, l, c, length, factor)
    n = len(c)
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    opdir = np.full(n, None, dtype=object)
    for i in range(n):
        if np.isnan(atr[i]):
            continue
        mid = (h[i]+l[i])/2
        u, d = mid+factor*atr[i], mid-factor*atr[i]
        if i == 0 or np.isnan(upper[i-1]):
            upper[i], lower[i] = u, d
            continue
        pu, pl = upper[i-1], lower[i-1]
        upper[i] = u if u < pu or c[i-1] > pu else pu
        lower[i] = d if d > pl or c[i-1] < pl else pl
        # ATR на первом тике: TR = abs(open - previous close).
        a = (atr[i-1]*(length-1)+abs(o[i]-c[i-1]))/length
        ou, ol = o[i]+factor*a, o[i]-factor*a
        ou = ou if ou < pu or c[i-1] > pu else pu
        ol = ol if ol > pl or c[i-1] < pl else pl
        opdir[i] = ("up" if o[i] > ou else "down") if dirs[i-1] == "down" else ("down" if o[i] < ol else "up")
    return dirs, opdir

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="A.yaml")
    args = p.parse_args()
    cfg = load_profile(args.config)
    df = load_candles(cfg["data_csv"])
    h,l,c,o = (df[k].to_numpy(dtype=float) for k in ("high","low","close","open"))
    dirs, op = opening_states(h,l,c,o,int(cfg["st_fast_atr_length"]),float(cfg["st_fast_factor"]))
    rows = []
    for i in range(1,len(df)):
        t = df["begin"].iloc[i]
        if not (pd.Timestamp(cfg["window_start"]) <= t < pd.Timestamp(cfg["window_end"])+pd.Timedelta(days=1)):
            continue
        if dirs[i-1] != "down":
            continue
        at_open = op[i] == "up"
        at_close = dirs[i] == "up"
        if not (at_open or at_close):
            continue
        rows.append({"time":str(t),"prev_close":c[i-1],"open":o[i],"high":h[i],"low":l[i],"close":c[i],
                     "bst_at_open":bool(at_open),"bst_at_close":bool(at_close),
                     "open_above_prev_close":bool(o[i]>c[i-1]),
                     "classification":"both" if at_open and at_close else "open_only" if at_open else "close_only"})
    out = Path("reports/open_signal_diagnostic")
    out.mkdir(parents=True,exist_ok=True)
    table = pd.DataFrame(rows,columns=["time","prev_close","open","high","low","close","bst_at_open","bst_at_close","open_above_prev_close","classification"])
    table.to_csv(out/"bst_open_vs_close.csv",index=False,encoding="utf-8-sig")
    print("БСТ: сравнение открытия и закрытия, все сигналы (без фильтров МСТ/MACD и без сделок)")
    print("На открытии:", int(table.bst_at_open.sum()))
    print("На закрытии:", int(table.bst_at_close.sum()))
    print("По категориям:", table.classification.value_counts().to_dict())
    print("Отчёт:",out/"bst_open_vs_close.csv")
    print("Внутриминутные переключения между open и close неизвестны без тиков.")

if __name__ == "__main__":
    main()
