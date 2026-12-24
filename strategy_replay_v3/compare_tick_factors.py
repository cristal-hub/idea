# -*- coding: utf-8 -*-
"""Диагностика БСТ по реальным тикам: сравнение факторов 2 и 3, без сделок."""
import argparse
import pandas as pd
from core.config import load_profile
from core.data import load_candles
from core.tick_loader import load_ticks
from core.incremental import SupertrendInc, MacdInc

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--ticks", required=True)
    a = p.parse_args()
    c = load_profile(a.config)
    df = load_candles(c["data_csv"])
    ticks, _ = load_ticks(a.ticks)
    if ticks.empty:
        raise ValueError("Нет тиков")
    ticks = ticks.sort_values(["time", "tradeno"], kind="stable") if "tradeno" in ticks else ticks.sort_values("time", kind="stable")
    start = pd.Timestamp(ticks.time.iloc[0]).floor("min")
    warm = df[df.begin < start]
    models = {
        "MST": SupertrendInc(int(c["st_slow_atr_length"]), float(c["st_slow_factor"])),
        "BST_cfg": SupertrendInc(int(c["st_fast_atr_length"]), float(c["st_fast_factor"])),
        "BST_2": SupertrendInc(int(c["st_fast_atr_length"]), 2.0),
        "BST_3": SupertrendInc(int(c["st_fast_atr_length"]), 3.0),
    }
    macd = MacdInc(int(c["macd_fast"]), int(c["macd_slow"]), int(c["macd_signal"]))
    for r in warm.itertuples():
        for m in models.values():
            m.update(r.open, r.high, r.low, r.close)
        macd.update(r.open, r.high, r.low, r.close)
    print("Прогрев:", len(warm), "свечей; начало тиков:", start)
    print("БСТ из конфига:", c["st_fast_atr_length"], c["st_fast_factor"])
    targets = {"12:34", "13:31", "14:21", "14:24", "14:25", "14:42", "14:43", "14:44"}
    minute = None
    o = h = l = close = None
    prev = {k: m.prev_dir for k, m in models.items()}
    prev["MACD"] = None
    rows = []
    for r in ticks.itertuples():
        t = pd.Timestamp(r.time)
        mn = t.floor("min")
        price = float(r.price)
        if mn != minute:
            if minute is not None:
                for m in models.values():
                    m.update(o, h, l, close)
                macd.update(o, h, l, close)
            minute = mn
            o = h = l = close = price
        h, l, close = max(h, price), min(l, price), price
        values = {}
        for k, m in models.items():
            line, direction = m.tentative(o, h, l, close)
            values[k] = (line, direction)
        ml, ms = macd.tentative(o, h, l, close)
        values["MACD"] = (None if ml is None or ms is None else ml-ms,
                          None if ml is None or ms is None else ("above" if ml > ms else "below"))
        changed = [k for k, (_, d) in values.items() if d != prev[k]]
        if t.strftime("%H:%M") in targets and (changed or not rows or rows[-1]["minute"] != str(mn)):
            row = {"time": str(t), "minute": str(mn), "price": price, "changed": ",".join(changed)}
            for k, (line, direction) in values.items():
                row[k + "_dir"] = direction
                row[k + "_line"] = None if line is None else round(float(line), 6)
            rows.append(row)
        prev = {k: d for k, (_, d) in values.items()}
    out = pd.DataFrame(rows)
    import os
    os.makedirs("reports/indicator_parity", exist_ok=True)
    path = "reports/indicator_parity/tick_factor_compare.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print("Сохранено:", path, "строк:", len(out))
    if not out.empty:
        print(out.to_string(index=False))
if __name__ == "__main__":
    main()
