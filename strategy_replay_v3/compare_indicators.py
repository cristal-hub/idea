"""Сверка индикаторов с терминалом. Только закрытые минутные свечи, без сделок."""
import argparse
from pathlib import Path
import pandas as pd
from core.config import load_profile
from core.data import load_candles
from core.indicators import supertrend, wilder_atr, macd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="B.yaml")
    p.add_argument("--date", default="2026-11-19")
    a = p.parse_args()
    cfg = load_profile(a.config)
    df = load_candles(cfg["data_csv"])
    h, l, c = (df[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    fast, fd = supertrend(h, l, c, int(cfg["st_fast_atr_length"]), float(cfg["st_fast_factor"]))
    slow, sd = supertrend(h, l, c, int(cfg["st_slow_atr_length"]), float(cfg["st_slow_factor"]))
    fa = wilder_atr(h, l, c, int(cfg["st_fast_atr_length"]))
    sa = wilder_atr(h, l, c, int(cfg["st_slow_atr_length"]))
    m, sig = macd(c, int(cfg["macd_fast"]), int(cfg["macd_slow"]), int(cfg["macd_signal"]))
    out = df[["begin", "end", "open", "high", "low", "close"]].copy()
    out["bst_line"] = fast
    out["bst_dir"] = fd
    out["bst_atr"] = fa
    out["mst_line"] = slow
    out["mst_dir"] = sd
    out["mst_atr"] = sa
    out["macd"] = m
    out["macd_signal"] = sig
    out["macd_hist"] = m - sig
    out["bst_flip_up"] = (out.bst_dir == "up") & (out.bst_dir.shift(1) == "down")
    out["mst_flip_up"] = (out.mst_dir == "up") & (out.mst_dir.shift(1) == "down")
    out["macd_cross_up"] = (out.macd_hist > 0) & (out.macd_hist.shift(1) <= 0)
    out["macd_cross_down"] = (out.macd_hist < 0) & (out.macd_hist.shift(1) >= 0)
    # Сравнение по времени CSV, без неявного перевода часового пояса.
    out = out[out.begin.dt.strftime("%Y-%m-%d") == a.date]
    if out.empty:
        raise SystemExit("Нет свечей за выбранную дату в CSV")
    folder = Path("reports/indicator_parity")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("indicators_" + a.date + ".csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print("Время как в CSV. Значения рассчитаны на ЗАКРЫТИИ свечи, не тиковые.")
    print("Файл:", path)
    sub = out[out.begin.dt.strftime("%H:%M").between("13:00", "15:00")]
    print(sub[["begin", "close", "bst_line", "bst_dir", "mst_line", "mst_dir", "macd_hist", "bst_flip_up", "mst_flip_up", "macd_cross_up"]].to_string(index=False))
    print("Это сравнение с терминалом, а не подтверждение совпадения.")
if __name__ == "__main__":
    main()
