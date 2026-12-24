# -*- coding: utf-8 -*-
"""Полная диагностика MST/BST/MACD по тикам и закрытым минутам.

Ничего не торгует и не меняет. Создаёт:
  reports/indicator_parity/all_indicator_events.csv
  reports/indicator_parity/all_indicator_minutes.csv
Показывает отдельно внутриминутные переключения и подтверждённые закрытия.
"""
import argparse
import os
import pandas as pd

from core.config import load_profile
from core.data import load_candles
from core.tick_loader import load_ticks, aggregate_ticks_to_minutes
from core.incremental import SupertrendInc, MacdInc


def direction(value):
    return None if value is None else str(value)


def macd_relation(line, signal):
    if line is None or signal is None:
        return None
    return "above" if float(line) > float(signal) else "not_above"


def main():
    parser = argparse.ArgumentParser(description="Сверка МСТ, БСТ и MACD на тиках и закрытии минут")
    parser.add_argument("--config", required=True)
    parser.add_argument("--ticks", required=True)
    parser.add_argument("--from", dest="time_from", default="13:15")
    parser.add_argument("--to", dest="time_to", default="14:40")
    args = parser.parse_args()

    cfg = load_profile(args.config)
    candles = load_candles(cfg["data_csv"])
    ticks, tick_desc = load_ticks(args.ticks)
    if ticks.empty:
        raise SystemExit("Тиковый файл пуст.")
    ticks = ticks.sort_values(["time", "tradeno"], kind="stable").reset_index(drop=True)
    first_minute = pd.Timestamp(ticks.time.iloc[0]).floor("min")
    warm = candles[candles.begin < first_minute]

    mst = SupertrendInc(int(cfg["st_slow_atr_length"]), float(cfg["st_slow_factor"]))
    bst = SupertrendInc(int(cfg["st_fast_atr_length"]), float(cfg["st_fast_factor"]))
    macd = MacdInc(int(cfg["macd_fast"]), int(cfg["macd_slow"]), int(cfg["macd_signal"]))

    # Прогрев строго закрытыми минутными свечами до первого тика.
    for r in warm.itertuples():
        mst.update(r.open, r.high, r.low, r.close)
        bst.update(r.open, r.high, r.low, r.close)
        macd.update(r.open, r.high, r.low, r.close)

    confirmed = {
        "MST": direction(mst.prev_dir),
        "BST": direction(bst.prev_dir),
        "MACD": macd_relation(
            macd.ema_fast - macd.ema_slow if macd.ema_fast is not None and macd.ema_slow is not None and macd.count >= macd.slow else None,
            macd.ema_sig if macd.line_valid_count >= macd.signal else None
        ),
    }
    provisional = dict(confirmed)
    event_rows = []
    minute_rows = []
    forming = None
    minute_key = None
    minute_ticks = 0

    def add_event(ts, minute, indicator, mode, old, new, price, line=None, signal=None):
        event_rows.append({
            "time": pd.Timestamp(ts).isoformat(),
            "minute": pd.Timestamp(minute).isoformat(),
            "indicator": indicator,
            "mode": mode,
            "from": old,
            "to": new,
            "price": price,
            "line": line,
            "signal_line": signal,
        })

    def confirm_minute(f):
        nonlocal confirmed, provisional
        # Обновляем все три индикатора закрытой свечой.
        _, mst_dir = mst.update(f["open"], f["high"], f["low"], f["close"])
        _, bst_dir = bst.update(f["open"], f["high"], f["low"], f["close"])
        ml, ms = macd.update(f["open"], f["high"], f["low"], f["close"])
        current = {
            "MST": direction(mst_dir),
            "BST": direction(bst_dir),
            "MACD": macd_relation(ml, ms),
        }
        for name in ("MST", "BST", "MACD"):
            if current[name] is not None and confirmed[name] is not None and current[name] != confirmed[name]:
                add_event(f["minute"] + pd.Timedelta(minutes=1), f["minute"], name,
                          "CLOSED_MINUTE", confirmed[name], current[name], f["close"],
                          ml if name == "MACD" else None, ms if name == "MACD" else None)
        confirmed = {k: (current[k] if current[k] is not None else confirmed[k]) for k in confirmed}
        provisional = dict(confirmed)
        minute_rows.append({
            "minute": pd.Timestamp(f["minute"]).isoformat(),
            "ticks": f["ticks"],
            "tick_open": f["open"], "tick_high": f["high"],
            "tick_low": f["low"], "tick_close": f["close"],
            "MST_close": confirmed["MST"], "BST_close": confirmed["BST"],
            "MACD_relation_close": confirmed["MACD"],
            "MACD_line_close": ml, "MACD_signal_close": ms,
        })

    for r in ticks.itertuples():
        ts = pd.Timestamp(r.time)
        mn = ts.floor("min")
        price = float(r.price)
        if minute_key is None:
            minute_key = mn
            forming = {"minute": mn, "open": price, "high": price, "low": price,
                       "close": price, "ticks": 0}
        elif mn != minute_key:
            confirm_minute(forming)
            minute_key = mn
            forming = {"minute": mn, "open": price, "high": price, "low": price,
                       "close": price, "ticks": 0}

        forming["high"] = max(forming["high"], price)
        forming["low"] = min(forming["low"], price)
        forming["close"] = price
        forming["ticks"] += 1

        _, mst_t = mst.tentative(forming["open"], forming["high"], forming["low"], price)
        _, bst_t = bst.tentative(forming["open"], forming["high"], forming["low"], price)
        ml_t, ms_t = macd.tentative(forming["open"], forming["high"], forming["low"], price)
        now = {
            "MST": direction(mst_t),
            "BST": direction(bst_t),
            "MACD": macd_relation(ml_t, ms_t),
        }
        for name in ("MST", "BST", "MACD"):
            if now[name] is not None and provisional[name] is not None and now[name] != provisional[name]:
                add_event(ts, mn, name, "INTRABAR_TICK", provisional[name], now[name],
                          price, ml_t if name == "MACD" else None,
                          ms_t if name == "MACD" else None)
        provisional = {k: (now[k] if now[k] is not None else provisional[k]) for k in provisional}

    if forming is not None:
        # Последняя минута может быть неполной: не называем её подтверждённой.
        pass

    out_dir = os.path.join("reports", "indicator_parity")
    os.makedirs(out_dir, exist_ok=True)
    events = pd.DataFrame(event_rows)
    minutes = pd.DataFrame(minute_rows)

    # Сопоставление агрегированных тиков с исходными минутными свечами.
    tick_ohlc = aggregate_ticks_to_minutes(ticks)
    ref = candles[candles.begin.dt.date == pd.Timestamp(ticks.time.iloc[0]).date()].copy()
    compare = tick_ohlc.merge(ref[["begin", "open", "high", "low", "close"]],
                              on="begin", how="left", suffixes=("_ticks", "_candles"))
    for col in ("open", "high", "low", "close"):
        compare[col + "_diff"] = compare[col + "_ticks"] - compare[col + "_candles"]
    compare_path = os.path.join(out_dir, "tick_vs_candle_ohlc.csv")
    compare.to_csv(compare_path, index=False, encoding="utf-8-sig")

    events_path = os.path.join(out_dir, "all_indicator_events.csv")
    minutes_path = os.path.join(out_dir, "all_indicator_minutes.csv")
    events.to_csv(events_path, index=False, encoding="utf-8-sig")
    minutes.to_csv(minutes_path, index=False, encoding="utf-8-sig")

    print("=== ДИАГНОСТИКА МСТ / БСТ / MACD ===")
    print("Профиль:", args.config)
    print("Тики:", tick_desc, "| строк:", len(ticks))
    print("Прогрев:", len(warm), "закрытых свечей")
    print("Параметры: MST", cfg["st_slow_atr_length"], "/", cfg["st_slow_factor"],
          "| BST", cfg["st_fast_atr_length"], "/", cfg["st_fast_factor"],
          "| MACD", cfg["macd_fast"], "/", cfg["macd_slow"], "/", cfg["macd_signal"])
    print("Таймфрейм: 1m; MACD CLOSED_MINUTE отдельно от INTRABAR_TICK")
    print("События по времени", args.time_from, "-", args.time_to, "(время файла, MSK):")
    if not events.empty:
        view = events.copy()
        view["_clock"] = pd.to_datetime(view["time"]).dt.strftime("%H:%M:%S")
        view = view[(view["_clock"] >= args.time_from + ":00") &
                    (view["_clock"] <= args.time_to + ":59")]
        if view.empty:
            print("  В выбранном интервале переключений нет.")
        else:
            print(view[["time", "indicator", "mode", "from", "to", "price", "line", "signal_line"]]
                  .to_string(index=False))
    print("\nOHLC сверка тиков с минутными свечами:")
    if not compare.empty:
        matched = compare.dropna(subset=["open_candles"])
        print("Совпавших минут:", len(matched), "| всего минут с тиками:", len(compare))
        for col in ("open", "high", "low", "close"):
            bad = int((matched[col + "_diff"].abs() > 1e-9).sum())
            print(f"  {col}: расхождений {bad}")
    print("\nФайлы:")
    print(" ", events_path)
    print(" ", minutes_path)
    print(" ", compare_path)
    print("Важно: последняя минута файла не подтверждается, пока не пришёл тик следующей минуты.")


if __name__ == "__main__":
    main()
