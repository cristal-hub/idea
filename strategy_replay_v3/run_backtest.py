#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Запуск исторического бэктеста double_supertrend_macd_v2 (ТЗ V2).

Примеры (Windows PowerShell, Python 3.11):
  py -3.11 run_backtest.py --config config/double_supertrend_macd_v2_A.yaml --mode CLOSED_BAR
  py -3.11 run_backtest.py --config config/double_supertrend_macd_v2_B.yaml --mode CLOSED_BAR --no-slippage
  py -3.11 run_backtest.py --config config/double_supertrend_macd_v2_A.yaml --mode INTRABAR --ticks-csv data/ticks/VKCO_ticks.csv

Торговля исключительно виртуальная и историческая. Реальные заявки не отправляются.
INTRABAR без реальных тиков НЕ выполняется и не имитируется (ТЗ §5, §15).
"""
import argparse
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.config import load_profile
from core.data import load_candles, warmup_window_split
from core.engine_closed_bar import ClosedBarEngine
from core.engine_bst_open import OpenSignalEngine
from core.engine_bst_intraday import OpenSignalEngine as IntradayOpenEngine
from core.engine_intrabar import IntrabarEngine
from core.indicators import supertrend, macd
from core.journal import RunJournal
from core.metrics import summarize, write_summary
from core.tick_loader import TickDataUnavailable, load_ticks


def compute_indicators(df, cfg):
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    sl_line, sl_dir = supertrend(h, l, c, int(cfg["st_slow_atr_length"]), float(cfg["st_slow_factor"]))
    ft_line, ft_dir = supertrend(h, l, c, int(cfg["st_fast_atr_length"]), float(cfg["st_fast_factor"]))
    ml, ms = macd(c, int(cfg["macd_fast"]), int(cfg["macd_slow"]), int(cfg["macd_signal"]))
    return {
        "st_slow_line": sl_line, "st_slow_dir": sl_dir,
        "st_fast_line": ft_line, "st_fast_dir": ft_dir,
        "macd_line": ml, "macd_signal": ms,
    }


def resolve_config_path(value):
    if os.path.exists(value):
        return value
    here = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.join(here, "config", value)
    if os.path.exists(cand):
        return cand
    if os.path.exists(cand + ".yaml"):
        return cand + ".yaml"
    raise FileNotFoundError(f"Конфиг не найден: {value}")


def data_info_from(df, cfg):
    root = os.path.dirname(os.path.abspath(__file__))
    csv_disp = os.path.relpath(cfg.get("data_csv"), root) if cfg.get("data_csv") else None
    return {
        "csv": csv_disp,
        "candles": int(len(df)),
        "first_candle": pd.Timestamp(df["begin"].iloc[0]).isoformat(sep=" ") + " (MSK, +03:00)",
        "last_candle": pd.Timestamp(df["begin"].iloc[-1]).isoformat(sep=" ") + " (MSK, +03:00)",
        "last_close": float(df["close"].iloc[-1]),
        "timezone": "Europe/Moscow (UTC+03:00) — время MOEX ISS, совпадает с торговым терминалом",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", dest="config", default=None, help="путь к YAML-профилю")
    ap.add_argument("--mode", dest="mode", default="CLOSED_BAR",
                    choices=["CLOSED_BAR", "BST_OPEN", "BST_OPEN_INTRADAY", "INTRABAR"], help="режим исполнения (ТЗ §5)")
    ap.add_argument("--no-slippage", dest="no_slippage", action="store_true",
                    help="диагностический прогон: без проскальзывания, комиссия остаётся")
    ap.add_argument("--ticks", default=None,
                    help="источник тиков для INTRABAR: csv:<путь> или iss:<тикер>:<борд>")
    ap.add_argument("--data", default=None, help="переопределить путь к CSV минуток")
    ap.add_argument("--report-dir", default=None, help="каталог отчётов")
    args = ap.parse_args()

    if not args.config:
        ap.error("укажите --config <путь к YAML-профилю>")
    cfg = load_profile(resolve_config_path(args.config))
    if args.data:
        cfg["data_csv"] = args.data

    # метаданные инструмента имеют приоритет (лот/шаг цены)
    if cfg.get("meta_json") and os.path.exists(cfg["meta_json"]):
        with open(cfg["meta_json"], encoding="utf-8") as f:
            meta = json.load(f)
        cfg["lot"] = int(meta.get("lot", cfg["lot"]))
        cfg["minstep"] = float(meta.get("minstep", cfg["minstep"]))
        cfg["decimals"] = int(meta.get("decimals", 2))

    if args.no_slippage:
        cfg["_no_slippage"] = True
        cfg["slippage_side"] = 0.0

    df = load_candles(cfg["data_csv"])
    mode_suffix = args.mode + ("_noslip" if args.no_slippage else "")
    report_dir = args.report_dir or os.path.join(
        cfg.get("report_dir", "reports"), cfg["profile_name"], mode_suffix)
    journal = RunJournal(cfg["profile_name"], args.mode)

    t0 = time.perf_counter()
    data_info = data_info_from(df, cfg)

    if args.mode in ("CLOSED_BAR", "BST_OPEN", "BST_OPEN_INTRADAY"):
        ind = compute_indicators(df, cfg)
        if args.mode == "BST_OPEN_INTRADAY":
            cfg["_intraday_session"] = True
            engine = IntradayOpenEngine(cfg)
        else:
            engine = OpenSignalEngine(cfg) if args.mode == "BST_OPEN" else ClosedBarEngine(cfg)
        journal = engine.run(df, ind, journal)
        data_info["mode_note"] = ("сигналы только по закрытым свечам; вход по открытию "
                                  "следующей свечи (ТЗ §5, режим 1)")
        if args.mode in ("BST_OPEN", "BST_OPEN_INTRADAY"):
            data_info["mode_note"] = ("БСТ на первом тике минуты (open); МСТ и MACD по предыдущим закрытым свечам; "
                                      "стопы по OHLC, изменения защиты со следующей свечи. Не тиковый тест.")
        if args.mode == "BST_OPEN_INTRADAY":
            data_info["session_note"] = ("MSK 07:00–22:59; вход до 22:59, выход по open 22:59. "
                "Если свечи 22:59 нет — close последней доступной свечи до 22:59. "
                "Внутрисессионные гэпы сохраняются; ночного переноса нет.")
    else:
        # ---- INTRABAR: строго по реальным тикам ---- #
        ticks = None
        ticks_desc = None
        ticks_csv = args.ticks or (f"csv:{cfg['ticks_csv']}" if cfg.get("ticks_csv") else None)
        if not ticks_csv:
            raise TickDataUnavailable(
                "INTRABAR требует РЕАЛЬНЫЕ тиковые данные (ТЗ §5). Для окна "
                f"{cfg['window_start']}..{cfg['window_end']} официальные тики недоступны: "
                "архив обезличенных сделок MOEX (iss/downloads) выдаётся только по платной "
                "подписке (проверено 2026-12-23), текущая сессия ISS содержит только "
                "последний торговый день. Подмена тиков синтетикой или внутрисвечная "
                "интерполяция минутных OHLC запрещены ТЗ §5 и §15. "
                "Положите CSV с реальными тиками в data/ticks/ и укажите "
                "--ticks, либо запустите CLOSED_BAR.")
        ticks, ticks_desc = load_ticks(ticks_csv)
        if ticks.empty:
            raise TickDataUnavailable(
                f"Источник тиков пуст: {ticks_desc}. INTRABAR-прогон не выполняется.")
        # фильтр тиков по торговому окну
        ws = pd.Timestamp(cfg["window_start"])
        we = pd.Timestamp(cfg["window_end"]) + pd.Timedelta(days=1)
        ticks = ticks[(ticks["time"] >= ws) & (ticks["time"] < we)].reset_index(drop=True)
        if ticks.empty:
            raise TickDataUnavailable(
                f"В указанных тиках нет данных внутри окна {ws}..{we}: {ticks_desc}. "
                "INTRABAR-прогон не выполняется.")
        # Тики могут покрывать лишь часть запрошенного окна. Прогреваем индикаторы
        # всеми доступными свечами строго до первой тикововой минуты.
        first_tick_minute = pd.Timestamp(ticks["time"].iloc[0]).floor("min")
        warm_df = df[df["begin"] < first_tick_minute].reset_index(drop=True)
        engine = IntrabarEngine(cfg)
        journal = engine.run(ticks, warm_df, journal)
        data_info["ticks_source"] = ticks_desc
        data_info["ticks_requested_window"] = f'{cfg["window_start"]}..{cfg["window_end"]}'
        data_info["ticks_count"] = int(len(ticks))
        data_info["ticks_first"] = pd.Timestamp(ticks["time"].iloc[0]).isoformat(sep=" ")
        data_info["ticks_last"] = pd.Timestamp(ticks["time"].iloc[-1]).isoformat(sep=" ")
        # техническая сверка тиков с минутными свечами ISS (если дни пересекаются)
        try:
            from core.tick_loader import validate_ticks_against_candles
            overlap = df[(df["begin"] >= ticks["time"].min()) &
                         (df["begin"] <= ticks["time"].max() + pd.Timedelta(minutes=1))]
            data_info["ticks_vs_candles_check"] = validate_ticks_against_candles(ticks, overlap)
        except Exception as e:  # сверка не должна ломать прогон
            data_info["ticks_vs_candles_check"] = {"error": str(e)}

    runtime = time.perf_counter() - t0
    summary = summarize(cfg, journal, args.mode, runtime, data_info)
    outs = write_summary(report_dir, summary, journal, None)

    # ---- консольная сводка ---- #
    print(f"=== {cfg['profile_name']} | {args.mode}"
          + (" | БЕЗ ПРОСКАЛЬЗЫВАНИЯ" if args.no_slippage else "") + " ===")
    print(f"Данные: {data_info['candles']} свечей, {data_info['first_candle']} .. {data_info['last_candle']}")
    if args.mode == "INTRABAR":
        print(f"Тики: {data_info.get('ticks_count')} ({data_info.get('ticks_source')})")
    print(f"Закрытых сделок: {summary['count_trades_closed']}  "
          f"Чистая прибыль: {summary['net_profit_rub']} ₽  "
          f"Доходность: {summary['net_return_pct']} %")
    pf = summary["profit_factor"]
    print(f"PF: {pf if pf is not None else '—'}  "
          f"WinRate: {summary['win_rate_pct']} %  "
          f"Макс. просадка: {summary['max_drawdown_rub']} ₽ "
          f"({summary['max_drawdown_pct_of_capital']} % от капитала)")
    print(f"Выходы: первоначальный стоп={summary['exits_initial_stop']}, "
          f"безубыток={summary['exits_breakeven']}, трейлинг={summary['exits_trailing']}, "
          f"закрытие сессии={summary['exits_session_close']}")
    print(f"Комиссии: {summary['commissions_rub']} ₽  "
          f"Проскальзывание: {summary['slippage_rub']} ₽")
    bought = summary["bst_flip_up_bought"]
    print(f"Сигналов БСТ вверх: {summary['bst_flip_up_signals_total']}, "
          f"одобрено к покупке: {bought}")
    print(f"Отклонённые входы по причинам: {summary['rejected_entries_by_reason']}")
    if summary["open_position_at_end"]:
        op = summary["open_position_at_end"]
        print(f"Открытая позиция на конец данных: вход {op['entry_time']} @ {op['entry_exec_price']} "
              f"qty={op['quantity']}, стоп {op['current_stop']}, "
              f"нереализовано (оценка): {op['unrealized_pnl_gross_est']} ₽")
    print(f"Время расчёта: {summary['runtime_seconds']} сек")
    for k, v in outs.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    try:
        main()
    except TickDataUnavailable as e:
        print("ОШИБКА: INTRABAR-прогон не выполнен.", file=sys.stderr)
        print(str(e), file=sys.stderr)
        sys.exit(2)
