#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Запуск исторического бэктеста Samsung-V4-CORE по конфигурационному профилю.

Пример:
  python run_backtest.py --config config/profiles/double_supertrend_macd_A.yaml
  python run_backtest.py --profile double_supertrend_macd_B

Торговля исключительно виртуальная. Реальные заявки не отправляются.
"""
import argparse
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.config import load_profile
from core.data import load_candles
from core.registry import STRATEGIES
from core.strategy_dsm import DoubleSupertrendMacdStrategy
from core.backtester import Backtester
from core.metrics import (summarize, trade_rows, reject_rows, comparison_row_set,
                          write_summary_files)


def resolve_config_path(value):
    if os.path.exists(value):
        return value
    for _, spec in STRATEGIES.items():
        profs = spec.get("profiles", {})
        if value in profs and os.path.exists(profs[value]):
            return profs[value]
        for p in profs.values():
            if os.path.basename(p) == value:
                return p
    raise FileNotFoundError(f"Конфиг не найден: {value}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", dest="config", default=None, help="путь к YAML-профилю")
    ap.add_argument("--profile", dest="profile", default=None, help="имя профиля из реестра")
    ap.add_argument("--data", default=None, help="переопределить путь к CSV минуток")
    ap.add_argument("--report-dir", default=None, help="переопределить каталог отчётов")
    args = ap.parse_args()

    path = args.config or args.profile
    if not path:
        ap.error("укажите --config <path.yaml> или --profile <имя>")
    cfg_path = resolve_config_path(path)
    cfg = load_profile(cfg_path)

    # метаданные инструмента (лот/шаг цены) имеют приоритет над конфигом
    if cfg.get("meta_json") and os.path.exists(cfg["meta_json"]):
        with open(cfg["meta_json"], encoding="utf-8") as f:
            meta = json.load(f)
        cfg["lot"] = int(meta.get("lot", cfg["lot"]))
        cfg["minstep"] = float(meta.get("minstep", cfg["minstep"]))
        cfg["decimals"] = int(meta.get("decimals", 2))

    data_csv = args.data or cfg.get("data_csv")
    df = load_candles(data_csv)

    t0 = time.perf_counter()
    strategy = DoubleSupertrendMacdStrategy()
    ind = strategy.compute_indicators(df, cfg)
    bt = Backtester(cfg)
    trades, rejections, open_pos = bt.run(df, ind)
    runtime = time.perf_counter() - t0

    data_info = {
        "csv": str(data_csv),
        "candles": int(len(df)),
        "first_candle": pd.Timestamp(df["begin"].iloc[0]).isoformat(sep=" "),
        "last_candle": pd.Timestamp(df["begin"].iloc[-1]).isoformat(sep=" "),
        "last_close": float(df["close"].iloc[-1]),
    }
    summary = summarize(cfg, trades, rejections, open_pos, runtime, data_info)

    report_dir = args.report_dir or cfg.get("report_dir", "reports")
    outs = write_summary_files(report_dir, cfg["profile_name"],
                               summary, trade_rows(cfg["profile_name"], trades, open_pos),
                               reject_rows(rejections))

    # --- печать сводки ---
    print(f"=== {cfg['profile_name']} ===")
    print(f"Данные: {data_info['candles']} свечей, {data_info['first_candle']} .. {data_info['last_candle']}")
    print(f"Сделок: {summary['count_trades']}  "
          f"Чистая прибыль: {summary['net_profit_rub']} ₽  "
          f"Доходность: {summary['net_return_pct']} %")
    pf = summary["profit_factor"]
    print(f"PF: {'inf' if pf is None and summary['gross_profit_rub'] > 0 else pf}  "
          f"WinRate: {summary['win_rate_pct']} %  "
          f"Макс. просадка: {summary['max_drawdown_rub']} ₽ ({summary['max_drawdown_pct_of_capital']} %)")
    print(f"Выходы: первоначальный стоп={summary['exits_initial_stop']}, "
          f"безубыток={summary['exits_breakeven']}, трейлинг={summary['exits_trailing']}")
    print(f"Комиссии: {summary['commissions_rub']} ₽  Проскальзывание: {summary['slippage_rub']} ₽")
    print(f"Пропущенные сигналы: {summary['signals_skipped_by_reason']}")
    if summary["open_position_at_end"]:
        print(f"Открытая позиция на конец данных: {summary['open_position_at_end']}")
    print(f"Время расчёта: {summary['runtime_seconds']} сек")
    for k, v in outs.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
