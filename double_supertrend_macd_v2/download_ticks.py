#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Загрузка РЕАЛЬНЫХ тиковых данных VKCO (ТЗ §5, §6).

Режимы:
  --session                  тики текущей (последней) торговой сессии из MOEX ISS
                             (официальный бесплатный источник; отдаёт только
                             последний торговый день) + автоматическая сверка
                             агрегированных тиков с минутными свечами ISS;
  --archive YYYY-MM-DD       попытка дневного архива сделок MOEX (iss/downloads):
                             ОФИЦИАЛЬНО ДОСТУПЕН ТОЛЬКО ПО ПЛАТНОЙ ПОДПИСКЕ —
                             программа прямо сообщит причину отказа;
  --csv <путь>               пользовательский CSV с тиками (time,price,volume[,tradeno]).

Сеть с ограничением исходящих (песочница): добавьте --relay https://r.jina.ai/
Примеры (Windows PowerShell):
  py -3.11 download_ticks.py --session --out data/ticks --relay https://r.jina.ai/
  py -3.11 download_ticks.py --archive 2026-10-01 --out data/ticks
"""
import argparse
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.tick_loader import (CsvTickLoader, IssSessionTickLoader,
                              MoexArchiveTickLoader, TickDataUnavailable,
                              aggregate_ticks_to_minutes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", action="store_true", help="тики текущей сессии MOEX ISS")
    ap.add_argument("--archive", default=None, help="дата архива YYYY-MM-DD (требуется подписка MOEX)")
    ap.add_argument("--csv", default=None, help="путь к пользовательскому CSV тиков")
    ap.add_argument("--ticker", default="VKCO")
    ap.add_argument("--board", default="TQBR")
    ap.add_argument("--relay", default="", help="prefix ретранслятора для ISS (песочница)")
    ap.add_argument("--out", default="data/ticks", help="каталог сохранения")
    ap.add_argument("--pause", type=float, default=1.5, help="пауза между страницами ISS")
    ap.add_argument("--compare-candles", default=None,
                    help="CSV минутных свечей для сверки тиков (опционально)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.session:
        loader = IssSessionTickLoader(relay=args.relay, pause=args.pause)
        t0 = time.time()
        ticks = loader.fetch(args.ticker, args.board)
        dt = time.time() - t0
        if ticks.empty:
            print("Тики текущей сессии не получены (пустой ответ ISS)")
            sys.exit(1)
        day = str(pd.Timestamp(ticks["time"].iloc[0]).date())
        out_csv = os.path.join(args.out, f"{args.ticker}_ticks_session_{day}.csv")
        ticks.to_csv(out_csv, index=False)
        print(f"OK: {len(ticks)} тиков за {day} -> {out_csv} ({dt:.0f} сек)")
        meta = {
            "source": "MOEX ISS /iss/engines/stock/markets/shares/boards/TQBR/securities/VKCO/trades.csv",
            "date": day, "ticks": int(len(ticks)),
            "first": str(ticks["time"].iloc[0]), "last": str(ticks["time"].iloc[-1]),
            "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(os.path.join(args.out, f"{args.ticker}_ticks_session_{day}.json"),
                  "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        if args.compare_candles and os.path.exists(args.compare_candles):
            from core.tick_loader import validate_ticks_against_candles
            mdf = pd.read_csv(args.compare_candles)
            mdf["begin"] = pd.to_datetime(mdf["begin"])
            rep = validate_ticks_against_candles(ticks, mdf)
            print("Сверка тиков со свечами:", json.dumps(rep, ensure_ascii=False, indent=2))
            with open(os.path.join(args.out, f"{args.ticker}_ticks_session_{day}_check.json"),
                      "w", encoding="utf-8") as f:
                json.dump(rep, f, ensure_ascii=False, indent=2)
        return
    if args.archive:
        try:
            MoexArchiveTickLoader(relay=args.relay).fetch_date(args.archive, args.ticker, args.board)
        except TickDataUnavailable as e:
            print("ТИКОВЫЕ ДАННЫЕ НЕДОСТУПНЫ:", str(e))
            sys.exit(3)
        return
    if args.csv:
        ticks = CsvTickLoader(args.csv).fetch()
        out_csv = os.path.join(args.out, "ticks_converted.csv")
        ticks.to_csv(out_csv, index=False)
        print(f"OK: {len(ticks)} тиков -> {out_csv}")
        return
    ap.error("укажите --session, --archive <дата> или --csv <путь>")


if __name__ == "__main__":
    main()
