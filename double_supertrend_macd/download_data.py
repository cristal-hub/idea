#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Загрузка минутных свечей VKCO с MOEX ISS (официальный источник) в CSV-кэш.

Windows (обычная сеть, прямой доступ):
  python download_data.py --latest-complete-months 2 --warmup-days 7

Сеть с ограничением исходящих (песочница): добавьте --relay https://r.jina.ai/

Только реальные данные MOEX. Синтетические данные для торговых прогонов запрещены.
"""
import argparse
import calendar
import datetime as dt
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.iss_loader import fetch_page, extract_json  # noqa: E402


def latest_trading_date(ticker, board, relay):
    """Дата последней доступной минутной свечи."""
    today = dt.date.today()
    base = (f"https://iss.moex.com/iss/engines/stock/markets/shares/"
            f"boards/{board}/securities/{ticker}/candles.json")
    url = f"{base}?interval=1&from={today - dt.timedelta(days=6)}&till={today + dt.timedelta(days=1)}&start=0"
    blk = fetch_page(url, relay)
    cols = blk.get("columns") or []
    rows = blk.get("data") or []
    if not rows:
        raise RuntimeError("MOEX не вернул свечи за последние 6 дней — проверьте связь и тикер")
    idx = {c: i for i, c in enumerate(cols)}
    last = max(r[idx["begin"]] for r in rows)
    return dt.datetime.fromisoformat(last).date()


def month_add(d, k):
    m = d.month - 1 + k
    y = d.year + m // 12
    m = m % 12 + 1
    return dt.date(y, m, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="VKCO")
    ap.add_argument("--board", default="TQBR")
    ap.add_argument("--latest-complete-months", type=int, default=2,
                    help="взять N последних ПОЛНЫХ календарных месяцев перед последней свечой")
    ap.add_argument("--warmup-days", type=int, default=7,
                    help="дополнительные календарные дни ДО окна для прогрева индикаторов")
    ap.add_argument("--from", dest="date_from", default=None, help="ручной старт YYYY-MM-DD")
    ap.add_argument("--till", dest="date_till", default=None, help="ручной финиш YYYY-MM-DD")
    ap.add_argument("--relay", default="", help="prefix ретранслятора (пусто = прямой доступ к MOEX)")
    ap.add_argument("--pause", type=float, default=1.2, help="пауза между страницами, сек")
    ap.add_argument("--out-dir", default="data", help="каталог data/")
    args = ap.parse_args()

    if args.date_from and args.date_till:
        d_from = dt.date.fromisoformat(args.date_from)
        d_till = dt.date.fromisoformat(args.date_till)
    else:
        last = latest_trading_date(args.ticker, args.board, args.relay)
        if last == dt.date(last.year, last.month, calendar.monthrange(last.year, last.month)[1]):
            # месяц последней свечи полностью завершён — можно включать
            m2_end = last
        else:
            # текущий месяц незавершён: окно = 2 предыдущих полных месяца
            m2_end = dt.date(last.year, last.month, 1) - dt.timedelta(days=1)
        d_till = m2_end
        d_from = month_add(m2_end, -(args.latest_complete_months))
    d_warm = d_from - dt.timedelta(days=args.warmup_days)

    cache_dir = os.path.join(args.out_dir, "cache", "pages")
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "meta"), exist_ok=True)

    import subprocess
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "core", "iss_loader.py")
    out_csv = os.path.join(args.out_dir, "cache",
                           f"{args.ticker}_1m_{d_warm.isoformat()}_{d_till.isoformat()}.csv")
    meta_out = os.path.join(args.out_dir, "meta", f"{args.ticker}_meta.json")
    cmd = [sys.executable, script,
           "--ticker", args.ticker, "--board", args.board,
           "--from", d_warm.isoformat(), "--till", d_till.isoformat(),
           "--out", out_csv, "--cache", cache_dir, "--meta-out", meta_out,
           "--pause", str(args.pause)]
    if args.relay:
        cmd += ["--relay", args.relay]
    print("RUN:", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
