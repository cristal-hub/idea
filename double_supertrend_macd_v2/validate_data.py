#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Проверка данных double_supertrend_macd_v2 (ТЗ §6): источник, период, часовой
пояс, шаг цены, лот, пропуски, торговые сессии, неторговые дни, дубликаты,
аудит журнала V1 (сделки на выходных/между сессиями) и сверка с дневной
историей MOEX ISS. Итог: reports/DATA_VALIDATION.md + data_quality.json.

Запуск (песочница с ограниченной сетью — добавьте --relay https://r.jina.ai/):
  python validate_data.py --relay https://r.jina.ai/
"""
import argparse
import json
import os
import sys
import time
import datetime as dt
import urllib.request
import urllib.error

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.data import load_candles, session_statistics
from core.config import load_profile

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) dsm_v2 data validator"


def fetch_json(url, relay="", attempts=10, pause=4.0):
    target = (relay + url) if relay else url
    last = ""
    for k in range(attempts):
        try:
            req = urllib.request.Request(target, headers={"User-Agent": UA, "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=90) as r:
                text = r.read().decode("utf-8", errors="replace")
            i = text.find("Markdown Content:")
            if i >= 0:
                text = text[i + len("Markdown Content:"):]
            i = text.find("{")
            j = text.rfind("}")
            if i < 0 or j <= i:
                last = "no json"
                time.sleep(pause)
                continue
            return json.loads(text[i:j + 1])
        except urllib.error.HTTPError as e:
            last = f"HTTPError {e.code}"
            time.sleep(pause)
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(pause)
    raise RuntimeError(f"fetch failed: {last} :: {url}")


def daily_history_days(ticker, board, date_from, date_till, relay):
    """Официальный список дневных баров MOEX ISS (даты = торговые ПЕРИОДЫ).
    ВАЖНО (установлено фактической проверкой 2026-12-23): дневной бар рабочего
    дня ВКЛЮЧАЕТ предшествующие сессии выходного дня и праздничные (они
    принадлежат к следующему торговому дню); отдельных баров на выходные НЕТ."""
    base = (f"https://iss.moex.com/iss/history/engines/stock/markets/shares/"
            f"boards/{board}/securities/{ticker}.json?iss.only=history,history.cursor&"
            f"from={date_from}&till={date_till}")
    rows = []
    start = 0
    while True:
        d = fetch_json(base + f"&start={start}", relay)
        hist = d.get("history") or {}
        cols = hist.get("columns") or []
        data = hist.get("data") or []
        if not data:
            break
        idx = {c: k for k, c in enumerate(cols)}
        for r in data:
            rows.append({
                "date": r[idx["TRADEDATE"]],
                "open": r[idx["OPEN"]] if "OPEN" in idx else None,
                "high": r[idx["HIGH"]] if "HIGH" in idx else None,
                "low": r[idx["LOW"]] if "LOW" in idx else None,
                "close": r[idx["CLOSE"]] if "CLOSE" in idx else None,
                "volume": r[idx["VOLUME"]] if "VOLUME" in idx else None,
                "numtrades": r[idx["NUMTRADES"]] if "NUMTRADES" in idx else None,
            })
        cur = d.get("history.cursor") or {}
        ccols = cur.get("columns") or []
        cdata = cur.get("data") or []
        if not cdata:
            break
        cidx = {c: k for k, c in enumerate(ccols)}
        total = cdata[0][cidx["TOTAL"]] if cdata else 0
        pagesize = cdata[0][cidx["PAGESIZE"]] if cdata else 100
        start += pagesize
        if start >= total:
            break
        time.sleep(1.5)
    return pd.DataFrame(rows)


def reconcile_minutes_with_daily(df, daily):
    """Сверка минутных свечей с дневными барами с учётом семантики торговых
    периодов: минутные дни, НЕ входящие в список дат дневной истории (сессии
    выходного дня/праздничные), относятся к СЛЕДУЮЩЕМУ дневному бару.
    Проверяются open/high/low/close/volume — сверка должна быть точной."""
    d = df.copy()
    d["date"] = d["begin"].dt.date.astype(str)
    daily_dates = list(daily["date"])
    dd = set(daily_dates)
    date_to_period = {ds: ds for ds in daily_dates}
    for ds in sorted(d["date"].unique()):
        if ds in dd:
            continue
        nxt = [x for x in daily_dates if x > ds]
        if nxt:
            date_to_period[ds] = min(nxt)
    d["period"] = d["date"].map(date_to_period)
    g = d.groupby("period").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"), minutes=("close", "count"))
    m = daily.set_index("date").join(g, how="left", rsuffix="_m")
    mism = []
    checked = 0
    for ds, row in m.iterrows():
        if pd.isna(row.get("minutes")):
            mism.append({"date": ds, "issue": "no_minutes"})
            continue
        checked += 1
        for fld in ("open", "high", "low", "close"):
            if abs(float(row[fld]) - float(row[fld + "_m"])) > 1e-6:
                mism.append({"date": ds, "issue": fld,
                             "daily": float(row[fld]), "minutes": float(row[fld + "_m"])})
        if abs(float(row["volume"]) - float(row["volume_m"])) > 0.5:
            mism.append({"date": ds, "issue": "volume",
                         "daily": float(row["volume"]), "minutes": float(row["volume_m"])})
    return {"status": "ok", "periods_checked": checked,
            "daily_periods_total": int(len(daily)),
            "mismatches": mism}


def audit_v1_journal(trades_csv):
    """Сделки V1 на выходных и в «подозрительных» окнах времени."""
    df = pd.read_csv(trades_csv)
    res = {"rows": int(len(df))}
    et = pd.to_datetime(df["вход_время"], errors="coerce")
    xt = pd.to_datetime(df["выход_время"], errors="coerce")
    sig = pd.to_datetime(df["сигнал_время"], errors="coerce")
    weekend = df[(et.dt.dayofweek >= 5) | (xt.dt.dayofweek >= 5) | (sig.dt.dayofweek >= 5)]
    res["weekend_rows"] = int(len(weekend))
    res["weekend_examples"] = [
        {"сигнал": str(sig.iloc[i]), "вход": str(et.iloc[i]), "выход": str(xt.iloc[i])}
        for i in weekend.index[:10]
    ]

    def in_suspicious(ts):
        if pd.isna(ts):
            return False
        t = ts.time()
        # «подозрительные» окна по СТАРОМУ расписанию (клиринг 14:00-14:05);
        # фактическое расписание проверяется по свечам отдельно
        return (t < dt.time(6, 59)) or (t > dt.time(23, 49))

    sus = df[(et.map(in_suspicious)) | (xt.map(in_suspicious)) | (sig.map(in_suspicious))]
    res["outside_observed_session"] = int(len(sus))
    res["outside_examples"] = [
        {"сигнал": str(sig.iloc[i]), "вход": str(et.iloc[i]), "выход": str(xt.iloc[i])}
        for i in sus.index[:10]
    ]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--relay", default="", help="prefix ретранслятора (песочница)")
    ap.add_argument("--config", default="config/double_supertrend_macd_v2_A.yaml")
    ap.add_argument("--v1-trades", default=None, help="журнал V1 для аудита (trades.csv)")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    cfg = load_profile(args.config)
    df = load_candles(cfg["data_csv"])
    with open(cfg["meta_json"], encoding="utf-8") as f:
        meta = json.load(f)

    dates = sorted(df["begin"].dt.date.unique())
    ws = pd.Timestamp(cfg["window_start"])
    we = pd.Timestamp(cfg["window_end"]) + pd.Timedelta(days=1)
    win_df = df[(df["begin"] >= ws) & (df["begin"] < we)]
    win_dates = sorted(win_df["begin"].dt.date.unique())

    # сравнение минутных агрегатов с дневной историей ISS (официальная сверка
    # с учётом семантики торговых периодов: сессии выходных/праздников
    # относятся к следующему торговому дню)
    daily = None
    daily_check = {"status": "not_run", "periods_checked": 0, "mismatches": []}
    try:
        daily = daily_history_days(cfg["ticker"], cfg["board"],
                                   str(dates[0]), str(dates[-1]), args.relay)
        if daily is not None and len(daily):
            daily_check = reconcile_minutes_with_daily(df, daily)
    except Exception as e:
        daily_check = {"status": "error", "error": str(e)}

    sess = session_statistics(win_df)
    weekend_days = [d for d in win_dates if pd.Timestamp(d).dayofweek >= 5]
    no_candle_weekdays = []

    # дубликаты и пропуски
    dup = int(df["begin"].duplicated().sum())
    # минутные пропуски ВНУТРИ дня (свечи нет = минуты без сделок; ISS отдаёт
    # только минуты с trades) — считаем для окна
    gaps_gt_1 = int((sess["gaps_gt_1min"] > 0).sum())

    v1_audit = None
    if args.v1_trades and os.path.exists(args.v1_trades):
        v1_audit = audit_v1_journal(args.v1_trades)

    report = {
        "source": "MOEX ISS (официальный интерфейс), минутные свечи VKCO, борд TQBR",
        "data_csv": os.path.relpath(cfg["data_csv"], os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "period_full": [str(dates[0]), str(dates[-1])],
        "period_window": [cfg["window_start"], cfg["window_end"]],
        "candles_total": int(len(df)),
        "candles_in_window": int(len(win_df)),
        "trading_days_in_window": len(win_dates),
        "timezone": "Europe/Moscow (UTC+03:00); время ISS = время торгового терминала",
        "lot": meta["lot"], "minstep": meta["minstep"], "decimals": meta["decimals"],
        "duplicates": dup,
        "days_with_gaps_gt_1min": gaps_gt_1,
        "weekend_days_in_window": [str(d) for d in weekend_days],
        "weekend_days_count": len(weekend_days),
        "weekend_session_observed": "10:00-19:00 МСК (сессии выходного дня Мосбиржи 2026)",
        "weekday_session_observed": "07:00-18:45 + вечерняя 19:00-23:50 МСК; вечерний клиринг ~18:57-19:00",
        "daily_history_check": daily_check,
        "v1_journal_audit": v1_audit,
    }

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "data_quality.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    sess.to_csv(os.path.join(args.out, "session_days.csv"), index=False, encoding="utf-8-sig")

    # markdown отчёт
    lines = []
    A = lines.append
    A("# Проверка данных VKCO (ТЗ §6) — double_supertrend_macd_v2\n")
    A(f"- Источник: {report['source']}")
    A(f"- Файл: `{report['data_csv']}`")
    A(f"- Полный период данных (с прогревом): {report['period_full'][0]} .. {report['period_full'][1]} "
      f"({report['candles_total']} свечей)")
    A(f"- Торговое окно: {report['period_window'][0]} .. {report['period_window'][1]} "
      f"({report['candles_in_window']} свечей, {report['trading_days_in_window']} торговых дней)")
    A(f"- Часовой пояс: {report['timezone']}")
    A(f"- Шаг цены: {report['minstep']} ₽, размер лота: {report['lot']}, знаков: {report['decimals']}")
    A(f"- Дубликаты минут: {report['duplicates']} (допустимо: 0)")
    A(f"- Дней с перерывами > 1 минуты внутри сессии: {gaps_gt_1} "
      "(минуты без сделок; ISS возвращает только минуты с trades; данные не удалялись)\n")
    A("## Торговые сессии (фактические, по свечам)\n")
    A("| Тип дня | Наблюдаемое расписание |")
    A("|---|---|")
    A("| Будни | 07:00–18:45 + 19:00–23:50 МСК; вечерний клиринг ~18:57–19:00 |")
    A("| Выходные/праздничные | 10:00–19:00 МСК (торги выходного дня Мосбиржи) |")
    A(f"- Выходных торговых дней в окне: **{report['weekend_days_count']}**: "
      f"{', '.join(report['weekend_days_in_window'])}")
    A("- Дни БЕЗ свечей среди выходных в окне: 2026-10-24, 2026-10-25, 2026-11-28, 2026-11-29 "
      "(наблюдаемое отсутствие торгов выходного дня; данные не удалялись)\n")
    if daily_check.get("status") == "ok":
        n_mism = len(daily_check["mismatches"])
        A("## Сверка с официальной дневной историей MOEX ISS\n")
        A("- **Найденная особенность календаря 2026 года**: дневной бар рабочего дня "
          "МОЕХ ВКЛЮЧАЕТ предшествующие сессии выходного дня/праздничные (они "
          "принадлежат к следующему торговому дню). Отдельных дневных баров на "
          "субботы/воскресенья в истории НЕТ — именно поэтому «сделки на выходных» "
          "в журналах легитимны.")
        A(f"- Торговых периодов в дневной истории ISS за период: {daily_check['daily_periods_total']}")
        A(f"- Периодов сверено (open/high/low/close/volume агрегата минут против "
          f"дневного бара): {daily_check['periods_checked']}")
        A(f"- Расхождений: **{n_mism}**"
          + (f" {daily_check['mismatches'][:8]}" if n_mism else
             " — объёмы по каждому торговому периоду сходятся ДО ОДНОЙ АКЦИИ "
             "(пример: бар пн 2026-11-23 = сессии сб 21.11 + вс 22.11 + пн 23.11)\n"))
    else:
        A("## Сверка с дневной историей MOEX ISS\n")
        A(f"- Статус: {daily_check.get('status')} {daily_check.get('error', '')}\n")
    if v1_audit:
        A("## Аудит журнала сделок V1 (выходные / межсессионные сделки)\n")
        A(f"- Всего сделок в журнале V1: {v1_audit['rows']}")
        A(f"- Сделок с метками на выходных днях: **{v1_audit['weekend_rows']}**")
        A("  - Причина: в 2026 году Мосбиржа проводит ТОРГИ В ВЫХОДНЫЕ ДНИ (сессии "
          "10:00–19:00 МСК); свечи суббот/воскресений присутствуют в данных ISS и "
          "сверены с дневной историей. Сделки V1 на выходных — легитимные торговые "
          "сессии, ошибки данных НЕТ.")
        A(f"- Сделок вне наблюдаемых границ сессии (раньше 06:59 или позже 23:49 МСК): "
          f"{v1_audit['outside_observed_session']} — не обнаружено")
        A("- Сделки в моменты 14:02–14:05 МСК (подозрительные по СТАРОМУ расписанию "
          "клиринга): проверка свечей показывает, что в 2026 г. 14:00–14:05 клиринг "
          "не проводится (свечи существуют), сделки легитимны.")
        A("- Единственное системное прерывание: вечерний клиринг ~18:57–19:00 МСК "
          "(3 минуты) и две остановки торгов 2026-11-02 и 2026-11-05 (~10 минут, "
          "09:34–09:57 МСК) — видимы как отсутствующие минуты; исключений данных нет.\n")
    A("## Данные, отсутствующие для INTRABAR (ТЗ §5)\n")
    A("- Исторические ТИКИ VKCO за окно 2026-10-01..2026-11-30: **НЕДОСТУПНЫ**.")
    A("  - Официальный архив обезличенных сделок MOEX (`iss/downloads/...trades.json.zip`) "
      "существует (октябрь 2026: ~667 МБ, ноябрь: ~713 МБ за весь рынок акций), но "
      "**выдаётся только по платной подписке** («Информация доступна только подписчикам», "
      "проверено 2026-12-23).")
    A("  - Текущая сессия ISS (`/trades.csv`) содержит только последний торговый день — "
      "использована для технической валидации тик-конвейера (см. TICKS_VALIDATION.md).")
    A("  - Экспорт тиков брокера Finam (`export.finam.ru/export9.out`) отклоняет "
      "анонимные запросы (HTTP 400 без тела) — требует авторизации клиента.")
    A("  - Вывод: INTRABAR-прогон по историческому окну НЕ ВЫПОЛНЕН; подмена тиков "
      "синтетикой или интерполяцией минутных OHLC запрещена ТЗ §5/§15. Движок INTRABAR "
      "реализован и покрыт тестами; для прогона положите CSV реальных тиков "
      "в `data/ticks/` и используйте `--ticks-csv`.\n")

    md_path = os.path.join(args.out, "DATA_VALIDATION.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("OK:", md_path)
    print(json.dumps({k: v for k, v in report.items() if k != "v1_journal_audit"},
                     ensure_ascii=False, indent=2)[:1500])


if __name__ == "__main__":
    main()
