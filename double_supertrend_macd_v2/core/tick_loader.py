# -*- coding: utf-8 -*-
"""
Загрузчики тиковых данных double_supertrend_macd_v2 (ТЗ §5, §6).

ИСТОЧНИКИ И ИХ ДОСТУПНОСТЬ (проверено фактически 2026-12-23):

1. MOEX ISS «сделки текущей сессии» — ОФИЦИАЛЬНЫЙ, БЕСПЛАТНЫЙ, но отдаёт
   только ТЕКУЩУЮ (последнюю) торговую сессию:
   /iss/engines/stock/markets/shares/boards/TQBR/securities/VKCO/trades.csv
   Используется для технической валидации тик-конвейера на реальных данных.

2. MOEX ISS «архив сделок» (iss/downloads/.../trades.json.zip) — ОФИЦИАЛЬНЫЙ
   архив обезличенных сделок, НО ДОСТУПЕН ТОЛЬКО ПО ПЛАТНОЙ ПОДПИСКЕ
   (сервер возвращает страницу «Информация доступна только подписчикам»;
   проверено 2026-12-23). Именно поэтому INTRABAR-прогон по историческому
   окну 2026-10-01..2026-11-30 не может быть выполнен: нужных тиков нет.

3. Пользовательский CSV с тиками (например, экспорт брокера) — поддержка
   реализована: формат time,price,volume[,tradeno][,buysell].

Запрещено подменять отсутствие тиков синтетикой: движок INTRABAR отказывается
работать без реальных тиков (см. tests/test_v2.py, тест 20).
"""
import io
import json
import os
import time
import urllib.request
import urllib.error

import pandas as pd

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) double_supertrend_macd_v2 tick loader"


class TickDataUnavailable(Exception):
    """Реальные тиковые данные недоступны (с точной причиной)."""


def _http_get(url, timeout=90):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), r.status


def _strip_relay_wrapper(text):
    i = text.find("Markdown Content:")
    if i >= 0:
        return text[i + len("Markdown Content:"):]
    return text


def _extract_json_block(text):
    """Достаёт JSON из ответа ретранслятора (обёртка Title/URL Source/Markdown
    Content) либо из прямого ответа ISS."""
    i = text.find("Markdown Content:")
    if i >= 0:
        text = text[i + len("Markdown Content:"):]
    i = text.find("{")
    j = text.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(text[i:j + 1])
    except Exception:
        return None


def _parse_trades_csv(text, ticker):
    """Разбор ISS trades.csv. Ретранслятор сжимает переводы строк: все записи
    оказываются на одной строке, разделённые пробелами (при этом SYSTIME
    содержит пробел). Разделяем записи по признаку «новый TRADENO + время»."""
    text = _strip_relay_wrapper(text)
    header = None
    rows = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if ln.lower().startswith("trades"):
            first = ln.split(None, 1)[1] if " " in ln else ""
            chunks = first.split(" ")
            header = chunks[0].split(";")
            body = chunks[1:]
        elif header is not None:
            body = ln.split(" ")
        else:
            continue
        if not body:
            continue
        # склейка разорванных SYSTIME: собираем записи по маске TRADENO;time;
        import re
        joined = " ".join(body)
        parts = re.split(r" (?=\d{8,};\d{2}:\d{2}:\d{2};)", joined)
        for p_ in parts:
            fields = p_.strip().split(";")
            if len(fields) >= len(header) - 2:
                rows.append(fields)
    if not header or not rows:
        return pd.DataFrame(columns=["time", "price", "volume", "tradeno"])
    idx = {c.upper(): k for k, c in enumerate(header)}
    recs = []
    for fields in rows:
        try:
            tradeno = int(fields[idx["TRADENO"]])
            ttime = fields[idx["TRADETIME"]]          # HH:MM:SS
            price = float(fields[idx["PRICE"]])
            qty = int(fields[idx["QUANTITY"]])
            sysdate = (fields[idx["SYSTIME"]].split(" ")[0]
                       if "SYSTIME" in idx and fields[idx["SYSTIME"]] else None)
            if not sysdate:
                sysdate = fields[idx["TRADEDATE"]] if "TRADEDATE" in idx else None
            if not sysdate:
                continue
            recs.append((sysdate + " " + ttime, price, qty, tradeno))
        except Exception:
            continue
    df = pd.DataFrame(recs, columns=["time", "price", "volume", "tradeno"])
    df["time"] = pd.to_datetime(df["time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    df = df.dropna(subset=["time"]).sort_values(["time", "tradeno"]).reset_index(drop=True)
    return df


class IssSessionTickLoader:
    """Тики VKCO текущей торговой сессии (MOEX ISS, официальный источник).
    Использует JSON-формат (ретранслятор сохраняет JSON-блоки как есть)."""

    BASE = ("https://iss.moex.com/iss/engines/stock/markets/shares/boards/{board}/"
            "securities/{ticker}/trades.json")

    def __init__(self, relay="", pause=1.5, attempts=10, page_limit=5000):
        self.relay = relay
        self.pause = pause
        self.attempts = attempts
        self.page_limit = page_limit

    def fetch(self, ticker="VKCO", board="TQBR", max_pages=200):
        url = self.BASE.format(board=board, ticker=ticker)
        frames = []
        start = 0
        for page in range(max_pages):
            q = f"{url}?start={start}&limit={self.page_limit}"
            d = self._fetch_json(q)
            blk = (d or {}).get("trades") or {}
            cols = blk.get("columns") or []
            data = blk.get("data") or []
            if not data:
                break
            idx = {c: k for k, c in enumerate(cols)}
            # время свечи/тика у MOEX = TRADEDATE + TRADETIME (время биржи);
            # SYSTIME — время регистрации в системе и может сдвигать минуту
            recs = []
            for r in data:
                d_ = str(r[idx["TRADEDATE"]])
                t_ = str(r[idx["TRADETIME"]])
                if ":" not in t_ and len(t_) == 6:      # HHMMSS -> HH:MM:SS
                    t_ = f"{t_[0:2]}:{t_[2:4]}:{t_[4:6]}"
                recs.append((f"{d_} {t_}", r[idx["PRICE"]], r[idx["QUANTITY"]],
                             r[idx["TRADENO"]]))
            frames.append(pd.DataFrame(recs, columns=["time", "price", "volume", "tradeno"]))
            if len(data) < self.page_limit:
                break
            start += len(data)
            time.sleep(self.pause)
        if not frames:
            return pd.DataFrame(columns=["time", "price", "volume", "tradeno"])
        out = pd.concat(frames, ignore_index=True)
        out["time"] = pd.to_datetime(out["time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
        out = out.dropna(subset=["time"]).sort_values(["time", "tradeno"]).reset_index(drop=True)
        return out

    def _fetch_json(self, target):
        url = (self.relay + target) if self.relay else target
        last = ""
        for _ in range(self.attempts):
            try:
                data, status = _http_get(url)
                if status == 200:
                    text = data.decode("utf-8", errors="replace")
                    if "RateLimitTriggeredError" in text or '"code":429' in text[:200]:
                        last = "relay rate limit"
                        time.sleep(15.0)
                        continue
                    d = _extract_json_block(text)
                    if d is not None and "trades" in d:
                        return d
                    last = "no trades block"
                    time.sleep(5.0)
                    continue
                last = f"HTTP {status}"
            except urllib.error.HTTPError as e:
                last = f"HTTPError {e.code}"
                time.sleep(8.0)
            except Exception as e:
                last = f"{type(e).__name__}: {e}"
                time.sleep(8.0)
        raise RuntimeError(f"fetch failed: {last} :: {target}")


class MoexArchiveTickLoader:
    """Архив обезличенных сделок MOEX (iss/downloads/.../trades.json.zip).

    Файлы архива доступны ТОЛЬКО ПО ПЛАТНОЙ ПОДПИСКЕ: без подписки сервер
    возвращает HTML-страницу «Информация доступна только подписчикам».
    Загрузчик проверяет это и бросает TickDataUnavailable с точной причиной
    (никаких синтетических подмен)."""

    DAILY = ("https://iss.moex.com/iss/downloads/engines/stock/markets/shares/"
             "years/{y}/months/{m}/days/{d}/trades.json.zip")

    def __init__(self, relay="", pause=1.5):
        self.relay = relay
        self.pause = pause

    def fetch_date(self, date_iso, ticker="VKCO", board="TQBR"):
        y, m, d = date_iso.split("-")
        url = self.DAILY.format(y=int(y), m=int(m), d=int(d))
        target = (self.relay + url) if self.relay else url
        try:
            data, status = _http_get(target)
        except urllib.error.HTTPError as e:
            raise TickDataUnavailable(
                f"архив сделок MOEX за {date_iso}: HTTP {e.code} — файл недоступен")
        text_head = data[:512].lstrip().lower()
        if not data.startswith(b"PK"):
            raise TickDataUnavailable(
                "архив сделок MOEX недоступен без платной подписки: сервер вернул не ZIP, "
                "а страницу «Информация доступна только подписчикам» "
                "(проверено 2026-12-23). Для INTRABAR-прогона по историческому окну "
                "нужны реальные тики; подмена их синтетикой запрещена (ТЗ §5, §15).")
        raise TickDataUnavailable(
            "ZIP архива получен, но обработчик архива в этой сборке не подключён: "
            "положите распакованный тиковый CSV в data/ticks/ и используйте CsvTickLoader")


class CsvTickLoader:
    """Пользовательский CSV с тиками: time,price,volume[,tradeno][,buysell]."""

    def __init__(self, path):
        self.path = path

    def fetch(self, **kw):
        if not os.path.exists(self.path):
            raise TickDataUnavailable(f"файл тиков не найден: {self.path}")
        df = pd.read_csv(self.path)
        cols = {c.lower().strip(): c for c in df.columns}
        if "time" not in cols or "price" not in cols:
            raise ValueError("CSV тиков должен содержать колонки time и price")
        out = pd.DataFrame()
        out["time"] = pd.to_datetime(df[cols["time"]], errors="coerce")
        out["price"] = pd.to_numeric(df[cols["price"]], errors="coerce")
        out["volume"] = pd.to_numeric(df[cols.get("volume", cols["price"])], errors="coerce").fillna(0)
        out["tradeno"] = df[cols["tradeno"]] if "tradeno" in cols else range(len(df))
        out = out.dropna(subset=["time", "price"])
        out = out.sort_values(["time", "tradeno"]).reset_index(drop=True)
        return out


def load_ticks(spec):
    """spec: 'iss:<ticker>:<board>' | 'csv:<path>' | 'archive:<YYYY-MM-DD>'.
    Возвращает (ticks_df, description)."""
    if spec.startswith("iss:"):
        parts = spec.split(":")
        ticker = parts[1] if len(parts) > 1 else "VKCO"
        board = parts[2] if len(parts) > 2 else "TQBR"
        relay = parts[3] if len(parts) > 3 and parts[3] else ""
        df = IssSessionTickLoader(relay=relay).fetch(ticker, board)
        desc = f"MOEX ISS сделки текущей сессии ({ticker}, {board})"
        return df, desc
    if spec.startswith("csv:"):
        df = CsvTickLoader(spec[4:]).fetch()
        desc = f"CSV тики: {spec[4:]}"
        return df, desc
    if spec.startswith("archive:"):
        date_iso = spec[len("archive:"):]
        MoexArchiveTickLoader().fetch_date(date_iso)
        raise TickDataUnavailable("недостижимо")
    raise ValueError(f"неизвестный источник тиков: {spec}")


def aggregate_ticks_to_minutes(ticks):
    """Агрегация тиков в минутные свечи (open, high, low, close, volume)."""
    if ticks.empty:
        return pd.DataFrame(columns=["begin", "end", "open", "high", "low", "close", "volume"])
    t = ticks.copy()
    t["minute"] = t["time"].dt.floor("min")
    g = t.groupby("minute")
    out = pd.DataFrame({
        "begin": g["minute"].first(),
        "open": g["price"].first(),
        "high": g["price"].max(),
        "low": g["price"].min(),
        "close": g["price"].last(),
        "volume": g["volume"].sum(),
    }).reset_index(drop=True)
    out["end"] = out["begin"] + pd.Timedelta(minutes=1) - pd.Timedelta(seconds=1)
    return out[["begin", "end", "open", "high", "low", "close", "volume"]]


def validate_ticks_against_candles(ticks, minute_df, tol=1e-9):
    """Сверка тиков с эталонными минутными свечами ISS. Возвращает dict отчёта."""
    agg = aggregate_ticks_to_minutes(ticks)
    if agg.empty:
        return {"minutes_ticks": 0, "matched": 0, "ohlc_mismatch": [], "volume_mismatch": [],
                "missing_in_ticks": [], "note": "тики пусты"}
    m = minute_df.copy()
    m["begin"] = pd.to_datetime(m["begin"])
    merged = agg.merge(m, on="begin", how="inner", suffixes=("_tick", "_iss"))
    ohlc_bad = merged[
        (abs(merged["open_tick"] - merged["open_iss"]) > tol) |
        (abs(merged["high_tick"] - merged["high_iss"]) > tol) |
        (abs(merged["low_tick"] - merged["low_iss"]) > tol) |
        (abs(merged["close_tick"] - merged["close_iss"]) > tol)]
    vol_bad = merged[merged["volume_tick"] != merged["volume_iss"]]
    tick_minutes = set(agg["begin"])
    iss_minutes = set(m["begin"])
    report = {
        "minutes_ticks": int(len(agg)),
        "minutes_iss_same_day": int(len(m)),
        "matched": int(len(merged)),
        "ohlc_mismatch": int(len(ohlc_bad)),
        "volume_mismatch": int(len(vol_bad)),
        "missing_in_ticks": sorted(str(x) for x in list(iss_minutes - tick_minutes)[:20]),
        "extra_in_ticks": sorted(str(x) for x in list(tick_minutes - iss_minutes)[:20]),
    }
    return report
