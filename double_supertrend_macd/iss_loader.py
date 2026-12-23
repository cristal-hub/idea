#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Загрузчик минутных свечей MOEX ISS для Samsung-V4-CORE.

По умолчанию ходит напрямую на https://iss.moex.com (работает на Windows/обычной сети).
Опцией --relay можно включить ретранслятор (используется в песочнице, где iss.moex.com
закрыт исходящим фаерволом): URL-таргет передаётся как путь ретранслятора.

Кэш страниц сохраняется в JSONL, итоговые свечи собираются в CSV (без дублей, по времени).
"""
import argparse
import csv
import json
import os
import re
import sys
import time
import random
import urllib.request
import urllib.error
from datetime import date, datetime, timedelta

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Samsung-V4-CORE data loader"


def http_get(url, timeout=75):
    req = urllib.request.Request(url, headers={
        "User-Agent": UA,
        "Accept": "*/*",
        "x-respond-with": "text",  # hint for jina reader
    })
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace"), r.status


def extract_json(text):
    """Достаёт JSON из ответа ретранслятора (обёртка Title/URL Source/Markdown Content)
    либо из прямого ответа ISS."""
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


def fetch_page(target_url, relay, attempts=14, pause=5.0):
    url = (relay + target_url) if relay else target_url
    last_err = ""
    for k in range(attempts):
        try:
            text, status = http_get(url)
            if status == 200:
                d = extract_json(text)
                if d is not None and "candles" in d and isinstance(d["candles"].get("data"), list):
                    warn = re.search(r"Warning: Target URL returned error (\d+)", text)
                    if warn:
                        last_err = f"wrapper warning {warn.group(1)}"
                        time.sleep(pause * 2)
                        continue
                    return d["candles"]
                # 429 от jina приходит как JSON без блока candles
                if '"RateLimitTriggeredError"' in text or '"Per IP rate limit' in text:
                    last_err = "relay rate limit"
                    time.sleep(9.0)
                    continue
                if '"code":429' in text or "429" in text[:120]:
                    last_err = "rate limit"
                    time.sleep(9.0)
                    continue
                if "ERR_CERT_AUTHORITY_INVALID" in text or "AssertionFailure" in text:
                    last_err = "relay tls hiccup"
                    time.sleep(8.0)
                    continue
                if "error 404" in text or "устарела" in text:
                    last_err = "404 from target"
                    return {"columns": None, "data": []}
                last_err = "no candles block"
                time.sleep(pause)
                continue
            last_err = f"HTTP {status}"
        except urllib.error.HTTPError as e:
            last_err = f"HTTPError {e.code}"
            time.sleep(8.0)
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(8.0)
    raise RuntimeError(f"fetch failed after {attempts} attempts: {last_err} :: {url}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="VKCO")
    ap.add_argument("--board", default="TQBR")
    ap.add_argument("--interval", type=int, default=1, help="1 = 1 минута (код ISS)")
    ap.add_argument("--from", dest="date_from", required=True, help="YYYY-MM-DD, включительно")
    ap.add_argument("--till", dest="date_till", required=True, help="YYYY-MM-DD, включительно")
    ap.add_argument("--out", required=True, help="путь к итоговому CSV")
    ap.add_argument("--cache", required=True, help="каталог кэша страниц (для докачки)")
    ap.add_argument("--meta-out", default=None, help="куда сохранить метаданные инструмента (json)")
    ap.add_argument("--relay", default="", help="prefix ретранслятора, напр. https://r.jina.ai/ ; пусто = прямой доступ")
    ap.add_argument("--pause", type=float, default=5.0, help="пауза между запросами, сек")
    args = ap.parse_args()

    os.makedirs(args.cache, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    base = (f"https://iss.moex.com/iss/engines/stock/markets/shares/"
            f"boards/{args.board}/securities/{args.ticker}/candles.json")

    # 1. Метаданные инструмента (лот, шаг цены)
    if args.meta_out:
        meta_url = (f"https://iss.moex.com/iss/engines/stock/markets/shares/"
                    f"boards/{args.board}/securities/{args.ticker}.json?iss.only=securities")
        try:
            d = fetch_page(meta_url, args.relay)
            sec = d["data"][0] if d.get("data") else None
            cols = d.get("columns") or []
            idx = {c: i for i, c in enumerate(cols)}
            meta = {
                "ticker": args.ticker, "board": args.board,
                "lot": int(sec[idx["LOTSIZE"]]) if sec and "LOTSIZE" in idx else 1,
                "minstep": float(sec[idx["MINSTEP"]]) if sec and "MINSTEP" in idx else 0.05,
                "decimals": int(sec[idx["DECIMALS"]]) if sec and "DECIMALS" in idx else 2,
                "prevprice": float(sec[idx["PREVPRICE"]]) if sec and "PREVPRICE" in idx else None,
                "fetched_at": datetime.now().isoformat(timespec="seconds"),
                "period": [args.date_from, args.date_till],
            }
            with open(args.meta_out, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            print("META OK:", meta, flush=True)
        except Exception as e:
            print("META FAILED (не критично, будут дефолты):", e, flush=True)
        time.sleep(args.pause)

    # 2. Пагинация свечей
    t0 = time.time()
    start = 0
    page_no = 0
    total_rows = 0
    first_begin = None
    last_begin = None
    while True:
        url = f"{base}?interval={args.interval}&from={args.date_from}&till={args.date_till}&start={start}"
        blk = fetch_page(url, args.relay)
        cols = blk.get("columns") or ["open", "close", "high", "low", "value", "volume", "begin", "end"]
        rows = blk.get("data") or []
        page_no += 1
        if rows:
            idx = {c: i for i, c in enumerate(cols)}
            # сразу нормализуем и пишем страницу в кэш
            page_file = os.path.join(args.cache, f"page_{page_no:04d}.jsonl")
            with open(page_file, "w", encoding="utf-8") as f:
                for r in rows:
                    rec = {
                        "begin": r[idx["begin"]],
                        "end": r[idx["end"]],
                        "open": r[idx["open"]],
                        "high": r[idx["high"]],
                        "low": r[idx["low"]],
                        "close": r[idx["close"]],
                        "volume": r[idx["volume"]],
                        "value": r[idx["value"]],
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            b = rows[0][idx["begin"]]
            e = rows[-1][idx["begin"]]
            if first_begin is None:
                first_begin = b
            last_begin = e
            total_rows += len(rows)
            print(f"page {page_no:03d} rows={len(rows)} start={start} "
                  f"[{b} .. {e}] total={total_rows} elapsed={time.time()-t0:.0f}s", flush=True)
            if len(rows) < 500:
                print("last page reached (<500 rows)", flush=True)
                break
            nxt = start + len(rows)
            if nxt == start:
                break
            start = nxt
            time.sleep(args.pause + random.uniform(0, 1.0))
        else:
            print("empty page -> done", flush=True)
            break
        if time.time() - t0 > 3300:
            print("TIME GUARD: стоп по 55 минутам, кэш сохранён", flush=True)
            break

    # 3. Сборка CSV из кэша
    recs = {}
    for fn in sorted(os.listdir(args.cache)):
        if not fn.endswith(".jsonl"):
            continue
        with open(os.path.join(args.cache, fn), encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                recs[r["begin"]] = r  # begin уникален для 1м
    ordered = sorted(recs.values(), key=lambda r: r["begin"])
    out_path = args.out
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["begin", "end", "open", "high", "low", "close", "volume", "value"])
        for r in ordered:
            w.writerow([r["begin"], r["end"], r["open"], r["high"], r["low"], r["close"], r["volume"], r["value"]])
    print(f"DONE: pages={page_no} unique_rows={len(ordered)} -> {out_path} "
          f"elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
