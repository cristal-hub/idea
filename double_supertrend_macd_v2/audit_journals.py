# -*- coding: utf-8 -*-
"""Независимый аудит журнала сделок double_supertrend_macd_v2 (ТЗ §7, §14).

Проверяет по каждой закрытой сделке:
  * арифметику net_pnl = (sell_exec - buy_exec)*qty - buy_fee - sell_fee;
  * комиссии (0,05%/сторона) и цену исполнения (open след. свечи x 1,0002, вверх до 0,05);
  * причинность входа (вход на свече, следующей за сигналом БСТ);
  * ссылки выхода (гэп -> open свечи; стоп -> итоговый стоп);
  * отсутствие сделок со стопом >= цены покупки и снижений стопа.

Запуск: python audit_journals.py <каталог прогона> [CSV минутных свечей]
Для прогона без проскальзывания добавьте --noslip.
"""
import sys

import numpy as np
import pandas as pd

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("candles_csv", nargs="?", default="data/cache/VKCO_1m_2026-09-24_2026-11-30.csv")
ap.add_argument("--noslip", action="store_true", help="прогон без проскальзывания")
args = ap.parse_args()
run_dir = args.run_dir
candles_csv = args.candles_csv
SLIP = 1.0 if args.noslip else 1.0002

tr = pd.read_csv(f"{run_dir}/trades.csv")
candles = pd.read_csv(candles_csv)
candles["begin"] = pd.to_datetime(candles["begin"])
tmap = {b: i for i, b in enumerate(candles["begin"])}

closed = tr[tr["exit_reason"] != "open_position"]
print("closed trades:", len(closed), "| open:", len(tr) - len(closed))

# 1. арифметика net_pnl
bad = 0
for _, r in closed.iterrows():
    gross = (r["exit_exec_price"] - r["entry_exec_price"]) * r["quantity"]
    net = gross - r["buy_commission"] - r["sell_commission"]
    if abs(gross - r["gross_pnl"]) > 0.02 or abs(net - r["net_pnl"]) > 0.02:
        bad += 1
        if bad <= 5:
            print("ARITHMETIC MISMATCH:", r["trade_id"], gross, r["gross_pnl"], net, r["net_pnl"])
    fee_buy = r["entry_exec_price"] * r["quantity"] * 0.0005
    fee_sell = r["exit_exec_price"] * r["quantity"] * 0.0005
    if abs(fee_buy - r["buy_commission"]) > 0.02 or abs(fee_sell - r["sell_commission"]) > 0.02:
        bad += 1
        print("FEE MISMATCH:", r["trade_id"])
print("arithmetic mismatches:", bad)

# 2. причинность: вход на СЛЕДУЮЩЕЙ свече после сигнала БСТ (CLOSED_BAR)
viol = 0
for _, r in closed.iterrows():
    sig_t = pd.Timestamp(r["bst_signal_time"].replace("+03:00", ""))
    ent_t = pd.Timestamp(r["entry_time"].replace("+03:00", ""))
    sig_idx = tmap.get(sig_t)
    ent_idx = tmap.get(ent_t)
    if sig_idx is None or ent_idx is None or ent_idx != sig_idx + 1:
        viol += 1
        if viol <= 5:
            print("CAUSALITY VIOLATION:", r["trade_id"], sig_t, "->", ent_t)
print("entry causality violations:", viol)

# 3. входная цена = open следующей свечи с проскальзыванием (ceil до 0.05)
import math
bad_exec = 0
for _, r in closed.iterrows():
    ent_t = pd.Timestamp(r["entry_time"].replace("+03:00", ""))
    i = tmap[ent_t]
    o = candles["open"].iloc[i]
    exp = math.ceil(o * SLIP / 0.05 - 1e-9) * 0.05
    exp = round(exp, 2)
    if abs(exp - r["entry_exec_price"]) > 1e-9:
        bad_exec += 1
        if bad_exec <= 5:
            print("EXEC MISMATCH:", r["trade_id"], o, exp, r["entry_exec_price"])
print("entry exec mismatches:", bad_exec)

# 4. exits: время выхода и цена против свечей
bad_exit = 0
for _, r in closed.iterrows():
    xt = pd.Timestamp(r["exit_time"].replace("+03:00", ""))
    i = tmap.get(xt)
    if i is None:
        bad_exit += 1
        continue
    row = candles.iloc[i]
    if r["exit_kind"] == "gap":
        ok = r["exit_reference_price"] == row["open"]
    elif r["exit_kind"] == "stop":
        ok = abs(r["exit_reference_price"] - r["final_stop"]) < 1e-9
    else:
        ok = False
    if not ok:
        bad_exit += 1
        if bad_exit <= 5:
            print("EXIT REF MISMATCH:", r["trade_id"], r["exit_kind"], r["exit_reference_price"], row["open"], r["final_stop"])
print("exit reference mismatches:", bad_exit)

# 5. первоначальный стоп < цена входа (все сделки)
ge = closed[closed["initial_stop"] >= closed["entry_exec_price"]]
print("trades with initial_stop >= entry_exec:", len(ge))

# 6. stop monotonic: final_stop >= initial_stop
mono = closed[closed["final_stop"] < closed["initial_stop"]]
print("stop moved down violations:", len(mono))

# 7. чистая прибыль сумма
print("sum net_pnl:", round(closed["net_pnl"].sum(), 2),
      "| trades with qty>=1:", (closed["quantity"] >= 1).all())
