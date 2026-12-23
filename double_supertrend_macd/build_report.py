#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Сборка сравнительной таблицы прогонов А и Б (ТЗ §11) из reports/*/summary.json.
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.metrics import comparison_row_set


def load_summary(report_dir, profile):
    p = os.path.join(report_dir, profile, "summary.json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"Не найдена сводка прогона: {p} — сначала выполните run_backtest.py")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    report_dir = sys.argv[1] if len(sys.argv) > 1 else "reports"
    a = load_summary(report_dir, "double_supertrend_macd_A")
    b = load_summary(report_dir, "double_supertrend_macd_B")
    rows = comparison_row_set(a, b)
    out_csv = os.path.join(report_dir, "comparison.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(rows)
    out_md = os.path.join(report_dir, "comparison.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# Сравнительная таблица: double_supertrend_macd, VKCO 1м, два месяца\n\n")
        f.write("| " + " | ".join(rows[0]) + " |\n")
        f.write("|---|---|---|\n")
        for r in rows[1:]:
            f.write("| " + " | ".join(str(x) for x in r) + " |\n")
        f.write("\nПолные метрики: reports/double_supertrend_macd_A/summary.json и "
                "reports/double_supertrend_macd_B/summary.json; журналы сделок: trades.csv.\n")
    print("OK:", out_csv)
    print("OK:", out_md)
    for r in rows:
        print(" | ".join(str(x) for x in r))


if __name__ == "__main__":
    main()
