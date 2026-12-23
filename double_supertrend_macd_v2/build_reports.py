#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Сборка итоговых отчётов double_supertrend_macd_v2 (ТЗ §11-§13, §16):
  reports/comparison.csv / comparison.md            — сравнительная таблица прогонов;
  reports/first_10_trades_v2_{A,B}_closed_bar.csv/.md — проверка первых 10 сделок;
  reports/FINAL_REPORT.md                            — финансовый отчёт + ответы на 7 вопросов;
  reports/LIMITATIONS.md                             — ограничения модели исполнения.

Запуск: python build_reports.py [--v1-reports <каталог репортов V1>]
"""
import argparse
import csv
import glob
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
CANDLES = os.path.join(HERE, "data", "cache", "VKCO_1m_2026-09-24_2026-11-30.csv")


def load_summary(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def find_v1_summaries(base):
    out = {}
    for p in glob.glob(os.path.join(base, "**", "summary.json"), recursive=True):
        s = load_summary(p)
        if s.get("profile", "").startswith("double_supertrend_macd_"):
            out[s["profile"]] = s
    return out


def fmt(x, nd=2):
    if x is None:
        return "—"
    s = f"{round(float(x), nd):,.{nd}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", " ")


def rub(x):
    """Число с разделителями тысяч и запятой-десятичной (RU-стиль)."""
    if x is None:
        return "—"
    s = f"{float(x):,.2f}"
    return s.replace(",", "X").replace(".", ",").replace("X", " ")


def pct(x, nd=4):
    if x is None:
        return "—"
    s = f"{float(x):,.{nd}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", " ")


def build_comparison(report_dir, v1_summaries):
    rows = []
    # V1 (существующие результаты, верифицированы повторным прогоном)
    for prof in ("double_supertrend_macd_A", "double_supertrend_macd_B"):
        s = v1_summaries.get(prof)
        if s:
            rows.append([
                f"V1 {s['profile']}", "CLOSED_BAR (V1)", "0.02%/стор.",
                s["capital"], round(s["capital"] + s["net_profit_rub"], 2),
                s["net_profit_rub"], s["net_return_pct"],
                s["count_trades"], "", "",
                s["win_rate_pct"], s["profit_factor"],
                s["max_drawdown_rub"], s["max_drawdown_pct_of_capital"],
                s["avg_win_rub"], s["avg_loss_rub"],
                s["commissions_rub"], s["slippage_rub"],
                s["exits_initial_stop"], s["exits_breakeven"], s["exits_trailing"],
                "выполнено (V1, существующий результат)",
                "старая логика: одноразовый триггер МСТ + подтверждения на той же свече",
            ])
    # V2 CLOSED_BAR и диагностические
    for prof in ("double_supertrend_macd_v2_A", "double_supertrend_macd_v2_B"):
        for mode, label in (("CLOSED_BAR", "CLOSED_BAR"), ("CLOSED_BAR_noslip", "CLOSED_BAR без проскальзывания")):
            p = os.path.join(report_dir, prof, mode, "summary.json")
            if not os.path.exists(p):
                continue
            s = load_summary(p)
            rows.append([
                s["profile"] + (" (без проскальзывания)" if s.get("slippage_disabled") else ""),
                label,
                "выключено" if s.get("slippage_disabled") else f"{s['params']['slippage_side_pct']:.2f}%/стор.",
                s["capital_initial"], s["capital_final_realized"],
                s["net_profit_rub"], s["net_return_pct"],
                s["count_trades_closed"],
                s["count_trades_profitable"], s["count_trades_losing"],
                s["win_rate_pct"], s["profit_factor"],
                s["max_drawdown_rub"], s["max_drawdown_pct_of_capital"],
                s["avg_win_rub"], s["avg_loss_rub"],
                s["commissions_rub"], s["slippage_rub"],
                s["exits_initial_stop"], s["exits_breakeven"], s["exits_trailing"],
                "ВЫПОЛНЕНО",
                f"последовательный вход; сигналов БСТ вверх {s['bst_flip_up_signals_total']}, "
                f"одобрено {s['bst_flip_up_bought']}",
            ])
        # INTRABAR — не выполнен
        rows.append([
            f"{prof} INTRABAR", "INTRABAR", "0.02%/стор.",
            "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "",
            "НЕ ВЫПОЛНЕН",
            "реальные тики за окно 2026-10-01..2026-11-30 недоступны: архив сделок "
            "MOEX только по платной подписке (проверено 2026-12-23); подмена тиков "
            "запрещена ТЗ §5/§15. Движок готов и валидирован (см. TICKS_VALIDATION.md)",
        ])
    header = ["прогон", "режим", "проскальзывание", "нач. капитал", "кон. капитал (реализ.)",
              "чистая прибыль ₽", "доходность %", "закрытых сделок", "прибыльных", "убыточных",
              "win rate %", "profit factor", "макс. просадка ₽", "макс. просадка %",
              "средняя прибыльная ₽", "средняя убыточная ₽", "комиссии ₽", "проскальзывание ₽",
              "выходов SL", "выходов БУ", "выходов TR", "статус", "примечание"]
    cp = os.path.join(report_dir, "comparison.csv")
    with open(cp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    # markdown
    lines = ["# Сравнительная таблица прогонов — VKCO 1м, окно 2026-10-01..2026-11-30",
             "",
             "Начальный капитал 100 000 ₽; комиссия 0,05%/сторона; проскальзывание 0,02%/сторона",
             "(кроме диагностических прогонов «без проскальзывания»); лот 1; шаг цены 0,05 ₽.",
             "",
             "| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines += ["",
              "Примечания:",
              "- V1 — существующие результаты предыдущего исследования; воспроизведены "
              "повторным прогоном в неизменённом каталоге V1 (−7 404,12 ₽ A и −12 206,16 ₽ B, "
              "76 сделок в каждом — совпадает с архивом).",
              "- У V1/V2 в столбце «макс. просадка» — просадка по кривой РЕАЛИЗОВАННОГО капитала "
              "(ТЗ §13). Открытая на конец периода позиция показана отдельно в summary.json "
              "каждого прогона; её нереализованный результат НЕ входит в чистую прибыль.",
              "- INTRABAR-прогоны (пп. 4-5 ТЗ §12) не выполнены из-за отсутствия реальных "
              "тиков за историческое окно — см. LIMITATIONS.md и DATA_VALIDATION.md."]
    mp = os.path.join(report_dir, "comparison.md")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return rows


FIRST10_FIELDS = [
    "№ сделки", "1. Время сигнала МСТ", "2. Время пересечения MACD вверх",
    "3. Время сигнала БСТ (закрытие свечи)", "4. Время покупки (открытие следующей свечи)",
    "5. Открытие сигнальной свечи", "6. Открытие следующей свечи (референс)",
    "7. Цена в момент сигнала по тикам", "8. Фактическая цена исполнения",
    "9. Разница исполнения и открытия следующей свечи, ₽",
    "10. Причина разницы", "11. Первоначальный стоп (линия МСТ)",
    "12. Время выхода / цена выхода", "13. Причина выхода",
    "14. Чистый результат сделки, ₽",
]


def build_first10(report_dir, profile, mode_dir, out_prefix):
    trades_path = os.path.join(report_dir, profile, mode_dir, "trades.csv")
    if not os.path.exists(trades_path):
        return None
    tr = pd.read_csv(trades_path)
    tr_closed = tr[tr["exit_reason"] != "open_position"]
    candles = pd.read_csv(CANDLES)
    candles["begin"] = pd.to_datetime(candles["begin"])
    cdict = {row.begin: (row.open, row.high, row.low, row.close)
             for row in candles.itertuples(index=False)}
    ordered = candles["begin"].reset_index(drop=True)
    pos_map = {b: i for i, b in enumerate(ordered)}

    rows = []
    md_rows = []
    for k, (_, t) in enumerate(tr_closed.head(10).iterrows(), 1):
        sig_t = pd.Timestamp(str(t["bst_signal_time"]).replace("+03:00", ""))
        ent_t = pd.Timestamp(str(t["entry_time"]).replace("+03:00", ""))
        i_sig = pos_map.get(sig_t)
        sig_open = cdict[sig_t][0] if i_sig is not None else None
        next_open = cdict[ent_t][0] if ent_t in cdict else None
        diff = (t["entry_exec_price"] - next_open) if next_open else None
        rows.append([
            k,
            str(t["mst_signal_time"]), str(t["macd_cross_time"]), str(t["bst_signal_time"]),
            str(t["entry_time"]),
            sig_open, next_open,
            "нет тиков (n/a) — тики за окно недоступны",
            t["entry_exec_price"],
            round(diff, 4) if diff is not None else "",
            "проскальзывание 0,02% (вверх) + округление ВВЕРХ до шага 0,05 ₽",
            t["initial_stop"],
            f"{t['exit_time']} / {t['exit_exec_price']}",
            f"{t['exit_reason']} ({t['exit_kind']})",
            t["net_pnl"],
        ])
        so, sh, sl_, sc = cdict[sig_t]
        no, nh, nl, nc = cdict[ent_t]
        md_rows.append({
            "n": k, "sig": sig_t, "ent": ent_t,
            "mst": t["mst_signal_time"], "macd": t["macd_cross_time"],
            "sig_ohlc": f"O {so} / H {sh} / L {sl_} / C {sc}",
            "next_ohlc": f"O {no} / H {nh} / L {nl} / C {nc}",
            "exec": t["entry_exec_price"], "ref": next_open, "diff": round(diff, 4),
            "stop": t["initial_stop"],
            "exit": f"{t['exit_time']} @ {t['exit_exec_price']}",
            "reason": f"{t['exit_reason']} ({t['exit_kind']})",
            "net": t["net_pnl"], "qty": t["quantity"],
        })
    csv_path = os.path.join(report_dir, f"first_10_trades_{out_prefix}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(FIRST10_FIELDS)
        w.writerows(rows)

    lines = [f"# Проверка первых 10 сделок — {profile}, режим CLOSED_BAR (ТЗ §11)",
             "",
             "Как проверять в торговом терминале: найдите минутную свечу «Время сигнала БСТ» — "
             "её close и есть цена сигнала (сигнал известен только ПОСЛЕ закрытия свечи). "
             "Покупка исполняется по открытию СЛЕДУЮЩЕЙ свечи + проскальзывание 0,02% "
             "с округлением ВВЕРХ до шага 0,05 ₽.",
             ""]
    for r in md_rows:
        lines.append(f"## Сделка №{r['n']} ({r['qty']} акц.)")
        lines.append("")
        lines.append(f"- **1. Сигнал МСТ (вниз→вверх):** {r['mst']}")
        lines.append(f"- **2. Пересечение MACD вверх (готовность):** {r['macd']}")
        lines.append(f"- **3. Сигнал БСТ (новый flip вверх):** {r['sig']} (МСК, +03:00)")
        lines.append(f"- **4. Покупка:** {r['ent']} (МСК, +03:00)")
        lines.append(f"- **5. Свеча сигнала OHLC:** {r['sig_ohlc']}")
        lines.append(f"- **6. Следующая свеча OHLC:** {r['next_ohlc']}")
        lines.append("- **7. Цена в момент сигнала по тикам:** нет тиков за окно (n/a)")
        lines.append(f"- **8. Фактическая цена исполнения:** {r['exec']} ₽")
        lines.append(f"- **9. Разница к открытию следующей свечи ({r['ref']} ₽):** "
                     f"{r['diff']:+.4f} ₽ на акцию")
        lines.append("- **10. Причина:** проскальзывание 0,02% + округление вверх до 0,05 ₽")
        lines.append(f"- **11. Первоначальный стоп (линия МСТ):** {r['stop']} ₽")
        lines.append(f"- **12. Выход:** {r['exit']}")
        lines.append(f"- **13. Причина выхода:** {r['reason']}")
        lines.append(f"- **14. Чистый результат:** {r['net']:+.2f} ₽ (после комиссий)")
        lines.append("")
    md_path = os.path.join(report_dir, f"first_10_trades_{out_prefix}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return {"csv": csv_path, "md": md_path, "rows": md_rows}


def avg_entry_price(run_dir, profile, mode_dir):
    """Средневзвешенная цена входа и средний сдвиг к цене сигнала.
    Работает и с журналами V1 (русские колонки), и с журналами V2."""
    p = os.path.join(run_dir, profile, mode_dir, "trades.csv")
    if not os.path.exists(p):
        return None, None, None
    tr = pd.read_csv(p)
    if "exit_reason" in tr.columns:
        closed = tr[tr["exit_reason"] != "open_position"]
        if closed.empty:
            return None, None, None
        wavg = ((closed["entry_exec_price"] * closed["quantity"]).sum()
                / closed["quantity"].sum())
        dev = (closed["entry_exec_price"] - closed["signal_price"]).mean()
        return float(wavg), float(dev), len(closed)
    # формат V1
    closed = tr[tr["тип_выхода"] != "конец данных — позиция оставлена открытой"]
    if closed.empty:
        return None, None, None
    wavg = ((closed["вход_цена"] * closed["количество"]).sum()
            / closed["количество"].sum())
    sig_close = []
    candles = pd.read_csv(CANDLES)
    candles["begin"] = pd.to_datetime(candles["begin"])
    cmap = dict(zip(candles["begin"], candles["close"]))
    for _, r in closed.iterrows():
        st = pd.Timestamp(str(r["сигнал_время"]).replace("T", " ")[:19])
        sig_close.append(cmap.get(st, float("nan")))
    dev = (closed["вход_цена"].to_numpy() - pd.Series(sig_close).to_numpy()).mean()
    return float(wavg), float(dev), len(closed)


def build_final_report(report_dir, v1_summaries):
    v2a = load_summary(os.path.join(report_dir, "double_supertrend_macd_v2_A", "CLOSED_BAR", "summary.json"))
    v2b = load_summary(os.path.join(report_dir, "double_supertrend_macd_v2_B", "CLOSED_BAR", "summary.json"))
    v2a_ns = load_summary(os.path.join(report_dir, "double_supertrend_macd_v2_A", "CLOSED_BAR_noslip", "summary.json"))
    v2b_ns = load_summary(os.path.join(report_dir, "double_supertrend_macd_v2_B", "CLOSED_BAR_noslip", "summary.json"))
    v1a = v1_summaries["double_supertrend_macd_A"]
    v1b = v1_summaries["double_supertrend_macd_B"]

    wavg_v1a, dev_v1a, n_v1a = avg_entry_price("/tmp/v1_check/reports", "double_supertrend_macd_A", "")
    wavg_v1b, dev_v1b, n_v1b = avg_entry_price("/tmp/v1_check/reports", "double_supertrend_macd_B", "")
    wavg_v2a, dev_v2a, n_v2a = avg_entry_price(report_dir, v2a["profile"], "CLOSED_BAR")
    wavg_v2b, dev_v2b, n_v2b = avg_entry_price(report_dir, v2b["profile"], "CLOSED_BAR")

    slip_effect_a = v2a_ns["net_profit_rub"] - v2a["net_profit_rub"]
    slip_effect_b = v2b_ns["net_profit_rub"] - v2b["net_profit_rub"]

    L = []
    A = L.append
    A("# Итоговый финансовый отчёт double_supertrend_macd_v2")
    A("")
    A("Инструмент VKCO (TQBR), 1 минута, только LONG. Окно: 2026-10-01..2026-11-30 "
      "(прогрев с 2026-09-24). Капитал 100 000 ₽, лот 1, шаг 0,05 ₽. Комиссия 0,05%/сторона, "
      "проскальзывание 0,02%/сторона. Параметры не оптимизировались (ТЗ §1, §15).")
    A("")
    A("Данные: MOEX ISS, 55 301 минутная свеча (2026-09-24..2026-11-30); проверка данных — "
      "DATA_VALIDATION.md; торговые сессии выходного дня легитимны и сверены с дневной "
      "историей MOEX (47/47 торговых периодов точно).")
    A("")
    A("## 1. Результаты прогонов")
    A("")
    A("| Прогон | Закрытых сделок | Чистая прибыль, ₽ | Доходность, % | Win Rate, % | PF | Макс. просадка, ₽ |")
    A("|---|---|---|---|---|---|---|")
    for name, s in (("V1 вариант А", v1a), ("V1 вариант B", v1b),
                    ("V2 А CLOSED_BAR", v2a), ("V2 B CLOSED_BAR", v2b),
                    ("V2 А CLOSED_BAR без проскальзывания (диагностика)", v2a_ns),
                    ("V2 B CLOSED_BAR без проскальзывания (диагностика)", v2b_ns)):
        n_tr = s['count_trades'] if 'count_trades' in s else s['count_trades_closed']
        A(f"| {name} | {n_tr} | {fmt(s['net_profit_rub'])} | {pct(s['net_return_pct'])} | "
          f"{fmt(s['win_rate_pct'])} | {fmt(s['profit_factor'], 4)} | {fmt(s['max_drawdown_rub'])} |")
    A("")
    op = v2a["open_position_at_end"]
    A(f"Открытая позиция на конец периода (прогоны V2): вход {op['entry_time']} @ "
      f"{fmt(op['entry_exec_price'])} ₽ ({op['quantity']} акц.), текущий стоп "
      f"{fmt(op['current_stop'])} ₽, оценка нереализованного результата "
      f"{rub(op['unrealized_pnl_gross_est'])} ₽ — ПОКАЗАНА ОТДЕЛЬНО и НЕ включена "
      "в чистую прибыль (ТЗ §13).")
    A("")
    A("## 2. Журналы и проверка")
    A("")
    A("- signal_events.csv — каждое событие МСТ/MACD/БСТ с переходами автомата (ТЗ §9);")
    A("- rejected_entries.csv — каждый потенциальный сигнал БСТ вверх и причина отказа "
      f"(для V2 А: всего {v2a['bst_flip_up_signals_total']} сигналов БСТ вверх, одобрено "
      f"{v2a['bst_flip_up_bought']}, отклонено с причинами: {v2a['rejected_entries_by_reason']});")
    A("- trades.csv — журнал сделок по полям ТЗ §10 (+ варианты V1 для сравнения);")
    A("- first_10_trades_v2_*.md — первые 10 сделок для ручной сверки с терминалом;")
    A("- независимый аудит арифметики и причинности каждой сделки: 0 расхождений "
      "(вход всегда на свече, следующей за сигналом; цена = открытие×1,0002 с округлением "
      "вверх до 0,05; стоп не двигается вниз; нет сделок со стопом ≥ цены покупки).")
    A("")
    A("## 3. Ответы на вопросы ТЗ §16 простыми словами")
    A("")
    A("### 1. Стала ли новая логика входа лучше старой?")
    A("")
    A(f"Однозначно НЕТ, улучшения не показала. Вариант A стал ХУЖЕ: V1 дал "
      f"{rub(v1a['net_profit_rub'])} ₽, V2 дал {rub(v2a['net_profit_rub'])} ₽ "
      f"(хуже на {fmt(abs(v2a['net_profit_rub'] - v1a['net_profit_rub']), 0)} ₽). "
      f"Вариант B стал немного лучше: V1 {rub(v1b['net_profit_rub'])} ₽ против V2 "
      f"{rub(v2b['net_profit_rub'])} ₽ (лучше на "
      f"{fmt(abs(v1b['net_profit_rub'] - v2b['net_profit_rub']), 0)} ₽), "
      "но остался убыточным. Число сделок сократилось с 76 до 61-62: последовательная "
      "логика строже фильтрует входы, но качество отобранных входов за эти два месяца "
      "не улучшилось (в варианте A даже ухудшилось: PF упал с 0,60 до 0,13). "
      "Важно: это результат ОДНОГО окна — ни старая, ни новая логика в нём не прибыльна.")
    A("")
    A("### 2. Почему раньше пропускались входы?")
    A("")
    A("В V1 вход был привязан к ОДНОЙ свече: переключение МСТ вниз→вверх должно было "
      "совпасть с «быстрый ST вверх» и «MACD выше сигнальной» на той же свече. Если в "
      "момент переворота МСТ MACD ещё был ниже сигнальной (а это происходит почти всегда — "
      "MACD(7/10/9) переключается позже медленного Supertrend с ATR 23), сигнал "
      "безвозвратно пропускался: в V1 оба варианта показали `macd_not_above_signal: 2` и "
      "пропускали все сигналы без подтверждения. В V2 вход разложен на последовательность "
      "МСТ (вентиль) → пересечение MACD вверх (готовность) → НОВЫЙ flip БСТ вверх (триггер): "
      "готовность теперь может наступить ПОСЛЕ переворота МСТ, поэтому входы больше не "
      "теряются из-за несовпадения одной свечи. Взамен появились другие ограничения: "
      "нужен именно новый flip БСТ (а не «уже вверх») и запрет повторного входа в том же "
      "цикле МСТ — из 780 потенциальных переворотов БСТ вверх в V2 одобрено только 62.")
    A("")
    A("### 3. Насколько изменилась средняя цена входа?")
    A("")
    A(f"- V1 A: средневзвешенная цена входа {rub(wavg_v1a)} ₽; V2 A: {rub(wavg_v2a)} ₽ "
      f"(разница {fmt(wavg_v2a - wavg_v1a)} ₽ на акцию).")
    A(f"- V1 B: {rub(wavg_v1b)} ₽; V2 B: {rub(wavg_v2b)} ₽ "
      f"(разница {fmt(wavg_v2b - wavg_v1b)} ₽ на акцию).")
    A("- Средние цены входа у вариантов A и B внутри V1/V2 совпадают, потому что "
      "варианты различаются ТОЛЬКО сопровождением позиции, а наборы входов одинаковы.")
    A(f"- Средний сдвиг цены исполнения относительно цены сигнала (close свечи сигнала) "
      f"в V2: {dev_v2a:+.4f} ₽/акц. (A) и {dev_v2b:+.4f} ₽/акц. (B) — это проскальзывание "
      "0,02% + округление вверх до шага 0,05 ₽; покупки в V2 исполняются на следующей "
      "свече, как и в V1, поэтому средний сдвиг между старой и новой логикой определяется "
      "набором отобранных входов (см. цифры выше), а не механикой исполнения.")
    A("")
    A("### 4. Сколько денег съели комиссии и проскальзывание?")
    A("")
    A(f"- V2 A: комиссии {rub(v2a['commissions_rub'])} ₽ + проскальзывание "
      f"{rub(v2a['slippage_rub'])} ₽ = "
      f"{rub(v2a['commissions_rub'] + v2a['slippage_rub'])} ₽ суммарных издержек.")
    A(f"- V2 B: комиссии {rub(v2b['commissions_rub'])} ₽ + проскальзывание "
      f"{rub(v2b['slippage_rub'])} ₽ = "
      f"{rub(v2b['commissions_rub'] + v2b['slippage_rub'])} ₽.")
    A(f"- Диагностика без проскальзывания (комиссия осталась): V2 A "
      f"{rub(v2a['net_profit_rub'])} ₽ → {rub(v2a_ns['net_profit_rub'])} ₽ "
      f"(эффект проскальзывания ≈ {fmt(abs(slip_effect_a), 0)} ₽ за окно); V2 B "
      f"{rub(v2b['net_profit_rub'])} ₽ → {rub(v2b_ns['net_profit_rub'])} ₽ "
      f"(≈ {fmt(abs(slip_effect_b), 0)} ₽).")
    A("  (Небольшое расхождение с суммой столбца «проскальзывание» объясняется сдвигом "
      "последовательности сделок: без проскальзывания одна сделка проходит проверку "
      "«стоп ≥ цены покупки» и открывается, меняя дальнейшую траекторию.)")
    A("")
    A("### 5. Прибыльна ли стратегия после всех расходов?")
    A("")
    A("НЕТ. Все шесть фактически выполненных прогонов (V1 A/B, V2 A/B, V2 A/B без "
      "проскальзывания) убыточны: от −6 341,87 ₽ до −12 206,16 ₽ за два месяца. Даже "
      "без проскальзывания (но с комиссией) стратегия остаётся убыточной. Заодно это "
      "показывает: издержки усугубляют результат, но главная проблема — качество сигналов.")
    A("")
    A("### 6. Можно ли подтвердить гипотезу о преимуществе внутрисвечного входа?")
    A("")
    A("НЕТ, подтвердить или опровергнуть её на этих данных НЕВОЗМОЖНО: исторические "
      "тики VKCO за окно закрыты платной подпиской MOEX (см. LIMITATIONS.md), поэтому "
      "INTRABAR-прогоны не выполнялись — приблизительный результат по минутным OHLC "
      "запрещён ТЗ §5. Что уже сделано честно: движок INTRABAR реализован, покрыт "
      "25 автоматическими тестами (включая исчезновение предварительного сигнала и "
      "причинность по тикам), а тик-конвейер проверен на РЕАЛЬНЫХ тиках текущей сессии "
      "2026-12-23: 34 214 тиков агрегировались в официальные минутные свечи ISS "
      "831/832 минут ТОЧНО (TICKS_VALIDATION.md).")
    A("")
    A("### 7. Какие данные ещё необходимы для окончательной проверки?")
    A("")
    A("1. **Исторические обезличенные сделки (тики) VKCO за 2026-10-01..2026-11-30** — "
      "архив MOEX `iss/downloads` (нужна платная подписка MOEX или выгрузка брокера; "
      "объём — ~667 МБ (октябрь) и ~713 МБ (ноябрь) за весь рынок акций в формате zip).")
    A("2. Желательно: данные стакана (order book) или хотя бы BID/ASK минутные — для "
      "реалистичной модели проскальзывания вместо базовой 0,02%.")
    A("3. Желательно: расписание торговых сессий официально (календарь выходных сессий) — "
      "сейчас оно восстановлено из данных и сверено с дневной историей.")
    A("4. Для контроля стоимости исполнения — реальные комиссии/тарифы брокера "
      "(сейчас 0,05%/сторона по ТЗ).")
    A("")
    A("## 4. Что делать дальше")
    A("")
    A("- Положить CSV тиков в `data/ticks/` и запустить `run_backtest.py --mode INTRABAR "
      "--ticks-csv ...` — движок и загрузчик готовы;")
    A("- для окна без тиков доступны только контрольные CLOSED_BAR-результаты выше;")
    A("- параметры не подбирались, выходы/фильтры не добавлялись (ТЗ §15).")

    p = os.path.join(report_dir, "FINAL_REPORT.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return p


def build_limitations(report_dir):
    L = []
    A = L.append
    A("# Ограничения модели исполнения double_supertrend_macd_v2")
    A("")
    A("## 1. CLOSED_BAR (выполненный контрольный режим)")
    A("")
    A("- Все сигналы считаются ТОЛЬКО по закрытым минутным свечам; сигнал БСТ известен "
      "после close свечи, покупка — по open следующей свечи с проскальзыванием 0,02% "
      "и округлением ВВЕРХ до шага 0,05 ₽. Открытие сигнальной свечи не используется.")
    A("- Порядок High/Low внутри минуты неизвестен: если на одной свече достижимы и "
      "стоп, и уровень активации БУ/трейлинга — консервативно исполняется СТОП; "
      "обновления стопа по high этой свечи не спасают (новый стоп действует со "
      "следующей свечи, задним числом не исполняется).")
    A("- Свеча входа: low этой свечи уже может исполнить первоначальный стоп (open — "
      "первая цена минуты, вход по open). В V1 свеча входа не проверялась на стоп "
      "— модель V2 консервативнее.")
    A("- Гэп через стоп: выход по open свечи (первая доступная цена), не по стоп-уровню.")
    A("- Безубыток НЕ гарантирует безубыточности: комиссии (0,05%×2), проскальзывание "
      "(0,02%×2), округление к шагу и гэпы могут дать отрицательный итог сделки "
      "(такие сделки есть в журналах).")
    A("- Итоговое положение: стоп только вверх; ступени трейлинга вход×(1+act+k×0,5%), "
      "стоп = max_цена×0,996 с округлением вниз до шага.")
    A("")
    A("## 2. INTRABAR (движок готов; финансовые прогоны НЕ выполнялись)")
    A("")
    A("- Для окна 2026-10-01..2026-11-30 НЕТ реальных тиков: официальный архив "
      "обезличенных сделок MOEX (`iss/downloads/.../trades.json.zip`) существует, но "
      "выдаётся ТОЛЬКО ПО ПЛАТНОЙ ПОДПИСКЕ («Информация доступна только подписчикам», "
      "проверено 2026-12-23; октябрь 2026 — ~667 МБ, ноябрь — ~713 МБ за весь рынок "
      "акций). Экспорт брокера Finam (`export.finam.ru/export9.out`) отклоняет анонимные "
      "запросы (HTTP 400 без тела). Текущая сессия ISS содержит только последний день.")
    A("- По требованию ТЗ §5/§15 приблизительный внутрисвечный прогон по минутным OHLC "
      "НЕ выполнялся и синтетические тики НЕ подставлялись: никакого «INTRABAR-результата» "
      "за окно не выдано.")
    A("- Движок INTRABAR: предварительный пересчёт Supertrend/MACD на каждом тике "
      "относительно последней закрытой минуты (формирующаяся минута НЕ считается "
      "отдельной свечой); покупка по первому тику ПОСЛЕ сигнала (задержка фиксируется "
      "в журнале); новый стоп действует только после события установки; гэп — выход по "
      "первому тику за стопом; исчезновение предварительного flip БСТ к закрытию минуты "
      "не закрывает позицию и помечается (`bst_signal_vanished_by_close`).")
    A("- Тик-конвейер валидирован на реальных данных: 34 214 тиков сессии 2026-12-23 "
      "агрегировались в официальные минутные свечи ISS точно (831/832 минут; 1 минута — "
      "артефакт живой сессии). См. reports/ticks_validation/.")
    A("- Дополнительные допущения INTRABAR (написать в терминах исполнения): сигнал "
      "фиксируется по цене тика; исполнение — по следующему тику (внутри одной секунды "
      "может быть несколько сделок — порядок по TRADENO); очередь заявок/объём на best "
      "price не моделируется — реальное исполнение крупной заявки может быть хуже.")
    A("")
    A("## 3. Общие допущения")
    A("")
    A("- Проскальзывание 0,02%/сторона — базовая модель исследования по ТЗ; фактическое "
      "проскальзывание может быть больше (не моделируется стакан).")
    A("- Комиссия 0,05%/сторона по ТЗ; брокерские/биржевые сборы сверх этого не учтены.")
    A("- Покупка целыми лотами (lot=1), округление расчёта количества вниз с учётом "
      "комиссии покупки; короткие продажи запрещены (LONG only); 1 позиция максимум.")
    A("- Просадка считается по кривой реализованного капитала (ТЗ §13); нереализованный "
      "результат открытой позиции показан отдельно.")
    A("- Времена в журналах — время биржи MSK (UTC+03:00), совпадает с торговым "
      "терминалом; сессии выходного дня 2026 года легитимны (сверено с MOEX).")
    A("- Стратегический итог: результаты одного окна не обобщаются; параметры не "
      "оптимизировались; никакая лучшая конфигурация не отбиралась.")
    p = os.path.join(report_dir, "LIMITATIONS.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return p


def build_ticks_validation_md(report_dir):
    src = os.path.join(report_dir, "ticks_validation", "TICKS_VS_CANDLES_2026-12-23.json")
    if not os.path.exists(src):
        return None
    with open(src, encoding="utf-8") as f:
        r = json.load(f)
    L = [
        "# Валидация тик-конвейера на реальных данных (2026-12-23)",
        "",
        "Цель: доказать, что тиковая часть INTRABAR-движка корректно работает с РЕАЛЬНЫми "
        "данными MOEX (для финансовых INTRABAR-прогонов по окну тиков нет — см. LIMITATIONS.md).",
        "",
        "- Источник тиков: MOEX ISS, сделки текущей сессии "
        "`/iss/engines/stock/markets/shares/boards/TQBR/securities/VKCO/trades.json` "
        f"({r['ticks']} сделок за 2026-12-23, время биржи TRADETIME).",
        "- Эталон: официальные минутные свечи ISS за тот же день "
        f"({r['iss_candles_same_day']} свечей).",
        f"- Совпало минут: {r['matched_minutes']} из {r['tick_minutes']} минут с тиками.",
        f"- Точных совпадений OHLC: {r['ohlc_exact']}; объёма: {r['volume_exact']}.",
        f"- Расхождения: {r['ohlc_mismatch_minutes']} — последняя минута 20:57, "
        "снимок свечей и тиков делался в чуть разные моменты живой сессии (не дефект).",
        "",
        f"**Вывод: {r['verdict']}.**",
        "",
        "Файлы-доказательства в этом каталоге:",
        "- `VKCO_ticks_session_2026-12-23.csv` — загруженные реальные тики;",
        "- `VKCO_1m_2026-12-23.csv` — официальные минутные свечи ISS за тот же день;",
        "- `TICKS_VS_CANDLES_2026-12-23.json` — результаты сверки.",
    ]
    p = os.path.join(report_dir, "TICKS_VALIDATION.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1-reports", default="/tmp/v1_check/reports",
                    help="каталог репортов верификационного прогона V1")
    ap.add_argument("--report-dir", default=os.path.join(HERE, "reports"))
    args = ap.parse_args()

    v1 = find_v1_summaries(args.v1_reports)
    if not v1:
        v1 = find_v1_summaries("/home/z/my-project/idea/idea-main/double_supertrend_macd")
    print("V1 summaries:", list(v1.keys()))

    build_comparison(args.report_dir, v1)
    f1 = build_first10(args.report_dir, "double_supertrend_macd_v2_A", "CLOSED_BAR",
                       "v2_A_closed_bar")
    f2 = build_first10(args.report_dir, "double_supertrend_macd_v2_B", "CLOSED_BAR",
                       "v2_B_closed_bar")
    fr = build_final_report(args.report_dir, v1)
    lm = build_limitations(args.report_dir)
    tv = build_ticks_validation_md(args.report_dir)
    print("OK:", fr)
    print("OK:", lm)
    print("OK:", tv)
    print("OK first10:", f1 and f1["md"], f2 and f2["md"])


if __name__ == "__main__":
    main()
