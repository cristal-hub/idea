# -*- coding: utf-8 -*-
"""Финансовые метрики double_supertrend_macd_v2 (ТЗ §13) и сравнительная таблица."""
import json
import os

import numpy as np

from core.journal import fmt_ts


def summarize(cfg, journal, execution_mode, runtime_s, data_info):
    closed = journal.trades
    nets = [t["net"] for t in closed]
    wins = [x for x in nets if x > 0]
    losses = [x for x in nets if x < 0]
    net_profit = sum(nets)
    gross_profit = sum(wins)
    gross_loss = -sum(losses)
    commissions = sum(t["comm_buy"] + t["comm_sell"] for t in closed)
    slippage_total = sum(t["slip_buy"] + t["slip_sell"] for t in closed)
    if gross_loss > 0:
        pf = gross_profit / gross_loss
    else:
        pf = None

    # просадка по кривой РЕАЛИЗОВАННОГО капитала (ТЗ §13)
    equity = [cfg["capital"]]
    cum = 0.0
    for x in nets:
        cum += x
        equity.append(cfg["capital"] + cum)
    peak = equity[0]
    max_dd = 0.0
    for v in equity:
        peak = max(peak, v)
        max_dd = max(max_dd, peak - v)
    dd_pct_capital = max_dd / cfg["capital"] * 100.0

    reasons_cnt = {}
    for r in journal.rejections:
        if r[3] in ("rejected", "rejected_at_execution"):
            key = r[10] if r[10] else "unspecified"
            reasons_cnt[key] = reasons_cnt.get(key, 0) + 1

    open_info = None
    if journal.open_position is not None:
        p = dict(journal.open_position)
        open_info = {
            "entry_time": fmt_ts(p["entry_time"]),
            "entry_reference_price": round(p["entry_ref"], 4),
            "entry_exec_price": round(p["entry_exec"], 4),
            "quantity": int(p["qty"]),
            "initial_stop": round(p["initial_stop"], 4),
            "current_stop": round(p["final_stop"], 4),
            "stop_source": p.get("stop_source"),
            "max_price": round(p["max_price"], 4),
            "last_close": round(p["last_close"], 4),
            "unrealized_pnl_gross_est": round(p["unrealized_pnl_gross_est"], 2),
            "note": p.get("note"),
        }

    summary = {
        "profile": cfg["profile_name"],
        "strategy": cfg["strategy"],
        "execution_mode": execution_mode,
        "slippage_disabled": bool(cfg.get("_no_slippage", False)),
        "ticker": cfg["ticker"],
        "timeframe": cfg["timeframe"],
        "window": [cfg.get("window_start"), cfg.get("window_end")],
        "capital_initial": cfg["capital"],
        "capital_final_realized": round(cfg["capital"] + net_profit, 2),
        "net_profit_rub": round(net_profit, 2),
        "net_return_pct": round(net_profit / cfg["capital"] * 100.0, 4),
        "count_trades_closed": len(closed),
        "count_trades_profitable": len(wins),
        "count_trades_losing": len(losses),
        "win_rate_pct": round(len(wins) / len(closed) * 100.0, 2) if closed else None,
        "profit_factor": (round(pf, 4) if pf is not None else None),
        "max_drawdown_rub": round(max_dd, 2),
        "max_drawdown_pct_of_capital": round(dd_pct_capital, 4),
        "avg_win_rub": round(sum(wins) / len(wins), 2) if wins else None,
        "avg_loss_rub": round(sum(losses) / len(losses), 2) if losses else None,
        "avg_trade_rub": round(net_profit / len(closed), 2) if closed else None,
        "commissions_rub": round(commissions, 2),
        "slippage_rub": round(slippage_total, 2),
        "exits_initial_stop": sum(1 for t in closed if t["exit_reason"] == "initial_stop"),
        "exits_breakeven": sum(1 for t in closed if t["exit_reason"] == "breakeven"),
        "exits_trailing": sum(1 for t in closed if t["exit_reason"] == "trailing"),
        "exits_session_close": sum(1 for t in closed if t["exit_reason"] == "session_close"),
        "rejected_entries_by_reason": reasons_cnt,
        "bst_flip_up_signals_total": sum(1 for r in journal.rejections),
        "bst_flip_up_bought": sum(1 for r in journal.rejections if r[3] in
                                  ("approved_pending_execution",)),
        "open_position_at_end": open_info,
        "params": {
            "st_slow_atr_length": cfg["st_slow_atr_length"],
            "st_slow_factor": cfg["st_slow_factor"],
            "st_fast_atr_length": cfg["st_fast_atr_length"],
            "st_fast_factor": cfg["st_fast_factor"],
            "macd_fast": cfg["macd_fast"], "macd_slow": cfg["macd_slow"],
            "macd_signal": cfg["macd_signal"],
            "be_activation_pct": cfg["be_activation_pct"] * 100,
            "be_stop_level_pct": cfg["be_stop_level_pct"] * 100,
            "trail_activation_pct": cfg["trail_activation_pct"] * 100,
            "trail_step_pct": cfg["trail_step_pct"] * 100,
            "trail_offset_pct": cfg["trail_offset_pct"] * 100,
            "fee_side_pct": cfg["fee_side"] * 100,
            "slippage_side_pct": (0.0 if cfg.get("_no_slippage") else cfg["slippage_side"] * 100),
        },
        "data": data_info,
        "runtime_seconds": round(runtime_s, 3),
    }
    return summary


def write_summary(report_dir, summary, journal, trade_rows_v1):
    os.makedirs(report_dir, exist_ok=True)
    outs = {}
    sj = os.path.join(report_dir, "summary.json")
    with open(sj, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    outs["summary_json"] = sj
    sc = os.path.join(report_dir, "summary.csv")
    import csv
    with open(sc, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        for k, v in summary.items():
            if isinstance(v, dict):
                for k2, v2 in v.items():
                    w.writerow([f"{k}.{k2}", v2])
            elif isinstance(v, list):
                w.writerow([k, ";".join(str(x) for x in v)])
            else:
                w.writerow([k, v])
    outs["summary_csv"] = sc
    j = journal.write(report_dir)
    outs.update(j)
    # trades_v1style уже записан journal.write; проверим
    return outs


COMPARISON_COLUMNS = [
    "прогон", "execution_mode", "проскальзывание",
    "начальный_капитал", "конечный_капитал_реализованный",
    "чистая_прибыль_₽", "доходность_%",
    "закрытых_сделок", "прибыльных", "убыточных",
    "win_rate_%", "profit_factor",
    "макс_просадка_₽", "макс_просадка_%_от_капитала",
    "средняя_прибыльная_₽", "средняя_убыточная_₽",
    "комиссии_₽", "проскальзывание_₽",
    "выходов_SL", "выходов_безубыток", "выходов_трейлинг",
    "статус", "примечание",
]


def comparison_rows_v2(summaries):
    """summaries: list of dict(summary, status, note)."""
    rows = []
    for s, status, note in summaries:
        rows.append([
            s["profile"] + ("" if not s.get("slippage_disabled") else " (без проскальзывания)"),
            s["execution_mode"],
            ("выключено" if s.get("slippage_disabled") else
             f"{s['params']['slippage_side_pct']:.2f}%/сторона"),
            s["capital_initial"],
            s["capital_final_realized"],
            s["net_profit_rub"],
            s["net_return_pct"],
            s["count_trades_closed"],
            s["count_trades_profitable"],
            s["count_trades_losing"],
            s["win_rate_pct"] if s["win_rate_pct"] is not None else "",
            s["profit_factor"] if s["profit_factor"] is not None else "",
            s["max_drawdown_rub"],
            s["max_drawdown_pct_of_capital"],
            s["avg_win_rub"] if s["avg_win_rub"] is not None else "",
            s["avg_loss_rub"] if s["avg_loss_rub"] is not None else "",
            s["commissions_rub"],
            s["slippage_rub"],
            s["exits_initial_stop"],
            s["exits_breakeven"],
            s["exits_trailing"],
            status, note,
        ])
    return rows


def comparison_row_v1(summary_a, summary_b):
    """Строки для результатов V1 (существующие результаты, из архива)."""
    rows = []
    for s in (summary_a, summary_b):
        rows.append([
            f"V1 {s['profile']}",
            "CLOSED_BAR (V1: вход по open следующей свечи)",
            "0.02%/сторона",
            s["capital"], round(s["capital"] + s["net_profit_rub"], 2),
            s["net_profit_rub"], s["net_return_pct"],
            s["count_trades"], "", "",
            s["win_rate_pct"], s["profit_factor"],
            s["max_drawdown_rub"], s["max_drawdown_pct_of_capital"],
            s["avg_win_rub"], s["avg_loss_rub"],
            s["commissions_rub"], s["slippage_rub"],
            s["exits_initial_stop"], s["exits_breakeven"], s["exits_trailing"],
            "выполнено ранее (V1)",
            "старая логика: одноразовый триггер МСТ + подтверждения на той же свече",
        ])
    return rows


def comparison_row_not_executed(profile, mode, reason):
    return [profile, mode, "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "",
            "", "", "", "НЕ ВЫПОЛНЕН", reason]
