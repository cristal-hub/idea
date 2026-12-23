# -*- coding: utf-8 -*-
"""Финансовые отчёты Samsung-V4-CORE (ТЗ §9): метрики, журналы сделок, сравнение."""
import json
import math
import os
import numpy as np

TRADE_COLUMNS = [
    "вариант", "сделка", "сигнал_время", "вход_время", "вход_цена", "количество",
    "первоначальный_стоп", "время_активации_безубытка", "время_активации_трейлинга",
    "макс_цена", "макс_цена_время", "итоговый_стоп", "выход_время", "выход_цена",
    "причина_выхода", "тип_выхода", "валовый_результат", "комиссия_покупка",
    "комиссия_продажа", "проскальзывание_покупка", "проскальзывание_продажа",
    "чистый_результат",
]

REJECT_COLUMNS = ["сигнал_время", "причина", "медленный_st", "референс_цена", "комментарий"]


def _fmt_ts(x):
    if x is None:
        return ""
    try:
        return np.datetime_as_string(np.datetime64(x), unit="s")
    except Exception:
        return str(x)


def trade_rows(profile_name, trades, open_position):
    rows = []
    for k, t in enumerate(trades, 1):
        rows.append([
            profile_name, k,
            _fmt_ts(t["signal_time"]), _fmt_ts(t["entry_time"]),
            round(t["entry_price"], 4), int(t["qty"]),
            round(t["initial_stop"], 4),
            _fmt_ts(t["be_time"]), _fmt_ts(t["trail_time"]),
            round(t["max_price"], 4), _fmt_ts(t["max_time"]),
            round(t["final_stop"], 4),
            _fmt_ts(t["exit_time"]), round(t["exit_price"], 4),
            t["exit_reason"], t["exit_kind"],
            round(t["gross"], 2), round(t["comm_buy"], 2), round(t["comm_sell"], 2),
            round(t["slip_buy"], 2), round(t["slip_sell"], 2), round(t["net"], 2),
        ])
    if open_position is not None:
        p = open_position
        est_net = None  # нереализованный результат не включаем в чистую прибыль
        rows.append([
            profile_name, len(trades) + 1,
            _fmt_ts(p["signal_time"]), _fmt_ts(p["entry_time"]),
            round(p["entry_exec"], 4), int(p["qty"]),
            round(p["initial_stop"], 4),
            _fmt_ts(p["be_time"]), _fmt_ts(p["trail_time"]),
            round(p["max_price"], 4), _fmt_ts(p["max_time"]),
            round(p["stop"], 4),
            "", "", "open_position", "конец данных — позиция оставлена открытой",
            "", round(p["comm_buy"], 2), "", round(p["slip_buy"], 2), "", "",
        ])
    return rows


def reject_rows(rejections):
    return [[_fmt_ts(r["signal_time"]), r["reason"], r["st_slow_line"], r["ref_price"], r["comment"]]
            for r in rejections]


def summarize(cfg, trades, rejections, open_position, runtime_s, data_info):
    closed = trades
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
    elif gross_profit > 0:
        pf = None  # бесконечный PF
    else:
        pf = None
    # просадка по кривой реализованного капитала
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for x in nets:
        cum += x
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)
    dd_pct_capital = max_dd / cfg["capital"] * 100.0
    dd_pct_peak = (max_dd / peak * 100.0) if peak > 0 else 0.0
    open_info = None
    if open_position is not None:
        p = open_position
        last_close = float(data_info["last_close"])
        unrealized = (last_close - p["entry_exec"]) * p["qty"]
        open_info = {
            "entry_time": _fmt_ts(p["entry_time"]),
            "entry_price": round(p["entry_exec"], 4),
            "qty": int(p["qty"]),
            "current_stop": round(p["stop"], 4),
            "stop_source": p["stop_source"],
            "max_price": round(p["max_price"], 4),
            "last_close": last_close,
            "unrealized_pnl_gross_est": round(unrealized, 2),
            "note": "позиция оставлена открытой (решение пользователя); в чистую прибыль не входит",
        }
    summary = {
        "profile": cfg["profile_name"],
        "strategy": cfg["strategy"],
        "ticker": cfg["ticker"],
        "timeframe": cfg["timeframe"],
        "window": [cfg.get("window_start"), cfg.get("window_end")],
        "capital": cfg["capital"],
        "fee_side_pct": cfg["fee_side"] * 100,
        "slippage_side_pct": cfg["slippage_side"] * 100,
        "params": {
            "st_slow_atr_length": cfg["st_slow_atr_length"], "st_slow_factor": cfg["st_slow_factor"],
            "st_fast_atr_length": cfg["st_fast_atr_length"], "st_fast_factor": cfg["st_fast_factor"],
            "macd_fast": cfg["macd_fast"], "macd_slow": cfg["macd_slow"], "macd_signal": cfg["macd_signal"],
            "be_activation_pct": cfg["be_activation_pct"] * 100, "be_stop_level_pct": cfg["be_stop_level_pct"] * 100,
            "trail_activation_pct": cfg["trail_activation_pct"] * 100, "trail_step_pct": cfg["trail_step_pct"] * 100,
            "trail_offset_pct": cfg["trail_offset_pct"] * 100,
        },
        "data": data_info,
        "count_trades": len(closed),
        "net_profit_rub": round(net_profit, 2),
        "net_return_pct": round(net_profit / cfg["capital"] * 100.0, 4),
        "gross_profit_rub": round(gross_profit, 2),
        "gross_loss_rub": round(gross_loss, 2),
        "commissions_rub": round(commissions, 2),
        "slippage_rub": round(slippage_total, 2),
        "profit_factor": (round(pf, 4) if pf is not None else None),
        "max_drawdown_rub": round(max_dd, 2),
        "max_drawdown_pct_of_capital": round(dd_pct_capital, 4),
        "max_drawdown_pct_of_peak": round(dd_pct_peak, 4),
        "win_rate_pct": round(len(wins) / len(closed) * 100.0, 2) if closed else None,
        "avg_win_rub": round(sum(wins) / len(wins), 2) if wins else None,
        "avg_loss_rub": round(sum(losses) / len(losses), 2) if losses else None,
        "avg_trade_rub": round(net_profit / len(closed), 2) if closed else None,
        "exits_initial_stop": sum(1 for t in closed if t["exit_reason"] == "initial_stop"),
        "exits_breakeven": sum(1 for t in closed if t["exit_reason"] == "breakeven"),
        "exits_trailing": sum(1 for t in closed if t["exit_reason"] == "trailing"),
        "open_position_at_end": open_info,
        "signals_skipped_by_reason": _count_reasons(rejections),
        "runtime_seconds": round(runtime_s, 3),
    }
    return summary


def _count_reasons(rejections):
    cnt = {}
    for r in rejections:
        cnt[r["reason"]] = cnt.get(r["reason"], 0) + 1
    return cnt


def comparison_row_set(sum_a, sum_b):
    """Сравнительная таблица строго по ТЗ §11."""
    def f(x):
        if x is None:
            return ""
        if isinstance(x, float):
            return round(x, 4)
        return x
    rows = [
        ["Метрика", "Вариант А", "Вариант Б"],
        ["Количество сделок", f(sum_a["count_trades"]), f(sum_b["count_trades"])],
        ["Чистая прибыль, ₽", f(sum_a["net_profit_rub"]), f(sum_b["net_profit_rub"])],
        ["Доходность, %", f(sum_a["net_return_pct"]), f(sum_b["net_return_pct"])],
        ["Profit Factor", f(sum_a["profit_factor"]), f(sum_b["profit_factor"])],
        ["Максимальная просадка, ₽", f(sum_a["max_drawdown_rub"]), f(sum_b["max_drawdown_rub"])],
        ["Win Rate, %", f(sum_a["win_rate_pct"]), f(sum_b["win_rate_pct"])],
        ["Комиссии, ₽", f(sum_a["commissions_rub"]), f(sum_b["commissions_rub"])],
        ["Выходы по безубытку", f(sum_a["exits_breakeven"]), f(sum_b["exits_breakeven"])],
        ["Выходы по трейлингу", f(sum_a["exits_trailing"]), f(sum_b["exits_trailing"])],
        ["Время расчёта, сек", f(sum_a["runtime_seconds"]), f(sum_b["runtime_seconds"])],
    ]
    return rows


def write_summary_files(report_dir, profile_name, summary, trade_rows_list, reject_rows_list):
    out = {}
    pdir = os.path.join(report_dir, profile_name)
    os.makedirs(pdir, exist_ok=True)
    # JSON-сводка
    sj = os.path.join(pdir, "summary.json")
    with open(sj, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    out["summary_json"] = sj
    # журнал сделок CSV
    import csv
    tj = os.path.join(pdir, "trades.csv")
    with open(tj, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(TRADE_COLUMNS)
        w.writerows(trade_rows_list)
    out["trades_csv"] = tj
    # отклонённые сигналы
    rj = os.path.join(pdir, "rejections.csv")
    with open(rj, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(REJECT_COLUMNS)
        w.writerows(reject_rows_list)
    out["rejections_csv"] = rj
    # человекочитаемая сводка CSV (метрика;значение)
    sc = os.path.join(pdir, "summary.csv")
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
    out["summary_csv"] = sc
    return out
