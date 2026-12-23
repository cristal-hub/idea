# -*- coding: utf-8 -*-
"""Последовательный виртуальный бэктест основных режимов H1-C и H2-C
(ТЗ Stage 8 п.7.2). Цель — проверить КАЧЕСТВО ВХОДА, а не оптимизировать
сопровождение.

Условия (зафиксированы заранее):
- одна открытая позиция одновременно; только long;
- вход на следующем открытии 5m после закрытия сигнальной 15m свечи;
- выход через 60 минут (открытие 5m бара на целевом времени) либо по
  закрытию последней 5m свечи торгового дня — что наступит РАНЬШЕ;
- комиссия 0.05% и проскальзывание 0.02% с обеих сторон (мультипликативно);
- без подбора SL, TP, Trailing Stop и Breakeven;
- одинаковая модель исполнения для обеих гипотез;
- фиксированный размер позиции: вся текущая эквити (position_fraction=1.0),
  без плеча; начальный капитал 100000 руб; одинаковый для всех режимов;
- сигналы, поступившие в открытой позиции, ПРОПУСКАЮТСЯ (не ставятся в
  очередь) — перекрывающиеся сделки не суммируются, как если бы каждая
  могла быть исполнена на один и тот же капитал.

Издержки учитываются РОВНО ОДИН РАЗ на каждой стороне:
- покупка: исполнение по base*(1+slip_buy), комиссия от этой суммы;
- продажа: исполнение по exit*(1-slip_sell), комиссия от этой суммы.
Позиции через ночь не переносятся (выход в конце дня).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import sessions


def run_backtest(meta_rows: list, ex: sessions.ExecIndex, cost,
                 cfg: dict, horizon_main: int = 60):
    """Последовательный бэктест для одного режима.

    meta_rows: список dict с ключами mode, unit_id, sig_close_time
    (np.datetime64), split. Порядок не важен — сортируется по времени
    доступности сигнала. Возвращает (trades: DataFrame, summary: dict).
    """
    rows = sorted(meta_rows, key=lambda r: (np.datetime64(r["sig_close_time"]),
                                            r["mode"], r["unit_id"]))
    capital = float(cfg["backtest"]["initial_capital_rub"])
    frac = float(cfg["backtest"]["position_fraction"])
    trades = []
    in_pos_until = None  # время выхода из текущей позиции
    equity = capital
    for r in rows:
        ct = np.datetime64(r["sig_close_time"], "ns")
        # сигнал должен поступить вне открытой позиции
        if in_pos_until is not None and ct < in_pos_until:
            continue
        day_int = int(r.get("sig_day_int", -1))
        # разрешение входа
        j0 = int(np.searchsorted(ex.dt, ct, side="left"))
        if j0 >= ex.n or ex.day[j0] != day_int:
            continue  # нет входа в тот же день (конец сессии)
        base = float(ex.open[j0])
        buy_exec = base * (1.0 + cost.slippage_buy)
        invested = equity * frac
        shares = invested / buy_exec
        commission_buy = shares * buy_exec * cost.commission_buy
        cash_out = shares * buy_exec + commission_buy
        entry_dt = ex.dt[j0]
        # выход: 60 минут либо конец дня — что раньше
        j_exit, complete = ex.horizon_exit(j0, horizon_main)
        if complete:
            exit_px = float(ex.open[j_exit])
            exit_dt = ex.dt[j_exit]
            exit_reason = "60m"
        else:
            j_last = ex.day_exit(j0)
            exit_px = float(ex.close[j_last])
            exit_dt = ex.dt[j_last]
            exit_reason = "day_end"
        sell_exec = exit_px * (1.0 - cost.slippage_sell)
        proceeds = shares * sell_exec
        commission_sell = proceeds * cost.commission_sell
        cash_in = proceeds - commission_sell
        pnl_net = cash_in - cash_out
        pnl_gross = shares * (exit_px - base)
        slippage_rub = shares * base * cost.slippage_buy \
            + shares * exit_px * cost.slippage_sell
        equity += pnl_net
        in_pos_until = exit_dt
        trades.append({
            "mode": r["mode"], "unit_id": r["unit_id"],
            "split": r.get("split", ""),
            "entry_dt": pd.Timestamp(entry_dt),
            "entry_price": base,
            "exit_dt": pd.Timestamp(exit_dt),
            "exit_price": exit_px,
            "exit_reason": exit_reason,
            "shares": float(shares),
            "gross_pnl_rub": float(pnl_gross),
            "net_pnl_rub": float(pnl_net),
            "commission_rub": float(commission_buy + commission_sell),
            "slippage_rub": float(slippage_rub),
            "ret_pct": float(pnl_net / cash_out * 100.0),
            "equity_after": float(equity),
            "exit_complete_60m": bool(complete),
        })
    tr = pd.DataFrame(trades)
    summary = summarize(tr, capital)
    return tr, summary


def summarize(tr: pd.DataFrame, capital: float) -> dict:
    if len(tr) == 0:
        return {"n_trades": 0}
    net = tr["net_pnl_rub"].values
    wins = net[net > 0]
    losses = net[net <= 0]
    gross_w = wins.sum() if len(wins) else 0.0
    gross_l = abs(losses.sum()) if len(losses) else 0.0
    eq = tr["equity_after"].values
    peak = np.maximum.accumulate(np.concatenate([[capital], eq]))
    eq_full = np.concatenate([[capital], eq])
    dd = (eq_full - peak) / peak * 100.0
    # максимальная последовательность убытков
    max_loss_streak = cur = 0
    for v in net:
        if v <= 0:
            cur += 1
            max_loss_streak = max(max_loss_streak, cur)
        else:
            cur = 0
    return {
        "n_trades": int(len(tr)),
        "gross_pnl_rub": float(tr["gross_pnl_rub"].sum()),
        "net_pnl_rub": float(net.sum()),
        "commissions_rub": float(tr["commission_rub"].sum()),
        "slippage_rub": float(tr["slippage_rub"].sum()),
        "profit_factor": (float(gross_w / gross_l) if gross_l > 0
                          else float("inf") if gross_w > 0 else np.nan),
        "max_drawdown_pct": float(dd.min()),
        "avg_trade_net_rub": float(net.mean()),
        "win_share_pct": float((net > 0).mean() * 100.0),
        "max_consecutive_losses": int(max_loss_streak),
        "final_equity_rub": float(eq[-1]),
        "start_capital_rub": float(capital),
        "sum_trade_ret_pct": float(tr["ret_pct"].sum()),
    }


def monthly_table(tr: pd.DataFrame) -> pd.DataFrame:
    """Помесячные результаты по ВРЕМЕНИ ВХОДА."""
    if len(tr) == 0:
        return pd.DataFrame(columns=["month", "n_trades", "net_pnl_rub",
                                     "gross_pnl_rub", "win_share_pct",
                                     "equity_end"])
    df = tr.copy()
    df["month"] = df["entry_dt"].dt.strftime("%Y-%m")
    g = df.groupby("month")
    out = g.agg(
        n_trades=("net_pnl_rub", "size"),
        net_pnl_rub=("net_pnl_rub", "sum"),
        gross_pnl_rub=("gross_pnl_rub", "sum"),
        win_share_pct=("net_pnl_rub", lambda x: (x > 0).mean() * 100.0),
        equity_end=("equity_after", "last"),
    ).reset_index()
    return out
