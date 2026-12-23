# historical_backtest/report.py
# ФАЗА 5 ТЗ: финансовый отчёт, понятный человеку без знания внутренней
# архитектуры Python-модулей (backtest_summary.json / .md,
# equity_curve.csv).
#
# ОБЯЗАТЕЛЬНЫЕ ПОКАЗАТЕЛИ (ТЗ §7.1) и финансовая арифметика (§7.2):
#   * Gross PnL — по ценам исполнения (проскальзывание внутри цен);
#   * slippage impact — отдельно (величина отклонения exec/ref × qty);
#   * commissions — отдельно (по фактическому обороту каждой стороны);
#   * Net PnL = Gross PnL − commissions (без двойного учёта);
#   * Realized Net PnL / Unrealized PnL / Total Equity — раздельно;
#   * Max Drawdown — по кривой капитала (peak-to-trough);
#   * показатель, который невозможно рассчитать из имеющихся данных,
#     возвращается ЯВНЫМ статусом NOT_AVAILABLE с причиной —
#     отсутствие данных НИКОГДА не подменяется нулём.
#
# БЕЗОПАСНОСТЬ: только stdlib; детерминировано; запись только в
# каталог отчётов.

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Mapping, Optional

from historical_backtest.cost_model import money
from historical_backtest.trade_journal import TradeRecord

NOT_AVAILABLE = "NOT_AVAILABLE"

_SUMMARY_SCHEMA = "historical_backtest_summary_v1"


def _metric(value: Optional[Decimal], *, format_money: bool = True):
    """Число для отчёта; None -> NOT_AVAILABLE (без подмены нулём)."""
    if value is None:
        return {"status": NOT_AVAILABLE,
                "reason": "нет данных для расчёта показателя"}
    if format_money:
        return {"status": "MEASURED", "value": str(money(value))}
    return {"status": "MEASURED", "value": str(value)}


def _plain(value: Optional[Decimal]) -> Optional[Decimal]:
    return value


def compute_summary(*, trades: "list[TradeRecord]", portfolio,
                    config, run_identity: Mapping,
                    dataset_meta: Mapping, processed_events: int,
                    skipped_events: int, delivery_report: Mapping,
                    unexecuted_orders, unapplied_exits) -> Mapping:
    """Полный сводный отчёт прогона (все показатели ТЗ §7.1/§7.2)."""
    closed = len(trades)
    wins = [t for t in trades if t.net_pnl > 0]
    losses = [t for t in trades if t.net_pnl < 0]
    breakeven_count = closed - len(wins) - len(losses)

    # Gross buckets use gross sign; net buckets use net sign.
    gross_profit = sum((t.gross_pnl for t in trades if t.gross_pnl > 0),
                       Decimal("0"))
    gross_loss = sum((t.gross_pnl for t in trades if t.gross_pnl < 0),
                     Decimal("0"))
    net_profit = sum((t.net_pnl for t in trades), Decimal("0"))
    total_commissions = sum(
        (t.entry_commission + t.exit_commission for t in trades),
        Decimal("0"))
    total_slippage = sum(
        (t.entry_slippage + t.exit_slippage for t in trades),
        Decimal("0"))
    turnover = sum(
        (Decimal(str(t.entry_execution_price)) * Decimal(str(t.quantity))
         + Decimal(str(t.exit_execution_price)) * Decimal(str(t.quantity))
         for t in trades), Decimal("0"))

    initial_capital = Decimal(str(config.initial_capital))
    # Net Profit % — относительно начального капитала
    net_profit_pct = (net_profit / initial_capital * Decimal(100)
                      if initial_capital != 0 else None)

    win_rate = (Decimal(len(wins)) / Decimal(closed) * Decimal(100)
                if closed else None)
    net_wins = sum((t.net_pnl for t in wins), Decimal("0"))
    net_losses = sum((t.net_pnl for t in losses), Decimal("0"))
    if wins and losses and net_losses != 0:
        profit_factor_value = net_wins / abs(net_losses)
    else:
        profit_factor_value = None
    average_win = (sum((t.net_pnl for t in wins), Decimal("0"))
                   / Decimal(len(wins)) if wins else None)
    average_loss = (sum((t.net_pnl for t in losses), Decimal("0"))
                    / Decimal(len(losses)) if losses else None)
    expectancy = (net_profit / Decimal(closed) if closed else None)

    curve = portfolio.equity_curve
    max_drawdown, max_drawdown_pct = _max_drawdown(
        curve, initial_capital)

    avg_duration_bars = (sum(t.holding_bars for t in trades) / closed
                         if closed else None)
    max_duration_bars = (max(t.holding_bars for t in trades)
                         if closed else None)
    avg_duration = (f"PT{int(avg_duration_bars) * 5}M"
                    if avg_duration_bars is not None else None)
    max_duration = (f"PT{int(max_duration_bars) * 5}M"
                    if max_duration_bars is not None else None)
    max_win_streak, max_loss_streak = _streaks(trades)

    unrealized = portfolio.unrealized_total()
    equity = portfolio.equity()
    open_positions = portfolio.open_positions_count

    # Идентификация стратегии/профиля (Stage G): отпечатки из активации
    # выбора H.2; параметры — эффективные параметры прогона выбранной
    # стратегии (для sma_cross — {sma_fast, sma_slow}, исторический вид).
    strategy_identity = dict(run_identity.get("strategy") or {})
    effective_parameters = dict(config.strategy_parameters) or \
        {"sma_fast": config.sma_fast, "sma_slow": config.sma_slow}

    summary = {
        "schema_version": _SUMMARY_SCHEMA,
        "run_id": config.run_id,
        "execution_run_id": run_identity["execution_run_id"],
        "config_sha256": config.config_sha256,
        "strategy": {
            "strategy_id": config.strategy_id,
            "strategy_version": config.strategy_version,
            "profile_id": config.profile_id,
            "profile_version": strategy_identity.get("profile_version"),
            "selection_mode": strategy_identity.get("selection_mode"),
            "parameters": effective_parameters,
            "definition_sha256":
                strategy_identity.get("definition_sha256"),
            "profile_hash": strategy_identity.get("profile_hash"),
            "profile_config_hash":
                strategy_identity.get("profile_config_hash"),
            "profile_content_sha256":
                strategy_identity.get("selection_profile_content_sha256"),
            "selection_id": strategy_identity.get("selection_id"),
        },
        "dataset": {
            "dataset_id": dataset_meta["dataset_id"],
            "dataset_sha256": dataset_meta["dataset_sha256"],
            "declared_interval": dataset_meta.get("declared_interval"),
            "first_event_time": dataset_meta.get("first_event_time"),
            "last_event_time": dataset_meta.get("last_event_time"),
            "instruments": [
                {"instrument_id": item.instrument_id,
                 "figi": item.figi, "ticker": item.ticker,
                 "direction": item.direction,
                 "quantity": item.quantity,
                 "lot_size": item.lot_size}
                for item in config.instruments],
        },
        "execution": {
            "processed_events": processed_events,
            "skipped_events_range_filter": skipped_events,
            "delivery_status": delivery_report.get("status"),
            "ordering_rule": delivery_report.get("ordering_rule"),
            "unexecuted_orders": list(unexecuted_orders),
            "unapplied_exits": list(unapplied_exits),
        },
        "trades": {
            "closed_trades": _metric(Decimal(closed)),
            "winning_trades": _metric(Decimal(len(wins))),
            "losing_trades": _metric(Decimal(len(losses))),
            "breakeven_trades": _metric(Decimal(max(0, breakeven_count))),
            "win_rate_pct": _metric(win_rate, format_money=False),
            "max_consecutive_wins": _metric(Decimal(max_win_streak),
                                            format_money=False),
            "max_consecutive_losses": _metric(Decimal(max_loss_streak),
                                              format_money=False),
            "average_holding_bars": _metric(
                Decimal(avg_duration_bars) if avg_duration_bars is not None
                else None, format_money=False),
            "max_holding_bars": _metric(
                Decimal(max_duration_bars) if max_duration_bars is not None
                else None, format_money=False),
            "average_holding_duration": (
                {"status": "MEASURED", "value": avg_duration}
                if avg_duration else
                {"status": NOT_AVAILABLE,
                 "reason": "нет завершённых сделок"}),
            "max_holding_duration": (
                {"status": "MEASURED", "value": max_duration}
                if max_duration else
                {"status": NOT_AVAILABLE,
                 "reason": "нет завершённых сделок"}),
        },
        "financial": {
            "gross_profit": _metric(gross_profit if closed else None),
            "gross_loss": _metric(gross_loss if any(t.gross_pnl < 0 for t in trades) else None),
            "net_winning_pnl": _metric(net_wins if closed else None),
            "net_losing_pnl": _metric(net_losses if closed else None),
            "net_profit": _metric(net_profit if closed else None),
            "net_profit_pct": _metric(net_profit_pct
                                      if closed else None,
                                      format_money=False),
            "profit_factor": (
                {"status": "MEASURED",
                 "value": str(profit_factor_value)}
                if profit_factor_value is not None else
                {"status": NOT_AVAILABLE,
                 "reason": "Profit Factor не определён: нет одновременно "
                           "прибыльных и убыточных сделок"}),
            "average_win": _metric(average_win),
            "average_loss": _metric(average_loss),
            "expectancy": _metric(expectancy),
            "total_commissions": _metric(total_commissions),
            "total_slippage_impact": _metric(total_slippage),
            "total_turnover": _metric(turnover if closed else None),
            "max_drawdown": _metric(max_drawdown),
            "max_drawdown_pct": _metric(max_drawdown_pct,
                                        format_money=False),
            "realized_net_pnl": _metric(portfolio.realized_net),
            "unrealized_pnl": _metric(unrealized),
            "total_equity": _metric(equity),
            "initial_capital": _metric(initial_capital),
            "open_positions_at_end": {
                "status": "MEASURED",
                "value": open_positions,
                "positions": dict(
                    portfolio.summary()["open_positions"]),
            },
        },
        "accounting_model": {
            "gross_pnl": "по ценам исполнения; проскальзывание внутри цен",
            "commissions": "по фактическому обороту каждой стороны "
                           "(0.05%/0.05% по умолчанию ТЗ §9)",
            "slippage": "влияние на цену исполнения в неблагоприятную "
                        "сторону (0.02% на сторону по умолчанию); "
                        "учитывается в ценах, величина показана отдельно",
            "net_pnl": "gross − комиссии; комиссия вычитается один раз",
            "unrealized": "только открытые позиции по close последней "
                          "свечи; фиктивные закрытия не создаются",
        },
    }
    return summary


def _max_drawdown(curve, initial_capital: Decimal) \
        -> "tuple[Optional[Decimal], Optional[Decimal]]":
    """Peak-to-trough drawdown including initial capital."""
    if not curve:
        return None, None
    peak = initial_capital
    max_dd = Decimal("0")
    max_dd_pct = Decimal("0")
    for point in curve:
        equity = point.equity
        if equity > peak:
            peak = equity
            continue
        drawdown = peak - equity
        if drawdown > max_dd:
            max_dd = drawdown
        if peak > 0:
            pct = drawdown / peak * Decimal(100)
            if pct > max_dd_pct:
                max_dd_pct = pct
    return max_dd, max_dd_pct

def _streaks(trades: "list[TradeRecord]") -> "tuple[int, int]":
    max_win = 0
    max_loss = 0
    win_run = 0
    loss_run = 0
    for trade in trades:
        if trade.net_pnl > 0:
            win_run += 1
            loss_run = 0
        elif trade.net_pnl < 0:
            loss_run += 1
            win_run = 0
        else:
            win_run = 0
            loss_run = 0
        max_win = max(max_win, win_run)
        max_loss = max(max_loss, loss_run)
    return max_win, max_loss


def write_equity_curve(path: Path, curve) -> Path:
    """equity_curve.csv: капитал/реализованный/нереализованный/
    экспозиция на каждом обработанном событии."""
    import csv

    fields = ("event_time", "instrument_id", "event_kind", "equity",
              "realized_net", "unrealized", "gross_exposure",
              "open_positions")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(fields)
        for point in curve:
            writer.writerow([
                point.event_time, point.instrument_id, point.event_kind,
                str(money(point.equity)), str(money(point.realized_net)),
                str(money(point.unrealized)),
                str(money(point.gross_exposure)),
                point.open_positions,
            ])
    return path


def write_summary_json(path: Path, summary: Mapping) -> Path:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_jsonable(summary), handle, ensure_ascii=False,
                  indent=2, sort_keys=True)
        handle.write("\n")
    return path


def write_summary_markdown(path: Path, summary: Mapping,
                           trades: "list[TradeRecord]") -> Path:
    lines: "list[str]" = []
    lines.append("# Backtest Summary — "
                 f"{summary['strategy']['strategy_id']} "
                 f"(run_id: {summary['run_id']})")
    lines.append("")
    strategy = summary["strategy"]
    lines.append(f"* strategy: `{strategy['strategy_id']}` "
                 f"(версия {strategy['strategy_version']}, профиль "
                 f"`{strategy['profile_id']}` v"
                 f"{strategy.get('profile_version')}, режим выбора "
                 f"{strategy.get('selection_mode')})")
    lines.append(f"* profile_hash: `{strategy.get('profile_hash')}`")
    lines.append(f"* definition_sha256: "
                 f"`{strategy.get('definition_sha256')}`")
    lines.append(f"* config_sha256: `{summary['config_sha256']}`")
    lines.append(f"* dataset_sha256: "
                 f"`{summary['dataset']['dataset_sha256']}`")
    lines.append(f"* период набора: "
                 f"{summary['dataset']['first_event_time']} .. "
                 f"{summary['dataset']['last_event_time']}")
    lines.append(f"* обработано событий: "
                 f"{summary['execution']['processed_events']}"
                 f" (пропущено фильтром дат: "
                 f"{summary['execution']['skipped_events_range_filter']})")
    lines.append("")
    lines.append("## Результат торговли")
    lines.append("")
    trades_section = summary["trades"]
    fin = summary["financial"]
    for title, section, key in (
            ("Всего сделок (закрыто)", trades_section, "closed_trades"),
            ("Прибыльных", trades_section, "winning_trades"),
            ("Убыточных", trades_section, "losing_trades"),
            ("Win Rate, %", trades_section, "win_rate_pct"),
            ("Net Profit", fin, "net_profit"),
            ("Net Profit %", fin, "net_profit_pct"),
            ("Gross Profit", fin, "gross_profit"),
            ("Gross Loss", fin, "gross_loss"),
            ("Profit Factor", fin, "profit_factor"),
            ("Average Win", fin, "average_win"),
            ("Average Loss", fin, "average_loss"),
            ("Expectancy", fin, "expectancy"),
            ("Max Drawdown", fin, "max_drawdown"),
            ("Max Drawdown %", fin, "max_drawdown_pct"),
    ):
        lines.append(f"- {title}: {_fmt_metric(section.get(key))}")
    lines.append("")
    lines.append("## Расходы и оборот")
    lines.append("")
    for title, key in (
            ("Общая комиссия", "total_commissions"),
            ("Проскальзывание (суммарно)", "total_slippage_impact"),
            ("Итоговый оборот", "total_turnover"),
            ("Realized Net PnL", "realized_net_pnl"),
            ("Unrealized PnL", "unrealized_pnl"),
            ("Total Equity", "total_equity"),
            ("Начальный капитал", "initial_capital"),
    ):
        lines.append(f"- {title}: {_fmt_metric(fin.get(key))}")
    lines.append("")
    lines.append(f"- Открытых позиций на конец периода: "
                 f"{fin['open_positions_at_end']['value']}")
    lines.append("")
    lines.append("## Модель учёта")
    lines.append("")
    for key, text in summary["accounting_model"].items():
        lines.append(f"- **{key}**: {text}")
    lines.append("")
    if trades:
        lines.append("## Примеры сделок (первые 10)")
        lines.append("")
        lines.append("| trade_id | instrument | direction | entry (ref→exec) "
                     "| exit (ref→exec) | reason | net PnL |")
        lines.append("|---|---|---|---|---|---|---|")
        for trade in trades[:10]:
            lines.append(
                f"| {trade.trade_id} | {trade.instrument_id} | "
                f"{trade.direction} | "
                f"{trade.entry_reference_price}→{trade.entry_execution_price} "
                f"| {trade.exit_reference_price}→"
                f"{trade.exit_execution_price} | {trade.exit_reason} | "
                f"{money(trade.net_pnl)} |")
        lines.append("")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return path


def _fmt_metric(metric) -> str:
    if not isinstance(metric, Mapping):
        return str(metric)
    if metric.get("status") == NOT_AVAILABLE:
        return f"{NOT_AVAILABLE} ({metric.get('reason', '')})"
    return str(metric.get("value"))


def _jsonable(value):
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


__all__ = [
    "NOT_AVAILABLE",
    "compute_summary",
    "write_equity_curve",
    "write_summary_json",
    "write_summary_markdown",
]
