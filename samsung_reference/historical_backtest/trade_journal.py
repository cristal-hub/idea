# historical_backtest/trade_journal.py
# ФАЗА 4 ТЗ: полноценный журнал сделок. Одна завершённая сделка
# содержит ВСЕ обязательные поля ТЗ §6 (trade_id ... result_status) и
# позволяет восстановить, почему сделка состоялась (причины входа/
# выхода, reference/execution цены, расходы, protective-состояние).
#
# ПРОВОДИМОСТЬ: каждая сделка собирается ИСКЛЮЧИТЕЛЬНО из записей
# журнала прогона (ENTRY_FILLED/EXIT_FILLED + провайдер-записи + журнал
# ордеров ExecutionEngine), поэтому «каждую сделку можно проверить и
# восстановить её происхождение» (ТЗ §6).
#
# ФОРМАТЫ: trades.csv + trades.jsonl (ТЗ §6; CSV-строки — RFC 4180
# через stdlib csv); execution_events.jsonl — полный журнал событий
# исполнения. Provenance прогона (dataset id/SHA-256, hash конфигурации,
# run_id, версия бэктестера, параметры прогона из моделируемых данных)
# пишется в backtest_run_meta.json (ТЗ §6 «обязательно сохранять»).
#
# БЕЗОПАСНОСТЬ: только stdlib; запись ТОЛЬКО в каталог отчётов,
# заданный CLI; исходные данные не изменяются.

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Optional

from historical_backtest.cost_model import money

TRADE_CSV_FIELDS: tuple = (
    "trade_id", "strategy_id", "strategy_version", "profile_id",
    "instrument_id", "ticker", "figi", "direction", "quantity",
    "entry_signal_time", "entry_execution_time", "entry_reference_price",
    "entry_execution_price",
    "exit_signal_time", "exit_execution_time", "exit_reference_price",
    "exit_execution_price",
    "stop_loss_initial", "stop_loss_final", "trailing_stop_state",
    "breakeven_activated", "exit_reason", "exit_class",
    "gross_pnl", "entry_commission", "exit_commission",
    "entry_slippage", "exit_slippage", "total_costs",
    "net_pnl", "net_pnl_pct",
    "holding_bars", "holding_duration", "result_status", "position_id",
)

BACKTESTER_VERSION = "historical_backtest_v1.0.0"


@dataclass(frozen=True)
class TradeRecord:
    """Завершённая сделка (все обязательные поля ТЗ §6)."""

    trade_id: str
    strategy_id: str
    strategy_version: str
    profile_id: str
    instrument_id: str
    ticker: str
    figi: str
    direction: str
    quantity: float
    entry_signal_time: str
    entry_execution_time: str
    entry_reference_price: float
    entry_execution_price: float
    exit_signal_time: str
    exit_execution_time: str
    exit_reference_price: float
    exit_execution_price: float
    stop_loss_initial: Optional[float]
    stop_loss_final: Optional[float]
    trailing_stop_state: Mapping
    breakeven_activated: Optional[bool]
    exit_reason: str
    exit_class: str
    gross_pnl: Decimal
    entry_commission: Decimal
    exit_commission: Decimal
    entry_slippage: Decimal
    exit_slippage: Decimal
    total_costs: Decimal
    net_pnl: Decimal
    net_pnl_pct: Decimal
    holding_bars: int
    holding_duration: str
    result_status: str
    position_id: Optional[str] = None

    def as_dict(self) -> Mapping:
        return {
            "trade_id": self.trade_id,
            "strategy_id": self.strategy_id,
            "strategy_version": self.strategy_version,
            "profile_id": self.profile_id,
            "instrument_id": self.instrument_id,
            "ticker": self.ticker,
            "figi": self.figi,
            "direction": self.direction,
            "quantity": self.quantity,
            "entry_signal_time": self.entry_signal_time,
            "entry_execution_time": self.entry_execution_time,
            "entry_reference_price": self.entry_reference_price,
            "entry_execution_price": self.entry_execution_price,
            "exit_signal_time": self.exit_signal_time,
            "exit_execution_time": self.exit_execution_time,
            "exit_reference_price": self.exit_reference_price,
            "exit_execution_price": self.exit_execution_price,
            "stop_loss_initial": self.stop_loss_initial,
            "stop_loss_final": self.stop_loss_final,
            "trailing_stop_state": dict(self.trailing_stop_state),
            "breakeven_activated": self.breakeven_activated,
            "exit_reason": self.exit_reason,
            "exit_class": self.exit_class,
            "gross_pnl": str(self.gross_pnl),
            "entry_commission": str(self.entry_commission),
            "exit_commission": str(self.exit_commission),
            "entry_slippage": str(self.entry_slippage),
            "exit_slippage": str(self.exit_slippage),
            "total_costs": str(self.total_costs),
            "net_pnl": str(self.net_pnl),
            "net_pnl_pct": str(self.net_pnl_pct),
            "holding_bars": self.holding_bars,
            "holding_duration": self.holding_duration,
            "result_status": self.result_status,
            "position_id": self.position_id,
        }

    def csv_row(self) -> dict:
        row = dict(self.as_dict())
        trailing = row["trailing_stop_state"]
        row["trailing_stop_state"] = json.dumps(
            trailing, sort_keys=True, separators=(",", ":"))
        return row


def assemble_trades(runner_events, *, config, dataset_meta,
                    signal_times_by_decision) -> "list[TradeRecord]":
    """Сборка завершённых сделок из журнала прогона.

    Пары ENTRY_FILLED -> EXIT_FILLED по инструменту в хронологическом
    порядке; вход всегда закрыт выходом (одна позиция на инструмент).
    """
    trades: "list[TradeRecord]" = []
    open_entry: "dict[str, Mapping]" = {}
    counter = 0
    for event in runner_events:
        kind = event.get("kind")
        instrument_id = event.get("instrument_id")
        if kind == "ENTRY_FILLED":
            if instrument_id in open_entry:
                raise RuntimeError(
                    f"trade journal: повторный ENTRY_FILLED без закрытия "
                    f"для {instrument_id!r} (одно вхождение на "
                    "инструмент)")
            open_entry[instrument_id] = event
            continue
        if kind == "EXIT_FILLED":
            entry = open_entry.pop(instrument_id, None)
            if entry is None:
                raise RuntimeError(
                    f"trade journal: EXIT_FILLED без ENTRY_FILLED для "
                    f"{instrument_id!r}")
            counter += 1
            trades.append(_build_trade(
                trade_id=f"TRD-{counter:06d}",
                entry=entry, exit_event=event, config=config,
                dataset_meta=dataset_meta,
                signal_times_by_decision=signal_times_by_decision))
    return trades


def _signal_time_for_entry(entry_event: Mapping,
                           signal_times_by_decision: Mapping) -> str:
    decision_sha256 = entry_event.get("decision_sha256")
    return signal_times_by_decision.get(decision_sha256) or \
        entry_event.get("fill_event_time")


def _build_trade(*, trade_id: str, entry: Mapping, exit_event: Mapping,
                 config, dataset_meta,
                 signal_times_by_decision: Mapping) -> TradeRecord:
    gross = Decimal(exit_event["gross_pnl"])
    entry_commission = Decimal(entry["commission"])
    exit_commission = Decimal(exit_event["commission"])
    entry_slippage = Decimal(entry["slippage_impact"])
    exit_slippage = Decimal(exit_event["slippage_impact"])
    # Slippage is already embedded in execution prices and gross PnL.
    # Only commissions reconcile gross PnL to net PnL.
    total_costs = entry_commission + exit_commission
    net = Decimal(exit_event["net_pnl"])
    entry_notional = Decimal(str(entry["execution_price"])) * \
        Decimal(str(entry["quantity"]))
    net_pct = (net / entry_notional * Decimal(100)
               if entry_notional != 0 else Decimal(0))
    holding_bars = int(exit_event["exit_sequence_number"]) - \
        int(entry["fill_sequence_number"])
    if holding_bars < 0:
        holding_bars = 0
    duration_minutes = holding_bars * 5
    net_value = net
    if net_value > 0:
        status = "WIN"
    elif net_value < 0:
        status = "LOSS"
    else:
        status = "BREAKEVEN"
    trailing = exit_event.get("trailing_stop_state") or {}
    trailing = trailing if isinstance(trailing, Mapping) else {}
    return TradeRecord(
        trade_id=trade_id,
        strategy_id=config.strategy_id,
        strategy_version=config.strategy_version,
        profile_id=config.profile_id,
        instrument_id=exit_event["instrument_id"],
        ticker=dataset_meta["ticker_by_instrument"].get(
            exit_event["instrument_id"], ""),
        figi=dataset_meta["figi_by_instrument"].get(
            exit_event["instrument_id"], ""),
        direction=exit_event["direction"],
        quantity=float(exit_event["quantity"]),
        entry_signal_time=_signal_time_for_entry(
            entry, signal_times_by_decision),
        entry_execution_time=entry["fill_event_time"],
        entry_reference_price=float(entry["reference_price"]),
        entry_execution_price=float(entry["execution_price"]),
        exit_signal_time=exit_event.get("exit_signal_time")
        or exit_event["exit_event_time"],
        exit_execution_time=exit_event["exit_event_time"],
        exit_reference_price=float(exit_event["reference_price"]),
        exit_execution_price=float(exit_event["execution_price"]),
        stop_loss_initial=exit_event.get("stop_loss_initial"),
        stop_loss_final=exit_event.get("stop_loss_final"),
        trailing_stop_state=dict(trailing),
        breakeven_activated=exit_event.get("breakeven_activated"),
        exit_reason=exit_event["exit_reason"],
        exit_class=exit_event["exit_class"],
        gross_pnl=gross,
        entry_commission=entry_commission,
        exit_commission=exit_commission,
        entry_slippage=entry_slippage,
        exit_slippage=exit_slippage,
        total_costs=total_costs,
        net_pnl=net,
        net_pnl_pct=net_pct,
        holding_bars=holding_bars,
        holding_duration=f"PT{duration_minutes}M",
        result_status=status,
        position_id=exit_event.get("position_id"),
    )


class TradeJournalWriter:
    """Запись журнала сделок и provenance прогона на диск."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_trades(self, trades: "list[TradeRecord]") -> Path:
        csv_path = self.output_dir / "trades.csv"
        with open(csv_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle,
                                    fieldnames=list(TRADE_CSV_FIELDS),
                                    lineterminator="\n")
            writer.writeheader()
            for trade in trades:
                writer.writerow(trade.csv_row())
        jsonl_path = self.output_dir / "trades.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as handle:
            for trade in trades:
                handle.write(json.dumps(trade.as_dict(), sort_keys=True,
                                        ensure_ascii=False) + "\n")
        return csv_path

    def write_execution_events(self, events) -> Path:
        path = self.output_dir / "execution_events.jsonl"
        with open(path, "w", encoding="utf-8") as handle:
            for event in events:
                handle.write(json.dumps(_jsonable(event), sort_keys=True,
                                        ensure_ascii=False, default=str)
                             + "\n")
        return path

    def write_run_meta(self, *, config, dataset_meta: Mapping,
                       run_identity: Mapping) -> Path:
        strategy = dict(run_identity.get("strategy") or {})
        payload = {
            "backtester_version": BACKTESTER_VERSION,
            "schema_version": "historical_backtest_run_meta_v1",
            "run_id": config.run_id,
            "execution_run_id": run_identity["execution_run_id"],
            "config_sha256": config.config_sha256,
            "strategy_id": config.strategy_id,
            "strategy_version": config.strategy_version,
            "profile_id": config.profile_id,
            # Идентификация выбранной стратегии/профиля (Stage G):
            # отпечатки из активации выбора H.2 (дополнение схемы v1,
            # существующие поля сохранены).
            "strategy": {
                "strategy_id": config.strategy_id,
                "strategy_version": config.strategy_version,
                "profile_id": config.profile_id,
                "profile_version": strategy.get("profile_version"),
                "selection_mode": strategy.get("selection_mode"),
                "selection_id": strategy.get("selection_id"),
                "strategy_parameters": dict(config.strategy_parameters),
                "definition_sha256": strategy.get("definition_sha256"),
                "profile_hash": strategy.get("profile_hash"),
                "profile_config_hash":
                    strategy.get("profile_config_hash"),
                "profile_content_sha256":
                    strategy.get("selection_profile_content_sha256"),
            },
            "dataset_id": dataset_meta["dataset_id"],
            "dataset_sha256": dataset_meta["dataset_sha256"],
            "dataset_first_event_time":
                dataset_meta.get("first_event_time"),
            "dataset_last_event_time":
                dataset_meta.get("last_event_time"),
            "declared_interval": dataset_meta.get("declared_interval"),
            "mode": "READ_ONLY_DATA_RESEARCH_ONLY_VIRTUAL_EXECUTION",
            "no_live_orders": True,
            "no_real_money": True,
            "protected_stages_touched": False,
        }
        path = self.output_dir / "backtest_run_meta.json"
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2,
                      sort_keys=True)
            handle.write("\n")
        return path


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Decimal):
        return str(value)
    return str(value)


def money_str(value: Decimal) -> str:
    return str(money(value))


__all__ = [
    "TradeRecord",
    "TradeJournalWriter",
    "assemble_trades",
    "TRADE_CSV_FIELDS",
    "BACKTESTER_VERSION",
]
