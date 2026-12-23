# historical_backtest/cli.py
# ЕДИНСТВЕННЫЙ ПОНЯТНЫЙ СПОСОБ ЗАПУСКА (ТЗ §0.1/§8.3):
#   py -3.11 -m historical_backtest run --config configs/backtest/sma_cross.json
#
# ЯВНЫЙ ВЫБОР СТРАТЕГИИ (Stage C — механизм выбора и переключения):
#   py -3.11 -m historical_backtest strategies list
#   py -3.11 -m historical_backtest strategies show STRATEGY_ID
#   py -3.11 -m historical_backtest run --config CONFIG \
#       --strategy-id STRATEGY_ID --profile PATH_TO_PROFILE
#
# Выбор стратегии ВСЕГДА явный: strategy.strategy_id в конфигурации
# прогона; --strategy-id подтверждает его (расхождение — ошибка,
# никакой молчаливой замены); --profile загружает профиль параметров
# (принятая схема H.2 parameter_profile_v1) и согласует его с выбором
# (fail-closed: несовместимый профиль/версия/параметры — запуск
# прекращается, никакого fallback на другую стратегию).
#
# Шаги run: загрузка и валидация конфигурации -> явный выбор стратегии
# (resolve_selection) -> загрузка и проверка качества исторического
# набора (HistoricalDataSource; SHA-256; любые дефекты -> понятная
# ошибка, запуск прекращается) -> детерминированный прогон
# (BacktestRunner) -> журнал сделок -> финансовый отчёт с полной
# идентификацией стратегии/профиля -> запись артефактов.
#
# Никакой оптимизации параметров, никакого перебора стратегий: ОДИН
# прогон одной зафиксированной конфигурации (ТЗ §8.3/§13).
#
# БЕЗОПАСНОСТЬ: только stdlib; только локальные файлы; исходные CSV не
# изменяются (только чтение); никаких сетевых/брокерских вызовов;
# EXECUTION_DISABLED HE-3 не затрагивается (виртуальное исполнение).

from __future__ import annotations

import argparse
import sys
from typing import Mapping
from pathlib import Path
from typing import Optional, Sequence

from historical_engine.data_source import (
    HistoricalDataSource,
    InstrumentFileSpec,
)

from historical_backtest.config import load_raw_config
from historical_backtest.errors import (
    BacktestConfigError,
    BacktestDataError,
    BacktestError,
    BacktestExecutionError,
)
from historical_backtest.report import (
    NOT_AVAILABLE,
    compute_summary,
    write_equity_curve,
    write_summary_json,
    write_summary_markdown,
)
from historical_backtest.runner import BacktestRunner
from historical_backtest.trade_journal import (
    assemble_trades,
    TradeJournalWriter,
)

EXIT_OK = 0
EXIT_CONFIG_ERROR = 2
EXIT_DATA_ERROR = 3
EXIT_EXECUTION_ERROR = 4
EXIT_ERROR = 5


def console_metric(metric) -> str:
    """Показывает измеренное значение либо явный NOT_AVAILABLE с причиной."""
    if isinstance(metric, Mapping) and metric.get("status") == NOT_AVAILABLE:
        return f"{NOT_AVAILABLE} ({metric.get('reason', '')})"
    if isinstance(metric, Mapping):
        return str(metric.get("value"))
    return str(metric)


def load_dataset(config):
    """Загрузка исторического набора принятым HistoricalDataSource:
    проверки качества, хеширование, fail-closed на любом дефекте
    (ТЗ §3.3: не исправлять и не сортировать исходные данные)."""
    source = HistoricalDataSource()
    specs = []
    for item in config.instruments:
        csv_path = config.csv_paths.get(item.ticker)
        specs.append(InstrumentFileSpec(
            figi=item.figi, ticker=item.ticker,
            csv_path=Path(csv_path)))
    try:
        return source.load(specs, declared_interval=config.interval)
    except Exception as error:
        raise BacktestDataError(
            f"исторический набор не прошёл загрузку/проверку: "
            f"{type(error).__name__}: {error}",
            reason_code=getattr(error, "reason_code", "dataset_rejected")
        ) from error


def build_signal_times(runner) -> "dict[str, str]":
    """decision_sha256 -> время сигнального события (для
    entry_signal_time в журнале сделок; из журнала ордеров
    ExecutionEngine, без wall-clock)."""
    times: "dict[str, str]" = {}
    for record in runner.stack.engine.journal.records_of_kind(
            "order_created"):
        order = (record.get("payload") or {}).get("order") or {}
        decision_sha256 = order.get("decision_sha256")
        binding = order.get("created_event_binding") or {}
        signal_event_id = binding.get("event_id")
        if decision_sha256 is None or signal_event_id is None:
            continue
        event = runner._event_by_id.get(signal_event_id)
        if event is not None:
            times[decision_sha256] = event["event_time"]
    return times


def resolve_run_config(config_path: str, *,
                       strategy_id: Optional[str] = None,
                       profile_path: Optional[str] = None):
    """Явный выбор стратегии: raw config (+ --strategy-id/--profile)
    -> SelectionDecision (fail-closed, без fallback).

    Совместимость (документировано): запуск без --strategy-id/--profile
    выбирает стратегию строго по strategy.strategy_id конфигурации —
    поведение прежних версий, неявного выбора нет и здесь."""
    from historical_backtest.profile_loader import load_strategy_profile
    from historical_backtest.selection import resolve_selection

    raw_config = load_raw_config(config_path)
    profile = None
    if profile_path is not None:
        profile = load_strategy_profile(profile_path)
    decision = resolve_selection(raw_config, strategy_id=strategy_id,
                                 profile=profile)
    return decision


def run_backtest(*, config_path: str, out_dir: Optional[str],
                 strategy_id: Optional[str] = None,
                 profile_path: Optional[str] = None) -> int:
    decision = resolve_run_config(
        config_path, strategy_id=strategy_id, profile_path=profile_path)
    config = decision.config
    dataset = load_dataset(config)
    runner = BacktestRunner(config=config, dataset=dataset,
                            profile=decision.profile,
                            selection_mode=decision.selection_mode)
    outcome = runner.run()

    if out_dir:
        output_dir = Path(out_dir)
    else:
        output_dir = Path("reports") / "backtest" / config.run_id
    writer = TradeJournalWriter(output_dir)

    ticker_by_instrument = {item.instrument_id: item.ticker
                            for item in config.instruments}
    figi_by_instrument = {item.instrument_id: item.figi
                          for item in config.instruments}
    dataset_meta = {
        "dataset_id": dataset.manifest.dataset_sha256,
        "dataset_sha256": dataset.manifest.dataset_sha256,
        "declared_interval": dataset.manifest.declared_interval,
        "first_event_time": dataset.manifest.first_event_time,
        "last_event_time": dataset.manifest.last_event_time,
        "ticker_by_instrument": ticker_by_instrument,
        "figi_by_instrument": figi_by_instrument,
    }
    strategy_identity = runner.stack.strategy_identity()
    run_identity = {"execution_run_id": runner.stack.execution_run_id,
                    "strategy": strategy_identity}
    trades = assemble_trades(
        runner.journal_events, config=config, dataset_meta=dataset_meta,
        signal_times_by_decision=build_signal_times(runner))
    writer.write_trades(trades)
    writer.write_execution_events(runner.journal_events)
    writer.write_run_meta(
        config=config, dataset_meta=dataset_meta,
        run_identity=run_identity)

    equity_path = write_equity_curve(
        output_dir / "equity_curve.csv",
        runner.stack.portfolio.equity_curve)
    summary = compute_summary(
        trades=trades, portfolio=runner.stack.portfolio,
        config=config,
        run_identity=run_identity,
        dataset_meta=dataset_meta,
        processed_events=outcome.processed_events,
        skipped_events=outcome.skipped_events,
        delivery_report={
            "status": outcome.delivery_report.status,
            "ordering_rule": outcome.delivery_report.ordering_rule,
        },
        unexecuted_orders=outcome.unexecuted_orders,
        unapplied_exits=outcome.unapplied_exits)
    json_path = write_summary_json(output_dir / "backtest_summary.json",
                                   summary)
    md_path = write_summary_markdown(output_dir / "backtest_summary.md",
                                     summary, trades)

    financial = summary["financial"]
    strategy = summary["strategy"]
    print("=== BACKTEST RUN COMPLETE ===")
    print(f"run_id            : {config.run_id}")
    print(f"strategy          : {strategy['strategy_id']} "
          f"(profile {strategy['profile_id']}, "
          f"selection {strategy['selection_mode']})")
    print(f"execution_run_id  : {runner.stack.execution_run_id}")
    print(f"config_sha256     : {config.config_sha256}")
    print(f"profile_hash      : {strategy['profile_hash']}")
    print(f"dataset_sha256    : {dataset.manifest.dataset_sha256}")
    print(f"processed events  : {outcome.processed_events} "
          f"(skipped by range filter: {outcome.skipped_events})")
    print(f"closed trades     : {len(trades)}")
    print(f"net profit        : {console_metric(financial['net_profit'])}")
    print(f"total equity      : {console_metric(financial['total_equity'])}")
    print(f"open positions    : "
          f"{financial['open_positions_at_end']['value']}")
    print("artifacts:")
    for path in (output_dir / "trades.csv",
                 output_dir / "trades.jsonl",
                 output_dir / "execution_events.jsonl",
                 output_dir / "equity_curve.csv",
                 json_path, md_path,
                 output_dir / "backtest_run_meta.json"):
        print(f"  {path}")
    return EXIT_OK


# --- strategies: список/описание зарегистрированных стратегий -------------

def strategies_list() -> int:
    """strategies list: полный список зарегистрированных стратегий
    (явный выбор начинается с явного списка; никаких скрытых
    стратегий)."""
    from historical_backtest.strategy_catalog import (
        build_production_catalog,
    )
    catalog = build_production_catalog()
    print("=== REGISTERED STRATEGIES ===")
    for descriptor in catalog.descriptors():
        print(f"strategy_id       : {descriptor.strategy_id}")
        print(f"name              : {descriptor.name}")
        print(f"version           : {descriptor.version}")
        print(f"status            : {descriptor.status}")
        print(f"executable        : {str(descriptor.executable).lower()}")
        print(f"run parameters    : "
              f"{', '.join(spec['name'] for spec in descriptor.run_parameters)}")
        print(f"profile params    : "
              f"{', '.join(descriptor.profile_param_names)}")
        print()
    print(f"total: {len(catalog.descriptors())}")
    print("Выбор стратегии — ЯВНЫЙ: strategy.strategy_id в конфигурации "
          "прогона (+ опционально --strategy-id и --profile при запуске "
          "run). Неявный выбор или fallback запрещены.")
    return EXIT_OK


def strategies_show(strategy_id: str) -> int:
    """strategies show STRATEGY_ID: паспорт стратегии (неизвестный
    идентификатор — fail-closed, exit code 2, без fallback)."""
    from historical_backtest.strategy_catalog import (
        build_production_catalog,
    )
    catalog = build_production_catalog()
    descriptor = catalog.get(strategy_id).descriptor()
    print("=== STRATEGY ===")
    print(f"strategy_id       : {descriptor.strategy_id}")
    print(f"name              : {descriptor.name}")
    print(f"version           : {descriptor.version}")
    print(f"family            : {descriptor.family}")
    print(f"status            : {descriptor.status}")
    print(f"status note       : {descriptor.status_note}")
    print(f"description       : {descriptor.description}")
    print(f"executable        : {str(descriptor.executable).lower()}")
    print("run parameters:")
    for spec in descriptor.run_parameters:
        print(f"  - {spec['name']} ({spec['param_type']}, "
              f"minimum={spec.get('minimum')}, "
              f"required={str(spec.get('required', True)).lower()}): "
              f"{spec.get('description', '')}")
    print("profile parameters (parameter_profile_v1, union-имена):")
    for name in descriptor.profile_param_names:
        print(f"  - {name}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m historical_backtest",
        description=(
            "SAMSUNG-V4-CORE historical backtester (READ ONLY DATA / "
            "RESEARCH ONLY / VIRTUAL EXECUTION ONLY / NO LIVE ORDERS / "
            "NO REAL MONEY). Один прогон одной зафиксированной "
            "конфигурации на исторических 5m-данных. Выбор стратегии "
            "всегда явный."))
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser(
        "run", help="выполнить прогон по JSON-конфигурации")
    run_parser.add_argument(
        "--config", required=True,
        help="путь к JSON-конфигурации прогона "
             "(например configs/backtest/sma_cross.json)")
    run_parser.add_argument(
        "--strategy-id", default=None,
        help="явное подтверждение выбранной стратегии (обязано "
             "совпадать с strategy.strategy_id конфигурации; "
             "расхождение — ошибка, никакой молчаливой замены)")
    run_parser.add_argument(
        "--profile", default=None,
        help="путь к профилю параметров стратегии (parameter_profile_v1 "
             "с content_sha256; параметры профиля обязаны совпадать с "
             "strategy.parameters конфигурации)")
    run_parser.add_argument(
        "--out-dir", default=None,
        help="каталог артефактов (по умолчанию "
             "reports/backtest/<run_id>; создаётся при необходимости)")
    strategies_parser = subparsers.add_parser(
        "strategies",
        help="список и описание зарегистрированных стратегий")
    strategies_sub = strategies_parser.add_subparsers(
        dest="strategies_command", required=True)
    strategies_sub.add_parser(
        "list", help="список всех зарегистрированных стратегий")
    show_parser = strategies_sub.add_parser(
        "show", help="паспорт стратегии по strategy_id")
    show_parser.add_argument(
        "strategy_id",
        help="идентификатор стратегии (например sma_cross)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "run":
        try:
            return run_backtest(
                config_path=args.config, out_dir=args.out_dir,
                strategy_id=args.strategy_id,
                profile_path=args.profile)
        except BacktestConfigError as error:
            print(f"CONFIG ERROR: {error}", file=sys.stderr)
            return EXIT_CONFIG_ERROR
        except BacktestDataError as error:
            print(f"DATA ERROR: {error}", file=sys.stderr)
            return EXIT_DATA_ERROR
        except BacktestExecutionError as error:
            print(f"EXECUTION ERROR: {error}", file=sys.stderr)
            return EXIT_EXECUTION_ERROR
        except BacktestError as error:
            print(f"BACKTEST ERROR: {error}", file=sys.stderr)
            return EXIT_ERROR
    if args.command == "strategies":
        try:
            if args.strategies_command == "list":
                return strategies_list()
            if args.strategies_command == "show":
                return strategies_show(args.strategy_id)
        except BacktestConfigError as error:
            print(f"CONFIG ERROR: {error}", file=sys.stderr)
            return EXIT_CONFIG_ERROR
    parser.error(f"неизвестная команда {args.command!r}")
    return EXIT_ERROR


if __name__ == "__main__":  # py -3.11 -m historical_backtest.cli ...
    sys.exit(main())


__all__ = ["main", "build_parser", "run_backtest", "load_dataset",
           "resolve_run_config", "strategies_list", "strategies_show",
           "console_metric"]
