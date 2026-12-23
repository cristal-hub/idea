# historical_backtest/runner.py
# ЕДИНСТВЕННЫЙ РАБОЧИЙ ЦИКЛ БЭКТЕСТЕРА (ТЗ §0/§2/§5.6):
#   Historical CSV -> HistoricalDataset -> BAR_CLOSED (порядок
#   (event_time, FIGI), без look-ahead) -> Strategy Decision -> Signal
#   -> Risk Validation -> Virtual Order/Fill (входы) / Glue Exit
#   (выходы) -> Position Lifecycle (VPM) -> Trade Journal -> Report.
#
# ПОСЛЕДОВАТЕЛЬНОСТЬ ОБРАБОТКИ СВЕЧИ (ТЗ §5.6; детерминирована):
#   1. получена ЗАКРЫТАЯ свеча (BAR_CLOSED; отметка капитала — close);
#   2. composition.run: [окно: исполнение ордеров, созданных на
#      предыдущей свече, по OPEN текущей с проскальзыванием] ->
#      [вычисление решений стратегии по закрытию] -> [advance] ->
#      [Risk Gate + создание ENTRY-ордера для следующего окна];
#   3. защитные уровни, действовавшие ДО свечи (SL/TS/BE/TP), проверены
#      по OHLC текущей свечи (гэп → OPEN; SL приоритетнее TP; защитный
#      выход исполняется В ЭТОЙ свече через VPM.apply);
#   4. отложенный сигнальный выход (cross_down предыдущей свечи)
#      исполняется по OPEN текущей свечи, если позиция ещё открыта
#      (защитный выход имеет приоритет — CONSERVATIVE_STOP_FIRST);
#   5. обновление экстремумов и трейлинга/BE — применение СО СЛЕДУЮЩЕЙ
#      свечи (не задним числом);
#   6. cross_down текущей свечи откладывает сигнальный выход на
#      следующую свечу (исполнение только по будущей цене);
#   7. точка кривой капитала записана.
#
# БЕЗОПАСНОСТЬ: только локальные исторические данные; виртуальные
# позиции; никаких системных часов в торговых решениях (только
# event_time данных); fail-closed на любом отказе принятых компонентов.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from historical_engine.clock import SimulationClock
from historical_engine.data_source import HistoricalDataset
from historical_engine.event_driver import (
    HistoricalEventDriver,
    DeliveryReport,
)
from historical_engine.virtual_integration import EXECUTION_DISABLED

from historical_backtest.config import BacktestConfig, InstrumentConfig
from historical_backtest.errors import (
    BacktestDataError,
    BacktestExecutionError,
)
from historical_backtest.execution_adapter import (
    EXIT_CLASS_END_OF_DATA,
    EXIT_CLASS_PROTECTIVE,
    EXIT_CLASS_STRATEGY,
    EXIT_REASON_END_OF_DATA,
    EXIT_REASON_SIGNAL_EXIT,
)
from historical_backtest.stop_engine import BacktestStopEngine

if EXECUTION_DISABLED is not True:  # pragma: no cover - защита глубины
    raise BacktestExecutionError(
        "защитный контракт HE-3 нарушен (EXECUTION_DISABLED != True)",
        reason_code="execution_disabled_violation")

_RUNNER_SOURCE_LABEL = "historical_backtest_v1"


@dataclass(frozen=True)
class RunOutcome:
    """Результат прогона: отчёт драйвера + состояние стека + счётчики."""

    config: BacktestConfig
    dataset: HistoricalDataset
    delivery_report: DeliveryReport
    stack: Any
    stop_engine: BacktestStopEngine
    events: "list[Mapping]"
    processed_events: int
    skipped_events: int
    unexecuted_orders: "tuple[Mapping, ...]"
    unapplied_exits: "tuple[Mapping, ...]"
    dataset_sha256: str


class BacktestRunner:
    """Оркестратор одного детерминированного прогона конфигурации."""

    def __init__(self, *, config: BacktestConfig,
                 dataset: HistoricalDataset, profile=None,
                 selection_mode: "str | None" = None,
                 catalog=None) -> None:
        self.config = config
        self.dataset = dataset
        self.profile = profile
        self.selection_mode = selection_mode
        self.catalog = catalog
        self._validate_dataset()
        self.stack = None  # создаётся в run() после валидации
        self.stop_engine: Optional[BacktestStopEngine] = None
        self.events: "list[Mapping]" = []
        self.processed_events = 0
        self.skipped_events = 0
        self._event_by_id: "dict[str, Mapping]" = {}
        self._journal_cursor: "dict[str, int]" = {}
        self._pending_strategy_exit: "dict[str, Mapping]" = {}
        self._glue_outcomes_by_decision: "dict[str, Any]" = {}
        self._exit_signal_time_by_decision: "dict[str, str]" = {}
        self._provider_record_by_decision: "dict[str, Any]" = {}
        self._unapplied_exits: "list[Mapping]" = []
        self._unexecuted_orders: "list[Mapping]" = []
        self._last_runtime_event: "dict[str, Any]" = {}
        self._delivery_report: Optional[DeliveryReport] = None

    # --- валидация набора ------------------------------------------------------

    def _validate_dataset(self) -> None:
        dataset_figis = set(self.dataset.instrument_figis())
        config_figis = {item.figi for item in self.config.instruments}
        missing = sorted(dataset_figis - config_figis)
        extra = sorted(config_figis - dataset_figis)
        if missing or extra:
            raise BacktestDataError(
                "инструменты конфигурации и набора данных не совпадают: "
                f"в наборе отсутствуют {missing}, в наборе лишние "
                f"{extra} (reason_code=instrument_mismatch)",
                reason_code="instrument_mismatch")

    # --- запуск ------------------------------------------------------------------

    def run(self) -> RunOutcome:
        from historical_backtest.runtime_wiring import BacktestStack

        self.stack = BacktestStack(config=self.config,
                                   dataset=self.dataset,
                                   profile=self.profile,
                                   selection_mode=self.selection_mode,
                                   catalog=self.catalog)
        self.stop_engine = BacktestStopEngine(self.config)
        clock = SimulationClock()
        driver = HistoricalEventDriver(
            dataset=self.dataset, clock=clock, runtime_sink=self._sink,
            instrument_directory=self.stack.instruments,
            execution_run_id=self.stack.execution_run_id,
            stream_epoch=1,
            source_label=_RUNNER_SOURCE_LABEL)
        report = driver.run()
        self._delivery_report = report
        if report.status != "DELIVERED":
            raise BacktestExecutionError(
                f"доставка исторических событий остановлена: "
                f"{report.status!r} (stop_error={report.stop_error!r}); "
                "исполнение fail-closed прекращено",
                reason_code="delivery_stopped")
        self._finish_end_of_data()
        return RunOutcome(
            config=self.config,
            dataset=self.dataset,
            delivery_report=report,
            stack=self.stack,
            stop_engine=self.stop_engine,
            events=self.events,
            processed_events=self.processed_events,
            skipped_events=self.skipped_events,
            unexecuted_orders=tuple(self._unexecuted_orders),
            unapplied_exits=tuple(self._unapplied_exits),
            dataset_sha256=self.dataset.manifest.dataset_sha256,
        )

    # --- событийный цикл ------------------------------------------------------------

    def _in_range(self, event_time: str) -> bool:
        start = self.config.start
        end = self.config.end
        if start is not None and event_time[:10] < start:
            return False
        if end is not None and event_time[:10] > end:
            return False
        return True

    def _sink(self, batch):
        event = batch[0]
        event_time = event.event_time
        self._index_event(event)
        if not self._in_range(event_time):
            self.skipped_events += 1
            self.events.append({
                "kind": "EVENT_SKIPPED_RANGE",
                "event_id": event.event_id,
                "instrument_id": event.instrument_id,
                "event_time": event_time,
            })
            return None  # драйвер принимает None как «доставлено»
        if event.event_type.value == "BAR_CLOSED":
            payload = event.payload
            if (not isinstance(payload, Mapping)
                    or not isinstance(payload.get("bar"), Mapping)
                    or "close" not in payload["bar"]):
                raise BacktestExecutionError(
                    "BAR_CLOSED event has no valid close mark",
                    reason_code="bar_close_missing")
            self.stack.portfolio.update_mark(
                event.instrument_id, payload["bar"]["close"])
        result = self.stack.composition.run(batch, mode="interleaved")
        if not result.halted:
            self._after_event(event)
        self.processed_events += 1
        return result

    def _index_event(self, event) -> None:
        bar = None
        payload = event.payload
        if isinstance(payload, Mapping) and "bar" in payload:
            bar = dict(payload["bar"])
        self._event_by_id[event.event_id] = {
            "event_id": event.event_id,
            "event_type": event.event_type.value,
            "instrument_id": event.instrument_id,
            "event_time": event.event_time,
            "sequence_number": event.sequence_number,
            "stream_epoch": event.stream_epoch,
            "bar": bar,
        }
        if event.event_type.value == "BAR_CLOSED":
            previous = self._last_runtime_event.get(event.instrument_id)
            if previous is None or event.event_time >= previous.event_time:
                self._last_runtime_event[event.instrument_id] = event

    # --- шаги после composition.run ---------------------------------------------------

    def _after_event(self, event) -> None:
        instrument_id = event.instrument_id
        instrument = self._instrument_config(instrument_id)
        rid = self.stack.rid_for_instrument(instrument_id)
        if rid is None:
            raise BacktestExecutionError(
                f"событие {event.event_id!r} инструмента "
                f"{instrument_id!r} без runtime-экземпляра",
                reason_code="instance_missing")
        bar = dict(event.payload["bar"])
        self._drain_position_journal(event)
        # Сначала защитные уровни, уже пересечённые на OPEN (гэп).
        # Не используем HIGH/LOW будущей части свечи до сигнального выхода.
        open_price = float(bar["open"])
        open_bar = dict(bar, high=open_price, low=open_price)
        self._protective_check(event, rid, instrument, open_bar)
        # Отложенный сигнал исполняется на OPEN, если гэп не закрыл позицию.
        self._apply_pending_strategy_exit(event, rid, instrument, bar)
        # Только затем проверяем внутрисвечные защитные уровни.
        self._protective_check(event, rid, instrument, bar)
        # --- шаг 5: обновление экстремумов/трейлинга/BE (со следующей) ---
        if self.stop_engine.state_for(rid) is not None:
            self.stop_engine.advance_bar(rid, bar)
        # --- шаг 6: cross_down текущей свечи -> выход на следующую -------
        self._observe_strategy_exit_signal(event, rid, instrument, bar)
        # --- шаг 7: точка кривой капитала --------------------------------
        self.stack.portfolio.record_equity_point(
            event_time=event.event_time, instrument_id=instrument_id,
            event_kind=event.event_type.value)
        self.events.append({
            "kind": "BAR_PROCESSED",
            "event_id": event.event_id,
            "instrument_id": instrument_id,
            "event_time": event.event_time,
            "sequence_number": event.sequence_number,
            "bar": bar,
        })

    def _instrument_config(self, instrument_id: str) -> InstrumentConfig:
        for item in self.stack.instrument_configs:
            if item.instrument_id == instrument_id:
                return item
        raise BacktestExecutionError(
            f"конфигурация инструмента {instrument_id!r} не найдена",
            reason_code="instrument_config_missing")

    # --- журнал позиций (единственный источник фактов переходов) -------------

    def _drain_position_journal(self, event) -> None:
        """Обработка НОВЫХ записей PositionJournal (после composition
        или после glue-apply): OPENED -> запись входа; CLOSED -> запись
        выхода; диагностики — audit-only. Журнал append-only: курсор
        глобальный, обработка O(новых записей) на вызов."""
        records = self.stack.vpm.journal.all_records()
        cursor = self._journal_cursor.get("*", 0)
        fresh = records[cursor:]
        if not fresh:
            return
        for record in fresh:
            self._process_position_record(event, record)
        self._journal_cursor["*"] = cursor + len(fresh)

    def _process_position_record(self, event, record: Mapping) -> None:
        kind = record.get("kind")
        payload = record.get("payload") or {}
        if kind == "advance_confirmation":
            return
        rid = payload.get("runtime_instance_id") or \
            record.get("runtime_instance_id")
        transition_kind = payload.get("transition_kind")
        instrument_id = payload.get("instrument_id") or \
            event.instrument_id
        if transition_kind == "OPENED":
            self._handle_opened(event, rid, payload)
        elif transition_kind == "CLOSED":
            self._handle_closed(event, rid, payload)
        elif transition_kind in ("ENTRY_IGNORED_POSITION_OPEN",
                                 "EXIT_IGNORED_NO_POSITION",
                                 "EXECUTION_PRICE_REJECTED",
                                 "POSITION_DATA_UNAVAILABLE",
                                 "UNSUPPORTED_OPERATION"):
            self.events.append({
                "kind": "POSITION_DIAGNOSTIC",
                "transition_kind": transition_kind,
                "runtime_instance_id": rid,
                "instrument_id": instrument_id,
                "event_id": payload.get("event_id"),
                "decision_sha256": payload.get("decision_sha256"),
                "detail": payload.get("detail"),
                "data_unavailable_reason":
                    payload.get("data_unavailable_reason"),
                "event_time": event.event_time,
            })
        # прочие kinds (protocol violations и т.п.) фиксируются
        # компонентами в собственных журналах; исключения fail-closed
        # поднимаются ими же

    def _handle_opened(self, event, rid: str, payload: Mapping) -> None:
        instrument = self._instrument_config(payload["instrument_id"])
        direction = None
        view = self.stack.vpm.position_view(rid)
        if view is not None:
            direction = view.direction
        if direction is None:
            direction = instrument.direction
        entry_price = float(payload["price"])
        quantity = abs(float(payload["qty_delta"]))
        for record in self.stack.price_provider.records.values():
            self._provider_record_by_decision.setdefault(
                record.decision_sha256, record)
        provider_record = self._provider_record_by_decision.get(
            payload.get("decision_sha256"))
        reference_price = provider_record.reference_price \
            if provider_record is not None else entry_price
        side = "BUY" if direction == "LONG" else "SELL"
        costs = self.stack.cost_model.side_costs(
            reference_price=reference_price,
            execution_price=entry_price,
            quantity=quantity, side=side)
        self.stack.portfolio.on_entry(
            instrument_id=instrument.instrument_id,
            direction=direction,
            entry_price=entry_price,
            quantity=quantity,
            entry_commission=costs.commission,
            entry_slippage=costs.slippage_impact,
            entry_event_time=event.event_time)
        self.stop_engine.on_position_opened(
            runtime_instance_id=rid,
            instrument=instrument,
            direction=direction,
            entry_price=entry_price,
            quantity=quantity)
        self.events.append({
            "kind": "ENTRY_FILLED",
            "runtime_instance_id": rid,
            "instrument_id": instrument.instrument_id,
            "direction": direction,
            "side": side,
            "quantity": quantity,
            "reference_price": reference_price,
            "execution_price": entry_price,
            "commission": str(costs.commission),
            "slippage_impact": str(costs.slippage_impact),
            "decision_sha256": payload.get("decision_sha256"),
            "signal_sha256": payload.get("signal_sha256"),
            # якорь сигнала (событие решения) и якорь ИСПОЛНЕНИЯ
            # (бар заполнения) различаются: переход VPM якорится к
            # сигналу, фактическое заполнение произошло на текущем
            # событии (NEXT_BAR_OPEN)
            "signal_event_id": payload.get("event_id"),
            "signal_sequence_number": payload.get("sequence_number"),
            "fill_event_id": event.event_id,
            "fill_event_time": event.event_time,
            "fill_sequence_number": event.sequence_number,
            "position_id": payload.get("position_id"),
        })

    def _handle_closed(self, event, rid: str, payload: Mapping) -> None:
        instrument = self._instrument_config(payload["instrument_id"])
        decision_sha256 = payload.get("decision_sha256")
        outcome = self._glue_outcomes_by_decision.get(decision_sha256)
        exit_price = float(payload["price"])
        quantity = abs(float(payload["qty_delta"]))
        gross_vpm = payload.get("realized_pnl_delta")
        if outcome is not None:
            reference_price = outcome.reference_price
            side = outcome.side
            exit_class = outcome.exit_class
            exit_reason = outcome.exit_reason
            level = outcome.level
        else:
            reference_price = exit_price
            side = "SELL" if instrument.direction == "LONG" else "BUY"
            exit_class = "ORDER_WINDOW"
            exit_reason = "ORDER_WINDOW_EXIT"
            level = None
        costs = self.stack.cost_model.side_costs(
            reference_price=reference_price,
            execution_price=exit_price,
            quantity=quantity, side=side)
        direction = instrument.direction
        gross = self.stack.cost_model.gross_pnl(
            entry_price=self._entry_price_of(rid),
            exit_price=exit_price,
            quantity=quantity, direction=direction)
        net = self.stack.portfolio.on_exit(
            instrument_id=instrument.instrument_id,
            exit_price=exit_price,
            exit_commission=costs.commission,
            exit_slippage=costs.slippage_impact,
            gross_pnl=gross)
        protective_state = self.stop_engine.on_position_closed(rid)
        self.events.append({
            "kind": "EXIT_FILLED",
            "runtime_instance_id": rid,
            "instrument_id": instrument.instrument_id,
            "direction": direction,
            "side": side,
            "exit_class": exit_class,
            "exit_reason": exit_reason,
            "level": level,
            "quantity": quantity,
            "reference_price": reference_price,
            "execution_price": exit_price,
            "commission": str(costs.commission),
            "slippage_impact": str(costs.slippage_impact),
            "gross_pnl": str(gross),
            "net_pnl": str(net),
            "vpm_realized_pnl_delta": gross_vpm,
            "stop_loss_initial": (
                protective_state.stop_loss_initial
                if protective_state is not None else None),
            "stop_loss_final": (
                protective_state.effective_stop
                if protective_state is not None else None),
            "trailing_stop_state": (
                {"enabled": protective_state.trailing_enabled,
                 "distance_pct": protective_state.trailing_distance_pct,
                 "trail_extreme": protective_state.trail_extreme}
                if protective_state is not None else None),
            "breakeven_activated": (
                protective_state.breakeven_active
                if protective_state is not None else None),
            "exit_signal_time": self._exit_signal_time_by_decision.get(
                decision_sha256),
            "decision_sha256": decision_sha256,
            "exit_event_id": payload.get("event_id"),
            "exit_event_time": event.event_time,
            "exit_sequence_number": payload.get("sequence_number"),
            "position_id": payload.get("position_id"),
        })

    def _entry_price_of(self, rid: str) -> float:
        record = self.stack.portfolio.open_position(
            self.stack.instrument_for_rid(rid).instrument_id)
        if record is None:
            raise BacktestExecutionError(
                f"закрытие без записи входа для {rid!r}",
                reason_code="entry_record_missing")
        return float(record.entry_price)

    # --- защитные проверки --------------------------------------------------------

    def _protective_check(self, event, rid: str, instrument,
                          bar: Mapping[str, float]) -> None:
        decision = self.stop_engine.check_bar(rid, bar)
        if decision is None:
            return
        outcome = self.stack.exit_executor.apply_exit(
            runtime_instance_id=rid,
            execution_run_id=self.stack.execution_run_id,
            instrument=instrument,
            event=event,
            exit_class=EXIT_CLASS_PROTECTIVE,
            exit_reason=decision.exit_reason,
            reference_price=decision.reference_price,
            side=decision.side,
            level=decision.level,
            detail=decision.detail)
        self._register_glue_outcome(outcome)
        self._exit_signal_time_by_decision[outcome.decision_sha256] = \
            event.event_time
        self._drain_position_journal(event)
        self.events.append({
            "kind": "PROTECTIVE_EXIT_DECISION",
            "runtime_instance_id": rid,
            "instrument_id": instrument.instrument_id,
            "decision": decision.as_dict(),
            "transition_kind": outcome.transition_kind,
            "event_time": event.event_time,
        })
        pending = self._pending_strategy_exit.pop(rid, None)
        if pending is not None:
            self._unapplied_exits.append({
                "kind": "STRATEGY_EXIT_SUPERSEDED",
                "reason": "PROTECTIVE_STOP_EXECUTED",
                "runtime_instance_id": rid,
                "signal_event": pending.get("signal_event_id"),
                "applied_at_event": event.event_id,
            })

    def _register_glue_outcome(self, outcome) -> None:
        self._glue_outcomes_by_decision[outcome.decision_sha256] = outcome

    # --- сигнальные выходы (обратное пересечение) ----------------------------------

    def _apply_pending_strategy_exit(self, event, rid: str,
                                     instrument, bar) -> None:
        pending = self._pending_strategy_exit.get(rid)
        if pending is None:
            return
        self._pending_strategy_exit.pop(rid, None)
        if self.stop_engine.state_for(rid) is None:
            self._unapplied_exits.append({
                "kind": "STRATEGY_EXIT_SKIPPED",
                "reason": "POSITION_NOT_OPEN",
                "runtime_instance_id": rid,
                "signal_event": pending.get("signal_event_id"),
                "applied_at_event": event.event_id,
            })
            return
        outcome = self.stack.exit_executor.apply_exit(
            runtime_instance_id=rid,
            execution_run_id=self.stack.execution_run_id,
            instrument=instrument,
            event=event,
            exit_class=EXIT_CLASS_STRATEGY,
            exit_reason=EXIT_REASON_SIGNAL_EXIT,
            reference_price=float(bar["open"]),
            side="SELL" if instrument.direction == "LONG" else "BUY",
            level=None,
            detail={
                "signal_event_id": pending.get("signal_event_id"),
                "signal_event_time": pending.get("signal_event_time"),
                "signal_sequence_number":
                    pending.get("signal_sequence_number"),
                "cross_down_close": pending.get("close"),
            })
        self._register_glue_outcome(outcome)
        self._exit_signal_time_by_decision[outcome.decision_sha256] = \
            pending.get("signal_event_time") or event.event_time
        self._drain_position_journal(event)
        self.events.append({
            "kind": "STRATEGY_EXIT_DECISION",
            "runtime_instance_id": rid,
            "instrument_id": instrument.instrument_id,
            "signal_event": pending.get("signal_event_id"),
            "signal_event_time": pending.get("signal_event_time"),
            "decision_sha256": outcome.decision_sha256,
            "transition_kind": outcome.transition_kind,
            "reference_price": float(bar["open"]),
            "event_time": event.event_time,
        })

    def _observe_strategy_exit_signal(self, event, rid: str,
                                      instrument, bar) -> None:
        """Сигнальный выход выбранной стратегии по закрытию ТЕКУЩЕЙ
        свечи -> отложенный выход на следующую свечу (никакого
        исполнения внутри свечи решения). Экземпляр и имя выхода
        объявляет АДАПТЕР СТРАТЕГИИ (signal_exit_spec), runner
        стратегически агностичен."""
        if self.stop_engine.state_for(rid) is None:
            return
        spec = self.stack.signal_exit
        cross_down = self._read_block_output(rid, event,
                                             spec.instance_id,
                                             spec.output_name)
        if cross_down is True:
            self._pending_strategy_exit[rid] = {
                "signal_event_id": event.event_id,
                "signal_event_time": event.event_time,
                "signal_sequence_number": event.sequence_number,
                "close": float(bar["close"]),
            }

    def _read_block_output(self, rid: str, event, instance_id: str,
                           output_name: str) -> Any:
        trace = self.stack.instances[rid].execution_trace()
        for record in reversed(trace):
            if record.get("kind") != "event":
                continue
            if record.get("event_id") != event.event_id:
                break  # журнал append-only; событие ещё не в trace
            outputs = (record.get("block_outputs") or {}).get(instance_id)
            if outputs is None:
                return None
            return outputs.get(output_name)
        return None

    # --- окончание данных ------------------------------------------------------------

    def _finish_end_of_data(self) -> None:
        policy = self.config.execution.end_of_data_policy
        # 1. отложенные сигнальные выходы без следующей свечи
        for rid in sorted(self._pending_strategy_exit.keys()):
            pending = self._pending_strategy_exit.pop(rid)
            self._unapplied_exits.append({
                "kind": "STRATEGY_EXIT_UNAPPLIED",
                "reason": "END_OF_DATA",
                "runtime_instance_id": rid,
                "signal_event": pending.get("signal_event_id"),
            })
        # 2. политика конца периода для открытых позиций
        if policy == "CLOSE_AT_LAST_CLOSE":
            for rid in self.stack.open_rids():
                instrument = self.stack.instrument_for_rid(rid)
                instrument_id = instrument.instrument_id
                event = self._last_runtime_event.get(instrument_id)
                mark = self.stack.portfolio.mark(instrument_id)
                if event is None or mark is None:
                    self._unapplied_exits.append({
                        "kind": "END_OF_DATA_CLOSE_SKIPPED",
                        "reason": "NO_MARK",
                        "runtime_instance_id": rid,
                    })
                    continue
                outcome = self.stack.exit_executor.apply_exit(
                    runtime_instance_id=rid,
                    execution_run_id=self.stack.execution_run_id,
                    instrument=instrument,
                    event=event,
                    exit_class=EXIT_CLASS_END_OF_DATA,
                    exit_reason=EXIT_REASON_END_OF_DATA,
                    reference_price=float(mark),
                    side="SELL" if instrument.direction == "LONG"
                    else "BUY",
                    level=None,
                    detail={"policy": policy,
                            "last_close": float(mark)})
                self._register_glue_outcome(outcome)
                self._exit_signal_time_by_decision[
                    outcome.decision_sha256] = event.event_time
                self._drain_position_journal(event)
                self.events.append({
                    "kind": "END_OF_DATA_CLOSE",
                    "runtime_instance_id": rid,
                    "instrument_id": instrument_id,
                    "transition_kind": outcome.transition_kind,
                    "reference_price": float(mark),
                })
        # Отказы по капиталу уже отменены движком; сохраняем в отчёте.
        self._unexecuted_orders.extend(
            self.stack.price_provider.capital_rejections)
        # 3. неисполненные PENDING-ордера (окно не наступило)
        for rid in self.stack.rids:
            for order in self.stack.engine.pending_orders(rid):
                self._unexecuted_orders.append({
                    "kind": "ORDER_NOT_EXECUTED",
                    "reason": "END_OF_DATA_NO_NEXT_BAR",
                    "runtime_instance_id": rid,
                    "order_sha256": order.order_sha256,
                    "decision_sha256": order.decision_sha256,
                    "side": order.side,
                    "quantity": float(order.quantity),
                    "created_event_id": order.created_event_binding.get(
                        "event_id"),
                })

    # --- доступ к журналу событий ------------------------------------------------

    @property
    def journal_events(self) -> "tuple[Mapping, ...]":
        return tuple(self.events)


__all__ = [
    "BacktestRunner",
    "RunOutcome",
]
