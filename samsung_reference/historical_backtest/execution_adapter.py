# historical_backtest/execution_adapter.py
# ФАЗЫ 1-4 ТЗ: узкий адаптер исполнения бэктестера поверх ПУБЛИЧНЫХ API
# принятых компонентов (никаких параллельных реализаций позиции/
# ордеров/журналов — владелец состояния VPM, ордеров ExecutionEngine,
# журналов ExecutionJournal/PositionJournal).
#
# СОСТАВ:
#   1. BacktestNextBarOpenPriceProvider — доверенный glue-provider цены
#      (прецедент virtual_execution.NextBarOpenPriceProvider): цена
#      исполнения = OPEN следующего бара с проскальзыванием в
#      неблагоприятную сторону (ТЗ §3.4/§9.2), округлённой по ЯВНОЙ
#      точности инструмента; reference price сохраняется отдельно
#      (ТЗ §9.2).
#   2. BacktestGlueExitExecutor — исполнение ВЫХОДОВ (стратегических и
#      защитных SL/TS/BE/TP) через публичный VirtualPositionManager.apply
#      с полной родословной (SignalRecord + RiskVerdict через РЕАЛЬНЫЙ
#      RiskGate + ExecutionPrice SAME_EVENT_LATER_POINT).
#
# ПОЧЕМУ ВЫХОДЫ НЕ ИДУТ ЧЕРЕЗ ОКНО ОРДЕРОВ H.7.5 (обоснование,
# ТЗ §5.5/§5.6):
#   * окно ордеров одношансовое: ордер, созданный на баре N, может
#     исполниться ТОЛЬКО на баре N+1 по цене провайдера — защитные
#     стопы обязаны исполняться ВНУТРИ бара N по стоп-цене (или по OPEN
#     при гэпе), что окно не выражает;
#   * confirm_fill_applied карантинит экземпляр на диагностическом
#     переходе (virtual_execution/engine.py: NON_STATE_CHANGING_
#     TRANSITION) — EXIT-ордер, filling'ящийся против позиции, уже
#     закрытой защитным стопом, останавливает весь прогон;
#   * поэтому входы идут через РЕАЛЬНЫЕ ордера ExecutionEngine (Gate 2),
#     а выходы — через публичный VPM.apply с полной родословной; ЖИЗНЕН-
#     НЫЙ ЦИКЛ ПОЗИЦИИ В ЛЮБОМ СЛУЧАЕ ВЕДЁТ ЕДИНСТВЕННЫЙ ВЛАДЕЛЕЦ — VPM.
#
# БЕЗОПАСНОСТЬ: только stdlib; виртуальное исполнение; сеть/брокер/
# реальные ордера отсутствуют по построению.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from validators.canonical import canonical_sha256

from virtual_position import (
    ExecutionPrice,
    LATER_EVENT,
    SAME_EVENT_LATER_POINT,
    OWNER_EXPLICIT,
    execution_price_sha256_of,
)
from virtual_position.dictionaries import EVENT_TIME_ABSENT_DECLARED
from virtual_execution.models import VirtualOrder
from virtual_execution.pricing import BarEvidence, PriceEvidenceUnavailable
from virtual_execution.validation import validate_bar_evidence_structure

from signal_interpretation.model import SignalRecord, IDENTITY_PAYLOAD_FIELDS

from historical_backtest.config import InstrumentConfig
from historical_backtest.cost_model import BacktestCostModel

ENTRY_PROVIDER_SOURCE = "historical_backtest_next_bar_open_v1"
PROTECTIVE_PROVIDER_SOURCE = "historical_backtest_glue_exit_v1"
# лексикографический порядок обязателен (price_policy.provider_versions:
# детерминизм; PositionConfigError при нарушении)
PROVIDER_VERSIONS = tuple(sorted((
    ENTRY_PROVIDER_SOURCE, PROTECTIVE_PROVIDER_SOURCE)))

EXIT_CLASS_PROTECTIVE = "PROTECTIVE"
EXIT_CLASS_STRATEGY = "STRATEGY"
EXIT_CLASS_END_OF_DATA = "END_OF_DATA"

EXIT_REASON_STOP_LOSS = "STOP_LOSS"
EXIT_REASON_TRAILING_STOP = "TRAILING_STOP"
EXIT_REASON_BREAKEVEN_STOP = "BREAKEVEN_STOP"
EXIT_REASON_TAKE_PROFIT = "TAKE_PROFIT"
EXIT_REASON_SIGNAL_EXIT = "SIGNAL_EXIT"
EXIT_REASON_END_OF_DATA = "END_OF_DATA"


@dataclass(frozen=True)
class FillPriceRecord:
    """Прозрачная пара reference/execution цена одного исполнения
    (ТЗ §9.2: фактическая цена сохраняется отдельно от reference)."""

    order_sha256: str
    decision_sha256: str
    instrument_id: str
    side: str
    quantity: float
    reference_price: float
    execution_price: float
    event_id: str
    event_time: str
    sequence_number: int

    def as_dict(self) -> Mapping:
        return {
            "order_sha256": self.order_sha256,
            "decision_sha256": self.decision_sha256,
            "instrument_id": self.instrument_id,
            "side": self.side,
            "quantity": self.quantity,
            "reference_price": self.reference_price,
            "execution_price": self.execution_price,
            "event_id": self.event_id,
            "event_time": self.event_time,
            "sequence_number": self.sequence_number,
        }


class BacktestNextBarOpenPriceProvider:
    """NEXT_BAR_OPEN + slippage (ТЗ §3.4: «Обычный рыночный вход по
    сигналу на закрытии свечи N исполняется ... по OPEN свечи N+1 с
    применением проскальзывания»).

    Валидация evidence идентична референс-провайдеру H.7.5 (BAR_CLOSED,
    та же эпоха, sequence СТРОГО после сигнала, тот же инструмент/прогон,
    ровно один instrument_id); цена — bar["open"] с проскальзыванием
    стороны и округлением по явной точности инструмента. Ноль retries
    движка соблюдён (provider вызывается один раз на eligible-событие).
    """

    def __init__(self, *, instruments: Mapping[str, InstrumentConfig],
                 cost_model: BacktestCostModel, portfolio=None) -> None:
        self._instruments = dict(instruments)
        self._cost_model = cost_model
        self._portfolio = portfolio
        self.capital_rejections = []
        self.records: "dict[str, FillPriceRecord]" = {}

    def instrument(self, instrument_id: str) -> InstrumentConfig:
        try:
            return self._instruments[instrument_id]
        except KeyError:
            raise PriceEvidenceUnavailable(
                "INVALID_ANCHORS",
                f"инструмент {instrument_id!r} отсутствует в конфигурации "
                "бэктестера (провайдер цены)") from None

    def price_for(self, *, order: VirtualOrder,
                  bar_evidence: BarEvidence) -> ExecutionPrice:
        try:
            validate_bar_evidence_structure(bar_evidence.as_dict())
        except Exception as error:
            raise PriceEvidenceUnavailable(
                "INVALID_STRUCTURE",
                f"BarEvidence для ордера {order.order_sha256[:12]}… не "
                f"прошла структурную валидацию: {error}") from error
        if bar_evidence.event_type != "BAR_CLOSED":
            raise PriceEvidenceUnavailable(
                "INVALID_ANCHORS",
                f"event_type {bar_evidence.event_type!r} != BAR_CLOSED "
                "(ED-6)")
        if bar_evidence.stream_epoch != order.stream_epoch:
            raise PriceEvidenceUnavailable(
                "INVALID_ANCHORS",
                f"stream_epoch {bar_evidence.stream_epoch} != "
                f"order.stream_epoch {order.stream_epoch}")
        if bar_evidence.sequence_number <= \
                order.eligible_bar_binding["after_sequence_number"]:
            raise PriceEvidenceUnavailable(
                "INVALID_ANCHORS",
                f"sequence_number {bar_evidence.sequence_number} <= "
                "after_sequence_number "
                f"{order.eligible_bar_binding['after_sequence_number']} "
                "(строго после сигнала)")
        if bar_evidence.instrument_id != order.instrument_id or \
                bar_evidence.execution_run_id != order.execution_run_id:
            raise PriceEvidenceUnavailable(
                "INVALID_ANCHORS",
                "evidence чужого инструмента/прогона "
                f"({bar_evidence.instrument_id!r}/"
                f"{bar_evidence.execution_run_id!r}) для ордера "
                f"({order.instrument_id!r}/{order.execution_run_id!r})")
        instrument = self.instrument(bar_evidence.instrument_id)
        reference = float(bar_evidence.bar["open"])
        execution = float(self._cost_model.execution_price(
            reference_price=reference, side=order.side,
            instrument=instrument))
        # Fully collateralized entry, checked at actual next-open fill.
        # No borrowing; existing positions are not liquidated by this guard.
        if self._portfolio is not None and \
                self._portfolio.open_position(order.instrument_id) is None:
            costs = self._cost_model.side_costs(
                reference_price=reference, execution_price=execution,
                quantity=order.quantity, side=order.side)
            from decimal import Decimal
            required = (Decimal(str(execution)) * Decimal(str(order.quantity))
                        + costs.commission)
            exposure = self._portfolio.total_exposure_float()
            if exposure is None:
                self.capital_rejections.append({
                    "kind": "ENTRY_REJECTED_CAPITAL",
                    "order_sha256": order.order_sha256,
                    "instrument_id": order.instrument_id,
                    "event_id": bar_evidence.event_id,
                    "reason": "UNKNOWN_EXPOSURE",
                })
                raise PriceEvidenceUnavailable(
                    "UNAVAILABLE", "INSUFFICIENT_CAPITAL: unknown portfolio exposure")
            available = self._portfolio.equity() - Decimal(str(exposure))
            if required > available:
                self.capital_rejections.append({
                    "kind": "ENTRY_REJECTED_CAPITAL",
                    "order_sha256": order.order_sha256,
                    "instrument_id": order.instrument_id,
                    "event_id": bar_evidence.event_id,
                    "reason": "INSUFFICIENT_CAPITAL",
                    "required": str(required), "available": str(available),
                })
                raise PriceEvidenceUnavailable(
                    "UNAVAILABLE",
                    f"INSUFFICIENT_CAPITAL: required={required}; available={available}")
        payload = {
            "price": execution,
            "price_basis": OWNER_EXPLICIT,
            "source": ENTRY_PROVIDER_SOURCE,
            "price_time": None,
            "time_policy": EVENT_TIME_ABSENT_DECLARED,
            "stream_epoch": bar_evidence.stream_epoch,
            "state_version": int(bar_evidence.state_version_after),
            "event_id": bar_evidence.event_id,
            "sequence_number": bar_evidence.sequence_number,
            "signal_decision_sha256": order.decision_sha256,
            "price_source_policy": LATER_EVENT,
            "causality_token": canonical_sha256({
                "provider_version": ENTRY_PROVIDER_SOURCE,
                "event_id": bar_evidence.event_id,
                "sequence_number": bar_evidence.sequence_number,
                "state_version": int(bar_evidence.state_version_after),
                "signal_decision_sha256_token_scope": "per_order",
            }),
            "slippage": {"applied": True,
                         "method": "PERCENT_OF_REFERENCE_ADVERSE",
                         "provider_version": ENTRY_PROVIDER_SOURCE},
            "normalization": {"applied": False, "method": None,
                              "tick_size": instrument.tick_size,
                              "provider_version": ENTRY_PROVIDER_SOURCE},
        }
        self.records[order.order_sha256] = FillPriceRecord(
            order_sha256=order.order_sha256,
            decision_sha256=order.decision_sha256,
            instrument_id=order.instrument_id,
            side=order.side,
            quantity=float(order.quantity),
            reference_price=reference,
            execution_price=execution,
            event_id=bar_evidence.event_id,
            event_time=bar_evidence.event_time,
            sequence_number=bar_evidence.sequence_number,
        )
        return ExecutionPrice(
            execution_price_sha256=execution_price_sha256_of(payload),
            **payload)


@dataclass(frozen=True)
class GlueExitOutcome:
    """Результат glue-выхода: transition VPM (state-changing ИЛИ
    диагностический) + полная родословная."""

    decision_sha256: str
    signal: SignalRecord
    verdict: Any
    execution_price: ExecutionPrice
    transition: Any
    transition_kind: str
    reference_price: float
    execution_price_value: float
    side: str
    exit_class: str
    exit_reason: str
    level: Optional[float]


def build_glue_exit_signal(*, decision_sha256: str,
                           decision_config_sha256: str,
                           runtime_instance_id: str,
                           execution_run_id: str,
                           instrument_id: str,
                           event_id: str,
                           event_type: str,
                           sequence_number: int,
                           stream_epoch: int,
                           state_version_after: int) -> SignalRecord:
    """EXIT-SIGNAL конверт DC-5 для glue-выхода (все поля закрытого
    словаря политики v1; signal_sha256 — canonical payload; score/
    threshold/strength_basis — None по политике v1)."""
    fields = {
        "decision_sha256": decision_sha256,
        "interpretation_policy_version": "signal_interpretation_policy_v1",
        "runtime_instance_id": runtime_instance_id,
        "execution_run_id": execution_run_id,
        "instrument_id": instrument_id,
        "event_id": event_id,
        "event_type": event_type,
        "sequence_number": int(sequence_number),
        "stream_epoch": int(stream_epoch),
        "state_version_after": int(state_version_after),
        "signal_kind": "EXIT_SIGNAL",
        "entry_status": "NOT_EVALUATED",
        "exit_status": "FIRED",
        "score": None,
        "threshold": None,
        "strength_basis": None,
        "decision_config_sha256": decision_config_sha256,
    }
    payload = {name: fields[name] for name in IDENTITY_PAYLOAD_FIELDS}
    return SignalRecord(
        signal_sha256=canonical_sha256(payload), **fields)


class BacktestGlueExitExecutor:
    """Исполнитель выходов через публичный VPM.apply.

    Каждому выходу предшествует детерминированное решение
    (canonical_sha256 payload'а причины: класс, причина, уровень, якоря
    события, цены) — уникальный decision_sha256 в эпохе (дедуп VPM);
    вердикт выдаёт РЕАЛЬНЫЙ RiskGate (exit = pass-through PERMITTED,
    freshness-контекст совпадает с якорями сигнала).
    """

    def __init__(self, *, position_manager, risk_gate,
                 risk_context_factory, instruments:
                 Mapping[str, InstrumentConfig],
                 cost_model: BacktestCostModel,
                 decision_config_sha256: str) -> None:
        self._vpm = position_manager
        self._gate = risk_gate
        self._risk_context_factory = risk_context_factory
        self._instruments = dict(instruments)
        self._cost_model = cost_model
        self._decision_config_sha256 = decision_config_sha256

    def _build_execution_price(self, *, signal: SignalRecord,
                               reference: float,
                               side: str,
                               instrument: InstrumentConfig) \
            -> ExecutionPrice:
        execution = float(self._cost_model.execution_price(
            reference_price=reference, side=side,
            instrument=instrument))
        payload = {
            "price": execution,
            "price_basis": OWNER_EXPLICIT,
            "source": PROTECTIVE_PROVIDER_SOURCE,
            "price_time": None,
            "time_policy": EVENT_TIME_ABSENT_DECLARED,
            "stream_epoch": signal.stream_epoch,
            "state_version": int(signal.state_version_after),
            "event_id": signal.event_id,
            "sequence_number": signal.sequence_number,
            "signal_decision_sha256": signal.decision_sha256,
            "price_source_policy": SAME_EVENT_LATER_POINT,
            "causality_token": canonical_sha256({
                "provider_version": PROTECTIVE_PROVIDER_SOURCE,
                "event_id": signal.event_id,
                "sequence_number": signal.sequence_number,
                "state_version": int(signal.state_version_after),
                "signal_decision_sha256_token_scope": "per_exit",
            }),
            "slippage": {"applied": True,
                         "method": "PERCENT_OF_REFERENCE_ADVERSE",
                         "provider_version": PROTECTIVE_PROVIDER_SOURCE},
            "normalization": {"applied": False, "method": None,
                              "tick_size": instrument.tick_size,
                              "provider_version":
                                  PROTECTIVE_PROVIDER_SOURCE},
        }
        return ExecutionPrice(
            execution_price_sha256=execution_price_sha256_of(payload),
            **payload)

    def apply_exit(self, *, runtime_instance_id: str,
                   execution_run_id: str,
                   instrument: InstrumentConfig,
                   event: Any,
                   exit_class: str,
                   exit_reason: str,
                   reference_price: float,
                   side: str,
                   level: Optional[float],
                   detail: Mapping) -> GlueExitOutcome:
        """Полный цикл glue-выхода на якорях события event (водяной знак
        VPM обязан быть (stream_epoch, state_version_after) события —
        runner вызывает ПОСЛЕ composition.run(event))."""
        watermark = self._vpm.confirmed_watermark(runtime_instance_id)
        if watermark is None:
            raise RuntimeError(
                f"glue exit: водяной знак VPM отсутствует для "
                f"{runtime_instance_id!r} (advance-first протокол)")
        stream_epoch, state_version_after = watermark
        if stream_epoch != int(event.stream_epoch):
            raise RuntimeError(
                "glue exit: эпоха события не совпадает с подтверждённой "
                f"эпохой VPM ({event.stream_epoch} != {stream_epoch})")
        decision_payload = {
            "kind": "BACKTEST_GLUE_EXIT",
            "exit_class": exit_class,
            "exit_reason": exit_reason,
            "runtime_instance_id": runtime_instance_id,
            "execution_run_id": execution_run_id,
            "instrument_id": instrument.instrument_id,
            "event_id": event.event_id,
            "event_type": event.event_type.value,
            "sequence_number": int(event.sequence_number),
            "stream_epoch": int(stream_epoch),
            "state_version_after": int(state_version_after),
            "side": side,
            "level": level,
            "reference_price": float(reference_price),
            "detail": dict(detail),
        }
        decision_sha256 = canonical_sha256(decision_payload)
        signal = build_glue_exit_signal(
            decision_sha256=decision_sha256,
            decision_config_sha256=self._decision_config_sha256,
            runtime_instance_id=runtime_instance_id,
            execution_run_id=execution_run_id,
            instrument_id=instrument.instrument_id,
            event_id=event.event_id,
            event_type=event.event_type.value,
            sequence_number=int(event.sequence_number),
            stream_epoch=int(stream_epoch),
            state_version_after=int(state_version_after))
        context = self._risk_context_factory({
            "risk_context_version": "risk_context_v1",
            "context_id": f"ctx_exit_{decision_sha256[:12]}",
            "runtime_instance_id": runtime_instance_id,
            "execution_run_id": execution_run_id,
            "instrument_id": instrument.instrument_id,
            "stream_epoch": int(stream_epoch),
            "state_version": int(state_version_after),
            "state_sha256": None,
            # счётчики/экспозиции пересчитывает фабрика контекста
            # (runtime_wiring._risk_context_factory) из публичных view
            # VPM и портфеля; здесь передаётся форма композиции
            "provided_sections": ("PORTFOLIO_POSITIONS",),
            "active_positions_count": None,
            "instrument_positions_count": None,
            "instrument_exposure": None,
            "total_exposure": None,
            "period_pnl": None,
            "consecutive_losses": None,
        })
        verdict = self._gate.check(signal, context)
        if not verdict.allowed:
            raise RuntimeError(
                f"glue exit: RiskGate не разрешил выход ({exit_class}/"
                f"{exit_reason}): {verdict.reason_code}")
        execution_price = self._build_execution_price(
            signal=signal, reference=reference_price, side=side,
            instrument=instrument)
        transition = self._vpm.apply(signal, verdict, execution_price,
                                     view=None)
        return GlueExitOutcome(
            decision_sha256=decision_sha256,
            signal=signal,
            verdict=verdict,
            execution_price=execution_price,
            transition=transition,
            transition_kind=transition.transition_kind,
            reference_price=float(reference_price),
            execution_price_value=float(execution_price.price),
            side=side,
            exit_class=exit_class,
            exit_reason=exit_reason,
            level=level,
        )


__all__ = [
    "ENTRY_PROVIDER_SOURCE",
    "PROTECTIVE_PROVIDER_SOURCE",
    "PROVIDER_VERSIONS",
    "EXIT_CLASS_PROTECTIVE",
    "EXIT_CLASS_STRATEGY",
    "EXIT_CLASS_END_OF_DATA",
    "EXIT_REASON_STOP_LOSS",
    "EXIT_REASON_TRAILING_STOP",
    "EXIT_REASON_BREAKEVEN_STOP",
    "EXIT_REASON_TAKE_PROFIT",
    "EXIT_REASON_SIGNAL_EXIT",
    "EXIT_REASON_END_OF_DATA",
    "FillPriceRecord",
    "GlueExitOutcome",
    "BacktestNextBarOpenPriceProvider",
    "BacktestGlueExitExecutor",
    "build_glue_exit_signal",
]
