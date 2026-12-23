# historical_backtest/stop_engine.py
# ФАЗА 3 ТЗ: РЕАЛЬНОЕ влияние Stop Loss / Trailing Stop / Breakeven /
# Take Profit на исторические сделки (не декоративные поля конфигурации).
#
# КОНСЕРВАТИВНАЯ МОДЕЛЬ ВНУТРИСВЕЧНОЙ НЕОДНОЗНАЧНОСТИ (ТЗ §5.5; все
# правила детерминированы и покрыты тестами):
#   1. проверяются только стопы, действовавшие ДО начала свечи;
#   2. гэп: если OPEN уже хуже стопа — исполнение по OPEN (с
#      проскальзыванием), иначе по стоп-уровню (с проскальзыванием);
#   3. в одной свече SL и TP: приоритет У Stop Loss (CONSERVATIVE_STOP_
#      FIRST);
#   4. новый Trailing Stop по экстремуму текущей свечи действует только
#      со СЛЕДУЮЩЕЙ свечи (обновление уровней ПОСЛЕ проверок бара);
#   5. новая активация Breakeven не может задним числом закрыть позицию
#      в той же свече (аналогично — уровень применяется со следующей);
#   6. выгодный для стратегии сценарий не выбирается никогда: защитный
#      выход имеет приоритет над отложенным сигнальным выходом;
#   7. стоп не ухудшается: LONG — только вверх, SHORT — только вниз.
#
# ТРИГГЕР BE (ТЗ §5.3): благоприятный экстремум бара достиг прибыли
# trigger_pct (high для LONG / low для SHORT — ранняя защитная
# активация); стоп переносится на цену входа с offset_pct.
#
# БЕЗОПАСНОСТЬ: только stdlib; чистые детерминированные вычисления;
# никаких переходов состояния VPM здесь (только уровни/решения).

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Optional

from historical_backtest.config import BacktestConfig, InstrumentConfig
from historical_backtest.execution_adapter import (
    EXIT_REASON_BREAKEVEN_STOP,
    EXIT_REASON_STOP_LOSS,
    EXIT_REASON_TAKE_PROFIT,
    EXIT_REASON_TRAILING_STOP,
)


@dataclass(frozen=True)
class ProtectiveState:
    """Состояние сопровождения ОДНОЙ открытой позиции (per-instrument)."""

    instrument_id: str
    direction: str
    entry_price: float
    quantity: float
    stop_loss_initial: Optional[float]
    effective_stop: Optional[float]
    trailing_enabled: bool
    trailing_distance_pct: Optional[float]
    trail_extreme: float
    breakeven_enabled: bool
    breakeven_trigger_pct: Optional[float]
    breakeven_offset_pct: Optional[float]
    breakeven_active: bool = False
    breakeven_level: Optional[float] = None
    take_profit_level: Optional[float] = None

    def as_dict(self) -> Mapping:
        return {
            "instrument_id": self.instrument_id,
            "direction": self.direction,
            "entry_price": self.entry_price,
            "quantity": self.quantity,
            "stop_loss_initial": self.stop_loss_initial,
            "effective_stop": self.effective_stop,
            "trailing_enabled": self.trailing_enabled,
            "trailing_distance_pct": self.trailing_distance_pct,
            "trail_extreme": self.trail_extreme,
            "breakeven_enabled": self.breakeven_enabled,
            "breakeven_trigger_pct": self.breakeven_trigger_pct,
            "breakeven_offset_pct": self.breakeven_offset_pct,
            "breakeven_active": self.breakeven_active,
            "breakeven_level": self.breakeven_level,
            "take_profit_level": self.take_profit_level,
        }


@dataclass(frozen=True)
class ProtectiveExitDecision:
    """Решение о защитном выходе на баре (исполняется glue-адаптером по
    VPM.apply)."""

    instrument_id: str
    direction: str
    exit_reason: str
    reference_price: float
    side: str
    level: float
    stop_snapshot: Mapping
    detail: Mapping

    def as_dict(self) -> Mapping:
        return {
            "instrument_id": self.instrument_id,
            "direction": self.direction,
            "exit_reason": self.exit_reason,
            "reference_price": self.reference_price,
            "side": self.side,
            "level": self.level,
            "stop_snapshot": dict(self.stop_snapshot),
            "detail": dict(self.detail),
        }


def _pct_factor(pct: float) -> float:
    return pct / 100.0


def _exit_side(direction: str) -> str:
    return "SELL" if direction == "LONG" else "BUY"


def _stop_reason(state: ProtectiveState) -> str:
    """Детерминированная атрибуция причины срабатывания эффективного
    стопа: причиной считается КОМПОНЕНТ, чей уровень образует текущий
    эффективный стоп (max для LONG / min для SHORT); при равенстве
    уровней приоритет BE > TS > SL."""
    stop = state.effective_stop
    if stop is None:
        return EXIT_REASON_STOP_LOSS
    candidates = []
    if state.stop_loss_initial is not None:
        candidates.append((state.stop_loss_initial,
                           EXIT_REASON_STOP_LOSS, 3))
    if state.trailing_enabled and state.trailing_distance_pct is not None:
        if state.direction == "LONG":
            trail = state.trail_extreme * \
                (1.0 - _pct_factor(state.trailing_distance_pct))
        else:
            trail = state.trail_extreme * \
                (1.0 + _pct_factor(state.trailing_distance_pct))
        candidates.append((trail, EXIT_REASON_TRAILING_STOP, 2))
    if state.breakeven_active and state.breakeven_level is not None:
        candidates.append((state.breakeven_level,
                           EXIT_REASON_BREAKEVEN_STOP, 1))
    tolerance = 1e-9 * max(1.0, abs(stop))
    best = None
    for level, reason, priority in candidates:
        if abs(level - stop) <= tolerance:
            if best is None or priority < best[2]:
                best = (level, reason, priority)
    return best[1] if best is not None else EXIT_REASON_STOP_LOSS


class BacktestStopEngine:
    """Уровни сопровождения позиций и консервативная проверка баров.

    Уровни (ТЗ §5.1/§5.2/§5.3/§5.4):
      LONG:  sl = entry*(1 - sl_pct/100); tp = entry*(1 + tp_pct/100);
             trail = extreme_high*(1 - ts_pct/100);
             be  = entry*(1 + offset/100)
      SHORT: зеркально (sl = entry*(1 + sl_pct/100) и т.д.).
    """

    def __init__(self, config: BacktestConfig) -> None:
        self._config = config
        self._states: "dict[str, ProtectiveState]" = {}
        self._history: "list[Mapping]" = []

    # --- жизненный цикл сопровождения --------------------------------------

    def on_position_opened(self, *, runtime_instance_id: str,
                           instrument: InstrumentConfig,
                           direction: str,
                           entry_price: float,
                           quantity: float) -> ProtectiveState:
        risk = self._config.risk
        if direction == "LONG":
            sl = entry_price * (1.0 - _pct_factor(risk.stop_loss.distance_pct)) \
                if risk.stop_loss.enabled else None
            tp = entry_price * (1.0 + _pct_factor(risk.take_profit.distance_pct)) \
                if risk.take_profit.enabled else None
            be_level = entry_price * \
                (1.0 + _pct_factor(risk.breakeven.offset_pct)) \
                if risk.breakeven.enabled else None
        else:
            sl = entry_price * (1.0 + _pct_factor(risk.stop_loss.distance_pct)) \
                if risk.stop_loss.enabled else None
            tp = entry_price * (1.0 - _pct_factor(risk.take_profit.distance_pct)) \
                if risk.take_profit.enabled else None
            be_level = entry_price * \
                (1.0 - _pct_factor(risk.breakeven.offset_pct)) \
                if risk.breakeven.enabled else None
        state = ProtectiveState(
            instrument_id=instrument.instrument_id,
            direction=direction,
            entry_price=float(entry_price),
            quantity=float(quantity),
            stop_loss_initial=sl,
            effective_stop=sl,
            trailing_enabled=risk.trailing_stop.enabled,
            trailing_distance_pct=(
                risk.trailing_stop.distance_pct
                if risk.trailing_stop.enabled else None),
            trail_extreme=float(entry_price),
            breakeven_enabled=risk.breakeven.enabled,
            breakeven_trigger_pct=(
                risk.breakeven.trigger_pct
                if risk.breakeven.enabled else None),
            breakeven_offset_pct=(
                risk.breakeven.offset_pct
                if risk.breakeven.enabled else None),
            breakeven_active=False,
            breakeven_level=be_level,
            take_profit_level=tp,
        )
        self._states[runtime_instance_id] = state
        self._history.append({
            "event": "PROTECTIVE_STATE_OPENED",
            "runtime_instance_id": runtime_instance_id,
            "state": state.as_dict(),
        })
        return state

    def on_position_closed(self, runtime_instance_id: str) -> Optional[
            ProtectiveState]:
        state = self._states.pop(runtime_instance_id, None)
        if state is not None:
            self._history.append({
                "event": "PROTECTIVE_STATE_CLOSED",
                "runtime_instance_id": runtime_instance_id,
                "state": state.as_dict(),
            })
        return state

    def state_for(self, runtime_instance_id: str) -> Optional[
            ProtectiveState]:
        return self._states.get(runtime_instance_id)

    @property
    def history(self) -> "tuple[Mapping, ...]":
        return tuple(self._history)

    # --- проверка бара (уровни, действовавшие ДО бара) -----------------------

    def check_bar(self, runtime_instance_id: str,
                  bar: Mapping[str, float]) -> Optional[
            ProtectiveExitDecision]:
        state = self._states.get(runtime_instance_id)
        if state is None:
            return None
        open_price = float(bar["open"])
        high = float(bar["high"])
        low = float(bar["low"])
        stop = state.effective_stop
        tp = state.take_profit_level
        if state.direction == "LONG":
            stop_hit = stop is not None and low <= stop
            stop_gap = stop is not None and open_price <= stop
            tp_hit = tp is not None and high >= tp
            tp_gap = tp is not None and open_price >= tp
        else:
            stop_hit = stop is not None and high >= stop
            stop_gap = stop is not None and open_price >= stop
            tp_hit = tp is not None and low <= tp
            tp_gap = tp is not None and open_price <= tp
        if stop_hit:
            # правило 2: гэп — исполнение по OPEN; иначе по стоп-уровню
            reference = open_price if stop_gap else float(stop)
            return ProtectiveExitDecision(
                instrument_id=state.instrument_id,
                direction=state.direction,
                exit_reason=_stop_reason(state),
                reference_price=reference,
                side=_exit_side(state.direction),
                level=float(stop),
                stop_snapshot=state.as_dict(),
                detail={"stop_hit": True, "gap_through_stop": stop_gap,
                        "bar_open": open_price, "bar_high": high,
                        "bar_low": low},
            )
        if tp_hit:
            # лимитная семантика TP: при гэпе за целью исполнение по OPEN
            # (лучше цели); правило 3 уже отработало выше (SL приоритет)
            reference = open_price if tp_gap else float(tp)
            return ProtectiveExitDecision(
                instrument_id=state.instrument_id,
                direction=state.direction,
                exit_reason=EXIT_REASON_TAKE_PROFIT,
                reference_price=reference,
                side=_exit_side(state.direction),
                level=float(tp),
                stop_snapshot=state.as_dict(),
                detail={"tp_hit": True, "gap_through_target": tp_gap,
                        "bar_open": open_price, "bar_high": high,
                        "bar_low": low},
            )
        return None

    # --- обновление сопровождения (применяется СО СЛЕДУЮЩЕЙ свечи) ----------

    def advance_bar(self, runtime_instance_id: str,
                    bar: Mapping[str, float]) -> Optional[ProtectiveState]:
        state = self._states.get(runtime_instance_id)
        if state is None:
            return None
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])
        updated = state
        if state.direction == "LONG":
            extreme = max(state.trail_extreme, high)
            stop = updated.effective_stop
            if updated.trailing_enabled and \
                    updated.trailing_distance_pct is not None:
                candidate = extreme * \
                    (1.0 - _pct_factor(updated.trailing_distance_pct))
                stop = candidate if stop is None else max(stop, candidate)
            if updated.breakeven_enabled and not updated.breakeven_active \
                    and updated.breakeven_trigger_pct is not None:
                profit_pct = (extreme - updated.entry_price) \
                    / updated.entry_price * 100.0
                if profit_pct >= updated.breakeven_trigger_pct:
                    level = updated.breakeven_level
                    if level is not None:
                        stop = level if stop is None else max(stop, level)
                    updated = replace(updated, breakeven_active=True)
            updated = replace(updated, trail_extreme=extreme,
                              effective_stop=stop)
        else:
            extreme = min(state.trail_extreme, low)
            stop = updated.effective_stop
            if updated.trailing_enabled and \
                    updated.trailing_distance_pct is not None:
                candidate = extreme * \
                    (1.0 + _pct_factor(updated.trailing_distance_pct))
                stop = candidate if stop is None else min(stop, candidate)
            if updated.breakeven_enabled and not updated.breakeven_active \
                    and updated.breakeven_trigger_pct is not None:
                profit_pct = (updated.entry_price - extreme) \
                    / updated.entry_price * 100.0
                if profit_pct >= updated.breakeven_trigger_pct:
                    level = updated.breakeven_level
                    if level is not None:
                        stop = level if stop is None else min(stop, level)
                    updated = replace(updated, breakeven_active=True)
            updated = replace(updated, trail_extreme=extreme,
                              effective_stop=stop)
        self._states[runtime_instance_id] = updated
        del close
        return updated


__all__ = [
    "ProtectiveState",
    "ProtectiveExitDecision",
    "BacktestStopEngine",
]
