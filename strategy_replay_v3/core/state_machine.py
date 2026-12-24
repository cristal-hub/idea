# -*- coding: utf-8 -*-
"""
Последовательный автомат состояний входа double_supertrend_macd_v2 (ТЗ §4).

Состояния:
  WAIT_MST     — покупки запрещены, ждём переключение МСТ вниз->вверх;
  WAIT_MACD    — МСТ разрешил поиск; ждём пересечение MACD вверх;
  ARMED        — готовность к покупке; ждём НОВОЕ переключение БСТ вверх;
  IN_POSITION  — позиция открыта; новые сигналы входа игнорируются;
  после закрытия позиции автомат уходит в WAIT_MST с блокировкой цикла:
  следующая покупка разрешается только после нового цикла МСТ (вниз -> вверх).

Правила переходов:
  * MACD cross up:  WAIT_MACD -> ARMED; повторный cross up после отмены —
    снова ARMED (ТЗ §4 состояние 2);
  * MACD cross down в ARMED: -> WAIT_MACD, разрешение МСТ сохраняется;
  * МСТ flip down: из WAIT_MACD/ARMED — ПОЛНЫЙ сброс -> WAIT_MST;
  * БСТ должен именно СФОРМИРОВАТЬ новый flip вверх (переход вниз->вверх);
    просто «быть вверх» недостаточно: если БСТ уже был вверх до готовности
    MACD, автомат не покупает и ждёт нового цикла БСТ (вниз, затем вверх);
  * если MACD и БСТ переключились вверх на одном событии (одна свеча/тик),
    вход разрешён — события обрабатываются в порядке МСТ -> MACD -> БСТ;
  * после закрытия позиции вход заблокирован до нового цикла МСТ.
"""
from enum import Enum

WAIT_MST = "WAIT_MST"
WAIT_MACD = "WAIT_MACD"
ARMED = "ARMED"
IN_POSITION = "IN_POSITION"


class EntryStateMachine:
    """Автомат формирования входа. События поступают от движка в
    хронологическом порядке (закрытые свечи в CLOSED_BAR, тики в INTRABAR).

    Внутри одного момента времени события обрабатываются в фиксированном
    причинном порядке: МСТ, затем MACD, затем БСТ (ТЗ §5)."""

    def __init__(self):
        self.state = WAIT_MST
        self.mst_dir = None            # последнее известное направление МСТ
        self.macd_state = None         # 'above'/'below'/None — положение MACD
        self.cycle_locked = False      # True после закрытия позиции до нового цикла МСТ
        self.in_cycle_lock = False     # автомат ждёт нового цикла после выхода

    # --------------------------------------------------------------- #
    def on_mst_flip(self, direction, notify=None):
        """Направление МСТ изменилось: 'up' (вниз->вверх) или 'down' (вверх->вниз)."""
        before = self.state
        self.mst_dir = direction
        decision = "observed"
        if direction == "up":
            if self.state in (WAIT_MST,):
                self.state = ARMED if self.macd_state == "above" else WAIT_MACD
                self.cycle_locked = False
                decision = "gate_open"
            elif self.state == IN_POSITION:
                decision = "ignored_in_position"
            # WAIT_MACD/ARMED не могут получить flip up без промежуточного
            # flip down (тот уже сбросил бы их в WAIT_MST)
        else:  # down
            if self.state in (WAIT_MACD, ARMED):
                self.state = WAIT_MST
                decision = "full_reset"
            elif self.state == WAIT_MST:
                decision = "stays_waiting"
            elif self.state == IN_POSITION:
                decision = "ignored_in_position"
        if notify is not None:
            notify("MST", f"flip_{direction}", before, self.state, decision)
        return decision

    def on_macd_cross(self, direction, notify=None):
        """Пересечение MACD сигнальной линии: 'up' (снизу вверх) или 'down'."""
        before = self.state
        self.macd_state = "above" if direction == "up" else "below"
        decision = "observed"
        if direction == "up":
            if self.state == WAIT_MACD:
                self.state = ARMED
                decision = "armed"
            elif self.state == IN_POSITION:
                decision = "ignored_in_position"
            # повторный cross up в ARMED невозможен (cross down уже сбросил бы в WAIT_MACD)
        else:  # down
            if self.state == ARMED:
                self.state = WAIT_MACD
                decision = "disarmed_keep_mst"
            elif self.state == IN_POSITION:
                decision = "ignored_in_position"
        if notify is not None:
            notify("MACD", f"cross_{direction}", before, self.state, decision)
        return decision

    # --------------------------------------------------------------- #
    def evaluate_bst_flip_up(self, position_open, in_window):
        """Оценка НОВОГО переключения БСТ вверх. Ничего не меняет; возвращает
        (decision, flags). Решение о входе исполняет движок (исполнение по
        следующей доступной цене), затем вызывает on_entry()/on_exit()."""
        flags = {
            "mst_up": self.mst_dir == "up",
            "macd_armed": self.state == ARMED,
            "position_open": bool(position_open) or self.state == IN_POSITION,
            "cycle_locked": bool(self.cycle_locked),
            "in_window": bool(in_window),
            "machine_state": self.state,
        }
        # мст разрешил (автомат прошёл WAIT_MST) = автомат НЕ в WAIT_MST
        flags["mst_gate_open"] = self.state in (WAIT_MACD, ARMED, IN_POSITION)
        reasons = []
        if not flags["in_window"]:
            reasons.append("out_of_window")
        if not flags["mst_gate_open"]:
            reasons.append("mst_gate_closed")
        if not flags["macd_armed"]:
            reasons.append("macd_not_armed")
        if flags["position_open"]:
            reasons.append("position_open")
        if flags["cycle_locked"]:
            reasons.append("cycle_used")
        approved = (
            flags["in_window"]
            and self.state == ARMED
            and not flags["position_open"]
            and not flags["cycle_locked"]
        )
        decision = "enter" if approved else "reject"
        return decision, reasons, flags

    def on_entry(self):
        self.state = IN_POSITION

    def on_exit(self):
        self.state = WAIT_MST
        self.cycle_locked = True   # тот же цикл МСТ использован; ждём вниз->вверх
