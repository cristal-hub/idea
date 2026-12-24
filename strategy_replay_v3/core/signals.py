# -*- coding: utf-8 -*-
"""Общий обработчик сигналов МСТ/MACD/БСТ для обоих движков.

Гарантирует одинаковую семантику автомата и журналирования:
  * внутри одного момента времени события обрабатываются в фиксированном
    причинном порядке: МСТ -> MACD -> БСТ (ТЗ §5);
  * пересечение MACD: две категории — выше сигнальной (line > signal) и
    не выше (line <= signal); переход не_выше -> выше = пересечение вверх
    (предыдущее значение ниже ИЛИ равно, текущее выше — ТЗ §4);
    переход выше -> не_выше = пересечение вниз;
  * потенциальный сигнал БСТ вверх журналируется ВСЕГДА (покупка или
    отказ с причиной — ТЗ §9), молча пропускать сигналы запрещено.
"""
from core.state_machine import EntryStateMachine


class SignalProcessor:
    def __init__(self, journal):
        self.sm = EntryStateMachine()
        self.journal = journal
        self.last_mst_up_time = None   # время последнего переключения МСТ вверх
        self.last_arm_time = None      # время последнего «вооружения» MACD

    # ------------------------------------------------------------------ #
    def mst_initial(self, direction):
        """Первое валидное направление МСТ (без события flip)."""
        self.sm.mst_dir = direction

    def mst(self, t, price, prev_dir, cur_dir, comment="переключение медленного Supertrend"):
        ev = "flip_up" if cur_dir == "up" else "flip_down"
        self.sm.on_mst_flip(cur_dir, notify=lambda ind, e, mb, ma, d, _ev=ev, _p=prev_dir, _c=cur_dir:
                            self.journal.log_event(t, ind, _ev, _p, _c, mb, ma, price, d, comment))
        if cur_dir == "up":
            self.last_mst_up_time = t
        else:
            self.last_mst_up_time = None

    def macd(self, t, price, prev_line, prev_sig, line, sig):
        rel_prev = "above" if prev_line > prev_sig else "not_above"
        rel_cur = "above" if line > sig else "not_above"
        self.macd_rel(t, price, rel_prev, rel_cur)

    def macd_rel(self, t, price, rel_prev, rel_cur):
        """Пересечение по категориям относительного положения MACD."""
        if rel_prev == rel_cur:
            return
        cross = "up" if rel_cur == "above" else "down"
        dec = self.sm.on_macd_cross(
            cross, notify=lambda ind, e, mb, ma, d, _c=cross:
            self.journal.log_event(t, ind, f"cross_{_c}",
                                   "below" if _c == "up" else "above",
                                   "above" if _c == "up" else "below",
                                   mb, ma, price, d,
                                   "пересечение MACD сигнальной линии"))
        if cross == "up":
            self.last_arm_time = t
        else:
            self.last_arm_time = None

    def bst(self, t, price, prev_dir, cur_dir, st_line, in_window, position_open,
            entry_handler, exec_comment):
        """Новые переключения быстрого Supertrend. st_line — значение линии МСТ,
        известное в момент решения (для первоначального стопа)."""
        if cur_dir == "up":
            decision, reasons, flags = self.sm.evaluate_bst_flip_up(position_open, in_window)
            machine_before = flags["machine_state"]
            if decision == "enter":
                self.journal.log_bst_signal(
                    t, price, 1, "approved_pending_execution", flags, [],
                    self.sm.state, exec_comment)
                self.journal.log_event(t, "BST", "flip_up", prev_dir, cur_dir,
                                       machine_before, self.sm.state, price, "enter",
                                       "сигнал БСТ вверх при готовности")
                entry_handler(t, {
                    "mst": self.last_mst_up_time, "macd": self.last_arm_time, "bst": t,
                }, st_line, price)
            else:
                self.journal.log_bst_signal(t, price, 0, "rejected", flags, reasons,
                                            self.sm.state,
                                            "потенциальный сигнал БСТ вверх пропущен")
                self.journal.log_event(t, "BST", "flip_up", prev_dir, cur_dir,
                                       machine_before, self.sm.state, price, "reject",
                                       "+".join(reasons))
        else:
            self.journal.log_event(t, "BST", "flip_down", prev_dir, cur_dir,
                                   self.sm.state, self.sm.state, price, "observed",
                                   "переключение быстрого Supertrend вниз")
