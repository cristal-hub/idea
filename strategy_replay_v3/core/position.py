# -*- coding: utf-8 -*-
"""Сопровождение открытой позиции double_supertrend_macd_v2 (ТЗ §8).

Параметры сохранены от вариантов A и B предыдущего исследования:
  A: активация безубытка +0,14%, уровень стопа БУ +0,14% от входа,
     активация трейлинга +0,24%, шаг 0,5%, отступ 0,4%;
  B: активация безубытка +0,30%, уровень стопа БУ +0,14% от входа,
     активация трейлинга +0,40%, шаг 0,5%, отступ 0,4%.

Общие правила:
  * первоначальный стоп = значение линии МСТ, известное в момент решения
    о покупке; если он на уровне цены покупки или выше — вход отклоняется
    (проверяется движком);
  * стоп двигается только вверх;
  * ступенчатый трейлинг: пороги вход*(1+act + k*step), k=0,1,2,...;
    при достижении очередного порога стоп пересчитывается как
    max_цена * (1 - отступ) с округлением вниз до шага цены;
  * новый стоп не исполняется задним числом: в CLOSED_BAR действует со
    следующей свечи, в INTRABAR — после события установки;
  * гэп через стоп: выход по первой доступной цене.
"""
from core.execution import round_step


class Position:
    """Открытая виртуальная позиция LONG."""

    def __init__(self, cfg, signal_times, signal_price, entry_time, entry_ref,
                 entry_exec, qty, initial_stop):
        """signal_times: dict {mst, macd, bst} — метки времени цепочки сигналов;
        signal_price: цена в момент сигнала БСТ."""
        self.cfg = cfg
        self.signal_time = signal_times
        self.signal_price = float(signal_price)
        self.entry_time = entry_time
        self.entry_ref = float(entry_ref)
        self.entry_exec = float(entry_exec)
        self.qty = int(qty)
        self.initial_stop = float(initial_stop)
        self.stop = float(initial_stop)
        self.stop_source = "initial_stop"
        self.max_price = float(entry_exec)
        self.max_time = entry_time
        self.be_active = False
        self.be_time = None
        self.be_level = round_step(entry_exec * (1.0 + cfg["be_stop_level_pct"]),
                                   cfg["minstep"], False, cfg.get("decimals", 2))
        self.trail_active = False
        self.trail_time = None
        self.trail_k = 0
        self.trail_stop = None
        self.comm_buy = entry_exec * qty * cfg["fee_side"]
        self.slip_buy = (entry_exec - entry_ref) * qty

    # --------------------------------------------------------------- #
    def update_protections(self, price_extreme, t):
        """Обновление максимума, активаций БУ/трейлинга и итогового стопа
        по достигнутому экстремуму (high закрытой свечи в CLOSED_BAR или
        цена тика в INTRABAR). Вызывается ПОСЛЕ проверки стопа за этот
        момент — новый стоп действует со следующего момента.

        Возвращает список (new_stop, source) фактических повышений стопа."""
        cfg = self.cfg
        changes = []
        if price_extreme > self.max_price:
            self.max_price = float(price_extreme)
            self.max_time = t

        e = self.entry_exec
        if not self.be_active and price_extreme >= e * (1.0 + cfg["be_activation_pct"]):
            self.be_active = True
            self.be_time = t

        prev_k = self.trail_k
        step = cfg["trail_step_pct"]
        act = cfg["trail_activation_pct"]
        while price_extreme >= e * (1.0 + act + step * self.trail_k):
            self.trail_k += 1
            if not self.trail_active:
                self.trail_active = True
                self.trail_time = t
        if self.trail_k > prev_k:
            self.trail_stop = round_step(self.max_price * (1.0 - cfg["trail_offset_pct"]),
                                         cfg["minstep"], False, cfg.get("decimals", 2))

        # итоговый стоп: max(текущий, безубыток, трейлинг) — только вверх
        new_stop = self.stop
        new_src = self.stop_source
        if self.be_active and self.be_level > new_stop:
            new_stop, new_src = self.be_level, "breakeven"
        if self.trail_stop is not None and self.trail_stop > new_stop:
            new_stop, new_src = self.trail_stop, "trailing"
        if new_stop > self.stop:
            self.stop = new_stop
            self.stop_source = new_src
            changes.append((new_stop, new_src))
        return changes

    # --------------------------------------------------------------- #
    def close_costs(self, exit_ref, exit_exec):
        """Издержки и результат закрытия (ТЗ §7, net_pnl)."""
        sell_fee = exit_exec * self.qty * self.cfg["fee_side"]
        sell_slip = (exit_ref - exit_exec) * self.qty
        gross = (exit_exec - self.entry_exec) * self.qty
        net = gross - self.comm_buy - sell_fee
        return {
            "sell_fee": sell_fee, "sell_slip": sell_slip,
            "gross": gross, "net": net,
        }
