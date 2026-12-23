# -*- coding: utf-8 -*-
"""
Инкрементальные (потоковые) состояния индикаторов для INTRABAR-режима.

Каждый класс математически ИДЕНТИЧЕН батч-реализации из core.indicators
(равенство проверяется тестом на случайном блуждании и на реальных данных):
  * после каждой ЗАКРЫТОЙ свечи вызывается update(candle) — состояние
    совпадает с батч-расчётом на этой свече;
  * для формирующейся свечи вызывается tentative(candle) — возвращает
    (line, direction / line, signal) БЕЗ изменения состояния. Предварительный
    пересчёт выполняется относительно состояния последней закрытой свечи,
    формирующаяся минута НЕ считается отдельной минутной свечой.
"""
import numpy as np


class WilderAtrInc:
    """Wilder ATR (эквивалент ta.atr)."""

    def __init__(self, length):
        self.length = int(length)
        self.tr_history = []       # первые length значений TR для seed
        self.value = None          # текущий ATR (None = прогрев)
        self.prev_close = None

    def _tr(self, o, h, l, c):
        if self.prev_close is None:
            return h - l
        return max(h - l, abs(h - self.prev_close), abs(l - self.prev_close))

    def update(self, o, h, l, c):
        tr = self._tr(o, h, l, c)
        if self.value is None:
            self.tr_history.append(tr)
            if len(self.tr_history) == self.length:
                self.value = float(np.mean(self.tr_history))
        else:
            k = 1.0 / self.length
            self.value = self.value * (1.0 - k) + tr * k
        self.prev_close = c
        return self.value

    def copy_state(self):
        s = WilderAtrInc(self.length)
        s.tr_history = list(self.tr_history)
        s.value = self.value
        s.prev_close = self.prev_close
        return s


class SupertrendInc:
    """Supertrend (семантика TradingView), потоковая версия.

    Состояние: prev_final_upper, prev_final_lower, prev_direction, prev_close,
    ATR-подсостояние. Метод update() соответствует одному шагу батч-функции."""
    DOWN = "down"
    UP = "up"

    def __init__(self, atr_length, factor):
        self.atr_length = int(atr_length)
        self.factor = float(factor)
        self.atr = WilderAtrInc(self.atr_length)
        self.prev_fu = None        # финальная верхняя предыдущей свечи
        self.prev_fl = None        # финальная нижняя предыдущей свечи
        self.prev_dir = None       # направление предыдущей свечи
        self.prev_close = None     # close предыдущей свечи
        self.ready = False         # False, пока ATR в прогреве

    def _step(self, atr_val, o, h, l, c):
        """Один шаг алгоритма для свечи (o,h,l,c) при известном ATR и состоянии.
        Возвращает (line, direction, fu, fl) — НЕ меняет состояние."""
        if atr_val is None:
            return None, None, None, None
        hl2 = (h + l) / 2.0
        fub = hl2 + self.factor * atr_val
        flb = hl2 - self.factor * atr_val
        if not self.ready:
            # первая свеча с доступным ATR: seed как в Pine (direction := down)
            fu, fl = fub, flb
            direction = self.DOWN
            line = fu
            return line, direction, fu, fl
        # защёлкивание финальных полос
        fl = flb if (flb > self.prev_fl or self.prev_close < self.prev_fl) else self.prev_fl
        fu = fub if (fub < self.prev_fu or self.prev_close > self.prev_fu) else self.prev_fu
        # направление по финальным полосам ПРЕДЫДУЩЕЙ свечи
        if c > self.prev_fu:
            direction = self.UP
        elif c < self.prev_fl:
            direction = self.DOWN
        else:
            direction = self.prev_dir
            if direction == self.UP and c < fl:
                direction = self.DOWN
            elif direction == self.DOWN and c > fu:
                direction = self.UP
        line = fl if direction == self.UP else fu
        return line, direction, fu, fl

    def update(self, o, h, l, c):
        """Закрытие свечи: состояние сдвигается. Возвращает (line, direction)."""
        atr_val = self.atr.update(o, h, l, c)
        line, direction, fu, fl = self._step(atr_val, o, h, l, c)
        if direction is not None:
            if not self.ready:
                self.ready = True
            self.prev_fu = fu
            self.prev_fl = fl
            self.prev_dir = direction
            self.prev_close = c
        return line, direction

    def tentative(self, o, h, l, c):
        """Предварительный расчёт формирующейся свечи БЕЗ изменения состояния.
        Считается относительно состояния последней закрытой свечи; ATR
        формирующейся свечи тоже пересчитывается предварительно (TR текущей
        формирующейся свечи включается в рекурсию Уайлдера на черновой основе)."""
        atr_t = self._tentative_atr(o, h, l, c)
        line, direction, fu, fl = self._step(atr_t, o, h, l, c)
        return line, direction

    def _tentative_atr(self, o, h, l, c):
        pc = self.atr.prev_close
        tr = (h - l) if pc is None else max(h - l, abs(h - pc), abs(l - pc))
        if self.atr.value is None:
            hist = list(self.atr.tr_history) + [tr]
            if len(hist) >= self.atr.length:
                return float(np.mean(hist[:self.atr.length] if len(hist) > self.atr.length else hist))
            return None
        k = 1.0 / self.atr.length
        return self.atr.value * (1.0 - k) + tr * k

    def _snapshot(self):
        s = SupertrendInc(self.atr_length, self.factor)
        s.atr = self.atr.copy_state()
        s.prev_fu = self.prev_fu
        s.prev_fl = self.prev_fl
        s.prev_dir = self.prev_dir
        s.prev_close = self.prev_close
        s.ready = self.ready
        return s


class MacdInc:
    """MACD (fast/slow/signal), потоковая версия, идентичен батч-реализации.

    Особенности (совместимость с V1):
      * рекурсии EMA fast/slow идут с первой свечи (adjust=False), линия
        считается валидной с индекса slow-1;
      * сигнальная EMA строится ТОЛЬКО по валидным значениям линии (seed =
        первое валидное значение), но её ЗНАЧЕНИЕ скрыто (NaN) для первых
        signal-1 валидных значений линии — как в батч-реализации (маска
        out[:span-1] у pandas ewm), при этом рекурсия идёт по скрытым значениям."""

    def __init__(self, fast, slow, signal):
        self.fast = int(fast)
        self.slow = int(slow)
        self.signal = int(signal)
        self.af = 2.0 / (self.fast + 1.0)
        self.as_ = 2.0 / (self.slow + 1.0)
        self.asig = 2.0 / (self.signal + 1.0)
        self.ema_fast = None
        self.ema_slow = None
        self.count = 0             # сколько свечей обработано (0-based индекс текущей)
        self.line_valid_count = 0  # сколько ВАЛИДНЫХ значений линии обработано
        self.ema_sig = None        # рекурсия сигнальной EMA (внутреннее состояние)

    def _sig_visible(self):
        return self.line_valid_count >= self.signal

    def update(self, o, h, l, c):
        """Закрытие свечи. Возвращает (macd_line, signal_line) — NaN/None в прогреве."""
        c = float(c)
        if self.ema_fast is None:
            self.ema_fast = c
            self.ema_slow = c
        else:
            self.ema_fast += self.af * (c - self.ema_fast)
            self.ema_slow += self.as_ * (c - self.ema_slow)
        idx = self.count
        self.count += 1
        line = None
        sig = None
        if idx >= self.slow - 1:
            line = self.ema_fast - self.ema_slow
            if self.ema_sig is None:
                self.ema_sig = line       # seed по первому валидному значению линии
            else:
                self.ema_sig += self.asig * (line - self.ema_sig)
            self.line_valid_count += 1
            if self._sig_visible():
                sig = self.ema_sig
        return (line, sig)

    def tentative(self, o, h, l, c):
        """Предварительный расчёт по формирующейся свече без изменения состояния.
        Возвращает (macd_line, signal_line) или (None, None). Маска видимости
        сигнальной учитывает формирующуюся свечу как (+1) валидное значение."""
        c = float(c)
        ef = self.ema_fast if self.ema_fast is not None else c
        es = self.ema_slow if self.ema_slow is not None else c
        ef_t = c if self.ema_fast is None else ef + self.af * (c - ef)
        es_t = c if self.ema_slow is None else es + self.as_ * (c - es)
        idx = self.count          # индекс формирующейся свечи
        line = None
        sig = None
        if idx >= self.slow - 1:
            line = ef_t - es_t
            j_new = self.line_valid_count + 1   # формирующаяся была бы следующим валидным
            if self.ema_sig is None:
                # формирующаяся стала бы первым валидным значением линии
                if j_new >= self.signal:
                    sig = line
            else:
                y = self.ema_sig + self.asig * (line - self.ema_sig)
                if j_new >= self.signal:
                    sig = y
        return line, sig

    def copy_state(self):
        s = MacdInc(self.fast, self.slow, self.signal)
        s.ema_fast = self.ema_fast
        s.ema_slow = self.ema_slow
        s.count = self.count
        s.signal_ready = self.signal_ready
        s.ema_sig = self.ema_sig
        return s
