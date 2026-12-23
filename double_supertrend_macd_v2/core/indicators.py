# -*- coding: utf-8 -*-
"""
Индикаторы double_supertrend_macd_v2: Supertrend (TradingView-совместимый), MACD, Wilder ATR.

Батч-реализации взяты из V1 (double_supertrend_macd) БЕЗ изменения математики:
расчёты выполняются только по закрытым свечам, заглядывания в будущее нет.
Соответствие эталонной формуле проверено тестами (tests/test_v2.py) и
микро-проверкой против ручного расчёта.
"""
import numpy as np
import pandas as pd


def wilder_atr(high, low, close, length):
    """ATR по методу Уайлдера (эквивалент ta.atr в TradingView):
    TR[0] = high[0]-low[0]; ATR seed = SMA(TR, length); далее
    ATR[i] = (ATR[i-1]*(length-1) + TR[i]) / length.
    Возвращает numpy array с NaN до длины length."""
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = len(c)
    tr = np.empty(n, dtype=float)
    if n == 0:
        return tr
    tr[0] = h[0] - l[0]
    if n > 1:
        pc = c[:-1]
        tr[1:] = np.maximum.reduce([h[1:] - l[1:], np.abs(h[1:] - pc), np.abs(l[1:] - pc)])
    atr = np.full(n, np.nan)
    if n >= length:
        atr[length - 1] = tr[:length].mean()
        k = 1.0 / length
        for i in range(length, n):
            atr[i] = atr[i - 1] * (1.0 - k) + tr[i] * k
    return atr


def supertrend(high, low, close, atr_length, factor):
    """Supertrend, семантика TradingView (ta.supertrend).

    Возвращает (line, direction):
      line      — numpy array, значение линии Supertrend;
      direction — numpy array значений 'up'/'down';
                  'up' соответствует direction=-1 в Pine (линия под ценой),
                  переключение из 'down' в 'up' = появление Up Arrow.

    Алгоритм:
      базовые полосы:  upper = hl2 + factor*ATR,  lower = hl2 - factor*ATR
      финальные полосы «защёлкиваются»: нижняя может только расти
      (сброс вниз — если close[1] пробил её сверху), верхняя — только падать
      (сброс вверх — если close[1] пробил её снизу).
      направление: close > prev_final_upper -> 'up'; close < prev_final_lower -> 'down';
      иначе сохраняется прежнее; дополнительная поправка по текущим финальным
      полосам (как в эталонной реализации Pine).
    """
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = len(c)
    atr = wilder_atr(h, l, c, atr_length)
    hl2 = (h + l) / 2.0
    fub = hl2 + factor * atr          # базовая верхняя
    flb = hl2 - factor * atr          # базовая нижняя

    line = np.full(n, np.nan)
    direction = np.full(n, np.nan, dtype=object)
    fu = np.full(n, np.nan)           # финальная верхняя
    fl = np.full(n, np.nan)           # финальная нижняя

    for i in range(n):
        if np.isnan(atr[i]):
            continue
        if i == 0 or np.isnan(fu[i - 1]):
            # первая свеча с доступным ATR: seed как в Pine (direction := 1, т.е. 'down')
            fu[i] = fub[i]
            fl[i] = flb[i]
            direction[i] = "down"
            line[i] = fu[i]
            continue

        # защёлкивание финальных полос (правило ratchet)
        fl[i] = flb[i] if (flb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        fu[i] = fub[i] if (fub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]

        # направление: сравнение с финальными полосами ПРЕДЫДУЩЕЙ свечи
        if c[i] > fu[i - 1]:
            direction[i] = "up"
        elif c[i] < fl[i - 1]:
            direction[i] = "down"
        else:
            direction[i] = direction[i - 1]
            # поправка по текущим финальным полосам (эталон Pine)
            if direction[i] == "up" and c[i] < fl[i]:
                direction[i] = "down"
            elif direction[i] == "down" and c[i] > fu[i]:
                direction[i] = "up"

        line[i] = fl[i] if direction[i] == "up" else fu[i]

    return line, direction


def ema(values, span):
    """EMA с adjust=False (рекурсивная, seed = первое значение), NaN до накопления span значений."""
    s = pd.Series(np.asarray(values, dtype=float))
    out = s.ewm(span=span, adjust=False).mean()
    out[:span - 1] = np.nan
    return out.to_numpy()


def macd(close, fast, slow, signal):
    """MACD: линия = EMA(fast) - EMA(slow); сигнальная = EMA(signal) от линии MACD.
    Возвращает (macd_line, signal_line) как numpy arrays с NaN в зоне прогрева.

    ВАЖНО (совместимость с V1): сигнальная EMA строится по ДОСТУПНЫМ значениям
    линии (первое валидное значение линии = seed сигнальной EMA)."""
    c = np.asarray(close, dtype=float)
    ef = ema(c, fast)
    es = ema(c, slow)
    line = ef - es
    sig = np.full(len(c), np.nan)
    valid = ~np.isnan(line)
    if valid.sum() > 0:
        sig_vals = ema(line[valid], signal)
        sig[valid] = sig_vals
    return line, sig
