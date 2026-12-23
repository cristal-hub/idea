# -*- coding: utf-8 -*-
"""
Стратегия double_supertrend_macd (Samsung-V4-CORE).

Логика входа (ТЗ §3), LONG:
  Условие 1 (триггер): медленный Supertrend совершил новое переключение
     из нисходящего состояния в восходящее (Up Arrow).
  Условие 2: быстрый Supertrend на момент сигнала находится в восходящем
     состоянии (его Up Arrow на этой же свече не требуется).
  Условие 3: MACD выше сигнальной линии (пересечение могло быть раньше).

Сигнал медленного Supertrend одноразовый: без подтверждений на этой же свече —
пропуск, повторный вход возможен только после следующего переключения вверх.
Шорты запрещены. Все значения индикаторов — по закрытым свечам, без заглядывания
в будущее.
"""
import numpy as np

from core.indicators import supertrend, macd


class DoubleSupertrendMacdStrategy:
    name = "double_supertrend_macd"

    def compute_indicators(self, df, cfg):
        h = df["high"].to_numpy(dtype=float)
        l = df["low"].to_numpy(dtype=float)
        c = df["close"].to_numpy(dtype=float)

        st_line, st_dir = supertrend(h, l, c, int(cfg["st_slow_atr_length"]), float(cfg["st_slow_factor"]))
        ft_line, ft_dir = supertrend(h, l, c, int(cfg["st_fast_atr_length"]), float(cfg["st_fast_factor"]))
        m_line, m_sig = macd(c, int(cfg["macd_fast"]), int(cfg["macd_slow"]), int(cfg["macd_signal"]))

        n = len(c)
        up_flip = np.zeros(n, dtype=bool)     # переключение медленного ST вниз->вверх
        fast_up = np.zeros(n, dtype=bool)
        macd_bull = np.zeros(n, dtype=bool)
        for i in range(1, n):
            up_flip[i] = (st_dir[i] == "up" and st_dir[i - 1] == "down")
        for i in range(n):
            fast_up[i] = (ft_dir[i] == "up")
            macd_bull[i] = (not np.isnan(m_line[i])) and (not np.isnan(m_sig[i])) and (m_line[i] > m_sig[i])

        return {
            "st_slow_line": st_line, "st_slow_dir": st_dir,
            "st_fast_line": ft_line, "st_fast_dir": ft_dir,
            "macd_line": m_line, "macd_signal": m_sig,
            "up_flip_slow": up_flip, "fast_up": fast_up, "macd_bull": macd_bull,
        }

    # алиасы для реестра/совместимости
    compute = compute_indicators
