# -*- coding: utf-8 -*-
"""Исполнение и оценка движения после входа (ТЗ Stage 8 п.3.1, 3.3).

Правила (фиксированы заранее):
- Сигнал формируется ТОЛЬКО после закрытия 15m свечи. Фактическое время
  закрытия бара = open + 15 минут (бар [open, open+15)).
- Вход — на открытии СЛЕДУЮЩЕЙ доступной 5m свечи (первая 5m свеча с
  временем открытия >= времени закрытия сигнальной) в ТОМ ЖЕ торговом дне.
  Через ночь вход невозможен; вход по цене закрытия сигнальной свечи
  запрещён (проверяется тестами).
- Цена закрытия сигнальной свечи НЕ считается гарантированной ценой
  исполнения: base = фактическое 5m открытие.
- Горизонты 15/30/60/120/240 минут от входа: выход по ОТКРЫТИЮ 5m свечи,
  время открытия которой равно entry_dt + horizon. Если такой свечи нет
  (перерыв сессии MOEX, конец дня) — наблюдение помечается incomplete
  (не додумывается, не подменяется результатом до конца дня).
- MFE/MAE горизонта — по 5m свечам от бара входа до бара выхода
  (включительно до бара ПЕРЕД выходным), нормируются на base.
- Отдельный результат ДО КОНЦА ТОРГОВОЙ СЕССИИ: выход по закрытию последней
  5m свечи того же дня; позиции через ночь не переносятся.
- Покрытие издержек: be_price = base * be_ratio; различаются «по максимуму
  свечи» (достижимость) и «по закрытию» (реализуемость).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import core


class ExecIndex:
    """Индекс 5m свечей для поиска входов и горизонтов."""

    def __init__(self, c5: pd.DataFrame):
        self.dt = c5["dt"].values.astype("datetime64[ns]")
        self.open = c5["open"].values.astype(float)
        self.high = c5["high"].values.astype(float)
        self.low = c5["low"].values.astype(float)
        self.close = c5["close"].values.astype(float)
        self.day = core.day_index(c5["dt"])
        self.n = len(c5)
        # последний бар каждого торгового дня
        self.last_of_day = pd.Series(np.arange(self.n), index=self.day)\
            .groupby(level=0).max().to_dict()
        self._day_start = {}
        for d, last in self.last_of_day.items():
            self._day_start[d] = int(np.searchsorted(self.day, d))

    def resolve_entry(self, close_time: np.datetime64, sig_day: int):
        """Первое 5m открытие >= close_time в том же торговом дне.

        Возвращает (idx5, base, entry_dt) или (None, None, None).
        """
        j = int(np.searchsorted(self.dt, close_time, side="left"))
        if j >= self.n:
            return None, None, None
        if self.day[j] != sig_day:
            return None, None, None
        return j, float(self.open[j]), self.dt[j]

    def horizon_exit(self, j0: int, horizon_min: int):
        """Бар выхода для горизонта: 5m бар с открытием РОВНО entry_dt + h.

        Возвращает (j_exit, complete). complete=False, если бара нет
        (перерыв/конец дня) или он в другом дне — наблюдение incomplete.
        """
        tgt = self.dt[j0] + np.timedelta64(horizon_min, "m")
        j = int(np.searchsorted(self.dt, tgt, side="left"))
        if j >= self.n or self.dt[j] != tgt or self.day[j] != self.day[j0]:
            return (min(j, self.n - 1), False)
        return (j, True)

    def day_exit(self, j0: int):
        """Выход до конца торговой сессии: закрытие последней 5m свечи дня."""
        j_last = int(self.last_of_day[self.day[j0]])
        return j_last


def evaluate_entry(ex: ExecIndex, j0: int, cost, horizons: list) -> dict:
    """Полная оценка одного входа: по всем горизонтам + до конца сессии.

    Все доходности в % от base (5m открытие входа, без проскальзывания);
    net — мультипликативные издержки обеих сторон; MFE/MAE — по high/low
    5m свечей окна; время — астрономические минуты от входа.
    """
    base = ex.open[j0]
    entry_dt = ex.dt[j0]
    day = ex.day[j0]
    be = base * cost.be_ratio
    row: dict = {"entry_base": base, "entry_dt": entry_dt, "entry_day": int(day),
                 "entry_idx5": int(j0)}
    for h in horizons:
        tag = str(h)
        j_exit, complete = ex.horizon_exit(j0, h)
        if not complete:
            row[f"complete_{tag}"] = False
            row[f"gross_{tag}"] = np.nan
            row[f"net_{tag}"] = np.nan
            row[f"mfe_{tag}"] = np.nan
            row[f"mae_{tag}"] = np.nan
            row[f"t_mfe_{tag}"] = np.nan
            row[f"t_mae_{tag}"] = np.nan
            row[f"cover_high_{tag}"] = False
            row[f"cover_close_{tag}"] = False
            row[f"t_cover_high_{tag}"] = np.nan
            row[f"t_cover_close_{tag}"] = np.nan
            continue
        # окно наблюдения: бары входа .. бар ПЕРЕД выходным (выход по его open)
        sl = slice(j0, j_exit)
        H = ex.high[sl]
        L = ex.low[sl]
        C = ex.close[sl]
        DT = ex.dt[sl]
        imfe = int(np.argmax(H))
        imae = int(np.argmin(L))
        exit_px = ex.open[j_exit]
        row[f"complete_{tag}"] = True
        row[f"gross_{tag}"] = (exit_px / base - 1.0) * 100.0
        row[f"net_{tag}"] = cost.net_ret(base, exit_px) * 100.0
        row[f"mfe_{tag}"] = (H[imfe] / base - 1.0) * 100.0
        row[f"mae_{tag}"] = (L[imae] / base - 1.0) * 100.0
        row[f"t_mfe_{tag}"] = float((DT[imfe] - entry_dt) / np.timedelta64(1, "m"))
        row[f"t_mae_{tag}"] = float((DT[imae] - entry_dt) / np.timedelta64(1, "m"))
        hi_hit = H >= be
        cl_hit = C >= be
        kh = int(np.argmax(hi_hit)) if hi_hit.any() else -1
        kc = int(np.argmax(cl_hit)) if cl_hit.any() else -1
        row[f"cover_high_{tag}"] = kh >= 0
        row[f"cover_close_{tag}"] = kc >= 0
        row[f"t_cover_high_{tag}"] = (float((DT[kh] - entry_dt) / np.timedelta64(1, "m"))
                                      if kh >= 0 else np.nan)
        row[f"t_cover_close_{tag}"] = (float((DT[kc] - entry_dt) / np.timedelta64(1, "m"))
                                       if kc >= 0 else np.nan)
    # результат до конца торговой сессии
    j_last = ex.day_exit(j0)
    sl = slice(j0, j_last + 1)
    H = ex.high[sl]
    L = ex.low[sl]
    C = ex.close[sl]
    DT = ex.dt[sl]
    imfe = int(np.argmax(H))
    imae = int(np.argmin(L))
    row["day_end_close_dt"] = DT[-1]
    row["gross_day_end"] = (C[-1] / base - 1.0) * 100.0
    row["net_day_end"] = cost.net_ret(base, C[-1]) * 100.0
    row["mfe_day_end"] = (H[imfe] / base - 1.0) * 100.0
    row["mae_day_end"] = (L[imae] / base - 1.0) * 100.0
    row["t_mfe_day_end"] = float((DT[imfe] - entry_dt) / np.timedelta64(1, "m"))
    row["t_mae_day_end"] = float((DT[imae] - entry_dt) / np.timedelta64(1, "m"))
    hi_hit = H >= be
    cl_hit = C >= be
    kh = int(np.argmax(hi_hit)) if hi_hit.any() else -1
    kc = int(np.argmax(cl_hit)) if cl_hit.any() else -1
    row["cover_high_day_end"] = kh >= 0
    row["cover_close_day_end"] = kc >= 0
    row["t_cover_high_day_end"] = (float((DT[kh] - entry_dt) / np.timedelta64(1, "m"))
                                   if kh >= 0 else np.nan)
    row["t_cover_close_day_end"] = (float((DT[kc] - entry_dt) / np.timedelta64(1, "m"))
                                    if kc >= 0 else np.nan)
    row["bars_to_day_end"] = int(j_last - j0)
    return row


def resolve_entries_for_bars(sig15: pd.DataFrame, sig_bars: np.ndarray,
                             ex: ExecIndex) -> dict:
    """Массовое разрешение входов для сигнальных 15m баров.

    Возвращает dict по каждому бару: idx5 (или -1), base, entry_dt, excl
    ('ok' | 'no_next_open_same_day').
    """
    out = {}
    dt15 = sig15["dt"].values.astype("datetime64[ns]")
    ct15 = sig15["bar_close_time"].values.astype("datetime64[ns]")
    day15 = core.day_index(sig15["dt"])
    for i in np.asarray(sig_bars, dtype=np.int64):
        j, base, edt = ex.resolve_entry(ct15[i], day15[i])
        out[int(i)] = {
            "sig_bar": int(i),
            "sig_dt": dt15[i],
            "sig_close_time": ct15[i],
            "idx5": (-1 if j is None else int(j)),
            "base": base,
            "entry_dt": edt,
            "excl": ("ok" if j is not None else "no_next_open_same_day"),
        }
    return out


def evaluate_entry_set(ex: ExecIndex, entries: dict, cost, horizons: list,
                       meta_rows: list) -> pd.DataFrame:
    """Оценка набора входов; meta_rows — список dict с метаданными
    (hypothesis, mode, sig_bar, split, ...), выравненный по порядку entries."""
    rows = []
    for meta in meta_rows:
        j0 = entries[meta["key"]]["idx5"]
        if j0 is None or j0 < 0:
            continue
        r = evaluate_entry(ex, int(j0), cost, horizons)
        r.update(meta)
        rows.append(r)
    return pd.DataFrame(rows)
