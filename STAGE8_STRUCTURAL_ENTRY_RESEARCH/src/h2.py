# -*- coding: utf-8 -*-
"""Гипотеза H2 — восстановление после резкой продажи (ТЗ Stage 8 п.5).

Определение резкой продажи — КАУЗАЛЬНОЕ, по УЖЕ ПРОИЗОШЕДШЕМУ изменению
цены (определения Stage 7, пороги НЕ оптимизируются):
- падение не менее 1.0% за 15 минут (1 бар 15m);
- падение не менее 1.5% за 30 минут (2 бара);
- падение не менее 2.0% за 60 минут (4 бара);
окно падения целиком внутри одного торгового дня. Если условия выполнены
одновременно — СОЗДАЁТСЯ ОДНО событие со списком всех выполненных условий
(первичная категория — самое короткое окно, консистентно с Stage 7).

Дедупликация (зафиксирована заранее): в течение 8 баров после события новые
события не создаются (эпизоды повторных сигналов).

Входные режимы (максимальное ожидание подтверждения — 4 свечи 15m от бара
события, окно [i+1, i+4], тот же торговый день):
- H2-A: немедленный вход (сигнальный бар = бар события);
- H2-B: первая закрытая растущая свеча (close > open И close > close[prev]);
- H2-C: закрытие выше максимума предыдущей свечи (close > high[prev]).

События БЕЗ подтверждения НЕ удаляются из исследования. Отмены: у H2 нет
отмены по глубине — если цена продолжила падение, события остаются с
пометкой. Вход невозможен только если нет следующего 5m открытия в том же
дне (конец сессии).

Высокий объём сам по себе не считается положительным признаком — это
диагностический разрез, а не фильтр.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import core


def _hhmm_to_min(s: str) -> int:
    hh, mm = s.split(":")
    return int(hh) * 60 + int(mm)


def detect_h2_events(sig15: pd.DataFrame, cfg: dict, splits: dict,
                     rng: np.random.Generator) -> tuple:
    """Детекция событий резкой продажи + входные сигналы режимов A/B/C +
    случайный допустимый момент в окне ожидания (ТЗ п.6.2, seed зафиксирован
    заранее): бар в (i, i+4] в том же торговом дне, 1 на событие."""
    v = cfg["validity"]
    h2 = cfg["h2"]
    min_atr_pct = float(v["min_atr_pct"])
    wins = list(h2["windows_bars"])
    thr = list(h2["thresholds_pct"])
    dedup = int(h2["dedup_bars"])
    wait = int(h2["confirmation_wait_bars"])
    rel_win = int(h2["rel_volume_window_bars"])
    high_vol_ratio = float(h2["high_volume_ratio"])

    close = sig15["close"].values.astype(float)
    open_ = sig15["open"].values.astype(float)
    high = sig15["high"].values.astype(float)
    vol = sig15["volume"].values.astype(float)
    dt = sig15["dt"].values.astype("datetime64[ns]")
    ct = sig15["bar_close_time"].values.astype("datetime64[ns]")
    atr = sig15["atr14"].values.astype(float)
    sma100 = sig15["sma100"].values.astype(float)
    day = core.day_index(sig15["dt"])
    tod = core.tod_minutes(dt)
    n = len(sig15)

    # доходности окон (только внутри одного торгового дня)
    rets = {}
    for w in wins:
        prev = np.full(n, np.nan)
        prev[w:] = np.where(day[w:] == day[:-w], close[:-w], np.nan)
        rets[w] = (close - prev) / prev * 100.0

    m_end = _hhmm_to_min(cfg["h2_tod_buckets"]["morning_end"])
    d_end = _hhmm_to_min(cfg["h2_tod_buckets"]["midday_end"])

    events: list = []
    entries: list = []
    last_ev = -10 ** 9
    for i in range(n):
        if i - last_ev <= dedup:
            continue
        conds = []
        for w, t in zip(wins, thr):
            if np.isfinite(rets[w][i]) and rets[w][i] <= t:
                conds.append((w, float(rets[w][i])))
        if not conds:
            continue
        atr_ok = np.isfinite(atr[i]) and atr[i] > 0 \
            and atr[i] / close[i] * 100.0 >= min_atr_pct
        if not atr_ok:
            continue
        last_ev = i
        w_primary = conds[0][0]
        pre_price = float(close[i - w_primary])
        cond_str = "; ".join(f"{w * cfg['signal_tf_min']}m:{d:.2f}%"
                             for w, d in conds)
        # относительный объём: окно падения против 20 баров ДО окна,
        # знаменатель только внутри текущего торгового дня (правило валидности)
        base_v = np.full(0, np.nan)
        day_start = i
        while day_start > 0 and day[day_start - 1] == day[i]:
            day_start -= 1
        win_start = i - w_primary + 1
        denom_lo = win_start - rel_win
        rel_v = np.nan
        if denom_lo >= day_start:
            denom = vol[denom_lo:win_start]
            if len(denom) == rel_win and np.mean(denom) > 0:
                rel_v = float(np.mean(vol[win_start:i + 1]) / np.mean(denom))
        down_closes = int(sum(1 for k in range(win_start, i + 1)
                              if close[k] < close[k - 1]))
        look = 16
        pre_rise = np.nan
        if i - w_primary - look >= day_start:
            pre_rise = float((close[i - w_primary]
                              / close[i - w_primary - look] - 1.0) * 100.0)
        tod_b = int(tod[i])
        tod_bucket = ("morning" if tod_b < m_end
                      else ("midday" if tod_b < d_end else "evening"))
        ev_id = f"H2-{len(events) + 1:06d}"
        ev = {
            "event_id": ev_id,
            "event_bar": int(i),
            "event_time": pd.Timestamp(dt[i]),
            "close_time": pd.Timestamp(ct[i]),
            "day": pd.Timestamp(dt[i]).strftime("%Y-%m-%d"),
            "day_int": int(day[i]),
            "split": core.split_of(day[i], splits),
            "conditions": cond_str,
            "scale_cut": f"{w_primary * cfg['signal_tf_min']}m",
            "window_bars": int(w_primary),
            "pre_drop_price": pre_price,
            "detect_price": float(close[i]),
            "drop_pct": conds[0][1],
            "drop_atr": (float((close[i] - pre_price) / atr[i])
                         if np.isfinite(atr[i]) and atr[i] > 0 else np.nan),
            "atr_at_event": float(atr[i]) if np.isfinite(atr[i]) else np.nan,
            "atr_pct_at_event": (float(atr[i] / close[i] * 100.0)
                                 if np.isfinite(atr[i]) else np.nan),
            "rel_volume_window": rel_v,
            "high_volume": bool(np.isfinite(rel_v) and rel_v >= high_vol_ratio),
            "normal_volume": bool(np.isfinite(rel_v) and rel_v < high_vol_ratio),
            "down_candles_in_window": down_closes,
            "single_candle": bool(down_closes <= 1),
            "series_of_falling": bool(down_closes >= 2),
            "after_prolonged_rise": bool(np.isfinite(pre_rise)
                                         and pre_rise >= 2.0),
            "context_up": bool(np.isfinite(sma100[i - w_primary])
                               and close[i - w_primary] > sma100[i - w_primary]),
            "in_downtrend": bool(np.isfinite(sma100[i])
                                 and close[i] < sma100[i]),
            "tod_bucket": tod_bucket,
            "tod": int(tod_b),
        }
        # подтверждения и входные сигналы
        conf_b = conf_c = None
        hi_bar = min(i + wait, n - 1)
        crossed_day = False
        for u in range(i + 1, hi_bar + 1):
            if day[u] != day[i]:
                crossed_day = True
                break
            if conf_b is None and (close[u] > open_[u]) and (close[u] > close[u - 1]):
                conf_b = u
            if conf_c is None and close[u] > high[u - 1]:
                conf_c = u
            if conf_b is not None and conf_c is not None:
                break
        ev["wait_window_crossed_day"] = bool(crossed_day)
        ev["conf_bar_B"] = -1 if conf_b is None else int(conf_b)
        ev["conf_bar_C"] = -1 if conf_c is None else int(conf_c)
        ev["confirmed_any"] = bool(conf_b is not None or conf_c is not None)
        # случайный допустимый момент после резкой продажи: бар в (i, i+4],
        # тот же торговый день; если окно пусто (конец дня) — контроля нет
        lo_r = i + 1
        hi_r = min(i + wait, n - 1)
        if hi_r >= lo_r and day[hi_r] == day[i]:
            ev["random_bar"] = int(rng.choice(np.arange(lo_r, hi_r + 1)))
            ev["random_within_wait"] = True
        else:
            ev["random_bar"] = -1
            ev["random_within_wait"] = False
        ev["confirmation_status"] = ("B+C" if (conf_b is not None and conf_c is not None)
                                     else ("B" if conf_b is not None
                                           else ("C" if conf_c is not None
                                                 else "none")))
        events.append(ev)
        # сигнальные бары режимов: A — бар события; B/C — бары подтверждения
        sigs = [("A", i, 0)]
        if conf_b is not None:
            sigs.append(("B", conf_b, conf_b - i))
        if conf_c is not None:
            sigs.append(("C", conf_c, conf_c - i))
        for mode, sb, bars_wait in sigs:
            entries.append({
                "event_id": ev_id, "mode": f"H2-{mode}", "mode_letter": mode,
                "sig_bar": int(sb), "sig_dt": pd.Timestamp(dt[sb]),
                "sig_close_time": pd.Timestamp(ct[sb]),
                "sig_day_int": int(day[sb]),
                "sig_close": float(close[sb]),
                "bars_waited": int(bars_wait),
                "mode_coincidence": "",
                "split": core.split_of(day[sb], splits),
                "tod": int(tod[sb]),
                "event_bar": int(i),
            })
    return events, entries


def events_frame(events: list, sig15: pd.DataFrame, c5: pd.DataFrame,
                 cfg: dict) -> pd.DataFrame:
    """Таблица событий + диагностическое дальнейшее движение (только
    оценка, не вход): доходности закрытия 5m на целевых временах от
    ЗАКРЫТИЯ событийного бара; NaN, если точного 5m бара нет (перерыв/день)."""
    e_dt = c5["dt"].values.astype("datetime64[ns]")
    e_c = c5["close"].values.astype(float)
    e_day = core.day_index(c5["dt"])
    rows = []
    horizons = [15, 30, 60, 120, 240]
    for ev in events:
        r = dict(ev)
        # точный 5m бар на времени close_time + h минут
        for h in horizons:
            tgt = np.datetime64(ev["close_time"], "ns") + np.timedelta64(h, "m")
            j = int(np.searchsorted(e_dt, tgt, side="left"))
            if j < len(e_dt) and e_dt[j] == tgt and e_day[j] == ev["day_int"]:
                r[f"fwd_close_{h}m_pct"] = (e_c[j] / ev["detect_price"] - 1.0) * 100.0
            else:
                r[f"fwd_close_{h}m_pct"] = np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def build_h2_random_entries(events: list) -> list:
    """Метаданные случайных входов внутри событий (ТЗ п.6.2)."""
    rows = []
    for ev in events:
        if ev["random_bar"] is None or ev["random_bar"] < 0:
            continue
        rows.append({
            "event_id": ev["event_id"], "mode": "H2-RANDOM",
            "mode_letter": "RANDOM",
            "sig_bar": int(ev["random_bar"]),
            "event_bar": ev["event_bar"],
        })
    return rows
