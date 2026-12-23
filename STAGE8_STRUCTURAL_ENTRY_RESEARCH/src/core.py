# -*- coding: utf-8 -*-
"""Stage 8 core: конфиг, загрузка данных Stage 6, индикаторы, границы IS/VAL/OOS,
правила валидности данных (ТЗ Stage 8 п.2).

Формулы индикаторов и сплиты ПОВТОРЕНЫ ИДЕНТИЧНО Stage 7 (Stage 1-7 не
изменяются и не импортируются): RSI/ADX - Уайлдер, ATR14 - Уайлдер в
абсолютных рублях, SMA, vol_ma20. IS/VAL/OOS - то же хронологическое
разбиение торговых дней int(n*0.6)/int(n*0.8)/остаток.

Правила валидности (фиксируются ДО расчёта доходности, ТЗ п.2.4):
- min_atr_pct: ATR14 как % цены должен быть >= 0.05% в момент обнаружения
  события. Порог выведен из проверки п.2.2 (ATR->0 в неликвидных выходных
  сессиях) и затрагивает ТОЛЬКО такие сессии; на буднях таких баров 0.
- rel_volume: знаменатель - только бары текущего торгового дня.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

TICK = 0.05


# ----------------------------------------------------------------------- конфиг
def stage8_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def repo_root() -> str:
    return os.path.dirname(stage8_root())


def load_config() -> dict:
    with open(os.path.join(stage8_root(), "config.json"), encoding="utf-8") as f:
        return json.load(f)


def stage6_paths(cfg: dict) -> dict:
    s6 = os.path.join(repo_root(), cfg["stage6_dir"])
    return {
        "dir": s6,
        "c15": os.path.join(s6, "data", "raw", "VKCO_15m.csv"),
        "c5": os.path.join(s6, "data", "raw", "VKCO_5m.csv"),
    }


def require_stage6_data(cfg: dict) -> None:
    p = stage6_paths(cfg)
    missing = [k for k in ("c15", "c5") if not os.path.isfile(p[k])]
    if missing:
        print("ERROR: не найдены данные Stage 6:")
        for k in missing:
            print("  отсутствует:", p[k])
        print("Ожидаемая структура репозитория:")
        print("  <repo>/STAGE6_TREND_MOMENTUM_15M/data/raw/VKCO_15m.csv")
        print("  <repo>/STAGE6_TREND_MOMENTUM_15M/data/raw/VKCO_5m.csv")
        print("Сначала выполните Stage 6 (py -3.11 STAGE6_TREND_MOMENTUM_15M/run_stage6.py --download).")
        sys.exit(2)


# ----------------------------------------------------------------------- данные
def load_candles(path, tf_min: int) -> pd.DataFrame:
    """ISO8601 (+03:00 MSK) -> наивное московское время; сортировка по времени."""
    df = pd.read_csv(path)
    offsets = pd.to_datetime(df["time"], format="ISO8601", utc=True).dt.tz_convert(
        "Europe/Moscow").dt.strftime("%z").unique()
    if len(offsets) != 1 or offsets[0] != "+0300":
        raise ValueError(f"неожиданные смещения времени в {path}: {offsets}")
    df["dt"] = pd.to_datetime(df["time"], format="ISO8601", utc=True).dt.tz_convert(
        "Europe/Moscow").dt.tz_localize(None)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df["is_complete"] = df["is_complete"].astype(int)
    df = df.sort_values("dt").reset_index(drop=True)
    df.attrs["tf_min"] = tf_min
    return df


def day_index(dt_series: pd.Series) -> np.ndarray:
    """int-дни с эпохи (naive MSK)."""
    return dt_series.dt.normalize().values.astype("datetime64[D]").astype(int)


def tod_minutes(dt_values: np.ndarray) -> np.ndarray:
    d = dt_values.astype("datetime64[D]")
    return ((dt_values - d).astype("timedelta64[m]")).astype(int)


# -------------------------------------------------------------------- индикаторы
def sma(values: pd.Series, period: int) -> pd.Series:
    return values.rolling(window=period, min_periods=period).mean()


def wilder_smooth(x: np.ndarray, period: int, first_idx: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if first_idx >= len(x) or first_idx - period + 1 < 0:
        return out
    y = float(np.mean(x[first_idx - period + 1: first_idx + 1]))
    out[first_idx] = y
    for i in range(first_idx + 1, len(x)):
        y = y + (x[i] - y) / period
        out[i] = y
    return out


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> np.ndarray:
    """TR Уайлдера: max(h-l, |h-c_prev|, |l-c_prev|); ночные/межсессионные
    гэпы ВКЛЮЧАЮТСЯ в TR через |h-c_prev| — документировано в валидации."""
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = len(c)
    tr = np.empty(n)
    tr[0] = h[0] - l[0]
    if n > 1:
        tr[1:] = np.maximum(h[1:] - l[1:],
                            np.maximum(np.abs(h[1:] - c[:-1]),
                                       np.abs(l[1:] - c[:-1])))
    return tr


def atr_wilder(high: pd.Series, low: pd.Series, close: pd.Series,
               period: int) -> pd.Series:
    """ATR14 в абсолютных единицах (руб); первое значение на баре period
    (= среднее TR баров 1..period), далее сглаживание Уайлдера. Каузально:
    значение бара i зависит только от баров <= i (проверяется тестом)."""
    tr = true_range(high, low, close)
    out = wilder_smooth(tr, period, first_idx=period)
    return pd.Series(out, index=close.index)


def _wilder_sum_smooth(x: np.ndarray, period: int, first_idx: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if first_idx >= len(x) or first_idx - period + 1 < 0:
        return out
    s = float(np.sum(x[first_idx - period + 1: first_idx + 1]))
    out[first_idx] = s
    for i in range(first_idx + 1, len(x)):
        s = s - s / period + x[i]
        out[i] = s
    return out


def rsi_wilder(close: pd.Series, period: int) -> pd.Series:
    c = np.asarray(close, dtype=float)
    n = len(c)
    out = np.full(n, np.nan)
    if n < period + 1:
        return pd.Series(out, index=close.index)
    delta = np.diff(c)
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)
    ag = float(np.mean(gains[:period]))
    al = float(np.mean(losses[:period]))
    out[period] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    for i in range(period, n - 1):
        ag = (ag * (period - 1) + gains[i]) / period
        al = (al * (period - 1) + losses[i]) / period
        out[i + 1] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    return pd.Series(out, index=close.index)


def adx_wilder(high: pd.Series, low: pd.Series, close: pd.Series,
               period: int) -> pd.Series:
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    n = len(close)
    out = np.full(n, np.nan)
    if n < 2 * period + 1:
        return pd.Series(out, index=close.index)
    up = np.diff(h)
    dn = -np.diff(l)
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = true_range(high, low, close)[1:]
    s_tr = _wilder_sum_smooth(tr, period, period - 1)
    s_pdm = _wilder_sum_smooth(plus_dm, period, period - 1)
    s_mdm = _wilder_sum_smooth(minus_dm, period, period - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi_f = np.full(n, np.nan)
        mdi_f = np.full(n, np.nan)
        pdi_f[1:] = np.where(s_tr > 0, 100.0 * s_pdm / s_tr, np.nan)
        mdi_f[1:] = np.where(s_tr > 0, 100.0 * s_mdm / s_tr, np.nan)
        denom = pdi_f + mdi_f
        dx = np.where(denom > 0, 100.0 * np.abs(pdi_f - mdi_f) / np.where(denom > 0, denom, 1.0), 0.0)
        dx[:period] = np.nan
    adx = wilder_smooth(dx, period, first_idx=2 * period - 1)
    return pd.Series(adx, index=close.index)


def avg_volume_prev(volume: pd.Series, period: int) -> pd.Series:
    return volume.shift(1).rolling(window=period, min_periods=period).mean()


def compute_indicators(c15: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Идентично Stage 6-7: SMA9/21/100, RSI14, ATR14, ADX14, vol_ma20 (каузально)."""
    ind = cfg["ind"]
    df = c15.copy()
    df["sma9"] = sma(df["close"], ind["sma_fast"])
    df["sma21"] = sma(df["close"], ind["sma_slow"])
    df["sma100"] = sma(df["close"], ind["sma_trend"])
    df["rsi14"] = rsi_wilder(df["close"], ind["rsi_period"])
    df["atr14"] = atr_wilder(df["high"], df["low"], df["close"], ind["atr_period"])
    df["adx14"] = adx_wilder(df["high"], df["low"], df["close"], ind["adx_period"])
    df["vol_ma20"] = avg_volume_prev(df["volume"], ind["vol_ma_period"])
    # фактическое время закрытия 15m бара = открытие + 15 минут (бар
    # [open, open+15)); первое 5m открытие после этого времени = вход
    df["bar_close_time"] = df["dt"] + pd.Timedelta(minutes=cfg["signal_tf_min"])
    return df


def atr_valid(atr: np.ndarray, close: np.ndarray, min_atr_pct: float) -> np.ndarray:
    """Валидность ATR: конечен и ATR% >= порога (правило валидности п.2.4)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = atr / close * 100.0
    return np.isfinite(atr) & np.isfinite(pct) & (pct >= min_atr_pct)


# ----------------------------------------------------------------------- сплиты
def split_days(trading_days: list, cfg: dict) -> dict:
    """Хронологическое разбиение по торговым дням — идентично Stage 6-7."""
    days = sorted(pd.Timestamp(d) for d in trading_days)
    n = len(days)
    i1 = int(n * cfg["splits"]["is_frac"])
    i2 = int(n * (cfg["splits"]["is_frac"] + cfg["splits"]["val_frac"]))
    return {
        "IS": set(d.date() for d in days[:i1]),
        "VAL": set(d.date() for d in days[i1:i2]),
        "OOS": set(d.date() for d in days[i2:]),
        "bounds": {"IS": (days[0], days[i1 - 1]), "VAL": (days[i1], days[i2 - 1]),
                   "OOS": (days[i2], days[-1])},
        "n_days": n,
    }


def split_of(day_int: int, splits: dict) -> str:
    d = (pd.Timestamp("1970-01-01") + pd.Timedelta(days=int(day_int))).date()
    if d in splits["IS"]:
        return "IS"
    if d in splits["VAL"]:
        return "VAL"
    return "OOS"
