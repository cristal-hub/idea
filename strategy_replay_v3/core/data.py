# -*- coding: utf-8 -*-
"""Загрузка и базовая проверка минутных свечей VKCO из CSV-кэша (ТЗ §6)."""
import os

import pandas as pd

REQUIRED_COLUMNS = ["begin", "end", "open", "high", "low", "close", "volume"]


def load_candles(csv_path):
    """Читает CSV кэша и проверяет целостность (OHLC, дубликаты, сортировка)."""
    if not csv_path or not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Файл минутных свечей не найден: {csv_path}. "
            f"Реальные данные MOEX обязательны: синтетические свечи для торгового "
            f"прогона запрещены (ТЗ §6).")
    df = pd.read_csv(csv_path)
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"В CSV нет обязательной колонки: {col} (файл {csv_path})")
    df["begin"] = pd.to_datetime(df["begin"], format="mixed")
    df["end"] = pd.to_datetime(df["end"], format="mixed")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    n_bad = int(df[["open", "high", "low", "close"]].isna().any(axis=1).sum())
    if n_bad:
        raise ValueError(f"Свечей с пустыми OHLC: {n_bad} — данные повреждены")
    df = df.sort_values("begin").reset_index(drop=True)
    dup = int(df["begin"].duplicated().sum())
    if dup:
        raise ValueError(f"Дубликаты времени свечей: {dup}")
    bad_ohlc = int(((df["high"] < df[["open", "close"]].max(axis=1)) |
                    (df["low"] > df[["open", "close"]].min(axis=1))).sum())
    if bad_ohlc:
        raise ValueError(f"Свечей с нарушением OHLC: {bad_ohlc}")
    return df


def warmup_window_split(df, window_start):
    """Разделение на прогрев (до окна) и торговое окно."""
    ws = pd.Timestamp(window_start)
    warm = df[df["begin"] < ws].reset_index(drop=True)
    win = df[df["begin"] >= ws].reset_index(drop=True)
    return warm, win


def session_statistics(df):
    """Статистика торговых сессий по дням (для отчёта проверки данных §6)."""
    d = df.copy()
    d["date"] = d["begin"].dt.date
    rows = []
    for day, sub in d.groupby("date"):
        sub = sub.sort_values("begin")
        b = sub["begin"].reset_index(drop=True)
        gaps = b.diff().dt.total_seconds().dropna()
        big = gaps[gaps > 60]
        rows.append({
            "date": str(day),
            "weekday": pd.Timestamp(day).day_name(),
            "candles": int(len(sub)),
            "first": b.iloc[0].strftime("%H:%M"),
            "last": b.iloc[-1].strftime("%H:%M"),
            "gaps_gt_1min": int(len(big)),
            "max_gap_min": round(float(gaps.max()) / 60.0, 1) if len(gaps) else 0.0,
            "gap_starts": ";".join(b.iloc[int(i)].strftime("%H:%M") for i in big.index[:6]),
        })
    return pd.DataFrame(rows)
