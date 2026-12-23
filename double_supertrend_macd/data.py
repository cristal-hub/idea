# -*- coding: utf-8 -*-
"""Загрузка и проверка исторических минутных свечей из CSV-кэша."""
import os
import pandas as pd

REQUIRED_COLUMNS = ["begin", "end", "open", "high", "low", "close", "volume"]


def load_candles(csv_path):
    """Читает CSV кэша (begin,end,open,high,low,close,volume[,value]).
    Возвращает DataFrame с datetime begin/end (naive, время биржи) и float OHLCV."""
    if not csv_path or not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Файл минутных свечей не найден: {csv_path}. "
            f"Сначала выполните загрузку данных (download_data.py) — синтетические данные "
            f"для торгового прогона запрещены."
        )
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
    # базовая проверка согласованности OHLC
    bad_ohlc = int(((df["high"] < df[["open", "close"]].max(axis=1)) |
                    (df["low"] > df[["open", "close"]].min(axis=1))).sum())
    if bad_ohlc:
        raise ValueError(f"Свечей с нарушением OHLC (high<max(O,C) или low>min(O,C)): {bad_ohlc}")
    return df
