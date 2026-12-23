# -*- coding: utf-8 -*-
"""Загрузка и валидация конфигурации профиля double_supertrend_macd_v2 (YAML)."""
import datetime as _dt
import os

import yaml

DEFAULTS = {
    "strategy": "double_supertrend_macd_v2",
    "ticker": "VKCO",
    "board": "TQBR",
    "timeframe": "1m",
    "direction": "LONG",
    "max_positions": 1,
    "capital": 100000.0,
    "lot": 1,
    "minstep": 0.05,
    "fee_side": 0.0005,          # 0.05% на сторону
    "slippage_side": 0.0002,     # 0.02% на сторону
    # медленный Supertrend (МСТ — вентиль цикла)
    "st_slow_atr_length": 23,
    "st_slow_factor": 10.0,
    # быстрый Supertrend (БСТ — триггер входа)
    "st_fast_atr_length": 10,
    "st_fast_factor": 3.0,
    # MACD
    "macd_fast": 7,
    "macd_slow": 10,
    "macd_signal": 9,
    # сопровождение позиции — параметры сохранены от вариантов A и B
    "be_activation_pct": None,     # A: +0.14% / B: +0.30%
    "be_stop_level_pct": 0.0014,   # уровень стопа после переноса: вход +0,14%
    "trail_activation_pct": None,  # A: +0.24% / B: +0.40%
    "trail_step_pct": 0.005,       # шаг ступеней трейлинга 0,5%
    "trail_offset_pct": 0.004,     # отступ трейлинга 0,4% (factor = 0.996)
    # данные
    "data_csv": None,
    "meta_json": None,
    "window_start": None,          # YYYY-MM-DD — торговое окно (2 месяца)
    "window_end": None,
    "ticks_csv": None,             # CSV реальных тиков для INTRABAR (опционально)
    "report_dir": "reports",
    "profile_name": None,
}

REQUIRED_NUMERIC = [
    "st_slow_atr_length", "st_slow_factor", "st_fast_atr_length", "st_fast_factor",
    "macd_fast", "macd_slow", "macd_signal", "be_activation_pct", "be_stop_level_pct",
    "trail_activation_pct", "trail_step_pct", "trail_offset_pct", "fee_side",
    "slippage_side", "capital", "lot", "minstep", "max_positions",
]


def load_profile(path):
    """Читает YAML-профиль, накладывает на DEFAULTS и валидирует."""
    with open(path, "r", encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    cfg = dict(DEFAULTS)
    unknown = [k for k in user.keys() if k not in DEFAULTS]
    if unknown:
        raise ValueError(f"Неизвестные ключи конфигурации: {unknown}")
    cfg.update(user)
    if cfg["direction"] != "LONG":
        raise ValueError("По ТЗ шорты запрещены: реализован только LONG")
    if int(cfg["max_positions"]) != 1:
        raise ValueError("По ТЗ количество одновременных позиций = 1")
    missing = [k for k in REQUIRED_NUMERIC if cfg.get(k) is None]
    if missing:
        raise ValueError(f"Не заданы обязательные параметры: {missing}")
    if not cfg.get("profile_name"):
        cfg["profile_name"] = os.path.splitext(os.path.basename(path))[0]
    # PyYAML превращает 2026-10-01 в datetime.date — нормализуем к строке ISO
    for k in ("window_start", "window_end"):
        if isinstance(cfg.get(k), _dt.date):
            cfg[k] = cfg[k].isoformat()
    base = os.path.dirname(os.path.abspath(path))
    for k in ("data_csv", "meta_json", "ticks_csv"):
        if cfg.get(k) and not os.path.isabs(cfg[k]):
            cand = os.path.join(base, cfg[k])
            cfg[k] = cand if os.path.exists(cand) else os.path.abspath(cfg[k])
    cfg["trail_factor"] = 1.0 - float(cfg["trail_offset_pct"])
    return cfg
