# -*- coding: utf-8 -*-
"""Загрузка и валидация конфигурации профиля стратегии (YAML)."""
import os
import yaml

DEFAULTS = {
    "strategy": "double_supertrend_macd",
    "ticker": "VKCO",
    "board": "TQBR",
    "timeframe": "1m",
    "direction": "LONG",
    "max_positions": 1,
    "capital": 100000.0,
    "lot": 1,                      # будет заменено метаданными, если есть
    "minstep": 0.05,               # будет заменено метаданными, если есть
    "fee_side": 0.0005,            # 0.05% на сторону
    "slippage_side": 0.0002,       # 0.02% на сторону
    # медленный Supertrend (основной триггер)
    "st_slow_atr_length": 23,
    "st_slow_factor": 10.0,
    # быстрый Supertrend (подтверждение состояния)
    "st_fast_atr_length": 10,
    "st_fast_factor": 3.0,
    # MACD
    "macd_fast": 7,
    "macd_slow": 10,
    "macd_signal": 9,
    # сопровождение позиции
    "be_activation_pct": None,     # +0.14% (A) / +0.30% (B)
    "be_stop_level_pct": 0.0014,   # уровень стопа после переноса, от входа
    "trail_activation_pct": None,  # +0.24% (A) / +0.40% (B)
    "trail_step_pct": 0.005,       # шаг ступеней трейлинга 0.5%
    "trail_offset_pct": 0.004,     # отступ трейлинга 0.4% (factor = 1-0.004 = 0.996)
    # данные
    "data_csv": None,              # путь к CSV кэша минуток
    "meta_json": None,             # путь к метаданным инструмента
    "window_start": None,          # YYYY-MM-DD — начало торгового окна (2 месяца)
    "window_end": None,            # YYYY-MM-DD — конец торгового окна (включительно)
    "report_dir": "reports",
    "profile_name": None,          # имя профиля для отчётов
}

REQUIRED_NUMERIC = [
    "st_slow_atr_length", "st_slow_factor", "st_fast_atr_length", "st_fast_factor",
    "macd_fast", "macd_slow", "macd_signal", "be_activation_pct", "be_stop_level_pct",
    "trail_activation_pct", "trail_step_pct", "trail_offset_pct", "fee_side",
    "slippage_side", "capital", "lot", "minstep", "max_positions",
]


def load_profile(path):
    """Читает YAML-профиль, накладывает значения на DEFAULTS и валидирует."""
    with open(path, "r", encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    cfg = dict(DEFAULTS)
    unknown = [k for k in user.keys() if k not in DEFAULTS]
    if unknown:
        raise ValueError(f"Неизвестные ключи конфигурации: {unknown}")
    cfg.update(user)
    if cfg["direction"] != "LONG":
        raise ValueError("Вариант сопровождения реализован только для LONG (по ТЗ шорты запрещены)")
    if int(cfg["max_positions"]) != 1:
        raise ValueError("По ТЗ количество одновременных позиций = 1")
    missing = [k for k in REQUIRED_NUMERIC if cfg.get(k) is None]
    if missing:
        raise ValueError(f"Не заданы обязательные параметры: {missing}")
    if not cfg.get("profile_name"):
        cfg["profile_name"] = os.path.splitext(os.path.basename(path))[0]
    # PyYAML превращает 2026-10-01 в datetime.date — нормализуем к строке ISO
    import datetime as _dt
    for k in ("window_start", "window_end"):
        if isinstance(cfg.get(k), _dt.date):
            cfg[k] = cfg[k].isoformat()
    if cfg.get("data_csv") and not os.path.isabs(cfg["data_csv"]):
        base = os.path.dirname(os.path.abspath(path))
        cand = os.path.join(base, cfg["data_csv"])
        cfg["data_csv"] = cand if os.path.exists(cand) else os.path.abspath(cfg["data_csv"])
    cfg["trail_factor"] = 1.0 - float(cfg["trail_offset_pct"])
    return cfg
