# -*- coding: utf-8 -*-
"""
Реестр стратегий Samsung-V4-CORE.

Добавление новой стратегии НЕ удаляет и не меняет существующие: достаточно
дописать блок в этот файл и положить конфигурационные профили в config/profiles.
"""
STRATEGIES = {
    "double_supertrend_macd": {
        "module": "core.strategy_dsm",
        "class": "DoubleSupertrendMacdStrategy",
        "description": "Вход: Up-переключение медленного Supertrend + быстрый ST вверх + MACD выше сигнальной",
        "profiles": {
            "double_supertrend_macd_A": "config/profiles/double_supertrend_macd_A.yaml",
            "double_supertrend_macd_B": "config/profiles/double_supertrend_macd_B.yaml",
        },
    },
}
