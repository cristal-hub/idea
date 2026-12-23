# historical_backtest/strategy_adapter.py
# ФАЗА 1/6 ТЗ: соединение конфигурации прогона с принятыми контрактами
# H.2 (DefinitionDocument / ParameterProfile / BlockRegistry /
# ActiveSelection). Параметры индикаторов (sma_fast/sma_slow) приходят
# ИЗ КОНФИГУРАЦИИ — редактирование Python-кода не требуется (Gate 7).
#
# ГРАНИЦЫ: адаптер НЕ содержит торговой логики — он только собирает
# артефакты H.2 из параметров прогона и регистрирует их принятыми API
# (DefinitionStore/ProfileStore/ActiveSelectionManager; финальная
# валидация — validate_profile + verify_passport при сборке экземпляров
# H.5 RuntimeAssembler).
#
# СТРАТЕГИЙНАЯ АРХИТЕКТУРА: функции принимают ЯВНЫЕ параметры прогона
# (strategy_parameters) вместо объекта конфигурации — стратегия
# подключается единым адаптером StrategyAdapter
# (historical_backtest/strategy_registry.py) без изменения ядра.
#
# ДЕТЕРМИНИЗМ: все артефакты — чистые функции параметров;
# created_at_utc профиля — фиксированная константа (исключена из
# identity-хеша H.2; хеши definition/profile/config детерминированы).
#
# БЕЗОПАСНОСТЬ: только stdlib.

from __future__ import annotations

from typing import Mapping, Tuple

PROFILE_CREATED_AT_UTC = "2026-01-01T00:00:00Z"
DEFINITION_FAMILY = "trend_following"
DEFINITION_NAME = "SMA Cross (historical backtest demo)"

ENTRY_INSTANCE_ID = "sma_cross_entry"
EXIT_INSTANCE_ID = "sma_cross_exit"
CROSS_UP_CONDITION_ID = "c_sma_cross_up"

# --- definition ------------------------------------------------------------


def build_definition_mapping(run_parameters: Mapping, *,
                             strategy_id: str,
                             strategy_version: str) -> Mapping:
    """DefinitionDocument-отображение демонстрационной стратегии
    SMA-cross из параметров прогона (strategy_parameters).

    entry_logic: mandatory = is_true(cross_up) — вход при пересечении
    быстрой SMA выше медленной (ТЗ §3.2). exit_logic ОТСУТСТВУЕТ
    (NOT_EVALUATED) — выходы (обратное пересечение и защитные уровни
    SL/TS/BE/TP) исполняет glue-адаптер бэктестера поверх публичного
    API VirtualPositionManager; обоснование см.
    historical_backtest/execution_adapter.py (окно ордеров H.7.5
    одношансовое и не выражает внутрисвечные защитные исполнения;
    диагностические переходы в confirm_fill_applied карантинят
    экземпляр — engine.py NON_STATE_CHANGING_TRANSITION).
    """
    fast = int(run_parameters["sma_fast"])
    slow = int(run_parameters["sma_slow"])
    return {
        "schema_version": "strategy_definition_v1",
        "strategy_id": strategy_id,
        "strategy_version": strategy_version,
        "family": DEFINITION_FAMILY,
        "name": DEFINITION_NAME,
        "description": (
            "Техническая демонстрационная стратегия исторического "
            "бэктестера: пересечение двух SMA по закрытию бара "
            f"(fast={fast}, slow={slow} — параметры конфигурации). НЕ "
            "является прибыльной стратегией и НЕ оптимизирована под "
            "исторические данные (ТЗ §3.2). Выходы: обратное "
            "пересечение (cross_down, glue) и защитные уровни "
            "SL/TS/BE/TP (risk-слой бэктестера)."),
        "blocks": [
            {"instance_id": ENTRY_INSTANCE_ID,
             "block_id": "sma_cross_entry",
             "block_version": "1.0.0",
             "role": "entry_filter"},
            {"instance_id": EXIT_INSTANCE_ID,
             "block_id": "sma_cross_exit",
             "block_version": "1.0.0",
             "role": "exit_rule"},
        ],
        # Параметры УРОВНЯ definition: пусто — все параметры стратегии
        # принадлежат блокам (fast_period/slow_period из param_specs
        # каталога блоков) и задаются профилем union-именами
        # "<instance_id>.<param>" (см. build_profile_mapping).
        "parameters": [],
        "entry_logic": {
            "mandatory": [
                {"condition_id": CROSS_UP_CONDITION_ID,
                 "instance_id": ENTRY_INSTANCE_ID,
                 "operator": "is_true"},
            ],
        },
        "constraints": {"long_only": False,
                        "requires_calendar": False},
        "data_requirements": {"min_history_candles": slow + 1},
    }


def build_profile_mapping(run_parameters: Mapping, *,
                          strategy_id: str,
                          strategy_version: str,
                          profile_id: str) -> Mapping:
    """ParameterProfile-отображение: привязки параметров блоков 1:1 к
    значениям из параметров прогона (формат принятой схемы
    parameter_profile_v1; прецедент virtual_execution/tests/stack.py).
    Имена параметров exit-блока — exit_fast_period/exit_slow_period
    (Stage A требует уникальных bare-имён в union-наборе)."""
    fast = int(run_parameters["sma_fast"])
    slow = int(run_parameters["sma_slow"])
    params = {
        f"{ENTRY_INSTANCE_ID}.fast_period": fast,
        f"{ENTRY_INSTANCE_ID}.slow_period": slow,
        f"{EXIT_INSTANCE_ID}.exit_fast_period": fast,
        f"{EXIT_INSTANCE_ID}.exit_slow_period": slow,
    }
    bindings = []
    for name in sorted(params):
        bindings.append({
            "param_name": name,
            "source": {"kind": "block_instance",
                       "instance_id": name.split(".", 1)[0]},
        })
    return {
        "schema_version": "parameter_profile_v1",
        "profile_id": profile_id,
        "profile_version": "1.0.0",
        "strategy_id": strategy_id,
        "strategy_version": strategy_version,
        "param_spec_bindings": bindings,
        "params": {name: params[name] for name in sorted(params)},
        "created_at_utc": PROFILE_CREATED_AT_UTC,
        "notes": "Сгенерировано historical_backtest из JSON-конфигурации",
    }


def build_decision_output_bindings() -> Mapping:
    """Явные привязки выходов DecisionConfig (P-1): condition ->
    output-name блока sma_cross_entry."""
    from decision_engine import DecisionOutputBinding

    return DecisionOutputBinding(
        condition_bindings={CROSS_UP_CONDITION_ID: "cross_up"})


__all__ = [
    "PROFILE_CREATED_AT_UTC",
    "DEFINITION_FAMILY",
    "DEFINITION_NAME",
    "ENTRY_INSTANCE_ID",
    "EXIT_INSTANCE_ID",
    "CROSS_UP_CONDITION_ID",
    "build_definition_mapping",
    "build_profile_mapping",
    "build_decision_output_bindings",
]
