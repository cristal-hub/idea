# historical_backtest/strategy_blocks.py
# ФАЗА 1 ТЗ (§3.2): минимальный набор РЕАЛЬНЫХ вычислительных блоков
# демонстрационной стратегии SMA-cross (техническая демонстрация
# бэктестера; НЕ объявляется прибыльной, НЕ оптимизируется под данные).
#
# Блоки — production-исполнители контракта H.3 BlockExecutor:
#   * sma_cross_entry (family trend): sma_fast, sma_slow, cross_up;
#   * sma_cross_exit  (family position_management_exit): cross_down
#     (требование validate_references H.2: блок exit-роли обязан быть
#     family position_management_exit).
#
# ДЕТЕРМИНИЗМ И СЛОЖНОСТЬ (ТЗ §13): чистая функция от (params, event,
# state); без системного времени/случайности/сети/файлов; инкрементальное
# обновление состояния — окно последних slow_period закрытий (deque на
# списке фиксированной ёмкости), O(1) на бар, БЕЗ пересчёта всей истории
# (никаких O(N^2)). Состояние — безопасный JSON (validate_json_value).
#
# WARM-UP (ТЗ §3.4): до накопления slow_period закрытий sma_* = None и
# cross_up/cross_down = None — стратегия не генерирует торговых сигналов;
# первое значение cross_* доступно только когда есть и текущая, и
# предыдущая пара средних (иначе пересечение не определено).
#
# СЕМАНТИКА ПЕРЕСЕЧЕНИЯ (строгая, без epsilon):
#   cross_up   = prev_fast <= prev_slow и fast > slow
#   cross_down = prev_fast >= prev_slow и fast < slow
# Сравниваются ПОСЛЕДНЕЕ и ПРЕДЫДУЩЕЕ закрытые средние — сигнал по
# закрытию бара N; исполнение — на следующем баре (backtest glue).
#
# БЕЗОПАСНОСТЬ: только stdlib; блоки НЕ содержат торговой логики
# исполнения (ни ордеров, ни позиций) — только вычисление переменных.

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

from strategy_runtime.blocks import (
    BlockExecutionContext,
    BlockExecutionResult,
    BlockExecutor,
)

from historical_backtest.errors import BacktestExecutionError

SMA_CROSS_ENTRY_BLOCK_ID = "sma_cross_entry"
SMA_CROSS_EXIT_BLOCK_ID = "sma_cross_exit"
SMA_CROSS_BLOCK_VERSION = "1.0.0"
BACKTEST_CATALOG_VERSION = "historical_backtest_blocks_v1"
IMPLEMENTATION_REF = "historical_backtest/strategy_blocks.py"

_STATE_REQUIREMENTS: Tuple[str, ...] = (
    "closes: окно последних slow_period закрытий (JSON-список)",
    "prev_fast/prev_slow: предыдущие значения SMA для "
    "детекции пересечения",
)
_SMA_CROSS_STATE_REQUIREMENTS = _STATE_REQUIREMENTS

_ENTRY_PARAM_SPECS: Tuple[Mapping, ...] = (
    {"name": "fast_period", "param_type": "int", "minimum": 1,
     "required": True,
     "description": "Период быстрой SMA (параметр конфигурации)"},
    {"name": "slow_period", "param_type": "int", "minimum": 2,
     "required": True,
     "description": "Период медленной SMA (параметр конфигурации)"},
)

# Имена параметров exit-блока отличаются (Stage A требует уникальных
# bare-имён в union-наборе параметров стратегии; см.
# strategy_definitions/validate.py::validate_references).
_EXIT_PARAM_SPECS: Tuple[Mapping, ...] = (
    {"name": "exit_fast_period", "param_type": "int", "minimum": 1,
     "required": True,
     "description": "Период быстрой SMA (параметр конфигурации)"},
    {"name": "exit_slow_period", "param_type": "int", "minimum": 2,
     "required": True,
     "description": "Период медленной SMA (параметр конфигурации)"},
)


def _initial_state() -> Mapping[str, Any]:
    return {"closes": [], "prev_fast": None, "prev_slow": None}


def _extract_close(context: BlockExecutionContext) -> float:
    """Закрытие бара из payload BAR_CLOSED (валидация payload уже
    выполнена H.3: конечные положительные OHLC)."""
    payload = context.event.payload
    if not isinstance(payload, Mapping) or "bar" not in payload:
        raise BacktestExecutionError(
            f"{context.block_instance.block_id}: событие "
            f"{context.event.event_id!r} без bar-payload",
            reason_code="block_event_without_bar")
    bar = payload["bar"]
    close = bar.get("close")
    if isinstance(close, bool) or not isinstance(close, (int, float)):
        raise BacktestExecutionError(
            f"{context.block_instance.block_id}: некорректный close "
            f"{close!r}",
            reason_code="block_invalid_close")
    return float(close)


def _periods(context: BlockExecutionContext) -> "tuple[int, int]":
    params = context.params
    fast = params.get("fast_period", params.get("exit_fast_period"))
    slow = params.get("slow_period", params.get("exit_slow_period"))
    if fast is None or slow is None:
        raise BacktestExecutionError(
            f"{context.block_instance.block_id}: профиль не предоставил "
            "параметры периодов",
            reason_code="block_params_missing")
    return int(fast), int(slow)


def _sma_pair(context: BlockExecutionContext, closes: Tuple[float, ...]) \
        -> "Tuple[Optional[float], Optional[float]]":
    fast_period, slow_period = _periods(context)
    if len(closes) < slow_period:
        return None, None
    slow = sum(closes[-slow_period:]) / slow_period
    if len(closes) < fast_period:
        return None, slow
    fast = sum(closes[-fast_period:]) / fast_period
    return fast, slow


def _sma_cross_entry_execute(
        context: BlockExecutionContext) -> BlockExecutionResult:
    """Инкрементальный расчёт SMA fast/slow и флага пересечения вверх.

    outputs: sma_fast (float|None), sma_slow (float|None),
             cross_up (True|False|None).
    """
    closes = list(context.state.get("closes", []))
    closes.append(_extract_close(context))
    _, slow_period = _periods(context)
    if len(closes) > slow_period:
        del closes[:len(closes) - slow_period]
    fast, slow = _sma_pair(context, tuple(closes))
    prev_fast = context.state.get("prev_fast")
    prev_slow = context.state.get("prev_slow")
    cross_up: Optional[bool] = None
    if fast is not None and slow is not None \
            and prev_fast is not None and prev_slow is not None:
        cross_up = (float(prev_fast) <= float(prev_slow)
                    and fast > slow)
    next_state = {"closes": closes, "prev_fast": fast, "prev_slow": slow}
    return BlockExecutionResult(
        outputs={"sma_fast": fast, "sma_slow": slow, "cross_up": cross_up},
        next_state=next_state)


def _sma_cross_exit_execute(
        context: BlockExecutionContext) -> BlockExecutionResult:
    """Инкрементальный расчёт SMA fast/slow и флага пересечения вниз.

    outputs: cross_down (True|False|None).
    """
    closes = list(context.state.get("closes", []))
    closes.append(_extract_close(context))
    _, slow_period = _periods(context)
    if len(closes) > slow_period:
        del closes[:len(closes) - slow_period]
    fast, slow = _sma_pair(context, tuple(closes))
    prev_fast = context.state.get("prev_fast")
    prev_slow = context.state.get("prev_slow")
    cross_down: Optional[bool] = None
    if fast is not None and slow is not None \
            and prev_fast is not None and prev_slow is not None:
        cross_down = (float(prev_fast) >= float(prev_slow)
                      and fast < slow)
    next_state = {"closes": closes, "prev_fast": fast, "prev_slow": slow}
    return BlockExecutionResult(
        outputs={"cross_down": cross_down},
        next_state=next_state)


SMA_CROSS_ENTRY_EXECUTOR = BlockExecutor(
    block_id=SMA_CROSS_ENTRY_BLOCK_ID,
    block_version=SMA_CROSS_BLOCK_VERSION,
    outputs=("sma_fast", "sma_slow", "cross_up"),
    param_names=("fast_period", "slow_period"),
    stateful=True,
    execute=_sma_cross_entry_execute,
    initial_state=_initial_state,
    description=("Демонстрационный production-блок SMA-cross: две "
                 "инкрементальные SMA и флаг пересечения вверх по "
                 "закрытию бара; только вычисление переменных, не "
                 "исполнение"),
)

SMA_CROSS_EXIT_EXECUTOR = BlockExecutor(
    block_id=SMA_CROSS_EXIT_BLOCK_ID,
    block_version=SMA_CROSS_BLOCK_VERSION,
    outputs=("cross_down",),
    param_names=("exit_fast_period", "exit_slow_period"),
    stateful=True,
    execute=_sma_cross_exit_execute,
    initial_state=_initial_state,
    description=("Демонстрационный production-блок SMA-cross (exit-"
                 "роль, family position_management_exit): флаг "
                 "пересечения вниз по закрытию бара; только вычисление "
                 "переменных, не исполнение"),
)

BACKTEST_EXECUTORS: Tuple[BlockExecutor, ...] = (
    SMA_CROSS_ENTRY_EXECUTOR,
    SMA_CROSS_EXIT_EXECUTOR,
)


def _catalog_entry(*, block_id: str, family: str, purpose: str,
                   outputs: Tuple[str, ...],
                   param_specs: Tuple[Mapping, ...]) -> Mapping[str, Any]:
    """Запись block_catalog_v1 (16 ключей; прецедент
    historical_engine/tests/test_hep3_bar_range.py::bar_range_spec_entry):
    production-статус IMPLEMENTED + implementation_ref; fixture=False.

    Форма записи — ЕДИНАЯ (build_catalog_entry из strategy_registry);
    SMA-значения подставляются здесь.
    """
    from historical_backtest.strategy_registry import build_catalog_entry

    return build_catalog_entry(
        block_id=block_id,
        block_version=SMA_CROSS_BLOCK_VERSION,
        family=family,
        purpose=purpose,
        outputs=outputs,
        param_specs=param_specs,
        implementation_ref=IMPLEMENTATION_REF,
        state_requirements=_STATE_REQUIREMENTS,
    )


def backtest_block_catalog_mapping() -> Mapping[str, Any]:
    """Документ каталога блоков бэктестера (kind initial_catalog_v1 —
    production-записи с IMPLEMENTED + implementation_ref; загрузка в
    BlockRegistry(allow_fixtures=False))."""
    return {
        "schema_version": "block_catalog_v1",
        "catalog_version": BACKTEST_CATALOG_VERSION,
        "catalog_kind": "initial_catalog_v1",
        "entries": [
            _catalog_entry(
                block_id=SMA_CROSS_ENTRY_BLOCK_ID, family="trend",
                purpose=(
                    "Демонстрационная стратегия SMA-cross (entry-роль): "
                    "инкрементальные SMA fast/slow по закрытию бара и "
                    "флаг пересечения быстрой выше медленной. Техническая "
                    "демонстрация бэктестера; НЕ прибыльная и НЕ "
                    "оптимизированная стратегия."),
                outputs=("sma_fast", "sma_slow", "cross_up"),
                param_specs=_ENTRY_PARAM_SPECS),
            _catalog_entry(
                block_id=SMA_CROSS_EXIT_BLOCK_ID,
                family="position_management_exit",
                purpose=(
                    "Демонстрационная стратегия SMA-cross (exit-роль): "
                    "флаг пересечения быстрой ниже медленной по закрытию "
                    "бара. Техническая демонстрация бэктестера."),
                outputs=("cross_down",),
                param_specs=_EXIT_PARAM_SPECS),
        ],
    }


def build_backtest_specification_registry():
    """Реестр спецификаций: каталог блоков бэктестера + начальный
    каталог H.2 (31 SPECIFIED-блок остаётся неисполнимым — ограничение
    H.2 сохраняется)."""
    from block_registry.catalog import (
        initial_catalog_mapping,
        load_catalog_into_registry,
    )
    from block_registry.registry import BlockRegistry

    registry = BlockRegistry(allow_fixtures=False)
    load_catalog_into_registry(backtest_block_catalog_mapping(), registry)
    load_catalog_into_registry(initial_catalog_mapping(), registry)
    return registry


def register_backtest_executors(executive_registry,
                                specification_registry):
    """Явная регистрация исполнителей SMA-блоков (прецедент
    historical_engine.production_blocks.register_production_executors:
    ExecutiveBlockRegistry.register(executor,
    specification_registry=...)). Возвращает executive_registry."""
    from strategy_runtime import ExecutiveBlockRegistry

    if not isinstance(executive_registry, ExecutiveBlockRegistry):
        raise BacktestExecutionError(
            "register_backtest_executors: ожидается ExecutiveBlockRegistry",
            reason_code="executive_registry_type")
    for executor in BACKTEST_EXECUTORS:
        executive_registry.register(
            executor, specification_registry=specification_registry)
    return executive_registry


__all__ = [
    "SMA_CROSS_ENTRY_BLOCK_ID",
    "SMA_CROSS_EXIT_BLOCK_ID",
    "SMA_CROSS_BLOCK_VERSION",
    "BACKTEST_CATALOG_VERSION",
    "SMA_CROSS_ENTRY_EXECUTOR",
    "SMA_CROSS_EXIT_EXECUTOR",
    "BACKTEST_EXECUTORS",
    "backtest_block_catalog_mapping",
    "build_backtest_specification_registry",
    "register_backtest_executors",
]
