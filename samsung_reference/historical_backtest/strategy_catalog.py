# historical_backtest/strategy_catalog.py
# ПРОИЗВОДСТВЕННЫЙ РЕЕСТР СТРАТЕГИЙ исторического бэктестера
# (Stage C/E: механизм выбора и первые стратегии).
#
# СТАТУС ПЕРВОЙ СТРАТЕГИИ (честно, ТЗ Stage E): sma_cross —
# техническая демонстрационная стратегия бэктестера. НЕ объявляется
# прибыльной, НЕ рекомендована, НЕ оптимизирована под исторические
# данные. Подключена как первый адаптер ЕДИНОГО контракта
# StrategyAdapter без изменения её торговой механики (блоки/definition
# переиспользованы из исторической поставки historical_backtest).
#
# ЕДИНСТВЕННЫЙ ИСТОЧНИК ИСТИНЫ strategy_id: SUPPORTED_STRATEGY_IDS
# config.py производит от этого каталога (регрессионный тест
# закрепляет согласованность — никакого параллельного списка).
#
# РАСШИРЕНИЕ (будущие стратегии MOEX-STRATEGY-LAB): новый адаптер
# StrategyAdapter + register() в производственный каталог. Ядро
# бэктестера (runner/runtime_wiring/report) НЕ изменяется — стратегия
# обязана сама предоставить definition/profile-билдеры, блоки H.3,
# привязки выходов решений и контракт сигнального выхода.
#
# БЕЗОПАСНОСТЬ: только stdlib; каталог НЕ исполняет торговую логику —
# он только собирает артефакты принятых контрактов.

from __future__ import annotations

from typing import Mapping, Tuple

from historical_backtest.config import (
    _require_positive_int,
)
from historical_backtest.errors import BacktestConfigError
from historical_backtest.strategy_registry import (
    STATUS_AVAILABLE_TECHNICAL_DEMO,
    SignalExitSpec,
    StrategyAdapter,
    StrategyCatalog,
    StrategyDescriptor,
    StrategySelectionError,
    build_catalog_entry,
)

_STRATEGY_ID = "sma_cross"
_STRATEGY_VERSION = "1.0.0"

_RUN_PARAMETERS: Tuple[Mapping, ...] = (
    {"name": "sma_fast", "param_type": "int", "minimum": 1,
     "required": True,
     "description": "Период быстрой SMA (параметр прогона)"},
    {"name": "sma_slow", "param_type": "int", "minimum": 2,
     "required": True,
     "description": "Период медленной SMA (параметр прогона)"},
)

# Union-имена параметров профиля parameter_profile_v1 (экземпляры
# блоков sma_cross_entry/sma_cross_exit).
PROFILE_PARAM_ENTRY_FAST = "sma_cross_entry.fast_period"
PROFILE_PARAM_ENTRY_SLOW = "sma_cross_entry.slow_period"
PROFILE_PARAM_EXIT_FAST = "sma_cross_exit.exit_fast_period"
PROFILE_PARAM_EXIT_SLOW = "sma_cross_exit.exit_slow_period"
PROFILE_PARAM_NAMES: Tuple[str, ...] = (
    PROFILE_PARAM_ENTRY_FAST,
    PROFILE_PARAM_ENTRY_SLOW,
    PROFILE_PARAM_EXIT_FAST,
    PROFILE_PARAM_EXIT_SLOW,
)

_STATUS_NOTE = (
    "Техническая демонстрация бэктестера. НЕ прибыльная, НЕ "
    "оптимизированная, НЕ рекомендованная торговая стратегия; "
    "READ ONLY DATA / RESEARCH ONLY / VIRTUAL EXECUTION ONLY.")


class SmaCrossStrategyAdapter(StrategyAdapter):
    """Адаптер демонстрационной стратегии SMA-cross (первая стратегия
    единого контракта; механика блоков переиспользована 1:1)."""

    strategy_id = _STRATEGY_ID

    def descriptor(self) -> StrategyDescriptor:
        return StrategyDescriptor(
            strategy_id=self.strategy_id,
            name="SMA Cross (historical backtest demo)",
            version=_STRATEGY_VERSION,
            family="trend_following",
            description=(
                "Пересечение двух SMA по закрытию бара: вход cross_up, "
                "сигнальный выход cross_down (исполнение — NEXT_BAR_OPEN "
                "через glue-слой бэктестера); защитные уровни "
                "SL/TS/BE/TP — risk-слой конфигурации прогона."),
            status=STATUS_AVAILABLE_TECHNICAL_DEMO,
            status_note=_STATUS_NOTE,
            run_parameters=_RUN_PARAMETERS,
            profile_param_names=PROFILE_PARAM_NAMES,
            executable=True,
        )

    # --- артефакты H.2 ------------------------------------------------------

    def build_definition_mapping(self, run_parameters: Mapping) -> Mapping:
        from historical_backtest.strategy_adapter import (
            build_definition_mapping as _build,
        )
        return _build(run_parameters, strategy_id=self.strategy_id,
                      strategy_version=_STRATEGY_VERSION)

    def build_profile_mapping(self, run_parameters: Mapping, *,
                              profile_id: str,
                              profile_version: str = "1.0.0") -> Mapping:
        from historical_backtest.strategy_adapter import (
            build_profile_mapping as _build,
        )
        if profile_version != "1.0.0":
            raise StrategySelectionError(
                f"sma_cross: синтез профиля поддерживает только версию "
                f"1.0.0; получено {profile_version!r}",
                reason_code="strategy_profile_version_unsupported")
        return _build(run_parameters, strategy_id=self.strategy_id,
                      strategy_version=_STRATEGY_VERSION,
                      profile_id=profile_id)

    # --- блоки H.3 ----------------------------------------------------------

    def block_executors(self) -> Tuple:
        from historical_backtest.strategy_blocks import BACKTEST_EXECUTORS
        return BACKTEST_EXECUTORS

    def block_catalog_entries(self) -> "list[Mapping]":
        from historical_backtest.strategy_blocks import (
            SMA_CROSS_BLOCK_VERSION,
            IMPLEMENTATION_REF,
            _ENTRY_PARAM_SPECS,
            _EXIT_PARAM_SPECS,
            _SMA_CROSS_STATE_REQUIREMENTS,
        )
        return [
            build_catalog_entry(
                block_id="sma_cross_entry",
                block_version=SMA_CROSS_BLOCK_VERSION,
                family="trend",
                purpose=(
                    "Демонстрационная стратегия SMA-cross (entry-роль): "
                    "инкрементальные SMA fast/slow по закрытию бара и "
                    "флаг пересечения быстрой выше медленной. "
                    "Техническая демонстрация бэктестера; НЕ прибыльная "
                    "и НЕ оптимизированная стратегия."),
                outputs=("sma_fast", "sma_slow", "cross_up"),
                param_specs=_ENTRY_PARAM_SPECS,
                implementation_ref=IMPLEMENTATION_REF,
                state_requirements=_SMA_CROSS_STATE_REQUIREMENTS,
            ),
            build_catalog_entry(
                block_id="sma_cross_exit",
                block_version=SMA_CROSS_BLOCK_VERSION,
                family="position_management_exit",
                purpose=(
                    "Демонстрационная стратегия SMA-cross (exit-роль): "
                    "флаг пересечения быстрой ниже медленной по "
                    "закрытию бара. Техническая демонстрация "
                    "бэктестера."),
                outputs=("cross_down",),
                param_specs=_EXIT_PARAM_SPECS,
                implementation_ref=IMPLEMENTATION_REF,
                state_requirements=_SMA_CROSS_STATE_REQUIREMENTS,
            ),
        ]

    # --- привязки решений и сигнальный выход --------------------------------

    def decision_output_bindings(self) -> Mapping:
        from historical_backtest.strategy_adapter import (
            build_decision_output_bindings,
        )
        return build_decision_output_bindings()

    def signal_exit_spec(self) -> SignalExitSpec:
        from historical_backtest.strategy_adapter import EXIT_INSTANCE_ID
        return SignalExitSpec(instance_id=EXIT_INSTANCE_ID,
                              output_name="cross_down")

    # --- параметры прогона (fail-closed, без молчаливых дефолтов) -----------

    def validate_config_parameters(self, parameters: Mapping) -> None:
        """Точная валидация параметров sma_cross (сообщения сохранены
        историческими — регрессионная совместимость ошибок)."""
        sma_fast = _require_positive_int(parameters, "sma_fast", "strategy")
        sma_slow = _require_positive_int(parameters, "sma_slow", "strategy")
        unknown_params = sorted(set(parameters.keys())
                                - {"sma_fast", "sma_slow"})
        if unknown_params:
            raise BacktestConfigError(
                f"strategy.parameters: неизвестные параметры "
                f"{unknown_params}; для sma_cross ожидается "
                "{sma_fast, sma_slow}",
                reason_code="strategy_parameter_unknown")
        if sma_fast >= sma_slow:
            raise BacktestConfigError(
                f"strategy.parameters: sma_fast ({sma_fast}) должен быть "
                f"меньше sma_slow ({sma_slow}) — иначе пересечение "
                "определено некорректно",
                reason_code="strategy_parameter_invalid")

    # --- профиль <-> параметры прогона ---------------------------------------

    def run_parameters_from_profile_params(
            self, profile_params: Mapping) -> "dict[str, int]":
        """Union-параметры профиля -> {sma_fast, sma_slow}.

        Fail-closed: отсутствующий обязательный параметр профиля —
        ошибка. Exit-периоды, отличающиеся от entry-периодов, в схеме
        прогона v1 не выражаются (известное ограничение, честная
        ошибка вместо молчаливой подмены значением entry)."""
        try:
            fast = int(profile_params[PROFILE_PARAM_ENTRY_FAST])
            slow = int(profile_params[PROFILE_PARAM_ENTRY_SLOW])
            exit_fast = int(profile_params[PROFILE_PARAM_EXIT_FAST])
            exit_slow = int(profile_params[PROFILE_PARAM_EXIT_SLOW])
        except KeyError as error:
            raise StrategySelectionError(
                f"профиль не содержит обязательный параметр "
                f"{error.args[0]!r} стратегии "
                f"{self.strategy_id!r} (никаких молчаливых дефолтов)",
                reason_code="profile_required_param_missing") from error
        if exit_fast != fast or exit_slow != slow:
            raise StrategySelectionError(
                "профиль sma_cross: exit-периоды "
                f"({exit_fast}, {exit_slow}) отличаются от entry-"
                f"периодов ({fast}, {slow}); схема прогона v1 выражает "
                "одну пару периодов (известное ограничение, "
                "документировано) — молчаливая подмена запрещена",
                reason_code="profile_exit_periods_unsupported")
        return {"sma_fast": fast, "sma_slow": slow}

    def profile_params_for_run_parameters(
            self, run_parameters: Mapping) -> "dict[str, int]":
        fast = int(run_parameters["sma_fast"])
        slow = int(run_parameters["sma_slow"])
        return {
            PROFILE_PARAM_ENTRY_FAST: fast,
            PROFILE_PARAM_ENTRY_SLOW: slow,
            PROFILE_PARAM_EXIT_FAST: fast,
            PROFILE_PARAM_EXIT_SLOW: slow,
        }


def build_production_catalog() -> StrategyCatalog:
    """Производственный каталог: ровно стратегии, готовые к запуску
    исторического бэктестера. Новый экземпляр при каждом вызове
    (никакого мутируемого глобального состояния)."""
    catalog = StrategyCatalog(production=True)
    catalog.register(SmaCrossStrategyAdapter())
    return catalog


def build_specification_registry(catalog: StrategyCatalog):
    """Реестр спецификаций: каталоги блоков всех стратегий
    производственного каталога + начальный каталог H.2 (31
    SPECIFIED-блок остаётся неисполнимым — ограничение H.2
    сохраняется). Для sma_cross состав идентичен историческому
    build_backtest_specification_registry()."""
    from block_registry.catalog import (
        initial_catalog_mapping,
        load_catalog_into_registry,
    )
    from block_registry.registry import BlockRegistry

    registry = BlockRegistry(allow_fixtures=False)
    load_catalog_into_registry({
        "schema_version": "block_catalog_v1",
        "catalog_version": "historical_backtest_blocks_v1",
        "catalog_kind": "initial_catalog_v1",
        "entries": catalog.block_catalog_entries(),
    }, registry)
    load_catalog_into_registry(initial_catalog_mapping(), registry)
    return registry


def register_catalog_executors(catalog: StrategyCatalog,
                               executive_registry,
                               specification_registry):
    """Явная регистрация исполнителей блоков всех стратегий каталога
    (прецедент
    historical_engine.production_blocks.register_production_executors)."""
    from strategy_runtime import ExecutiveBlockRegistry

    if not isinstance(executive_registry, ExecutiveBlockRegistry):
        raise BacktestConfigError(
            "register_catalog_executors: ожидается ExecutiveBlockRegistry",
            reason_code="executive_registry_type")
    for executor in catalog.block_executors():
        executive_registry.register(
            executor, specification_registry=specification_registry)
    return executive_registry


__all__ = [
    "SmaCrossStrategyAdapter",
    "build_production_catalog",
    "build_specification_registry",
    "register_catalog_executors",
    "PROFILE_PARAM_NAMES",
]