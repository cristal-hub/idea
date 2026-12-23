# historical_backtest/strategy_registry.py
# ЕДИНЫЙ КОНТРАКТ ТОРГОВОЙ СТРАТЕГИИ И РЕЕСТР СТРАТЕГИЙ (Stage B/C).
#
# РАЗДЕЛЕНИЕ УРОВНЕЙ (ТЗ стадии STRATEGY ARCHITECTURE & SELECTOR §2):
#   1. Торговая стратегия — правила входа/сигналы (определяется
#      адаптером стратегии: definition + блоки + привязки выходов);
#   2. Профиль стратегии — конкретные параметры выбранной стратегии
#      (принятая схема H.2 parameter_profile_v1);
#   3. Механизм исполнения — существующий виртуальный слой
#      (virtual_execution/execution_adapter; НЕ переносится в стратегию);
#   4. Исторический движок — BacktestRunner (не выбирает стратегию сам).
#
# РЕЕСТР: централизованное хранилище зарегистрированных адаптеров.
# Каждая стратегия обязана иметь уникальный strategy_id, название,
# версию, описание, статус доступности и явный интерфейс создания
# экземпляров артефактов (definition/profile/блоки/привязки).
#
# FAIL-CLOSED: неизвестный strategy_id — StrategySelectionError, а не
# автоматический выбор другой стратегии (никакого fallback). Регистрация
# дубликата strategy_id запрещена.
#
# ИЗОЛЯЦИЯ: StrategyCatalog — обычный объект; производственный каталог
# создаётся build_production_catalog() при каждом обращении (никакого
# мутируемого глобального состояния), тестовые контуры создают свои
# каталоги и регистрируют в них test-only стратегии.
#
# БЕЗОПАСНОСТЬ: только stdlib; никакой сети/брокера/системного времени.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Tuple

from historical_backtest.errors import BacktestConfigError

STATUS_AVAILABLE_TECHNICAL_DEMO = "AVAILABLE_TECHNICAL_DEMO"
STATUS_TEST_ONLY = "TEST_ONLY"


class StrategySelectionError(BacktestConfigError):
    """Ошибка явного выбора стратегии (fail-closed, без fallback)."""


@dataclass(frozen=True)
class SignalExitSpec:
    """Контракт сигнального выхода стратегии (glue-слой бэктестера):
    какой выход блока какого экземпляра читается как сигнал
    «закрыть позицию на СЛЕДУЮЩЕЙ свече» (NEXT_BAR_OPEN). Само
    исполнение выполняет существующий BacktestGlueExitExecutor."""
    instance_id: str
    output_name: str

    def as_dict(self) -> Mapping:
        return {"instance_id": self.instance_id,
                "output_name": self.output_name}


@dataclass(frozen=True)
class StrategyDescriptor:
    """Паспорт стратегии для реестра и CLI (strategies list/show)."""
    strategy_id: str
    name: str
    version: str
    family: str
    description: str
    status: str
    status_note: str
    run_parameters: Tuple[Mapping, ...] = ()
    profile_param_names: Tuple[str, ...] = ()
    executable: bool = True

    def as_dict(self) -> Mapping:
        return {
            "strategy_id": self.strategy_id,
            "name": self.name,
            "version": self.version,
            "family": self.family,
            "description": self.description,
            "status": self.status,
            "status_note": self.status_note,
            "run_parameters": [dict(spec) for spec in self.run_parameters],
            "profile_param_names": list(self.profile_param_names),
            "executable": self.executable,
        }


class StrategyAdapter:
    """Единый интерфейс стратегии: создание артефактов H.2/H.3 и
    привязок решений из параметров прогона.

    АДАПТЕР НЕ СОДЕРЖИТ торговой логики исполнения — только сборку
    артефактов принятых контрактов (strategy_definitions/
    parameter_profiles/block_registry/decision_engine) из явных
    параметров. Исполнение сигналов — существующий слой бэктестера.
    """

    #: уникальный идентификатор стратегии (константа подкласса)
    strategy_id: str = ""

    def descriptor(self) -> StrategyDescriptor:
        raise NotImplementedError(
            "StrategyAdapter.descriptor: подкласс обязан вернуть "
            "StrategyDescriptor")

    def build_definition_mapping(self, run_parameters: Mapping) -> Mapping:
        raise NotImplementedError(
            "StrategyAdapter.build_definition_mapping")

    def build_profile_mapping(self, run_parameters: Mapping, *,
                              profile_id: str,
                              profile_version: str = "1.0.0") -> Mapping:
        raise NotImplementedError(
            "StrategyAdapter.build_profile_mapping")

    def block_executors(self) -> Tuple:
        """BlockExecutor-исполнители стратегии (H.3) для регистрации."""
        return ()

    def block_catalog_entries(self) -> "list[Mapping]":
        """Записи block_catalog_v1 для спецификационного реестра."""
        return []

    def decision_output_bindings(self) -> Mapping:
        """Привязки выходов DecisionConfig (condition_id -> output)."""
        raise NotImplementedError(
            "StrategyAdapter.decision_output_bindings")

    def signal_exit_spec(self) -> SignalExitSpec:
        """Контракт сигнального выхода (glue): экземпляр + имя выхода."""
        raise NotImplementedError(
            "StrategyAdapter.signal_exit_spec")

    def validate_config_parameters(self, parameters: Mapping) -> None:
        """Проверка параметров прогона стратегии (fail-closed).

        Каждый исполняемый адаптер обязан реализовать собственную
        строгую валидацию. Базовая реализация намеренно падает, чтобы
        новый адаптер нельзя было случайно запустить без проверки.
        """
        raise NotImplementedError(
            "StrategyAdapter.validate_config_parameters: адаптер "
            "обязан реализовать строгую валидацию параметров")

    def run_parameters_from_profile_params(
            self, profile_params: Mapping) -> "dict[str, Any]":
        """Union-параметры профиля (parameter_profile_v1) -> параметры
        прогона. Отсутствие обязательного параметра — ошибка."""
        raise NotImplementedError(
            "StrategyAdapter.run_parameters_from_profile_params")

    def profile_params_for_run_parameters(
            self, run_parameters: Mapping) -> "dict[str, Any]":
        """Обратное отображение: параметры прогона -> union-параметры
        (для проверки согласованности профиля и конфигурации)."""
        raise NotImplementedError(
            "StrategyAdapter.profile_params_for_run_parameters")


class StrategyCatalog:
    """Реестр зарегистрированных стратегий (без fallback).

    Повторная регистрация того же strategy_id запрещена; get() по
    неизвестному идентификатору — StrategySelectionError.
    """

    def __init__(self, *, production: bool = False) -> None:
        self._adapters: "dict[str, StrategyAdapter]" = {}
        self._production = bool(production)

    def _validate_adapter(self, adapter: StrategyAdapter) -> StrategyDescriptor:
        descriptor = adapter.descriptor()
        if not isinstance(descriptor, StrategyDescriptor):
            raise StrategySelectionError(
                "catalog: adapter.descriptor() обязан вернуть "
                "StrategyDescriptor",
                reason_code="strategy_descriptor_invalid")
        if descriptor.strategy_id != adapter.strategy_id:
            raise StrategySelectionError(
                "catalog: strategy_id дескриптора не совпадает с "
                "adapter.strategy_id",
                reason_code="strategy_descriptor_id_mismatch")
        if self._production:
            if descriptor.status == STATUS_TEST_ONLY:
                raise StrategySelectionError(
                    f"production catalog: стратегия {adapter.strategy_id!r} "
                    "имеет статус TEST_ONLY и не может быть запущена",
                    reason_code="strategy_test_only_forbidden")
            if not descriptor.executable:
                raise StrategySelectionError(
                    f"production catalog: стратегия {adapter.strategy_id!r} "
                    "помечена executable=False",
                    reason_code="strategy_not_executable")
            if (type(adapter).validate_config_parameters
                    is StrategyAdapter.validate_config_parameters):
                raise StrategySelectionError(
                    f"production catalog: адаптер {adapter.strategy_id!r} "
                    "не реализует validate_config_parameters(); запуск "
                    "без строгой проверки параметров запрещён",
                    reason_code="strategy_parameter_validator_missing")
        return descriptor

    def register(self, adapter: StrategyAdapter) -> StrategyAdapter:
        if not isinstance(adapter, StrategyAdapter):
            raise StrategySelectionError(
                "catalog.register: ожидается StrategyAdapter; получено "
                f"{type(adapter).__name__}",
                reason_code="strategy_adapter_type")
        strategy_id = adapter.strategy_id
        if not isinstance(strategy_id, str) or not strategy_id.strip():
            raise StrategySelectionError(
                "catalog.register: adapter.strategy_id обязан быть "
                "непустой строкой",
                reason_code="strategy_id_invalid")
        self._validate_adapter(adapter)
        if strategy_id in self._adapters:
            raise StrategySelectionError(
                f"catalog.register: стратегия {strategy_id!r} уже "
                "зарегистрирована (дубликат strategy_id запрещён)",
                reason_code="strategy_id_duplicate")
        self._adapters[strategy_id] = adapter
        return adapter

    def has(self, strategy_id: str) -> bool:
        return strategy_id in self._adapters

    def get(self, strategy_id: str) -> StrategyAdapter:
        """Fail-closed: неизвестный strategy_id — ошибка, БЕЗ выбора
        другой стратегии (никакого fallback)."""
        adapter = self._adapters.get(strategy_id)
        if adapter is None:
            raise StrategySelectionError(
                f"стратегия {strategy_id!r} не зарегистрирована; "
                f"доступные: {self.strategy_ids()} "
                "(неявный выбор другой стратегии запрещён)",
                reason_code="strategy_unknown")
        # Повторная проверка при чтении защищает production-каталог и
        # от изменения descriptor/status адаптера после регистрации.
        self._validate_adapter(adapter)
        return adapter

    def strategy_ids(self) -> Tuple[str, ...]:
        return tuple(sorted(self._adapters))

    def descriptors(self) -> Tuple[StrategyDescriptor, ...]:
        return tuple(self._adapters[key].descriptor()
                     for key in sorted(self._adapters))

    def block_executors(self) -> Tuple:
        return tuple(executor
                     for key in sorted(self._adapters)
                     for executor in self._adapters[key].block_executors())

    def block_catalog_entries(self) -> "list[Mapping]":
        entries: "list[Mapping]" = []
        for key in sorted(self._adapters):
            entries.extend(self._adapters[key].block_catalog_entries())
        return entries


def build_catalog_entry(*, block_id: str, block_version: str,
                        family: str, purpose: str,
                        outputs: Tuple[str, ...],
                        param_specs: Tuple[Mapping, ...],
                        implementation_ref: str,
                        state_requirements: Tuple[str, ...]) -> Mapping:
    """Запись block_catalog_v1 (16 ключей; прецедент
    historical_engine/tests/test_hep3_bar_range.py::bar_range_spec_entry):
    production-статус IMPLEMENTED + implementation_ref; fixture=False."""
    return {
        "block_id": block_id,
        "block_version": block_version,
        "contract_version": "block_contract_v1",
        "family": family,
        "purpose": purpose,
        "inputs": ["BAR_CLOSED"],
        "outputs": list(outputs),
        "param_specs": [dict(spec) for spec in param_specs],
        "required_history_hint": 0,
        "stateful": True,
        "state_requirements": list(state_requirements),
        "historical_engine_compatibility": {
            "supported": False,
            "engines": [],
            "notes": (
                "Реализован BlockExecutor пакета historical_backtest "
                "(исполнение через ExecutiveBlockRegistry H.3 на "
                "исторических данных; EXECUTION_DISABLED HE-3 не "
                "затрагивается; promote на ENGINE_SUPPORTED — отдельное "
                "решение владельца)."),
        },
        "usage_constraints": [
            "COMPUTATION_ONLY",
            "DETERMINISTIC_PURE_FUNCTION",
            "NO_SYSTEM_TIME",
            "NO_RANDOMNESS",
            "SIGNAL_SOURCE_FOR_BACKTEST_ONLY",
            "NOT_AN_ORDER",
        ],
        "status": "IMPLEMENTED",
        "fixture": False,
        "implementation_ref": implementation_ref,
    }


__all__ = [
    "STATUS_AVAILABLE_TECHNICAL_DEMO",
    "STATUS_TEST_ONLY",
    "SignalExitSpec",
    "StrategyAdapter",
    "StrategyCatalog",
    "StrategyDescriptor",
    "StrategySelectionError",
    "build_catalog_entry",
]