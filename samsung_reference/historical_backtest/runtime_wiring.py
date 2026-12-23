# historical_backtest/runtime_wiring.py
# ЕДИНСТВЕННАЯ ЯВНАЯ КОМПОЗИЦИЯ исторического бэктеста (ТЗ §1.1/§2):
# отдельный безопасный путь исторического исполнения поверх ПУБЛИЧНЫХ
# API принятых компонентов. EXECUTION_DISABLED существующего HE-3
# остаётся неизменным (проверяется в historical_backtest/__init__.py);
# настоящий стек НЕ использует VirtualIntegrationBuilder/
# VirtualHistoryRunner и не затрагивает fixture-каталог HE-3.
#
# ЦЕПОЧКА: H.2 (definition/profile/registry/selection) -> H.3
# (RuntimeInstance + РЕАЛЬНЫЕ SMA-блоки) -> H.5 (диспетчер/цикл/
# RunSpec) -> H.6 (DecisionEngine) -> H.7.0/1/2 (stream/interpreter/
# RiskGate) -> H.7.3.1 (VPM — единственный владелец позиций) ->
# H.7.5 (ExecutionEngine execution_enabled=True + ExecutionCompositionRoot).
#
# ВХОДЫ исполняются через виртуальные ордера ExecutionEngine (сигнал на
# закрытии N -> исполнение по OPEN N+1 с проскальзыванием — ТЗ §3.4);
# ВЫХОДЫ — через BacktestGlueExitExecutor (обоснование в
# execution_adapter.py). Комиссии/проскальзывание — BacktestCostModel
# (FeesPolicy VPM — явные нули; двойного учёта нет — ТЗ §9.4).
#
# РИСК-КОНТЕКСТ (PD-16): реальные подтверждённые количества позиций из
# публичных view VPM + проформа экспозиции заявки + реализованный
# net-PnL портфеля + серия убытков; отсутствие данных → None и раздел
# НЕ объявляется (отсутствие ≠ ноль).
#
# ДЕТЕРМИНИЗМ: execution_run_id = "run_" + config_sha256[:24];
# id-генераторы детерминированы; никакой случайности/wall-clock.
#
# БЕЗОПАСНОСТЬ: только stdlib; виртуальное исполнение на исторических
# данных; сеть/брокер/реальные ордера отсутствуют по построению.

from __future__ import annotations

from typing import Any, Mapping, Optional

from validators.canonical import canonical_sha256

from block_registry.registry import BlockRegistry
from strategy_definitions.model import DefinitionDocument
from strategy_definitions.store import DefinitionStore
from parameter_profiles.model import ParameterProfile
from parameter_profiles.store import ProfileStore
from active_selection.manager import ActiveSelectionManager

from strategy_runtime import (
    ExecutiveBlockRegistry,
    RuntimeManager,
    SequentialIdGenerator,
)

from runtime_orchestration import (
    EventDispatcher,
    ExecutionRunRegistry,
    InstrumentDirectory,
    RuntimeAssembler,
    RuntimeLifecycleController,
    SequentialEventLoop,
)
from runtime_orchestration.event_loop import deterministic_stream_merge

import decision_engine as de
import decision_stream as ds
import risk_gate as rg
import signal_interpretation as si
import virtual_position as vp
from virtual_position.dictionaries import POSITION_STATUS_VALUES

import virtual_execution as ve
from virtual_execution.composition import (
    ExecutionCompositionRoot,
    VpmPositionStateSource,
)
from virtual_execution.journal import ExecutionJournal

from historical_backtest.config import BacktestConfig
from historical_backtest.cost_model import BacktestCostModel
from historical_backtest.errors import BacktestConfigError
from historical_backtest.execution_adapter import (
    BacktestGlueExitExecutor,
    BacktestNextBarOpenPriceProvider,
    PROVIDER_VERSIONS,
)
from historical_backtest.portfolio import BacktestPortfolio
from historical_backtest.strategy_catalog import (
    build_production_catalog,
    build_specification_registry,
    register_catalog_executors,
)

EXECUTION_POLICY_VERSION = "backtest_execution_v1"
POSITION_POLICY_VERSION = "backtest_position_policy_v1"
RISK_PROFILE_ID = "backtest_risk_profile"
RISK_POLICY_VERSION = "backtest_risk_policy_v1"
DECISION_POLICY_VERSION = "h6_policy_v1"


def deterministic_execution_run_id(config: BacktestConfig) -> str:
    """Детерминированный идентификатор прогона из хеша конфигурации
    (одинаковая конфигурация → одинаковый run_id; рандомных UUID нет)."""
    return f"run_{config.config_sha256[:24]}"


def build_risk_profile(config: BacktestConfig) -> rg.RiskProfile:
    """RiskProfile из конфигурации: одна открытая позиция на инструмент
    (ТЗ §4.4), портфельный лимит = число инструментов, опциональные
    лимиты экспозиции/серии убытков из конфигурации."""
    constraints = {
        "MAX_ACTIVE_POSITIONS": {"enabled": True,
                                 "limit": len(config.instruments)},
        "MAX_POSITIONS_PER_INSTRUMENT": {"enabled": True, "limit": 1},
        "MAX_INSTRUMENT_EXPOSURE": {"enabled": False, "limit": 0.0},
        "MAX_TOTAL_EXPOSURE": {
            "enabled": config.risk.max_total_exposure is not None,
            "limit": float(config.risk.max_total_exposure or 0.0)},
        "MIN_PERIOD_PNL": {"enabled": False, "limit": 0.0},
        "MAX_CONSECUTIVE_LOSSES": {
            "enabled": config.risk.max_consecutive_losses is not None,
            "limit": int(config.risk.max_consecutive_losses or 0)},
    }
    specs = {}
    for group, spec in constraints.items():
        specs[group] = rg.ConstraintSpec(
            enabled=spec["enabled"],
            limit=spec["limit"])
    payload = {
        "profile_id": RISK_PROFILE_ID,
        "risk_policy_version": RISK_POLICY_VERSION,
        "constraints": {group: spec.as_dict()
                        for group, spec in sorted(specs.items())},
    }
    return rg.RiskProfile(
        risk_policy_sha256=canonical_sha256(payload),
        profile_id=RISK_PROFILE_ID,
        risk_policy_version=RISK_POLICY_VERSION,
        constraints=specs,
    )


def build_position_policy(config: BacktestConfig) \
        -> vp.PositionOperationPolicy:
    """Политика позиций VPM: направление/количество — ЯВНЫЕ
    OWNER_MAPPING по инструментам из конфигурации; FeesPolicy — ЯВНЫЕ
    нули (процентные комиссии считает BacktestCostModel; ТЗ §9.4);
    лотность/точность enforced конфигурацией и провайдером цены."""
    mappings_direction = {}
    mappings_quantity = {}
    for item in config.instruments:
        mappings_direction[item.instrument_id] = item.direction
        mappings_quantity[item.instrument_id] = float(item.quantity)
    return vp.build_policy(
        position_policy_version=POSITION_POLICY_VERSION,
        direction_policy={
            "mode": "OWNER_MAPPING",
            "mappings": mappings_direction,
            "direction_policy_version": "dir_v1",
        },
        quantity_policy={
            "mode": "OWNER_MAPPING",
            "fixed_value": None,
            "mappings": mappings_quantity,
            "quantity_policy_version": "qty_v1",
        },
        price_policy={
            "basis": "OWNER_EXPLICIT",
            "provider_versions": list(PROVIDER_VERSIONS),
            "price_policy_version": "price_v1",
        },
        precision_policy={
            "rounding": "NONE", "tick_size": None,
            "price_precision": None,
            "precision_policy_version": "prec_v1",
        },
        fees_policy={
            "mode": "PER_TRANSITION_AMOUNT",
            "entry_fee_amount": 0.0, "exit_fee_amount": 0.0,
            "fee_policy_version": "fees_v1",
        },
        units_policy={
            "quantity_unit": "shares",
            "price_currency": config.account_currency,
            "value_unit": config.account_currency,
            "units_policy_version": "u_v1",
        },
        open_position_policy={"mode": "ENTRY_IGNORED_POSITION_OPEN"},
        reset_clearing_policy={"mode": "WITHOUT_REALIZATION"},
        valuation_policy={
            "exposure_basis": "MARK_PRICE",
            "scope": "RUNTIME_INSTANCE",
            "flat_exposure": "ZERO_WHEN_CONFIRMED",
        },
        period_policy={
            "period": "STREAM_EPOCH",
            "streak_rules": {"LOSS": "INCREMENT", "WIN": "RESET_TO_ZERO",
                             "BREAKEVEN": "UNCHANGED",
                             "RESET_CLEARING": "UNCHANGED"},
        },
    )


class BacktestStack:
    """Полная сборка стекa бэктестера (одна сборка = один прогон).

    Выбор стратегии ЯВЕН: стратегия берётся из производственного
    каталога по config.strategy_id (неизвестная — fail-closed); профиль
    либо синтезирован адаптером стратегии из параметров прогона, либо
    передан владельцем (--profile); выбор активируется принятым
    ActiveSelectionManager H.2 (полная валидация профиля, fail-closed,
    отпечатки профиля для отчёта)."""

    def __init__(self, *, config: BacktestConfig, dataset,
                 profile=None, selection_mode: "str | None" = None,
                 catalog=None) -> None:
        self.config = config
        self.dataset = dataset
        instrument_configs = sorted(config.instruments,
                                    key=lambda item: item.instrument_id)
        self.instrument_configs = tuple(instrument_configs)
        self._instrument_by_id = {item.instrument_id: item
                                  for item in instrument_configs}

        # --- единый контракт стратегии: каталог + адаптер -----------------
        # catalog — необязательный реестр (тестовые контуры подставляют
        # собственный; по умолчанию — производственный каталог).
        self.catalog = catalog
        if self.catalog is None:
            self.catalog = build_production_catalog()
        self.strategy_adapter = self.catalog.get(config.strategy_id)

        # --- H.2: реестры и артефакты стратегии ---------------------------
        self.specification_registry: BlockRegistry = \
            build_specification_registry(self.catalog)
        self.executive_registry: ExecutiveBlockRegistry = \
            register_catalog_executors(self.catalog,
                                       ExecutiveBlockRegistry(),
                                       self.specification_registry)
        run_parameters = dict(config.strategy_parameters)
        self.definition_mapping = \
            self.strategy_adapter.build_definition_mapping(run_parameters)
        if profile is not None:
            self.profile = profile
        else:
            self.profile_mapping = \
                self.strategy_adapter.build_profile_mapping(
                    run_parameters, profile_id=config.profile_id)
            self.profile = ParameterProfile.from_mapping(
                self.profile_mapping)
        self.definition = DefinitionDocument.from_mapping(
            self.definition_mapping)
        self.definition_store = DefinitionStore()
        self.profile_store = ProfileStore()
        self.definition_store.register(self.definition)
        self.profile_store.register(self.profile)
        self.selection = ActiveSelectionManager(
            self.definition_store, self.profile_store,
            self.specification_registry)
        # ЯВНАЯ активация выбора (H.2 §8): полная валидация профиля
        # против definition и реестра + запись выбора с отпечатками.
        # activated_at_utc — фиксированная константа (детерминизм:
        # артефакты прогона не зависят от wall-clock).
        from historical_backtest.strategy_adapter import (
            PROFILE_CREATED_AT_UTC,
        )
        self.selection_record = self.selection.activate(
            strategy_id=config.strategy_id,
            strategy_version=config.strategy_version,
            profile_id=self.profile.profile_id,
            profile_version=self.profile.profile_version,
            scope="GLOBAL",
            activated_at_utc=PROFILE_CREATED_AT_UTC,
            activated_by="historical_backtest")
        # Режим явного выбора (уровень бэктестера): из CLI
        # (resolve_selection) либо выводится по наличию профиля.
        self.selection_mode = selection_mode \
            or ("CLI_PROFILE" if profile is not None else "CONFIG")

        # --- инструменты ---------------------------------------------------
        self.instruments = InstrumentDirectory()
        for item in instrument_configs:
            self.instruments.bind(figi=item.figi, ticker=item.ticker,
                                  instrument_id=item.instrument_id)

        # --- идентичность прогона ------------------------------------------
        self.execution_run_id = deterministic_execution_run_id(config)
        self.data_source_id = dataset.manifest.dataset_sha256
        self.run_registry = ExecutionRunRegistry(
            id_generator=lambda: self.execution_run_id)
        self.manager = RuntimeManager(
            id_generator=SequentialIdGenerator(prefix="rti_bt"))

        self.assembler = RuntimeAssembler(
            definitions=self.definition_store,
            profiles=self.profile_store,
            selection=self.selection,
            specification_registry=self.specification_registry,
            executive_registry=self.executive_registry,
            run_registry=self.run_registry,
            instruments=self.instruments,
            runtime_manager=self.manager,
        )
        self.controller = RuntimeLifecycleController()

        self.instances: "dict[str, Any]" = {}
        self.rid_by_instrument: "dict[str, str]" = {}
        self.instrument_by_rid: "dict[str, Any]" = {}
        for item in instrument_configs:
            assembled = self.assembler.assemble(
                figi=item.figi, ticker=item.ticker,
                execution_run_id=self.execution_run_id,
                strategy_id=config.strategy_id,
                profile_id=config.profile_id,
                profile_version=self.profile.profile_version,
                data_source_id=self.data_source_id,
            )
            instance = assembled.instance
            activation = self.controller.activate(instance)
            if activation.to_status != "ACTIVE":
                raise BacktestConfigError(
                    f"активация экземпляра {instance.runtime_instance_id!r} "
                    f"не достигла ACTIVE ({activation.to_status})",
                    reason_code="instance_activation_failed")
            self.instances[instance.runtime_instance_id] = instance
            self.rid_by_instrument[item.instrument_id] = \
                instance.runtime_instance_id
            self.instrument_by_rid[instance.runtime_instance_id] = item
        self.rids: "tuple[str, ...]" = tuple(sorted(self.instances))

        # --- H.5: диспетчер + цикл -----------------------------------------
        self.dispatcher = EventDispatcher(
            instances=dict(self.instances),
            run_registry=self.run_registry)
        self.loop = SequentialEventLoop(dispatcher=self.dispatcher)

        # --- H.6: DecisionEngine -------------------------------------------
        self.decision_engine = de.DecisionEngine(
            de.DecisionConfig(
                output_bindings=self.strategy_adapter.
                decision_output_bindings(),
                scoring_threshold_param=None,
                cadence_mode=de.CADENCE_BAR_ONLY,
                policy_version=DECISION_POLICY_VERSION),
            self.definition, self.profile, self.specification_registry)
        self.adapter = de.DecisionInputAdapter(
            state=self.decision_engine.state)

        # --- H.7.0: DecisionStream -----------------------------------------
        self.reader = ds.DecisionStreamReader(
            bindings={rid: self.instances[rid] for rid in self.rids})

        # --- H.7.1 / H.7.2 ---------------------------------------------------
        self.interpreter = si.SignalInterpreter()
        self.gate = rg.RiskGate()
        self.risk_profile = build_risk_profile(config)
        for rid in self.rids:
            self.gate.set_profile(rid, self.risk_profile)

        # --- расходы/портфель/провайдеры -------------------------------------
        self.cost_model = BacktestCostModel(config.costs)
        self.portfolio = BacktestPortfolio(config, self.cost_model)
        self.price_provider = BacktestNextBarOpenPriceProvider(
            instruments=self._instrument_by_id,
            cost_model=self.cost_model, portfolio=self.portfolio)

        # --- H.7.3.1: VPM + slot-identity (задокументированное
        #     исключение приватности — прецедент
        #     virtual_execution/tests/stack.py:520-525) -------------------
        self.position_policy = build_position_policy(config)
        self.vpm = vp.VirtualPositionManager(policy=self.position_policy)
        self._register_slots()

        # --- glue-исполнитель выходов ----------------------------------------
        self.exit_executor = BacktestGlueExitExecutor(
            position_manager=self.vpm,
            risk_gate=self.gate,
            risk_context_factory=self._risk_context_factory,
            instruments=self._instrument_by_id,
            cost_model=self.cost_model,
            decision_config_sha256=
                self.decision_engine.decision_config_sha256)

        # --- H.7.5: движок исполнения + composition root ---------------------
        self.execution_config = ve.ExecutionConfig(
            execution_policy_version=EXECUTION_POLICY_VERSION,
            execution_enabled=True)
        self.engine_journal = ExecutionJournal()
        self.engine = ve.ExecutionEngine(
            policy=self.position_policy, config=self.execution_config,
            state_source=VpmPositionStateSource(self.vpm),
            journal=self.engine_journal)
        self.composition = ExecutionCompositionRoot(
            position_policy=self.position_policy,
            execution_config=self.execution_config,
            position_manager=self.vpm,
            event_loop=self.loop,
            decision_input_adapter=self.adapter,
            decision_engine=self.decision_engine,
            stream_reader=self.reader,
            signal_interpreter=self.interpreter,
            risk_gate=self.gate,
            risk_context_factory=self._risk_context_factory,
            stream_merge=deterministic_stream_merge,
            instance_reactivator=self._reactivate,
            instance_resolver=lambda rid: self.instances[rid],
            price_provider=self.price_provider,
            engine=self.engine,
        )

    # --- идентичность стратегии/профиля (Stage G) ---------------------------

    @property
    def signal_exit(self):
        """Контракт сигнального выхода выбранной стратегии (glue)."""
        return self.strategy_adapter.signal_exit_spec()

    def strategy_identity(self) -> Mapping:
        """Полная идентификация выбранной стратегии и профиля для
        отчётов/метаданных прогона (Stage G): идентификаторы, версии,
        отпечатки definition/profile/config и режимы выбора
        (selection_mode — уровень бэктестера/CLI; h2_selection_mode —
        режим записи H.2 ActiveSelectionManager: MANUAL)."""
        record = self.selection_record
        return {
            "strategy_id": self.config.strategy_id,
            "strategy_version": self.config.strategy_version,
            "profile_id": self.profile.profile_id,
            "profile_version": self.profile.profile_version,
            "definition_sha256": self.decision_engine.definition_sha256,
            "profile_hash": self.decision_engine.profile_hash,
            "profile_config_hash": self.decision_engine.config_hash,
            "selection_profile_hash": record.profile_hash,
            "selection_profile_content_sha256":
                record.profile_content_sha256,
            "selection_id": record.selection_id,
            "selection_mode": self.selection_mode,
            "h2_selection_mode": record.selection_mode,
            "strategy_parameters": dict(self.config.strategy_parameters),
        }

    # --- slot-identity -------------------------------------------------------

    def _register_slots(self) -> None:
        identity = vp.SlotIdentity(
            definition_sha256=self.decision_engine.definition_sha256,
            profile_hash=self.decision_engine.profile_hash)
        for rid in self.rids:
            self.vpm._register_slot_identity(rid, identity)

    def _reactivate(self, rid: str) -> Mapping[str, Any]:
        instance = self.instances.get(rid)
        if instance is None:
            return {"runtime_instance_id": rid, "skipped": True}
        from_status = instance.lifecycle_status.value
        self.controller.reinitialize(instance)
        mid_status = instance.lifecycle_status.value
        activation = self.controller.activate(instance)
        return {
            "runtime_instance_id": rid,
            "from_status": from_status,
            "reinitialized_to": mid_status,
            "activated_to": activation.to_status,
        }

    # --- RiskContext (PD-16) ----------------------------------------------

    def _open_status(self, rid: str) -> bool:
        view = self.vpm.position_view(rid)
        return view is not None and view.status == "OPEN"

    def _pending_notional(self, instrument_id: Optional[str] = None) \
            -> float:
        """Суммарный номинал PENDING-ордеров (все инструменты или один):
        заявка на вход ещё не открыла позицию, но капитал под неё
        резервируется — проформа экспозиции обязана её учитывать
        (иначе две одновременные заявки проходят лимит капитала)."""
        total = 0.0
        for order in self.engine.pending_orders():
            if instrument_id is not None and \
                    order.instrument_id != instrument_id:
                continue
            mark = self.portfolio.mark(order.instrument_id)
            if mark is None:
                continue
            total += float(order.quantity) * float(mark)
        return total

    def _risk_context_factory(self, fields: Mapping[str, Any]) \
            -> rg.RiskContext:
        """Реальный RiskContext: подтверждённые количества позиций из
        публичных view VPM + проформа экспозиции заявки (открытые
        позиции + номиналы PENDING-ордеров + заявляемое вхождение) +
        реализованный net-PnL + серия убытков портфеля. Раздел
        объявляется ТОЛЬКО когда все его поля известны (отсутствие
        данных ≠ ноль)."""
        instrument_id = fields.get("instrument_id")
        instrument_config = self._instrument_by_id.get(instrument_id)
        portfolio = self.portfolio
        open_count = 0
        for rid in self.rids:
            if self._open_status(rid):
                open_count += 1
        instrument_open = 0
        rid = self.rid_by_instrument.get(instrument_id)
        if rid is not None and self._open_status(rid):
            instrument_open = 1
        instrument_exposure = None
        total_exposure = None
        if instrument_config is not None:
            mark = portfolio.mark(instrument_id)
            if mark is not None:
                instrument_exposure = portfolio.pro_forma_exposure_float(
                    instrument_id, instrument_config.quantity)
                if instrument_exposure is not None:
                    instrument_exposure += \
                        self._pending_notional(instrument_id)
                total_exposure = portfolio.total_exposure_float(
                    instrument_id, instrument_config.quantity)
                if total_exposure is not None:
                    total_exposure += self._pending_notional()
        period_pnl = float(portfolio.realized_net)
        consecutive_losses = portfolio.consecutive_losses
        sections = ["PORTFOLIO_POSITIONS", "CUMULATIVE_RESULT",
                    "CONSECUTIVE_LOSSES"]
        if instrument_exposure is not None:
            sections.append("INSTRUMENT_EXPOSURE")
        if total_exposure is not None:
            sections.append("TOTAL_EXPOSURE")
        context_fields = dict(fields)
        context_fields.update({
            "provided_sections": tuple(sorted(sections)),
            "active_positions_count": int(open_count),
            "instrument_positions_count": int(instrument_open),
            "instrument_exposure": instrument_exposure,
            "total_exposure": total_exposure,
            "period_pnl": float(period_pnl),
            "consecutive_losses": int(consecutive_losses),
        })
        sha = canonical_sha256(dict(context_fields))
        return rg.RiskContext(risk_context_sha256=sha,
                              **context_fields)

    # --- прочее ----------------------------------------------------------------

    def instrument_for_rid(self, rid: str):
        return self.instrument_by_rid[rid]

    def rid_for_instrument(self, instrument_id: str) -> Optional[str]:
        return self.rid_by_instrument.get(instrument_id)

    def open_rids(self) -> "tuple[str, ...]":
        return tuple(rid for rid in self.rids if self._open_status(rid))


__all__ = [
    "BacktestStack",
    "build_risk_profile",
    "build_position_policy",
    "deterministic_execution_run_id",
    "EXECUTION_POLICY_VERSION",
    "POSITION_POLICY_VERSION",
    "POSITION_STATUS_VALUES",
]
