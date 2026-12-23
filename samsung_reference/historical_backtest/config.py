# historical_backtest/config.py
# ФАЗА 6 ТЗ: конфигурация стратегии/инструментов/данных/рисков/расходов/
# исполнения без редактирования Python-кода. Строгая валидация ДО прогона:
# отсутствующее обязательное значение вызывает понятную
# BacktestConfigError, а не молчаливую замену дефолтом (ТЗ §8.2).
#
# ДЕФОЛТЫ ТОЛЬКО ТАМ, ГДЕ ТЗ ЯВНО ИХ ЗАДАЁТ: торговые расходы (§9:
# комиссия 0.05%/0.05%, проскальзывание 0.02%/0.02% — «ставки по
# умолчанию», изменяемые в конфигурации).
#
# ЕДИНСТВЕННЫЙ ИСТОЧНИК ИСТИНЫ strategy_id: производственный каталог
# стратегий (strategy_catalog); параметр catalog параметров parse_config
# позволяет тестовым контурам подставлять собственный реестр
# (изоляция, никакого глобального состояния).
#
# ХЕШ КОНФИГУРАЦИИ: canonical_sha256 (принятый H.2 validators.canonical)
# нормализованного отображения конфигурации; сохраняется в журнале и
# отчёте (Gate 7). Входы хеша НЕ изменяются: strategy_parameters —
# производное поле от strategy.parameters и в хеш не добавляется.
# Никакого wall-clock/случайности.
#
# БЕЗОПАСНОСТЬ: только stdlib; конфигурация не может включить реальное
# исполнение, сеть или брокера (полей для этого не существует).

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from validators.canonical import canonical_sha256

from historical_backtest.errors import BacktestConfigError

# --- закрытые словари значений -------------------------------------------------

SUPPORTED_SCHEMA_VERSIONS = ("1.0",)
SUPPORTED_POSITION_SIZE_MODES = ("FIXED_QUANTITY",)
SUPPORTED_SIGNAL_EXECUTION = ("NEXT_BAR_OPEN",)
SUPPORTED_INTRABAR_POLICIES = ("CONSERVATIVE_STOP_FIRST",)
SUPPORTED_END_OF_DATA_POLICIES = ("MARK_TO_MARKET", "CLOSE_AT_LAST_CLOSE")
SUPPORTED_DIRECTIONS = ("LONG", "SHORT")

_INSTRUMENT_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]{2,63}$")
_RUN_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]{2,63}$")
_FIGI_PATTERN = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")
_TICKER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Ставки владельца по умолчанию (ТЗ §9) — единственные значения, для
# которых ТЗ прямо предписывает дефолт.
DEFAULT_COSTS: Mapping[str, float] = {
    "commission_buy_pct": 0.05,
    "commission_sell_pct": 0.05,
    "slippage_buy_pct": 0.02,
    "slippage_sell_pct": 0.02,
}


def _fail(message: str) -> None:
    raise BacktestConfigError(message)


def _require_mapping(value: Any, where: str) -> Mapping:
    if not isinstance(value, Mapping):
        _fail(f"{where}: ожидается JSON-объект; получено "
              f"{type(value).__name__}")
    return value


def _require_str(mapping: Mapping, key: str, where: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        _fail(f"{where}: обязательное поле {key!r} отсутствует или пусто "
              "(никакого молчаливого дефолта)")
    return value


def _require_bool(mapping: Mapping, key: str, where: str) -> bool:
    value = mapping.get(key)
    if not isinstance(value, bool):
        _fail(f"{where}: поле {key!r} обязательно и должно быть bool; "
              f"получено {value!r}")
    return value


def _require_positive_number(mapping: Mapping, key: str, where: str,
                             *, allow_int: bool = True) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{where}: поле {key!r} обязательно и должно быть числом; "
              f"получено {value!r}")
    value = float(value)
    if not (value == value) or value in (float("inf"), float("-inf")):
        _fail(f"{where}: поле {key!r} не конечно ({value!r})")
    if value <= 0.0:
        _fail(f"{where}: поле {key!r} должно быть > 0; получено {value!r}")
    return value


def _require_non_negative_number(mapping: Mapping, key: str,
                                 where: str) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{where}: поле {key!r} обязательно и должно быть числом; "
              f"получено {value!r}")
    value = float(value)
    if not (value == value) or value in (float("inf"), float("-inf")):
        _fail(f"{where}: поле {key!r} не конечно ({value!r})")
    if value < 0.0:
        _fail(f"{where}: поле {key!r} должно быть >= 0; получено {value!r}")
    return value


def _optional_positive_int(mapping: Mapping, key: str,
                           where: str) -> Optional[int]:
    value = mapping.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        _fail(f"{where}: поле {key!r} должно быть целым числом > 0 "
              f"или null; получено {value!r}")
    return int(value)


def _require_positive_int(mapping: Mapping, key: str, where: str) -> int:
    value = _optional_positive_int(mapping, key, where)
    if value is None:
        _fail(f"{where}: обязательное поле {key!r} отсутствует "
              "(никакого молчаливого дефолта)")
    return int(value)


def _require_enum(mapping: Mapping, key: str, where: str,
                  allowed: Tuple[str, ...]) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or value not in allowed:
        _fail(f"{where}: поле {key!r} обязательно и должно быть одним из "
              f"{list(allowed)}; получено {value!r}")
    return value


def _require_non_negative_optional_pct(mapping: Mapping, key: str,
                                       where: str) -> Optional[float]:
    """Опциональный процент (может быть null — «отключено»)."""
    value = mapping.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{where}: поле {key!r} должно быть числом или null; "
              f"получено {value!r}")
    value = float(value)
    if not (value == value) or value in (float("inf"), float("-inf")):
        _fail(f"{where}: поле {key!r} не конечно ({value!r})")
    if value < 0.0:
        _fail(f"{where}: поле {key!r} должно быть >= 0; получено {value!r}")
    return value


# --- структуры конфигурации -----------------------------------------------------


@dataclass(frozen=True)
class InstrumentConfig:
    """Явная инструментальная идентичность и метаданные (ТЗ §10):
    tick_size/lot_size НЕ придумываются — берутся из конфигурации."""

    instrument_id: str
    figi: str
    ticker: str
    lot_size: int
    currency: str
    direction: str
    quantity: int
    tick_size: Optional[float] = None
    price_precision: Optional[int] = None

    def as_dict(self) -> Mapping:
        return {
            "instrument_id": self.instrument_id,
            "figi": self.figi,
            "ticker": self.ticker,
            "lot_size": self.lot_size,
            "tick_size": self.tick_size,
            "price_precision": self.price_precision,
            "currency": self.currency,
            "direction": self.direction,
            "quantity": self.quantity,
        }


@dataclass(frozen=True)
class StopLossConfig:
    enabled: bool
    distance_pct: Optional[float]

    def as_dict(self) -> Mapping:
        return {"enabled": self.enabled,
                "distance_pct": self.distance_pct}


@dataclass(frozen=True)
class TrailingStopConfig:
    enabled: bool
    distance_pct: Optional[float]

    def as_dict(self) -> Mapping:
        return {"enabled": self.enabled,
                "distance_pct": self.distance_pct}


@dataclass(frozen=True)
class BreakevenConfig:
    enabled: bool
    trigger_pct: Optional[float]
    offset_pct: Optional[float]

    def as_dict(self) -> Mapping:
        return {"enabled": self.enabled, "trigger_pct": self.trigger_pct,
                "offset_pct": self.offset_pct}


@dataclass(frozen=True)
class TakeProfitConfig:
    enabled: bool
    distance_pct: Optional[float]

    def as_dict(self) -> Mapping:
        return {"enabled": self.enabled,
                "distance_pct": self.distance_pct}


@dataclass(frozen=True)
class RiskConfig:
    stop_loss: StopLossConfig
    trailing_stop: TrailingStopConfig
    breakeven: BreakevenConfig
    take_profit: TakeProfitConfig
    max_total_exposure: Optional[float]
    max_consecutive_losses: Optional[int]

    def as_dict(self) -> Mapping:
        return {
            "stop_loss": self.stop_loss.as_dict(),
            "trailing_stop": self.trailing_stop.as_dict(),
            "breakeven": self.breakeven.as_dict(),
            "take_profit": self.take_profit.as_dict(),
            "max_total_exposure": self.max_total_exposure,
            "max_consecutive_losses": self.max_consecutive_losses,
        }


@dataclass(frozen=True)
class CostsConfig:
    commission_buy_pct: float
    commission_sell_pct: float
    slippage_buy_pct: float
    slippage_sell_pct: float

    def as_dict(self) -> Mapping:
        return {
            "commission_buy_pct": self.commission_buy_pct,
            "commission_sell_pct": self.commission_sell_pct,
            "slippage_buy_pct": self.slippage_buy_pct,
            "slippage_sell_pct": self.slippage_sell_pct,
        }


@dataclass(frozen=True)
class ExecutionConfigSpec:
    signal_execution: str
    intrabar_collision_policy: str
    end_of_data_policy: str

    def as_dict(self) -> Mapping:
        return {
            "signal_execution": self.signal_execution,
            "intrabar_collision_policy": self.intrabar_collision_policy,
            "end_of_data_policy": self.end_of_data_policy,
        }


@dataclass(frozen=True)
class BacktestConfig:
    """Иммутабельная валидированная конфигурация прогона."""

    schema_version: str
    run_id: str
    strategy_id: str
    strategy_version: str
    profile_id: str
    #: параметры прогона демонстрационной стратегии sma_cross
    #: (известное ограничение v1: для других стратегий отсутствуют —
    #: их параметры несут strategy_parameters)
    sma_fast: Optional[int]
    sma_slow: Optional[int]
    instruments: Tuple[InstrumentConfig, ...]
    csv_paths: Mapping[str, str]
    interval: str
    start: Optional[str]
    end: Optional[str]
    account_currency: str
    initial_capital: float
    position_size_mode: str
    risk: RiskConfig
    costs: CostsConfig
    execution: ExecutionConfigSpec
    config_sha256: str = field(default="")
    #: параметры выбранной стратегии (уровень прогона; производное поле
    #: от strategy.parameters, в config_sha256 НЕ входит)
    strategy_parameters: Mapping[str, Any] = field(default_factory=dict)

    @property
    def instrument_ids(self) -> Tuple[str, ...]:
        return tuple(item.instrument_id for item in self.instruments)

    def instrument_by_ticker(self, ticker: str) -> InstrumentConfig:
        for item in self.instruments:
            if item.ticker == ticker:
                return item
        raise BacktestConfigError(
            f"инструмент с ticker {ticker!r} отсутствует в конфигурации")

    def instrument_by_id(self, instrument_id: str) -> InstrumentConfig:
        for item in self.instruments:
            if item.instrument_id == instrument_id:
                return item
        raise BacktestConfigError(
            f"инструмент {instrument_id!r} отсутствует в конфигурации")

    def as_dict(self) -> Mapping:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "strategy": {
                "strategy_id": self.strategy_id,
                "strategy_version": self.strategy_version,
                "profile_id": self.profile_id,
                "parameters": {"sma_fast": self.sma_fast,
                               "sma_slow": self.sma_slow},
            },
            "instruments": [item.as_dict() for item in self.instruments],
            "data": {"csv_paths": dict(self.csv_paths),
                     "interval": self.interval,
                     "start": self.start, "end": self.end},
            "account": {"currency": self.account_currency,
                        "initial_capital": self.initial_capital,
                        "position_size_mode": self.position_size_mode},
            "risk": self.risk.as_dict(),
            "costs": self.costs.as_dict(),
            "execution": self.execution.as_dict(),
        }


# --- валидация ------------------------------------------------------------------

def _parse_instruments(raw: Mapping, account: Mapping) \
        -> Tuple[InstrumentConfig, ...]:
    raw_items = raw.get("instruments")
    if not isinstance(raw_items, list) or not raw_items:
        _fail("instruments: обязателен непустой список инструментов")
    mode = account.get("position_size_mode", "FIXED_QUANTITY")
    if mode not in SUPPORTED_POSITION_SIZE_MODES:
        _fail(f"account.position_size_mode {mode!r} не поддерживается "
              f"в v1; поддерживается {list(SUPPORTED_POSITION_SIZE_MODES)} "
              "(размер позиции задаётся конфигурацией явно; "
              "денежный режим — известное ограничение v1)")
    global_quantity = account.get("quantity")
    instruments: list = []
    seen_ids: set = set()
    seen_figis: set = set()
    seen_tickers: set = set()
    for index, item in enumerate(raw_items):
        where = f"instruments[{index}]"
        item = _require_mapping(item, where)
        instrument_id = _require_str(item, "instrument_id", where)
        if not _INSTRUMENT_ID_PATTERN.match(instrument_id):
            _fail(f"{where}: instrument_id {instrument_id!r} не соответствует "
                  "^[a-z][a-z0-9_]{2,63}$ (принятый формат идентичности)")
        figi = _require_str(item, "figi", where)
        if not _FIGI_PATTERN.match(figi):
            _fail(f"{where}: figi {figi!r} не соответствует формату FIGI "
                  "^[A-Z]{2}[A-Z0-9]{9}[0-9]$")
        ticker = _require_str(item, "ticker", where)
        if not _TICKER_PATTERN.match(ticker):
            _fail(f"{where}: ticker {ticker!r} вне допустимого формата")
        lot_size = _require_positive_int(item, "lot_size", where)
        quantity = item.get("quantity")
        if quantity is None:
            quantity = global_quantity
        if quantity is None:
            _fail(f"{where}: размер позиции не задан (ни instruments[]."
                  "quantity, ни account.quantity) — размер позиции "
                  "обязан быть задан конфигурацией явно (ТЗ §4.4)")
        if isinstance(quantity, bool) or not isinstance(quantity, int) \
                or quantity <= 0:
            _fail(f"{where}: quantity должно быть целым числом > 0; "
                  f"получено {quantity!r}")
        if quantity % lot_size != 0:
            _fail(f"{where}: quantity {quantity} не кратно lot_size "
                  f"{lot_size} (ТЗ §10: количество корректно для лотности)")
        direction = _require_enum(item, "direction", where,
                                  SUPPORTED_DIRECTIONS)
        tick_size = _require_positive_number(item, "tick_size", where)
        price_precision = item.get("price_precision")
        if price_precision is not None and (
                isinstance(price_precision, bool)
                or not isinstance(price_precision, int)
                or price_precision < 0):
            _fail(f"{where}: price_precision должно быть целым >= 0 или "
                  f"null; получено {price_precision!r}")
        currency = _require_str(item, "currency", where)
        record = InstrumentConfig(
            instrument_id=instrument_id, figi=figi, ticker=ticker,
            lot_size=lot_size, currency=currency, direction=direction,
            quantity=int(quantity),
            tick_size=float(tick_size),
            price_precision=price_precision,
        )
        if instrument_id in seen_ids:
            _fail(f"{where}: дубликат instrument_id {instrument_id!r}")
        if figi in seen_figis:
            _fail(f"{where}: дубликат figi {figi!r}")
        if ticker in seen_tickers:
            _fail(f"{where}: дубликат ticker {ticker!r}")
        seen_ids.add(instrument_id)
        seen_figis.add(figi)
        seen_tickers.add(ticker)
        instruments.append(record)
    return tuple(instruments)


def _parse_risk(raw: Mapping) -> RiskConfig:
    where = "risk"
    raw = _require_mapping(raw, where)

    def _pct_block(name: str, keys: Tuple[str, ...]) -> Mapping:
        block = _require_mapping(raw.get(name), f"{where}.{name}")
        if not _require_bool(block, "enabled", f"{where}.{name}"):
            return {"enabled": False}
        values = {}
        for key in keys:
            values[key] = _require_positive_number(
                block, key, f"{where}.{name}")
        return {"enabled": True, **values}

    sl = _pct_block("stop_loss", ("distance_pct",))
    ts = _pct_block("trailing_stop", ("distance_pct",))
    be_block = _require_mapping(raw.get("breakeven"), f"{where}.breakeven")
    if _require_bool(be_block, "enabled", f"{where}.breakeven"):
        be = {"enabled": True,
              "trigger_pct": _require_positive_number(
                  be_block, "trigger_pct", f"{where}.breakeven"),
              "offset_pct": _require_non_negative_number(
                  be_block, "offset_pct", f"{where}.breakeven")}
    else:
        be = {"enabled": False}
    tp = _pct_block("take_profit", ("distance_pct",))
    max_total_exposure = _require_non_negative_optional_pct(
        raw, "max_total_exposure", where)
    max_consecutive_losses = _optional_positive_int(
        raw, "max_consecutive_losses", where)
    return RiskConfig(
        stop_loss=StopLossConfig(
            enabled=sl["enabled"],
            distance_pct=sl.get("distance_pct")),
        trailing_stop=TrailingStopConfig(
            enabled=ts["enabled"],
            distance_pct=ts.get("distance_pct")),
        breakeven=BreakevenConfig(
            enabled=be["enabled"], trigger_pct=be.get("trigger_pct"),
            offset_pct=be.get("offset_pct")),
        take_profit=TakeProfitConfig(
            enabled=tp["enabled"], distance_pct=tp.get("distance_pct")),
        max_total_exposure=max_total_exposure,
        max_consecutive_losses=max_consecutive_losses,
    )


def _parse_costs(raw: Mapping) -> CostsConfig:
    where = "costs"
    raw = _require_mapping(raw, where)
    merged = {key: raw.get(key, default)
              for key, default in DEFAULT_COSTS.items()}
    unknown = sorted(set(raw.keys()) - set(DEFAULT_COSTS.keys()))
    if unknown:
        _fail(f"{where}: неизвестные поля {unknown}; ожидается "
              f"{sorted(DEFAULT_COSTS.keys())}")
    return CostsConfig(
        commission_buy_pct=_require_non_negative_number(
            merged, "commission_buy_pct", where),
        commission_sell_pct=_require_non_negative_number(
            merged, "commission_sell_pct", where),
        slippage_buy_pct=_require_non_negative_number(
            merged, "slippage_buy_pct", where),
        slippage_sell_pct=_require_non_negative_number(
            merged, "slippage_sell_pct", where),
    )


def _parse_execution(raw: Mapping) -> ExecutionConfigSpec:
    where = "execution"
    raw = _require_mapping(raw, where)
    return ExecutionConfigSpec(
        signal_execution=_require_enum(raw, "signal_execution", where,
                                       SUPPORTED_SIGNAL_EXECUTION),
        intrabar_collision_policy=_require_enum(
            raw, "intrabar_collision_policy", where,
            SUPPORTED_INTRABAR_POLICIES),
        end_of_data_policy=_require_enum(
            raw, "end_of_data_policy", where,
            SUPPORTED_END_OF_DATA_POLICIES),
    )


def supported_strategy_ids() -> Tuple[str, ...]:
    """ЕДИНСТВЕННЫЙ ИСТОЧНИК ИСТИНЫ списка strategy_id: производственный
    каталог стратегий (historical_backtest.strategy_catalog). Импорт
    отложенный (внутри функции) — без циклов и без глобального
    состояния."""
    from historical_backtest.strategy_catalog import (
        build_production_catalog,
    )
    return build_production_catalog().strategy_ids()


def _strategy_adapter(strategy_id: str):
    """Адаптер стратегии из производственного каталога (deferred
    import — без циклов импорта)."""
    from historical_backtest.strategy_catalog import (
        build_production_catalog,
    )
    return build_production_catalog().get(strategy_id)


def _validated_mapping(raw: Mapping, *,
                       catalog: Optional[Any] = None) -> Mapping:
    raw = _require_mapping(raw, "config")
    unknown_top = sorted(set(raw.keys()) - {
        "schema_version", "run_id", "strategy", "instruments",
        "data", "account", "risk", "costs", "execution"})
    if unknown_top:
        _fail(f"config: неизвестные поля {unknown_top} — закрытая схема "
              "не допускает активацию боевого режима/оптимизаторов/" "сети")
    schema_version = _require_str(raw, "schema_version", "config")
    if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        _fail(f"schema_version {schema_version!r} не поддерживается; "
              f"поддерживается {list(SUPPORTED_SCHEMA_VERSIONS)}")
    run_id = _require_str(raw, "run_id", "config")
    if not _RUN_ID_PATTERN.match(run_id):
        _fail(f"run_id {run_id!r} не соответствует ^[a-z][a-z0-9_]{{2,63}}$")

    strategy = _require_mapping(raw.get("strategy"), "strategy")
    strategy_id = _require_str(strategy, "strategy_id", "strategy")
    supported_ids = supported_strategy_ids() if catalog is None \
        else tuple(catalog.strategy_ids())
    if strategy_id not in supported_ids:
        _fail(f"strategy_id {strategy_id!r} не поддерживается бэктестером "
              f"v1; поддерживается {list(supported_ids)} "
              "(архитектура допускает другие стратегии через block-"
              "контракты; v1 поставляется с демонстрационной SMA-cross)")
    adapter = (catalog.get(strategy_id) if catalog is not None
               else _strategy_adapter(strategy_id))
    strategy_version = _require_str(strategy, "strategy_version",
                                    "strategy")
    profile_id = _require_str(strategy, "profile_id", "strategy")
    parameters = _require_mapping(strategy.get("parameters"), "strategy")
    # Валидация параметров — ОБЯЗАННОСТЬ адаптера выбранной стратегии
    # (единый контракт; для sma_cross сообщения сохранены историческими).
    adapter.validate_config_parameters(parameters)

    instruments = _parse_instruments(raw, _require_mapping(
        raw.get("account"), "account"))

    data = _require_mapping(raw.get("data"), "data")
    interval = _require_str(data, "interval", "data")
    if interval != "5m":
        _fail(f"data.interval {interval!r}: основной таймфрейм бэктестера "
              "v1 — 5m (ТЗ)")
    csv_paths_raw = data.get("csv_paths")
    if not isinstance(csv_paths_raw, Mapping) or not csv_paths_raw:
        _fail("data.csv_paths: обязательный словарь {ticker: путь к CSV} "
              "(никаких дефолтных путей)")
    csv_paths: "dict[str, str]" = {}
    for ticker, path in csv_paths_raw.items():
        if not isinstance(ticker, str) or not isinstance(path, str) \
                or not path.strip():
            _fail("data.csv_paths: ожидается словарь непустых строк "
                  f"{ticker!r} -> {path!r}")
        csv_paths[ticker] = path
    tickers = {item.ticker for item in instruments}
    missing = sorted(tickers - set(csv_paths.keys()))
    if missing:
        _fail(f"data.csv_paths: отсутствуют пути для инструментов "
              f"{missing}")
    extra = sorted(set(csv_paths.keys()) - tickers)
    if extra:
        _fail(f"data.csv_paths: пути для инструментов вне конфигурации "
              f"{extra}")
    start = data.get("start")
    end = data.get("end")
    for name, value in (("start", start), ("end", end)):
        if value is not None and (not isinstance(value, str)
                                  or not _DATE_PATTERN.match(value)):
            _fail(f"data.{name}: ожидается дата YYYY-MM-DD или null; "
                  f"получено {value!r}")
    if start is not None and end is not None and start > end:
        _fail(f"data.start {start} позже data.end {end}")

    account = _require_mapping(raw.get("account"), "account")
    account_currency = _require_str(account, "currency", "account")
    initial_capital = _require_positive_number(account, "initial_capital",
                                               "account")
    position_size_mode = account.get("position_size_mode",
                                     "FIXED_QUANTITY")
    if position_size_mode not in SUPPORTED_POSITION_SIZE_MODES:
        _fail(f"account.position_size_mode {position_size_mode!r} не "
              "поддерживается в v1 (ТЗ §4.4: размер позиции задаётся "
              "конфигурацией явно)")

    currencies = {item.currency for item in instruments} \
        | {account_currency}
    if len(currencies) > 1:
        _fail("валюты инструментов и account.currency не совпадают: "
              f"{sorted(currencies)} — смешанная мультивалютная "
              "арифметика в v1 не поддерживается")

    return {
        "schema_version": schema_version,
        "run_id": run_id,
        "strategy": {"strategy_id": strategy_id,
                     "strategy_version": strategy_version,
                     "profile_id": profile_id,
                     "parameters": dict(parameters)},
        "instruments": [item.as_dict() for item in instruments],
        "data": {"csv_paths": dict(csv_paths), "interval": interval,
                 "start": start, "end": end},
        "account": {"currency": account_currency,
                    "initial_capital": initial_capital,
                    "position_size_mode": position_size_mode},
        "risk": _parse_risk(raw.get("risk")).as_dict(),
        "costs": _parse_costs(raw.get("costs")).as_dict(),
        "execution": _parse_execution(raw.get("execution")).as_dict(),
    }


def parse_config(raw: Mapping, *, catalog=None) -> BacktestConfig:
    """Валидация произвольного отображения конфигурации.

    catalog — необязательный реестр стратегий (тестовые контуры);
    по умолчанию — производственный каталог (единственный источник
    истины strategy_id и валидации параметров).

    Известное ограничение v1 (документировано): поля sma_fast/sma_slow
    BacktestConfig — параметры прогона демонстрационной стратегии
    sma_cross; другие стратегии несут свои параметры в
    strategy_parameters (общий механизм выбора и отчётности)."""
    validated = _validated_mapping(raw, catalog=catalog)
    instruments = tuple(
        InstrumentConfig(**item) for item in validated["instruments"])
    normalized = dict(validated)
    normalized["data"] = {
        "interval": validated["data"]["interval"],
        "start": validated["data"]["start"],
        "end": validated["data"]["end"],
        "instruments": sorted(
            item["instrument_id"] for item in validated["instruments"]),
    }
    digest = canonical_sha256(normalized)
    return BacktestConfig(
        schema_version=validated["schema_version"],
        run_id=validated["run_id"],
        strategy_id=validated["strategy"]["strategy_id"],
        strategy_version=validated["strategy"]["strategy_version"],
        profile_id=validated["strategy"]["profile_id"],
        sma_fast=validated["strategy"]["parameters"].get("sma_fast"),
        sma_slow=validated["strategy"]["parameters"].get("sma_slow"),
        instruments=instruments,
        csv_paths=dict(validated["data"]["csv_paths"]),
        interval=validated["data"]["interval"],
        start=validated["data"]["start"],
        end=validated["data"]["end"],
        account_currency=validated["account"]["currency"],
        initial_capital=validated["account"]["initial_capital"],
        position_size_mode=validated["account"]["position_size_mode"],
        risk=_parse_risk(raw.get("risk")),
        costs=_parse_costs(raw.get("costs")),
        execution=_parse_execution(raw.get("execution")),
        config_sha256=digest,
        strategy_parameters=dict(
            validated["strategy"]["parameters"]),
    )


def load_config_file(path: str | Path) -> BacktestConfig:
    """Загрузка JSON-конфигурации с понятной ошибкой на любом дефекте."""
    return parse_config(load_raw_config(path))


def load_raw_config(path: str | Path) -> Mapping:
    """Загрузка НЕОТВАЛИДИРОВАННОГО отображения конфигурации (для
    явного выбора стратегии: resolve_selection + parse_config).
    Ошибки идентичны load_config_file (fail-closed, понятные причины)."""
    path = Path(path)
    if not path.is_file():
        raise BacktestConfigError(
            f"конфигурация не найдена: {path} "
            "(reason_code=config_file_missing)",
            reason_code="config_file_missing")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise BacktestConfigError(
            f"конфигурация {path} не является корректным UTF-8 JSON: "
            f"{error}", reason_code="config_not_json") from error


def config_sha256(config: BacktestConfig) -> str:
    """Хеш конфигурации (Gate 7) — canonical SHA-256 нормализованного
    отображения (совпадает с config.config_sha256)."""
    return config.config_sha256


__all__ = [
    "BacktestConfig",
    "InstrumentConfig",
    "RiskConfig",
    "CostsConfig",
    "ExecutionConfigSpec",
    "StopLossConfig",
    "TrailingStopConfig",
    "BreakevenConfig",
    "TakeProfitConfig",
    "supported_strategy_ids",
    "SUPPORTED_END_OF_DATA_POLICIES",
    "DEFAULT_COSTS",
    "parse_config",
    "load_config_file",
    "load_raw_config",
    "config_sha256",
]
