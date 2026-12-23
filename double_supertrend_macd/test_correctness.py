# -*- coding: utf-8 -*-
"""
Короткие автоматические тесты корректности (ТЗ §10).

Проверяются через публичный API движка с синтетическими свечами и ЗАДАННЫМИ
массивами индикаторов (логика стратегии и исполнения). Корректность самих
индикаторов дополнительно проверяется численными микро-тестами против ручных
расчётов. Никаких статистических исследований — только правила исполнения.

Запуск: python -m pytest tests -q   или   python tests/test_correctness.py
"""
import math
import os
import sys
import datetime as dt

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.backtester import Backtester, _round_step
from core.indicators import wilder_atr, supertrend, macd
from core.strategy_dsm import DoubleSupertrendMacdStrategy

STEP = 0.05
DEC = 2


def make_cfg(**kw):
    cfg = {
        "strategy": "double_supertrend_macd", "profile_name": "test",
        "ticker": "VKCO", "timeframe": "1m", "direction": "LONG", "max_positions": 1,
        "capital": 100000.0, "lot": 1, "minstep": STEP, "decimals": DEC,
        "fee_side": 0.0005, "slippage_side": 0.0002,
        "st_slow_atr_length": 23, "st_slow_factor": 10.0,
        "st_fast_atr_length": 10, "st_fast_factor": 3.0,
        "macd_fast": 7, "macd_slow": 10, "macd_signal": 9,
        "be_activation_pct": 0.0014, "be_stop_level_pct": 0.0014,
        "trail_activation_pct": 0.0024, "trail_step_pct": 0.005, "trail_offset_pct": 0.004,
        "trail_factor": 0.996,
        "data_csv": None, "meta_json": None,
        "window_start": None, "window_end": None,
        "report_dir": "reports",
    }
    cfg.update(kw)
    return cfg


def build_df(ohlc, start="2026-10-01 10:00"):
    """ohlc: список (open, high, low, close); свечи идут подряд по 1 минуте."""
    rows = []
    t = dt.datetime.fromisoformat(start)
    for o, h, l, c in ohlc:
        rows.append((t, t + dt.timedelta(minutes=1), float(o), float(h), float(l), float(c), 100.0))
        t += dt.timedelta(minutes=1)
    return pd.DataFrame(rows, columns=["begin", "end", "open", "high", "low", "close", "volume"])


def flat(n, price, spread=0.0):
    return [(price, price + spread, price - spread, price) for _ in range(n)]


def cont(prices, hi=0.0, lo=0.0):
    """OHLC из последовательности close, open = предыдущий close."""
    out = []
    prev = None
    for p in prices:
        o = prev if prev is not None else p
        out.append((o, max(o, p) + hi, min(o, p) - lo, p))
        prev = p
    return out


def inject_ind(n, up_flip_idx=(), fast_up_from=None, macd_bull_from=None, st_line_fn=None,
               fast_up_idx=None, macd_bull_idx=None):
    up = np.zeros(n, dtype=bool)
    for i in up_flip_idx:
        up[i] = True
    if fast_up_idx is not None:
        fu = np.zeros(n, dtype=bool)
        for i in fast_up_idx:
            fu[i] = True
    elif fast_up_from is None:
        fu = np.zeros(n, dtype=bool)
    else:
        fu = np.arange(n) >= fast_up_from
    if macd_bull_idx is not None:
        mb = np.zeros(n, dtype=bool)
        for i in macd_bull_idx:
            mb[i] = True
    elif macd_bull_from is None:
        mb = np.zeros(n, dtype=bool)
    else:
        mb = np.arange(n) >= macd_bull_from
    line = np.full(n, np.nan)
    if st_line_fn is not None:
        for i in range(n):
            line[i] = st_line_fn(i)
    return {"up_flip_slow": up, "fast_up": fu, "macd_bull": mb, "st_slow_line": line}


def run_engine(df, ind, **cfgkw):
    bt = Backtester(make_cfg(**cfgkw))
    return bt.run(df, ind)


def no_nan_line(v):
    def fn(i):
        return 95.0 if v is None else v
    return fn


# --------------------------------------------------------------------------- #
# 1. Вход только при совпадении трёх условий                                   #
# --------------------------------------------------------------------------- #
def test_1_entry_requires_three_conditions():
    ohlc = flat(21, 100.0) + cont([100.0] + [100.5] * 8, hi=0.0, lo=0.4)
    df = build_df(ohlc)
    # сигнал на баре 20 (все три условия), вход на open бара 21
    ind = inject_ind(len(df), up_flip_idx=[20], fast_up_from=20, macd_bull_from=20,
                     st_line_fn=no_nan_line(95.0))
    trades, rej, open_pos = run_engine(df, ind)
    assert len(trades) == 1, f"должен быть ровно один вход, получено {len(trades)} (open={open_pos is not None})"
    exp_exec = _round_step(df["open"].iloc[21] * 1.0002, STEP, True, DEC)
    assert trades[0]["entry_price"] == exp_exec == 100.05
    assert trades[0]["signal_time"] == np.datetime64(df["begin"].iloc[20])
    assert trades[0]["entry_time"] == np.datetime64(df["begin"].iloc[21])

    # нет подтверждения быстрым ST — входа нет
    ind = inject_ind(len(df), up_flip_idx=[20], fast_up_idx=[], macd_bull_from=20,
                     st_line_fn=no_nan_line(95.0))
    trades, rej, _ = run_engine(df, ind)
    assert len(trades) == 0
    assert any(r["reason"] == "fast_supertrend_not_up" for r in rej)

    # нет подтверждения MACD — входа нет
    ind = inject_ind(len(df), up_flip_idx=[20], fast_up_from=20, macd_bull_idx=[],
                     st_line_fn=no_nan_line(95.0))
    trades, rej, _ = run_engine(df, ind)
    assert len(trades) == 0
    assert any(r["reason"] == "macd_not_above_signal" for r in rej)

    # сигнал вне торгового окна — не торгуется
    ind = inject_ind(len(df), up_flip_idx=[20], fast_up_from=20, macd_bull_from=20,
                     st_line_fn=no_nan_line(95.0))
    trades, rej, _ = run_engine(df, ind, window_start="2026-10-02", window_end="2026-10-30")
    assert len(trades) == 0 and rej == []


# --------------------------------------------------------------------------- #
# 2. Отсутствие повторного входа на одном сигнале                              #
# --------------------------------------------------------------------------- #
def test_2_no_reentry_within_same_slow_signal():
    # вход на баре 21, выход по первоначальному стопу на баре 25;
    # подтверждения (fast/macd) держатся до конца данных, но БЕЗ нового up_flip
    # новых входов быть не должно; повторный вход — только после нового flip на баре 31
    ohlc = (flat(21, 100.0)
            + [(100.0, 100.10, 99.90, 100.00)]   # бар 21
            + [(100.0, 100.12, 99.90, 100.00)]   # бар 22
            + [(100.0, 100.14, 99.90, 100.00)]   # бар 23
            + [(100.0, 100.10, 99.90, 100.00)]   # бар 24
            + [(100.0, 100.00, 94.00, 94.50)]    # бар 25: пробой первоначального стопа 95
            + [(94.5, 95.5, 94.4, 95.2), (95.2, 96.2, 95.1, 96.0),
               (96.0, 97.0, 95.9, 96.8), (96.8, 97.5, 96.7, 97.4),
               (97.4, 98.0, 97.3, 97.9)]         # бары 26-30
            + [(97.9, 98.4, 97.8, 98.2), (98.2, 98.6, 98.1, 98.5),
               (98.5, 98.9, 98.4, 98.8), (98.8, 99.2, 98.7, 99.1),
               (99.1, 99.5, 99.0, 99.4), (99.4, 99.8, 99.3, 99.7)])  # бары 31-36
    df = build_df(ohlc)
    ind = inject_ind(len(df), up_flip_idx=[20, 31], fast_up_from=20, macd_bull_from=20,
                     st_line_fn=no_nan_line(95.0))
    trades, rej, open_pos = run_engine(df, ind)
    assert len(trades) == 1 and open_pos is not None, \
        f"ожидается 1 закрытая сделка и 1 открытая, получено закрытых {len(trades)}"
    # первая сделка закрылась по первоначальному стопу на баре 25
    assert trades[0]["exit_time"] == np.datetime64(df["begin"].iloc[25])
    assert trades[0]["exit_reason"] == "initial_stop"
    # вторая сделка открыта только после нового переключения: вход на баре 32
    assert open_pos["signal_time"] == np.datetime64(df["begin"].iloc[31])
    assert open_pos["entry_time"] == np.datetime64(df["begin"].iloc[32])
    # между выходом (бар 25) и новым сигналом (бар 31) никаких попыток входа
    for sig in [trades[0]["signal_time"], open_pos["signal_time"]]:
        sig = pd.Timestamp(sig)
        assert not (pd.Timestamp(df["begin"].iloc[26]) <= sig < pd.Timestamp(df["begin"].iloc[31]))


# --------------------------------------------------------------------------- #
# 3. Правильный первоначальный стоп                                            #
# --------------------------------------------------------------------------- #
def test_3_initial_stop_is_slow_st_line():
    ohlc = flat(30, 100.0)
    df = build_df(ohlc)
    # линия медленного ST на сигнальном баре = 97.313 -> округление вниз к шагу = 97.30
    ind = inject_ind(len(df), up_flip_idx=[20], fast_up_from=20, macd_bull_from=20,
                     st_line_fn=no_nan_line(97.313))
    trades, _, open_pos = run_engine(df, ind)
    assert len(trades) + (1 if open_pos else 0) == 1
    t = trades[0] if trades else open_pos
    assert t["initial_stop"] == 97.30
    assert t["stop"] == 97.30
    assert t["stop_source"] == "initial_stop"

    # стоп выше цены входа -> вход пропускается с причиной (ТЗ §4)
    ind = inject_ind(len(df), up_flip_idx=[20], fast_up_from=20, macd_bull_from=20,
                     st_line_fn=no_nan_line(105.0))
    trades, rej, open_pos2 = run_engine(df, ind)
    assert len(trades) == 0 and open_pos2 is None
    assert any(r["reason"] == "stop_ge_entry" for r in rej)
    # стоп на уровне цены входа -> тоже пропуск
    ind = inject_ind(len(df), up_flip_idx=[20], fast_up_from=20, macd_bull_from=20,
                     st_line_fn=no_nan_line(100.05))
    trades, rej, open_pos3 = run_engine(df, ind)
    assert len(trades) == 0 and open_pos3 is None
    assert any(r["reason"] == "stop_ge_entry" for r in rej)


# --------------------------------------------------------------------------- #
# 4. Перенос в безубыток                                                       #
# --------------------------------------------------------------------------- #
def test_4_breakeven_transfer():
    # вход на баре 21 по 100.05; бар 22: high 100.40 >= 100.19 (активация +0,14%)
    # последующие свечи держат low выше 100.15, чтобы стоп не сработал,
    # и high ниже 100.29 (порог трейлинга), чтобы трейлинг не вмешивался
    ohlc = (flat(22, 100.0)
            + [(100.0, 100.40, 100.10, 100.20)]    # бар 22: активация безубытка (вход был на баре 21)
            + [(100.2, 100.28, 100.22, 100.25)] * 6)  # бары 23-28
    df = build_df(ohlc)
    ind = inject_ind(len(df), up_flip_idx=[20], fast_up_from=20, macd_bull_from=20,
                     st_line_fn=no_nan_line(95.0))
    trades, _, open_pos = run_engine(df, ind)
    assert open_pos is not None, "позиция должна остаться открытой"
    entry = _round_step(100.0 * 1.0002, STEP, True, DEC)   # 100.05
    assert open_pos["entry_exec"] == entry
    exp_be = _round_step(entry * 1.0014, STEP, False, DEC)  # 100.15
    assert open_pos["be_active"] is True
    assert open_pos["be_time"] == np.datetime64(df["begin"].iloc[22])
    assert open_pos["stop"] == exp_be == 100.15
    assert open_pos["stop_source"] == "breakeven"


# --------------------------------------------------------------------------- #
# 5. Ступенчатый трейлинг (и правило «стоп активен со следующей свечи»)         #
# --------------------------------------------------------------------------- #
def test_5_stepwise_trailing_and_next_candle_rule():
    # бар 21 вход 100.05
    # бар 22: high 100.60 -> BE активирован и ступень 1 трейлинга; low 100.10 НИЖЕ
    #          нового стопа 100.15, но выход на этой свече НЕ допускается
    #          (новый стоп активен только со следующей свечи)
    # бар 23: активен стоп 100.15; low 100.20 — нет выхода; high 101.00 ->
    #          ступень 2, трейлинг = 101.00*0.996 -> 100.55
    # бар 24: активен стоп 100.55; low 100.50 -> выход по трейлингу, цена 100.55->100.50
    ohlc = (flat(22, 100.0)
            + [(100.0, 100.60, 100.10, 100.40)]   # бар 22
            + [(100.40, 101.00, 100.20, 100.90)]  # бар 23
            + [(100.90, 101.00, 100.50, 100.60)]  # бар 24 (пробой стопа 100.55)
            + flat(4, 100.5))
    df = build_df(ohlc)
    ind = inject_ind(len(df), up_flip_idx=[20], fast_up_from=20, macd_bull_from=20,
                     st_line_fn=no_nan_line(95.0))
    trades, _, open_pos = run_engine(df, ind)
    assert len(trades) == 1, "выход должен случиться на баре 24"
    t = trades[0]
    assert open_pos is None
    assert t["be_time"] == np.datetime64(df["begin"].iloc[22])
    assert t["trail_time"] == np.datetime64(df["begin"].iloc[22])
    assert t["final_stop"] == 100.55
    assert t["exit_reason"] == "trailing"
    assert t["exit_time"] == np.datetime64(df["begin"].iloc[24])
    assert t["exit_price"] == _round_step(100.55 * 0.9998, STEP, False, DEC) == 100.50


# --------------------------------------------------------------------------- #
# 6. Запрет снижения стопа                                                     #
# --------------------------------------------------------------------------- #
def test_6_stop_never_moves_down():
    # серия ступеней: стоп должен только расти: 100.15 -> 100.55 -> 100.95 -> 101.35;
    # лоу свечей держится выше действующих стопов, чтобы не было выходов раньше времени
    ohlc = (flat(21, 100.0)
            + [(100.0, 100.60, 99.98, 100.50)]     # бар 22: ступень 1 (и безубыток)
            + [(100.50, 101.00, 100.48, 100.90)]   # бар 23: ступень 2
            + [(100.90, 101.40, 100.88, 101.30)]   # бар 24: ступень 3
            + [(101.30, 101.80, 101.28, 101.70)]   # бар 25: ступень 4
            + [(101.7, 101.73, 101.67, 101.71)] * 4)
    df = build_df(ohlc)
    ind = inject_ind(len(df), up_flip_idx=[20], fast_up_from=20, macd_bull_from=20,
                     st_line_fn=no_nan_line(95.0))
    trades, _, open_pos = run_engine(df, ind)
    assert open_pos is not None, "выходов быть не должно — все стопы выше лоу"
    entry = _round_step(100.0 * 1.0002, STEP, True, DEC)
    # пороги ступеней: +0.24%, +0.74%, +1.24%, +1.74% от входа
    thresholds = [entry * (1 + 0.0024 + 0.005 * k) for k in range(4)]
    highs = [100.60, 101.00, 101.40, 101.80]
    running = open_pos["initial_stop"]
    seq = []
    for k, (th, hx) in enumerate(zip(thresholds, highs)):
        assert hx >= th, f"ступень {k} не достигнута в фикстуре"
        running = max(running, _round_step(max(entry, hx) * 0.996, STEP, False, DEC),
                      _round_step(entry * 1.0014, STEP, False, DEC))
        seq.append(running)
    assert all(seq[i] <= seq[i + 1] for i in range(len(seq) - 1)), "стоп снизился!"
    assert open_pos["stop"] == seq[-1] == 101.35
    assert open_pos["stop"] >= open_pos["initial_stop"]
    assert open_pos["stop"] >= open_pos["be_level"]


# --------------------------------------------------------------------------- #
# 7. Учёт комиссий и проскальзывания                                           #
# --------------------------------------------------------------------------- #
def test_7_fees_and_slippage():
    ohlc = (flat(21, 100.0)
            + [(100.0, 100.2, 94.0, 95.0)]      # бар 22: сразу пробой первоначального стопа 95
            + flat(4, 95.0))
    df = build_df(ohlc)
    ind = inject_ind(len(df), up_flip_idx=[20], fast_up_from=20, macd_bull_from=20,
                     st_line_fn=no_nan_line(95.0))
    trades, _, _ = run_engine(df, ind)
    assert len(trades) == 1
    t = trades[0]
    entry = _round_step(100.0 * 1.0002, STEP, True, DEC)        # 100.05
    exit_ref = 95.0
    exit_exec = _round_step(exit_ref * 0.9998, STEP, False, DEC)  # 94.95
    qty = math.floor(100000.0 / (entry * 1.0005))               # целые лоты
    assert t["entry_price"] == entry == 100.05
    assert t["exit_price"] == exit_exec == 94.95
    assert t["qty"] == qty
    assert math.isclose(t["comm_buy"], entry * qty * 0.0005, abs_tol=1e-6)
    assert math.isclose(t["comm_sell"], exit_exec * qty * 0.0005, abs_tol=1e-6)
    assert math.isclose(t["slip_buy"], (entry - 100.0) * qty, abs_tol=1e-6)
    assert math.isclose(t["slip_sell"], (exit_ref - exit_exec) * qty, abs_tol=1e-6)
    gross = (exit_exec - entry) * qty
    assert math.isclose(t["gross"], gross, abs_tol=1e-6)
    assert math.isclose(t["net"], gross - t["comm_buy"] - t["comm_sell"], abs_tol=1e-6)
    # издержки делают убыточную сделку ещё хуже
    assert t["net"] < t["gross"]


# --------------------------------------------------------------------------- #
# 8. Корректное исполнение при гэпе                                            #
# --------------------------------------------------------------------------- #
def test_8_gap_through_stop():
    ohlc = (flat(22, 100.0)
            + [(90.0, 91.0, 89.0, 90.5)]   # бар 22: гэп вниз сквозь стоп 95 (вход был на баре 21)
            + flat(4, 90.0))
    df = build_df(ohlc)
    ind = inject_ind(len(df), up_flip_idx=[20], fast_up_from=20, macd_bull_from=20,
                     st_line_fn=no_nan_line(95.0))
    trades, _, _ = run_engine(df, ind)
    assert len(trades) == 1
    t = trades[0]
    # выход по цене ОТКРЫТИЯ свечи (хуже стопа), а не по стопу
    exp = _round_step(90.0 * 0.9998, STEP, False, DEC)
    assert t["exit_price"] == exp == 89.95
    assert t["exit_kind"] == "gap"
    assert t["exit_reason"] == "initial_stop"
    assert t["exit_time"] == np.datetime64(df["begin"].iloc[22])


# --------------------------------------------------------------------------- #
# 9. Отсутствие использования будущих свечей                                   #
# --------------------------------------------------------------------------- #
def test_9_no_lookahead():
    # (а) индикаторы на усечённых данных совпадают со значениями на полных данных
    rng = np.random.default_rng(7)
    prices = 100 + np.cumsum(rng.normal(0, 0.3, 300))
    ohlc = cont(list(prices), hi=0.15, lo=0.15)
    df = build_df(ohlc)
    strat = DoubleSupertrendMacdStrategy()
    cfg = make_cfg()
    full = strat.compute_indicators(df, cfg)
    for cut in (50, 150, 299):
        part = strat.compute_indicators(df.iloc[:cut + 1].reset_index(drop=True), cfg)
        for key in ("st_slow_line", "up_flip_slow", "fast_up", "macd_bull"):
            a = np.asarray(full[key][:cut + 1], dtype=float)
            b = np.asarray(part[key], dtype=float)
            assert np.allclose(a, b, equal_nan=True), f"заглядывание в будущее в {key} при cut={cut}"

    # (б) решение о входе не зависит от свечей ПОСЛЕ сигнальной/входной
    ohlc = (flat(21, 100.0) + cont([100.0, 100.5, 101.0, 100.8, 100.6], hi=0.2, lo=0.1)
            + flat(6, 100.5, spread=0.05))
    df = build_df(ohlc)
    ind = inject_ind(len(df), up_flip_idx=[20], fast_up_from=20, macd_bull_from=20,
                     st_line_fn=no_nan_line(95.0))
    t1, r1, o1 = run_engine(df, ind)
    df2 = df.copy()
    df2.loc[df2.index > 22, "high"] = df2.loc[df2.index > 22, "high"] * 1.05   # меняем будущее
    df2.loc[df2.index > 22, "low"] = df2.loc[df2.index > 22, "low"] * 0.95
    df2.loc[df2.index > 22, "close"] = df2.loc[df2.index > 22, "close"] * 1.02
    t2, r2, o2 = run_engine(df2, ind)
    base1 = t1[0] if t1 else o1
    base2 = t2[0] if t2 else o2
    assert base1["signal_time"] == base2["signal_time"]
    assert base1["entry_time"] == base2["entry_time"]
    ep1 = base1["entry_price"] if t1 else base1["entry_exec"]
    ep2 = base2["entry_price"] if t2 else base2["entry_exec"]
    assert ep1 == ep2
    assert base1["initial_stop"] == base2["initial_stop"]
    assert base1["qty"] == base2["qty"]


# --------------------------------------------------------------------------- #
# Микро-тесты индикаторов против ручного расчёта                               #
# --------------------------------------------------------------------------- #
def test_indicators_reference_values():
    # ATR(3), метод Уайлдера: TR[0]=h-l, seed = среднее TR за 3 свечи
    h = [10.0, 10.5, 11.0, 11.5]
    l = [9.0, 9.5, 10.0, 10.5]
    c = [9.5, 10.0, 10.5, 11.0]
    atr = wilder_atr(h, l, c, 3)
    # TR: 1.0; max(10.5-9.5, |10.5-9.5|, |9.5-10.0|)=1.0; далее тоже 1.0
    assert math.isclose(atr[2], 1.0, abs_tol=1e-9)
    assert math.isclose(atr[3], (1.0 * 2 + 1.0) / 3, abs_tol=1e-9)

    # MACD: сверка с независимой рекурсивной реализацией EMA (adjust=False)
    closes = [100, 100.5, 101.2, 100.8, 101.5, 102.0, 101.8, 102.4]
    line, sig = macd(closes, 2, 4, 2)

    def ema_ref(x, span):
        out = np.full(len(x), np.nan)
        a = 2.0 / (span + 1)
        prev = None
        for i, v in enumerate(x):
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            prev = v if prev is None else a * v + (1 - a) * prev
            out[i] = prev
        return out

    ef_r = ema_ref(closes, 2)
    es_r = ema_ref(closes, 4)
    ef_r[:1] = np.nan   # зона прогрева EMA(2), как в production
    es_r[:3] = np.nan   # зона прогрева EMA(4)
    line_r = np.asarray(ef_r) - np.asarray(es_r)
    valid = ~np.isnan(line_r)
    sig_r = np.full(len(closes), np.nan)
    sig_r[valid] = ema_ref(np.asarray(line_r)[valid], 2)
    v2 = ~np.isnan(sig) & ~np.isnan(sig_r)
    assert v2.sum() >= 4, "слишком мало общих валидных точек MACD"
    assert np.allclose(np.asarray(line)[v2], line_r[v2], atol=1e-9), "MACD line не совпала с референсом"
    assert np.allclose(np.asarray(sig)[v2], sig_r[v2], atol=1e-9), "сигнальная линия MACD не совпала с референсом"

    # Supertrend: сильное падение -> направление 'down', линия ВЫШЕ цены;
    # затем сильный рост -> переключение 'up', линия НИЖЕ цены
    n_down = 40
    prices_down = list(np.linspace(110, 95, n_down))
    oh = cont(prices_down, hi=0.4, lo=0.4)
    prices_up = list(np.linspace(95, 130, 40))
    oh += cont(prices_up, hi=0.4, lo=0.4)[1:]
    dfst = build_df(oh)
    line, direction = supertrend(dfst["high"].to_numpy(), dfst["low"].to_numpy(),
                                 dfst["close"].to_numpy(), 5, 2.0)
    d = np.asarray(direction, dtype=object)
    assert d[20] == "down"
    assert line[20] > dfst["close"].to_numpy()[20]
    flips = [i for i in range(1, len(d)) if d[i] == "up" and d[i - 1] == "down"]
    assert flips, "должно быть переключение вверх"
    f = flips[0]
    assert line[f] < dfst["close"].to_numpy()[f]


def test_round_step_rules():
    assert _round_step(100.02, STEP, True, DEC) == 100.05    # покупка worsening вверх
    assert _round_step(100.02, STEP, False, DEC) == 100.00   # продажа worsening вниз
    assert _round_step(100.05, STEP, True, DEC) == 100.05    # уже на сетке
    assert _round_step(100.05, STEP, False, DEC) == 100.05


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"OK   {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
        except Exception as e:
            failed += 1
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} тестов пройдено")
    sys.exit(1 if failed else 0)
