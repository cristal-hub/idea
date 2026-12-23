# -*- coding: utf-8 -*-
"""
Автоматические тесты корректности double_supertrend_macd_v2 (ТЗ §14, п.1-20).

Проверяется ЛОГИКА (автомат входа, исполнение, сопровождение) через публичный
API движков с синтетическими свечами/тиками и ЗАДАННЫМИ массивами
индикаторов; сами индикаторы проверяются отдельными численными тестами
(батч-реализация, инкрементальная эквивалентность, эталонная формула).

Запуск:  python -m pytest tests -q   или   python tests/test_v2.py
"""
import math
import os
import subprocess
import sys
import datetime as dt

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.engine_closed_bar import ClosedBarEngine
from core.engine_intrabar import IntrabarEngine
from core.execution import round_step, buy_exec_price, sell_exec_price
from core.indicators import supertrend, macd, wilder_atr
from core.incremental import SupertrendInc, MacdInc
from core.journal import RunJournal
from core.tick_loader import aggregate_ticks_to_minutes

STEP = 0.05
DEC = 2


# --------------------------------------------------------------------- #
# помощники
# --------------------------------------------------------------------- #
def make_cfg(**kw):
    cfg = {
        "strategy": "double_supertrend_macd_v2", "profile_name": "test",
        "ticker": "VKCO", "timeframe": "1m", "direction": "LONG", "max_positions": 1,
        "capital": 100000.0, "lot": 1, "minstep": STEP, "decimals": DEC,
        "fee_side": 0.0005, "slippage_side": 0.0002,
        "st_slow_atr_length": 2, "st_slow_factor": 0.5,     # крошечные параметры
        "st_fast_atr_length": 2, "st_fast_factor": 0.5,     # — для управляемости
        "macd_fast": 2, "macd_slow": 3, "macd_signal": 2,
        "be_activation_pct": 0.0014, "be_stop_level_pct": 0.0014,
        "trail_activation_pct": 0.0024, "trail_step_pct": 0.005, "trail_offset_pct": 0.004,
        "trail_factor": 0.996,
        "data_csv": None, "meta_json": None, "ticks_csv": None,
        "window_start": None, "window_end": None,
        "report_dir": "reports",
    }
    cfg.update(kw)
    return cfg


def build_df(ohlc, start="2026-10-01 10:00"):
    rows = []
    t = dt.datetime.fromisoformat(start)
    for o, h, l, c in ohlc:
        rows.append((t, t + dt.timedelta(minutes=1), float(o), float(h), float(l),
                     float(c), 100.0))
        t += dt.timedelta(minutes=1)
    return pd.DataFrame(rows, columns=["begin", "end", "open", "high", "low",
                                       "close", "volume"])


def dir_arr(dirs):
    """object-array направлений; None -> NaN (прогрев)."""
    return np.array([np.nan if d is None else d for d in dirs], dtype=object)


def flat(n, price):
    return [(price, price, price, price)] * n


def run_closed(ohlc, slow_dirs, fast_dirs, slow_line, m_line, m_sig, cfg):
    """Прогон CLOSED_BAR с заданными массивами индикаторов."""
    df = build_df(ohlc)
    ind = {
        "st_slow_line": np.asarray(slow_line, dtype=float),
        "st_slow_dir": dir_arr(slow_dirs),
        "st_fast_line": np.full(len(ohlc), np.nan),
        "st_fast_dir": dir_arr(fast_dirs),
        "macd_line": np.asarray(m_line, dtype=float),
        "macd_signal": np.asarray(m_sig, dtype=float),
    }
    j = RunJournal(cfg["profile_name"], "CLOSED_BAR")
    eng = ClosedBarEngine(cfg)
    eng.run(df, ind, j)
    return j, df


def rej_reasons(j):
    return [r[10] for r in j.rejections]


def find_events(j, indicator, event):
    return [r for r in j.events if r[1] == indicator and r[2] == event]


def ticks_df(times_prices):
    rows = [(pd.Timestamp(t), float(p), 10, i + 1) for i, (t, p) in enumerate(times_prices)]
    return pd.DataFrame(rows, columns=["time", "price", "volume", "tradeno"])


# --------------------------------------------------------------------- #
# базовые сценарии автомата (ТЗ §14 п.1-11)
# --------------------------------------------------------------------- #
def scenario_signals(n, slow_flip_idx=None, macd_up_idx=None, macd_down_idx=None,
                     fast_flip_idx=None, base=100.0):
    """Свечи flat + заданные события; индикаторы заданы явно.
    ВАЖНО: переключение направления возможно только при валидном предыдущем
    значении, поэтому индексы flips >= 2 (свечи 0-1 в прогреве направления)."""
    ohlc = flat(n, base)
    slow = [None] + ["down"] * (n - 1)
    fast = [None] + ["down"] * (n - 1)
    m_line = [np.nan] * n
    m_sig = [np.nan] * n
    slow_line = [np.nan] + [base - 1.0] * (n - 1)
    if slow_flip_idx is not None:
        assert slow_flip_idx >= 2, "MST flip требует предыдущего валидного 'down'"
        for k in range(slow_flip_idx, n):      # после переворота остаётся вверх
            slow[k] = "up"
    if macd_up_idx is not None:
        assert macd_up_idx >= 2
        m_line[macd_up_idx - 1] = -0.1     # ниже сигнальной
        m_sig[macd_up_idx - 1] = 0.1
        for k in range(macd_up_idx, n):    # выше сигнальной, непрерывно
            m_line[k] = 0.2
            m_sig[k] = 0.1
    if macd_down_idx is not None:
        for k in range(macd_down_idx, n):  # ниже сигнальной, непрерывно
            m_line[k] = -0.2
            m_sig[k] = 0.1
    if fast_flip_idx is not None:
        assert fast_flip_idx >= 2
        for k in range(fast_flip_idx, n):      # после переворота остаётся вверх
            fast[k] = "up"
    return ohlc, slow, fast, slow_line, m_line, m_sig


def test_01_mst_down_entry_forbidden():
    # БСТ вверх при МСТ вниз (автомат в WAIT_MST) — вход запрещён
    cfg = make_cfg(window_start="2026-10-01", window_end="2026-10-30")
    ohlc, slow, fast, sl, ml, ms = scenario_signals(
        6, slow_flip_idx=None, fast_flip_idx=3)
    j, _ = run_closed(ohlc, slow, fast, sl, ml, ms, cfg)
    assert len(j.trades) == 0, "позиция не должна открываться при МСТ вниз"
    rs = rej_reasons(j)
    assert any("mst_gate_closed" in r and "macd_not_armed" in r for r in rs), rs
    ev = find_events(j, "BST", "flip_up")
    assert ev and ev[0][8] == "reject"
    print("  ok 1. МСТ вниз — вход запрещён")


def test_02_mst_up_waits_macd():
    # МСТ вверх -> автомат в WAIT_MACD; БСТ вверх без MACD — отказ
    cfg = make_cfg(window_start="2026-10-01", window_end="2026-10-30")
    ohlc, slow, fast, sl, ml, ms = scenario_signals(
        8, slow_flip_idx=2, fast_flip_idx=4)
    j, _ = run_closed(ohlc, slow, fast, sl, ml, ms, cfg)
    ev = find_events(j, "MST", "flip_up")
    assert ev and ev[0][6] == "WAIT_MACD", ev          # автомат после события
    assert len(j.trades) == 0
    assert any(r == "macd_not_armed" for r in rej_reasons(j))
    print("  ok 2. МСТ вверх — ожидание MACD")


def test_03_macd_up_arms():
    cfg = make_cfg(window_start="2026-10-01", window_end="2026-10-30")
    ohlc, slow, fast, sl, ml, ms = scenario_signals(
        8, slow_flip_idx=2, macd_up_idx=3)
    j, _ = run_closed(ohlc, slow, fast, sl, ml, ms, cfg)
    ev = [r for r in j.events if r[1] == "MACD" and r[2] == "cross_up"]
    assert ev and ev[0][6] == "ARMED" and ev[0][8] == "armed", ev
    print("  ok 3. MACD вверх — готовность")


def test_04_macd_down_disarms_keep_mst():
    cfg = make_cfg(window_start="2026-10-01", window_end="2026-10-30")
    ohlc, slow, fast, sl, ml, ms = scenario_signals(
        9, slow_flip_idx=2, macd_up_idx=3, macd_down_idx=5)
    j, _ = run_closed(ohlc, slow, fast, sl, ml, ms, cfg)
    ev = [r for r in j.events if r[1] == "MACD" and r[2] == "cross_down"]
    assert ev and ev[0][6] == "WAIT_MACD" and ev[0][8] == "disarmed_keep_mst", ev
    print("  ok 4. MACD вниз — отмена готовности (разрешение МСТ сохранено)")


def test_05_second_macd_up_re_arms():
    cfg = make_cfg(window_start="2026-10-01", window_end="2026-10-30")
    # повторное пересечение вверх: up(3) -> down(5) -> up(7)
    ohlc, slow, fast, sl, ml, ms = scenario_signals(
        10, slow_flip_idx=2, macd_up_idx=3, macd_down_idx=5)
    ml[6], ms[6] = -0.2, 0.1      # остаёмся ниже
    ml[7], ms[7] = 0.3, 0.1       # снова выше -> cross up
    ml[8], ms[8] = 0.3, 0.1
    ml[9], ms[9] = 0.3, 0.1
    j, _ = run_closed(ohlc, slow, fast, sl, ml, ms, cfg)
    ups = [r for r in j.events if r[1] == "MACD" and r[2] == "cross_up"]
    assert len(ups) == 2, ups
    assert all(r[6] == "ARMED" for r in ups)
    print("  ok 5. Повторный MACD вверх — повторная готовность")


def test_06_bst_flip_while_armed_buys():
    cfg = make_cfg(window_start="2026-10-01", window_end="2026-10-30")
    ohlc, slow, fast, sl, ml, ms = scenario_signals(
        8, slow_flip_idx=2, macd_up_idx=3, fast_flip_idx=5)
    j, df = run_closed(ohlc, slow, fast, sl, ml, ms, cfg)
    entry_ev = find_events(j, "SYSTEM", "ENTRY_EXECUTED")
    assert entry_ev, "должна открыться позиция"
    t = j.open_position
    assert t is not None
    sig_t = pd.Timestamp(t["bst_signal_time"])
    ent_t = pd.Timestamp(t["entry_time"])
    i_sig = list(df["begin"]).index(sig_t)
    assert ent_t == df["begin"].iloc[i_sig + 1], "вход на следующей свече"
    exp_exec = round_step(df["open"].iloc[i_sig + 1] * 1.0002, STEP, True, DEC)
    assert abs(t["entry_exec"] - exp_exec) < 1e-9
    exp_stop = round_step(sl[5], STEP, False, DEC)
    assert abs(t["initial_stop"] - exp_stop) < 1e-9
    print("  ok 6. БСТ вверх при готовности — покупка по открытию следующей свечи")


def test_07_bst_flip_without_ready_rejected():
    cfg = make_cfg(window_start="2026-10-01", window_end="2026-10-30")
    # БСТ вверх при МСТ вверх, но MACD не вооружён
    ohlc, slow, fast, sl, ml, ms = scenario_signals(
        8, slow_flip_idx=2, fast_flip_idx=4)
    j, _ = run_closed(ohlc, slow, fast, sl, ml, ms, cfg)
    assert len(j.trades) == 0
    assert any(r == "macd_not_armed" for r in rej_reasons(j))
    print("  ok 7. БСТ вверх без готовности — покупка запрещена")


def test_08_mst_down_full_reset():
    cfg = make_cfg(window_start="2026-10-01", window_end="2026-10-30")
    ohlc, slow, fast, sl, ml, ms = scenario_signals(
        12, slow_flip_idx=2, macd_up_idx=3, macd_down_idx=5)
    # автомат ARMED до свечи 5; затем МСТ вниз (6) и снова вверх (8), MACD
    # снова вверх (9), БСТ вверх (10): после сброса готовность MACD потеряна,
    # но новый цикл МСТ + новый MACD up + новый flip БСТ = вход (по ТЗ)
    slow[6] = "down"
    slow[7] = "down"
    slow[8] = "up"
    ml[8], ms[8] = -0.3, 0.1          # после сброса MACD ниже сигнальной
    ml[9], ms[9] = 0.5, 0.1           # перевооружение в новом цикле
    ml[10], ms[10] = 0.5, 0.1
    ml[11], ms[11] = 0.5, 0.1
    fast[10] = "up"
    j, _ = run_closed(ohlc, slow, fast, sl, ml, ms, cfg)
    ev_down = [r for r in j.events if r[1] == "MST" and r[2] == "flip_down"]
    assert ev_down and ev_down[0][6] == "WAIT_MST" and ev_down[0][8] == "full_reset"
    entry_ev = find_events(j, "SYSTEM", "ENTRY_EXECUTED")
    assert entry_ev, "новый цикл МСТ разрешает вход заново"
    print("  ok 8. МСТ вниз — полный сброс подготовки")


def test_09_bst_already_up_needs_new_flip():
    # БСТ уже вверх ДО готовности MACD: входа нет, ждём нового flip БСТ
    cfg = make_cfg(window_start="2026-10-01", window_end="2026-10-30")
    ohlc, slow, fast, sl, ml, ms = scenario_signals(
        12, slow_flip_idx=2, macd_up_idx=6, fast_flip_idx=3)
    j, _ = run_closed(ohlc, slow, fast, sl, ml, ms, cfg)
    # flip БСТ на свече 3 (до MACD 6) — отказ; после готовности нового flip
    # БСТ нет — покупки нет
    assert len(j.trades) == 0, "БСТ должен сформировать НОВЫЙ flip вверх"
    assert any(r == "macd_not_armed" for r in rej_reasons(j))
    # теперь добавляем новый цикл БСТ: вниз (8) и вверх (10) -> покупка
    fast[8] = "down"
    fast[10] = "up"
    j2, _ = run_closed(ohlc, slow, fast, sl, ml, ms, cfg)
    assert find_events(j2, "SYSTEM", "ENTRY_EXECUTED"), "после нового flip БСТ вход происходит"
    print("  ok 9. БСТ уже вверх до готовности MACD — ожидание нового сигнала")


def test_10_simultaneous_macd_and_bst():
    cfg = make_cfg(window_start="2026-10-01", window_end="2026-10-30")
    # МСТ вверх (2); MACD cross up и БСТ flip up ОДНОВРЕМЕННО (4)
    ohlc, slow, fast, sl, ml, ms = scenario_signals(
        8, slow_flip_idx=2, macd_up_idx=4, fast_flip_idx=4)
    j, _ = run_closed(ohlc, slow, fast, sl, ml, ms, cfg)
    assert find_events(j, "SYSTEM", "ENTRY_EXECUTED"), "одновременный MACD+БСТ разрешает вход"
    print("  ok 10. Одновременное подтверждение MACD и БСТ")


def test_11_no_reentry_same_mst_cycle():
    cfg = make_cfg(window_start="2026-10-01", window_end="2026-10-30")
    n = 40
    base = 100.0
    ohlc = flat(n, base)
    slow = [None] + ["down"] * (n - 1)
    fast = [None] + ["down"] * (n - 1)
    sl = [np.nan] + [base - 1.0] * (n - 1)     # первоначальный стоп 99.0
    ml = [np.nan] * n
    ms = [np.nan] * n
    for k in range(2, n):
        slow[k] = "up"                 # МСТ вверх на весь цикл
    ml[2], ms[2] = -0.1, 0.1
    ml[3], ms[3] = 0.2, 0.1            # MACD вверх (готовность)
    for k in range(4, n):
        ml[k], ms[k] = 0.2, 0.1
    for k in range(3, n):
        fast[k] = "up"                 # БСТ вверх (флип на 3-й)
    fast[3] = "up"                     # вход (свеча 4)
    # выход по первоначальному стопу: свеча 5 с low ниже стопа (99.0)
    ohlc[5] = (base, base, base - 1.2, base - 1.0)
    # повторный сигнал БСТ в ТОМ ЖЕ цикле: БСТ вниз (6) и вверх (7)
    fast[6] = "down"
    fast[7] = "up"
    j, _ = run_closed(ohlc, slow, fast, sl, ml, ms, cfg)
    assert len(j.trades) == 1, "повторный вход в том же цикле МСТ запрещён"
    assert any("cycle_used" in r for r in rej_reasons(j)), rej_reasons(j)
    # новый цикл МСТ: вниз (12), вверх (13); MACD снова вверх (14); БСТ вниз/вверх (16/17)
    slow[12] = "down"
    slow[13] = "up"
    ml[13], ms[13] = -0.2, 0.1
    ml[14], ms[14] = 0.3, 0.1
    fast[16] = "down"
    fast[17] = "up"
    j2, _ = run_closed(ohlc, slow, fast, sl, ml, ms, cfg)
    assert len(j2.trades) == 1 and j2.open_position is not None, \
        "после нового цикла МСТ вход разрешён"
    print("  ok 11. Запрет повторного входа в том же цикле МСТ")


# --------------------------------------------------------------------- #
# сопровождение позиции и издержки (ТЗ §14 п.12-16, 18)
# --------------------------------------------------------------------- #
def enter_position_scenario(exit_candle_edits, extra=None, base=100.0, n=14):
    """Сценарий: МСТ вверх (2), MACD вверх (3), БСТ вверх (4), вход на свече 5,
    далее заданные правки свечей и выход."""
    cfg = make_cfg(window_start="2026-10-01", window_end="2026-10-30")
    ohlc = flat(n, base)
    slow = [None] + ["down"] * (n - 1)
    fast = [None] + ["down"] * (n - 1)
    sl = [np.nan] + [base - 1.0] * (n - 1)     # первоначальный стоп 99.0
    ml = [np.nan] * n
    ms = [np.nan] * n
    for k in range(2, n):
        slow[k] = "up"                 # МСТ остаётся вверх
    ml[2], ms[2] = -0.1, 0.1
    ml[3], ms[3] = 0.2, 0.1
    for k in range(4, n):
        ml[k], ms[k] = 0.2, 0.1
    for k in range(3, n):
        fast[k] = "up"                 # БСТ остаётся вверх после переворота
    for idx, ohlc4 in exit_candle_edits.items():
        ohlc[idx] = ohlc4
    if extra:
        extra(ohlc, slow, fast, sl, ml, ms)
    j, df = run_closed(ohlc, slow, fast, sl, ml, ms, cfg)
    return j, df, cfg


def test_12_initial_stop_execution():
    # стоп 99.0 (линия МСТ); свеча 6 с low 98.5 -> выход по стопу с проскальзыванием
    j, df, cfg = enter_position_scenario(
        {6: (100.0, 100.0, 98.5, 98.7)})
    assert len(j.trades) == 1
    t = j.trades[0]
    assert t["exit_reason"] == "initial_stop" and t["exit_kind"] == "stop"
    assert abs(t["exit_ref"] - 99.0) < 1e-9
    exp = round_step(99.0 * (1 - 0.0002), STEP, False, DEC)      # 98.95
    assert abs(t["exit_exec"] - exp) < 1e-9
    gross = (t["exit_exec"] - t["entry_exec"]) * t["qty"]
    net = gross - t["comm_buy"] - t["comm_sell"]
    assert abs(t["gross"] - gross) < 1e-6 and abs(t["net"] - net) < 1e-6
    print("  ok 12. Правильное исполнение первоначального SL")


def test_13_breakeven_activation():
    # high свечи 6 достигает +0.5% от входа (~100.55) -> безубыток активирован,
    # стоп = вход+0.14% (100.15); свеча 7 низом задевает безубыток -> выход BE
    j, df, cfg = enter_position_scenario(
        {6: (100.0, 100.55, 99.5, 100.4), 7: (100.4, 100.4, 100.0, 100.1)})
    assert len(j.trades) == 1
    t = j.trades[0]
    assert t["exit_reason"] == "breakeven", t["exit_reason"]
    assert t["be_time"] is not None
    be_lvl = round_step(t["entry_exec"] * 1.0014, STEP, False, DEC)
    assert abs(t["final_stop"] - be_lvl) < 1e-9
    assert abs(t["exit_ref"] - be_lvl) < 1e-9
    # безубыток не гарантирует прибыли: комиссии и проскальзывание могут дать минус
    print("  ok 13. Активация Breakeven (стоп перенесён на вход+0.14%)")


def test_14_trailing_activation():
    # свеча 6: high 100.75 включает и безубыток (+0.14%), и трейлинг (+0.24%);
    # трейлинг-стоп floor(100.75*0.996)=100.30 ВЫШЕ безубытка 100.15 -> итоговый
    # стоп трейлинг; свеча 7 не задевает стоп; свеча 8 low 99.5 -> выход trailing
    j, df, cfg = enter_position_scenario(
        {6: (100.0, 100.75, 99.6, 100.7), 7: (100.7, 100.8, 100.4, 100.5),
         8: (100.5, 100.5, 99.5, 99.7)})
    assert len(j.trades) == 1, j.trades
    t = j.trades[0]
    assert t["exit_reason"] == "trailing", t["exit_reason"]
    assert t["trail_time"] is not None
    # максимум цены обновился на свече 7 (100.8): новая ступень (акт+шаг),
    # стоп = floor(100.8*0.996) = 100.35
    exp_stop = round_step(100.8 * 0.996, STEP, False, DEC)
    assert abs(t["final_stop"] - exp_stop) < 1e-9, (t["final_stop"], exp_stop)
    print("  ok 14. Активация Trailing (ступенчатый, стоп = max*0.996)")


def test_15_gap_through_stop():
    # открытие свечи 6 НИЖЕ стопа 99.0 -> выход по open (гэп, первая цена)
    j, df, cfg = enter_position_scenario(
        {6: (98.5, 98.6, 98.2, 98.4)})
    assert len(j.trades) == 1
    t = j.trades[0]
    assert t["exit_kind"] == "gap" and t["exit_reason"] == "initial_stop"
    assert abs(t["exit_ref"] - 98.5) < 1e-9, "выход по первой доступной цене"
    exp = round_step(98.5 * (1 - 0.0002), STEP, False, DEC)
    assert abs(t["exit_exec"] - exp) < 1e-9
    print("  ok 15. Гэп через стоп — выход по первой доступной цене")


def test_16_fees_and_slippage_arithmetic():
    # точная арифметика на сделке из сценария 12
    j, df, cfg = enter_position_scenario(
        {6: (100.0, 100.0, 98.5, 98.7)})
    t = j.trades[0]
    qty = t["qty"]
    assert qty == int(math.floor(cfg["capital"] / (t["entry_exec"] * 1.0005)))
    assert abs(t["comm_buy"] - t["entry_exec"] * qty * 0.0005) < 1e-9
    assert abs(t["comm_sell"] - t["exit_exec"] * qty * 0.0005) < 1e-9
    entry_ref = df["open"].iloc[list(df["begin"]).index(pd.Timestamp(t["entry_time"]))]
    assert abs(t["entry_exec"] - buy_exec_price(entry_ref, 0.0002, STEP, DEC)) < 1e-9
    assert abs(t["slip_buy"] - (t["entry_exec"] - entry_ref) * qty) < 1e-6
    assert abs(t["slip_sell"] - (t["exit_ref"] - t["exit_exec"]) * qty) < 1e-6
    print("  ok 16. Комиссии и проскальзывание — точная арифметика")


def test_17_no_lookahead_candles():
    # ПРИЧИННОСТЬ: изменение БУДУЩИХ свечей не меняет уже совершённые входы
    cfg = make_cfg(window_start="2026-10-01", window_end="2026-10-30")
    n = 30
    ohlc, slow, fast, sl, ml, ms = scenario_signals(
        n, slow_flip_idx=2, macd_up_idx=3, fast_flip_idx=4)
    # будущие свечи после входа (с 10-й) меняем радикально в двух вариантах
    ohlc_a = list(ohlc)
    ohlc_b = list(ohlc)
    for i in range(10, n):
        ohlc_a[i] = (100.0, 100.2, 99.8, 100.0)
        ohlc_b[i] = (95.0, 96.0, 94.0, 95.5)
    j_a, _ = run_closed(ohlc_a, slow, fast, sl, ml, ms, cfg)
    j_b, _ = run_closed(ohlc_b, slow, fast, sl, ml, ms, cfg)
    assert len(j_a.trades) >= 1 and len(j_b.trades) >= 1
    a = j_a.trades[0]
    b = j_b.trades[0]
    assert a["bst_signal_time"] == b["bst_signal_time"]
    assert a["entry_time"] == b["entry_time"]
    assert abs(a["entry_exec"] - b["entry_exec"]) < 1e-9
    print("  ok 17. Заглядывания в будущее нет (изменение будущих свечей не меняет входы)")


def test_18_no_double_slippage():
    # проскальзывание входит в цены исполнения ОДИН раз:
    # gross = (exit_exec - entry_exec)*qty, без повторного вычитания
    j, df, cfg = enter_position_scenario(
        {6: (100.0, 100.0, 98.5, 98.7)})
    t = j.trades[0]
    qty = t["qty"]
    gross_exec = (t["exit_exec"] - t["entry_exec"]) * qty
    assert abs(t["gross"] - gross_exec) < 1e-6
    # если бы проскальзывание вычиталось повторно, net был бы меньше на
    # (slip_buy + slip_sell); проверяем, что это НЕ так
    wrong_net = t["gross"] - t["comm_buy"] - t["comm_sell"] - t["slip_buy"] - t["slip_sell"]
    assert abs(t["net"] - wrong_net) > abs(t["slip_buy"] + t["slip_sell"]) * 0.5, \
        "проскальзывание не должно вычитаться второй раз"
    correct_net = t["gross"] - t["comm_buy"] - t["comm_sell"]
    assert abs(t["net"] - correct_net) < 1e-6
    print("  ok 18. Повторного вычитания проскальзывания нет")


# --------------------------------------------------------------------- #
# INTRABAR (ТЗ §14 п.19, 20, 17-тики) и индикаторы
# --------------------------------------------------------------------- #
def build_warmup(minutes=60, base=100.0, spread=0.05):
    """Прогрев: minutes минут около base."""
    rows = []
    t = dt.datetime.fromisoformat("2026-10-01 09:00")
    p = base
    for k in range(minutes):
        o = p
        h = o + spread
        l = o - spread
        c = o
        rows.append((t, t + dt.timedelta(minutes=1), o, h, l, c, 100.0))
        t += dt.timedelta(minutes=1)
    return pd.DataFrame(rows, columns=["begin", "end", "open", "high", "low",
                                       "close", "volume"])


def intrabar_cfg(**kw):
    cfg = make_cfg(**kw)
    cfg["window_start"] = "2026-10-01 10:00"
    cfg["window_end"] = "2026-10-01 23:59"
    return cfg


def test_19_bst_vanished_signal_keeps_position():
    # ВНУТРИ свечи: цена прыгает вверх -> предварительный flip БСТ вверх -> вход;
    # к закрытию свечи цена возвращается -> flip исчез, ПОЗИЦИЯ ОСТАЁТСЯ.
    cfg = intrabar_cfg()
    warm = build_warmup(60)
    # тики: минута 10:00 — старт 100.00; прыжок к 101.2 (flip БСТ вверх),
    # затем возврат к 100.0 (исчезновение); следующая минута 100.0
    tp = [("2026-10-01 10:00:01", 100.0),
          ("2026-10-01 10:00:10", 101.2),
          ("2026-10-01 10:00:20", 101.3),
          ("2026-10-01 10:00:30", 100.4),
          ("2026-10-01 10:00:40", 100.1),
          ("2026-10-01 10:00:50", 100.0),
          ("2026-10-01 10:01:10", 100.0),
          ("2026-10-01 10:01:20", 100.0),
          ("2026-10-01 10:01:30", 100.05),
          ("2026-10-01 10:02:10", 100.0),
          ("2026-10-01 10:02:20", 99.9),
          ("2026-10-01 10:03:10", 100.0),
          ("2026-10-01 10:03:20", 100.0)]
    ticks = ticks_df(tp)
    j = RunJournal("test", "INTRABAR")
    eng = IntrabarEngine(cfg)
    eng.run(ticks, warm, j)
    assert len(j.trades) == 1, f"ожидается одна сделка, есть {len(j.trades)}"
    t = j.trades[0]
    # вход на тике ПОСЛЕ сигнального тика (10:00:20)
    assert pd.Timestamp(t["entry_time"]) == pd.Timestamp("2026-10-01 10:00:20"), t["entry_time"]
    assert t.get("bst_vanished") in ("yes", True), "сигнал должен исчезнуть к закрытию"
    # позиция не закрывается из-за исчезновения: выход позже по стопу/данным
    assert t["exit_reason"] in ("initial_stop", "breakeven", "trailing", "open_position")
    print("  ok 19. Исчезновение предварительного сигнала БСТ — позиция остаётся")


def test_20_intrabar_refuses_without_ticks():
    # INTRABAR без реальных тиков ДОЛЖЕН отказываться (exit code 2)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(here, "run_backtest.py")
    config = os.path.join(here, "config", "double_supertrend_macd_v2_A.yaml")
    res = subprocess.run([sys.executable, script, "--config", config,
                          "--mode", "INTRABAR"], capture_output=True, text=True)
    assert res.returncode == 2, (res.returncode, res.stdout[-500:], res.stderr[-800:])
    assert "INTRABAR" in res.stderr and "тиков" in res.stderr.lower()
    print("  ok 20. INTRABAR без тиков — отказ с точной причиной (exit 2)")


def test_17b_no_lookahead_ticks():
    # ПРИЧИННОСТЬ по тикам: изменение будущих тиков не меняет уже совершённый вход
    cfg = intrabar_cfg()
    warm = build_warmup(60)
    tp_a = [("2026-10-01 10:00:01", 100.0),
            ("2026-10-01 10:00:10", 101.2),
            ("2026-10-01 10:00:20", 101.3),
            ("2026-10-01 10:01:10", 101.0),
            ("2026-10-01 10:02:10", 100.5),
            ("2026-10-01 10:03:10", 100.0)]
    tp_b = list(tp_a) + [("2026-10-01 10:04:10", 105.0), ("2026-10-01 10:05:10", 110.0)]
    j_a = IntrabarEngine(cfg).run(ticks_df(tp_a), warm, RunJournal("t", "INTRABAR"))
    j_b = IntrabarEngine(cfg).run(ticks_df(tp_b), warm, RunJournal("t", "INTRABAR"))
    assert len(j_a.trades) == 1 and len(j_b.trades) == 1
    a, b = j_a.trades[0], j_b.trades[0]
    assert a["entry_time"] == b["entry_time"]
    assert abs(a["entry_exec"] - b["entry_exec"]) < 1e-9
    print("  ok 17b. Изменение будущих тиков не меняет уже совершённый вход")


def test_21_incremental_matches_batch():
    rng = np.random.default_rng(42)
    n = 600
    steps = rng.normal(0, 0.15, n)
    close = 100 + np.cumsum(steps)
    high = close + np.abs(rng.normal(0, 0.08, n))
    low = close - np.abs(rng.normal(0, 0.08, n))
    open_ = np.roll(close, 1) + rng.normal(0, 0.03, n)
    open_[0] = close[0]
    # батч
    st_line, st_dir = supertrend(high, low, close, 10, 3.0)
    m_line, m_sig = macd(close, 5, 8, 6)
    # инкрементально
    inc_st = SupertrendInc(10, 3.0)
    inc_m = MacdInc(5, 8, 6)
    for i in range(n):
        line_i, dir_i = inc_st.update(open_[i], high[i], low[i], close[i])
        ml_i, ms_i = inc_m.update(open_[i], high[i], low[i], close[i])
        if not np.isnan(st_line[i]):
            assert abs(line_i - st_line[i]) < 1e-9, (i, line_i, st_line[i])
            assert dir_i == st_dir[i], (i, dir_i, st_dir[i])
        else:
            assert line_i is None
        if not np.isnan(m_line[i]):
            assert ml_i is not None and abs(ml_i - m_line[i]) < 1e-9, (i, ml_i, m_line[i])
            if not np.isnan(m_sig[i]):
                assert ms_i is not None and abs(ms_i - m_sig[i]) < 1e-9, (i, ms_i, m_sig[i])
            else:
                assert ms_i is None, ("m_sig_hidden", i, ms_i)
    print("  ok 21. Инкрементальные Supertrend/MACD идентичны батч-реализации")


def test_22_reference_supertrend_formula():
    # эталонный ручной расчёт Supertrend/Wilder ATR на 5 свечах
    o = [10.0, 10.0, 10.3, 10.2, 10.7]
    h = [10.2, 10.4, 10.5, 10.8, 11.3]
    l = [9.8, 9.9, 10.1, 10.2, 10.6]
    c = [10.0, 10.3, 10.2, 10.7, 11.2]
    # Wilder ATR(3): TR по свечам
    tr0 = h[0] - l[0]                        # 0.4
    tr1 = max(h[1] - l[1], abs(h[1] - c[0]), abs(l[1] - c[0]))   # 0.5
    tr2 = max(h[2] - l[2], abs(h[2] - c[1]), abs(l[2] - c[1]))   # 0.4
    atr2 = (tr0 + tr1 + tr2) / 3.0
    tr3 = max(h[3] - l[3], abs(h[3] - c[2]), abs(l[3] - c[2]))   # 0.6
    atr3 = atr2 * (2.0 / 3.0) + tr3 / 3.0
    tr4 = max(h[4] - l[4], abs(h[4] - c[3]), abs(l[4] - c[3]))   # 0.7
    atr4 = atr3 * (2.0 / 3.0) + tr4 / 3.0
    line, direction = supertrend(h, l, c, 3, 1.0)
    # свеча 2 (первая с ATR): seed direction down, line = fub = hl2 + atr
    hl2_2 = (h[2] + l[2]) / 2.0
    fu2 = hl2_2 + atr2
    fl2 = hl2_2 - atr2
    assert abs(line[2] - fu2) < 1e-9 and direction[2] == "down"
    # свеча 3: направление по полосам ПРЕДЫДУЩЕЙ свечи; close не пробил
    # финальные полосы -> dir прежний (down); fu защёлкнута, line = fu3
    hl2_3 = (h[3] + l[3]) / 2.0
    fub3 = hl2_3 + atr3
    fu3 = fub3 if (fub3 < fu2 or c[2] > fu2) else fu2
    assert direction[3] == "down"
    assert abs(line[3] - fu3) < 1e-9, (line[3], fu3)
    # свеча 4: close 11.2 > fu3 -> переворот вверх, line = fl4
    hl2_4 = (h[4] + l[4]) / 2.0
    fl4 = hl2_4 - atr4
    assert direction[4] == "up"
    assert abs(line[4] - fl4) < 1e-9, (line[4], fl4)
    print("  ok 22. Соответствие эталонной формуле Supertrend/ATR")


def test_23_ticks_aggregate_to_candles():
    # агрегация тиков == минутные свечи
    tp = [("2026-10-01 10:00:05", 100.0), ("2026-10-01 10:00:20", 101.0),
          ("2026-10-01 10:00:40", 100.5), ("2026-10-01 10:01:10", 100.6),
          ("2026-10-01 10:01:30", 100.4)]
    ticks = ticks_df(tp)
    ticks.loc[ticks.index, "volume"] = [10, 20, 30, 40, 50]
    agg = aggregate_ticks_to_minutes(ticks)
    assert len(agg) == 2
    r0 = agg.iloc[0]
    assert r0["open"] == 100.0 and r0["high"] == 101.0 and r0["low"] == 100.0 \
        and r0["close"] == 100.5 and r0["volume"] == 60
    r1 = agg.iloc[1]
    assert r1["open"] == 100.6 and r1["close"] == 100.4 and r1["volume"] == 90
    print("  ok 23. Агрегация тиков совпадает с минутными свечами")


def test_24_stop_only_moves_up_and_conservative_order():
    # стоп не двигается вниз; на свече, где возможны и стоп, и активация,
    # приоритет у СТОПА (консервативно), обновления этой свечи не спасают
    j, df, cfg = enter_position_scenario(
        {6: (100.0, 100.6, 98.5, 100.4)})     # и high+0.6%, и low ниже стопа
    assert len(j.trades) == 1
    t = j.trades[0]
    assert t["exit_reason"] == "initial_stop", "стоп приоритетнее активации"
    assert t["final_stop"] >= t["initial_stop"] - 1e-9
    print("  ok 24. Стоп только вверх; стоп приоритетнее активации той же свечи")


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    print(f"Запуск {len(tests)} тестов double_supertrend_macd_v2...")
    failed = 0
    for t in tests:
        try:
            t()
        except AssertionError as e:
            failed += 1
            print(f"  FAIL {t.__name__}: {e}")
        except Exception as e:
            failed += 1
            print(f"  ERROR {t.__name__}: {type(e).__name__}: {e}")
    print(f"Итог: {len(tests) - failed}/{len(tests)} тестов пройдено")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
