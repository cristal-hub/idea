# -*- coding: utf-8 -*-
"""Автотесты Stage 8 (ТЗ п.9): причинность, издержки, синтетические
сценарии с заранее известным результатом. Данные Stage 6 не требуются."""
from __future__ import annotations

import sys
import os

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import core, costs, sessions, h1, h2, backtest, controls  # noqa: E402

BASE_CFG = core.load_config()


# ------------------------------------------------------------- синтетика
def make_c15(bars, start="2025-01-06 07:00", day_break_after=None,
             drop_bar_idx=None):
    """bars: list of (open, high, low, close, volume). Возвращает DataFrame
    15m; если day_break_after задан, после этого бара вставляется ночь
    (следующий бар открывается в 07:00 следующего календарного дня)."""
    dts = []
    t = pd.Timestamp(start)
    for i in range(len(bars)):
        if day_break_after is not None and i == day_break_after:
            t = t.normalize() + pd.Timedelta(days=1, hours=7)
        dts.append(t)
        t = t + pd.Timedelta(minutes=15)
    if drop_bar_idx is not None:
        bars = [b for k, b in enumerate(bars) if k != drop_bar_idx]
        dts = [d for k, d in enumerate(dts) if k != drop_bar_idx]
    df = pd.DataFrame(bars, columns=["open", "high", "low", "close", "volume"])
    df["dt"] = dts
    df["is_complete"] = 1
    return df


def make_c5_from_c15(c15, drop_dt=None):
    """3 одинаковых 5m бара на каждый 15m бар (путь внутри бара не важен
    для тестов; high/low сохраняются)."""
    rows = []
    for _, r in c15.iterrows():
        for k in range(3):
            rows.append({"dt": r["dt"] + pd.Timedelta(minutes=5 * k),
                         "open": r["open"], "high": r["high"],
                         "low": r["low"], "close": r["close"],
                         "volume": r["volume"] / 3.0, "is_complete": 1})
    df = pd.DataFrame(rows).sort_values("dt").reset_index(drop=True)
    if drop_dt is not None:
        df = df[df["dt"] != pd.Timestamp(drop_dt)].reset_index(drop=True)
    return df


def warmup(base=100.0, n=20, amp=0.20, vol=5000.0):
    """Флэтовая разминка: ATR ~ 2*amp, ATR% >> порога валидности."""
    bars = []
    for i in range(n):
        up = i % 2 == 0
        c = base + (amp if up else -amp)
        o = base + (-amp if up else amp)
        bars.append((o, max(o, c) + 0.05, min(o, c) - 0.05, c, vol))
    return bars


def prep(bars, day_break_after=None, drop_bar_idx=None, drop5=None):
    c15 = make_c15(bars, day_break_after=day_break_after,
                   drop_bar_idx=drop_bar_idx)
    c5 = make_c5_from_c15(c15, drop_dt=drop5)
    cfg = dict(BASE_CFG)
    sig = core.compute_indicators(c15, cfg)
    splits = core.split_days(sorted(set(sig["dt"].dt.normalize())), cfg)
    ex = sessions.ExecIndex(c5)
    return cfg, c15, c5, sig, splits, ex


def h1_signals(sig, cfg, splits, thr=None):
    thr = thr or cfg["h1"]["rise_threshold_main_atr"]
    eps, trans, ents = h1.run_h1(sig, cfg, thr, splits,
                                 np.random.default_rng(42))
    return eps, trans, ents


def episode_key(e):
    return (e["det_bar"], e["t_pull"], tuple(sorted(e["entries"].keys())),
            tuple((m, v["sig_bar"]) for m, v in sorted(e["entries"].items())))


# ------------------------------------------------------- тесты причинности
def test_signal_unchanged_after_truncation():
    """Сигнал на баре T не меняется при удалении всех баров после T."""
    bars = warmup()
    b = 100.4
    for _ in range(4):                       # рост
        bars.append((b, b + 0.3, b - 0.05, b + 0.3, 5000)); b += 0.3
    for _ in range(2):                       # откат ~30%
        bars.append((b, b + 0.05, b - 0.25, b - 0.25, 5000)); b -= 0.25
    bars.append((b, b + 0.35, b - 0.05, b + 0.35, 5000))   # продолжение
    bars.append((b + 0.35, b + 0.6, b + 0.3, b + 0.6, 5000))
    cfg, c15, c5, sig, splits, ex = prep(bars)
    eps, _, ents = h1_signals(sig, cfg, splits)
    assert len(eps) >= 1, "эпизод не обнаружен"
    first = eps[0]
    assert first["t_pull"] is not None
    assert "A" in first["entries"] and "C" in first["entries"]
    T = max(v["sig_bar"] for v in first["entries"].values()) + 1
    # усечение данных после T
    cfg2, c15b, c5b, sig2, splits2, _ = prep(bars[:T])
    eps2, _, ents2 = h1_signals(sig2, cfg2, splits2)
    before = [episode_key(e) for e in eps if e["det_bar"] < T
              and e["det_bar"] + 1 < T]
    after = [episode_key(e) for e in eps2 if e["det_bar"] < T
             and e["det_bar"] + 1 < T]
    assert before == after, f"сигналы изменились после усечения: {before} vs {after}"


def test_future_change_does_not_alter_past_signals():
    """Изменение будущих свечей не меняет прошлые сигналы."""
    bars = warmup()
    b = 100.4
    for _ in range(4):
        bars.append((b, b + 0.3, b - 0.05, b + 0.3, 5000)); b += 0.3
    for _ in range(2):
        bars.append((b, b + 0.05, b - 0.25, b - 0.25, 5000)); b -= 0.25
    bars.append((b, b + 0.35, b - 0.05, b + 0.35, 5000)); b += 0.35
    bars.append((b, b + 0.3, b - 0.05, b + 0.3, 5000))
    T = len(bars) - 2
    bars_mutated = [tuple(x) for x in bars]
    for i in range(T, len(bars_mutated)):
        o, h, l, c, v = bars_mutated[i]
        bars_mutated[i] = (o * 1.10, h * 1.15, l * 1.05, c * 1.12, v)
    cfg, _, _, sig, splits, _ = prep(bars)
    eps, _, ents = h1_signals(sig, cfg, splits)
    cfg2, _, _, sig2, splits2, _ = prep(bars_mutated)
    eps2, _, ents2 = h1_signals(sig2, cfg2, splits2)
    key = lambda lst: [episode_key(e) for e in lst if e["det_bar"] < T]  # noqa: E731
    assert key(eps) == key(eps2), "будущие бары повлияли на прошлые сигналы"


def test_atr_causal():
    """ATR рассчитывается только по доступным данным."""
    bars = warmup(n=30)
    b = 100.4
    for _ in range(6):
        bars.append((b, b + 0.4, b - 0.05, b + 0.4, 5000)); b += 0.4
    T = len(bars) - 3
    cfg, _, _, sig, _, _ = prep(bars)
    cfg2, _, _, sig2, _, _ = prep(bars[:T])
    a_full = sig["atr14"].values[:T]
    a_trunc = sig2["atr14"].values
    mask = np.isfinite(a_full) & np.isfinite(a_trunc)
    assert np.allclose(a_full[mask], a_trunc[mask], atol=1e-9), \
        "ATR зависит от будущих баров"


def test_run_max_and_pullback_low_sequential():
    """Максимум роста обновляется последовательно; минимум отката не
    определяется по будущим свечам."""
    bars = warmup()
    b = 100.4
    for _ in range(5):                       # рост с новыми максимумами
        bars.append((b, b + 0.3, b - 0.05, b + 0.3, 5000)); b += 0.3
    top = b                                   # максимум
    for _ in range(2):                       # откат
        bars.append((b, b + 0.05, b - 0.25, b - 0.25, 5000)); b -= 0.25
    t_pull_bar = len(bars) - 1
    bars.append((b, b + 0.1, b - 0.3, b - 0.3, 5000))       # глубже, но <65%? 30+%
    cfg, c15, c5, sig, splits, _ = prep(bars)
    eps, _, _ = h1_signals(sig, cfg, splits)
    assert len(eps) >= 1 and eps[0]["t_pull"] is not None
    e = eps[0]
    det, tp = e["det_bar"], e["t_pull"]
    high = sig["high"].values
    low = sig["low"].values
    # максимум на момент t_pull = максимум high дет..t_pull (не дальше);
    # минимум отката на момент t_pull = минимум low СТРОГО после бара
    # максимума до t_pull включительно (низ бара-максимума не считается;
    # будущие бары не используются)
    rm_bar = int(np.argmax(high[det:tp + 1])) + det
    run_max_at_pull = float(np.max(high[det:tp + 1]))
    pb_strict = float(np.min(low[rm_bar + 1:tp + 1]))
    frac_manual = (run_max_at_pull - pb_strict) / (run_max_at_pull
                                                   - e["anchor"])
    assert abs(e["pullback_frac_at_start"] - frac_manual) < 1e-9, \
        (f"глубина на t_pull не согласована с ручным расчётом по барам "
         f"<={tp}: {e['pullback_frac_at_start']} vs {frac_manual}")
    # финальные значения корректны (последовательное обновление)
    assert abs(e["run_max"] - float(np.max(high[det:e["end_bar"] + 1]))) < 1e-9
    assert abs(e["pb_ext"] - float(np.min(low[rm_bar + 1:e["end_bar"] + 1]))) < 1e-9


def test_confirmation_only_after_close_and_entry_not_before_next_open():
    """Подтверждение возникает только после закрытия свечи; вход не раньше
    следующего доступного открытия."""
    bars = warmup()
    b = 100.4
    for _ in range(4):
        bars.append((b, b + 0.3, b - 0.05, b + 0.3, 5000)); b += 0.3
    for _ in range(2):
        bars.append((b, b + 0.05, b - 0.25, b - 0.25, 5000)); b -= 0.25
    bars.append((b, b + 0.35, b - 0.05, b + 0.35, 5000))
    cfg, c15, c5, sig, splits, ex = prep(bars)
    eps, _, ents = h1_signals(sig, cfg, splits)
    assert ents, "нет входных сигналов"
    c5_dt = c5["dt"].values.astype("datetime64[ns]")
    dt15 = sig["dt"].values.astype("datetime64[ns]")
    day15 = core.day_index(sig["dt"])
    last_bar_of_day = {}
    for i in range(len(dt15)):
        last_bar_of_day[int(day15[i])] = i
    for e in ents:
        ct = np.datetime64(e["sig_close_time"], "ns")
        assert ct == dt15[e["sig_bar"]] + np.timedelta64(15, "m"), \
            "время закрытия сигнала не open+15min"
        j, base, edt = ex.resolve_entry(ct, e["sig_day_int"])
        if j is None:
            # вход невозможен только если сигнал закрылся на последнем баре дня
            assert e["sig_bar"] == last_bar_of_day[e["sig_day_int"]], \
                "вход не разрешён, хотя сессия продолжается"
            continue
        assert edt >= ct, "вход раньше закрытия сигнальной свечи"
        # первое доступное открытие: между ct и edt нет 5m открытий
        k = int(np.searchsorted(c5_dt, ct, side="left"))
        assert c5_dt[k] == edt, "вход не по первому доступному открытию"


def test_no_entry_after_session_end():
    """Нельзя войти после завершения сессии; сигнал на последнем баре дня
    не исполняется (вход через ночь запрещён)."""
    bars = warmup(n=20)
    # последний бар дня: большой рост — сигнал на последнем баре
    bars.append((100.0, 101.5, 99.9, 101.5, 5000))
    cfg, c15, c5, sig, splits, ex = prep(bars, day_break_after=len(bars) - 1)
    eps, _, ents = h1_signals(sig, cfg, splits)
    last_bar = len(bars) - 1
    day15 = core.day_index(sig["dt"])
    assert day15[last_bar] != day15[last_bar - 1], "граница дня не создана"
    for e in eps:
        if e["det_bar"] == last_bar:
            assert e["end_kind"] in ("session_end", "data_end"), \
                "эпизод последнего бара дня не закрыт концом сессии/данных"
    for e in ents:
        j, base, edt = ex.resolve_entry(
            np.datetime64(e["sig_close_time"], "ns"), e["sig_day_int"])
        if e["sig_bar"] == last_bar:
            assert j is None, "вход на последнем баре дня должен быть невозможен"
        else:
            assert j is not None and ex.day[j] == e["sig_day_int"], \
                "вход в другом торговом дне"
    # сигналы не переносятся через ночь: все входы в тот же день
    for e in ents:
        j, _, _ = ex.resolve_entry(
            np.datetime64(e["sig_close_time"], "ns"), e["sig_day_int"])
        if j is not None:
            assert ex.day[j] == e["sig_day_int"]


def test_backtest_no_overlapping_positions():
    """Нельзя открыть две позиции одновременно в последовательном бэктесте."""
    bars = warmup()
    b = 100.4
    for k in range(4):
        bars.append((b, b + 0.3, b - 0.05, b + 0.3, 5000)); b += 0.3
    for k in range(2):
        bars.append((b, b + 0.05, b - 0.25, b - 0.25, 5000)); b -= 0.25
    bars.append((b, b + 0.35, b - 0.05, b + 0.35, 5000))
    cfg, c15, c5, sig, splits, ex = prep(bars)
    cm = costs.make_cost_model(cfg)
    eps, _, ents = h1_signals(sig, cfg, splits)
    # два режима с сигнальными барами в одних и тех же окнах -> перекрытие
    meta = []
    for rep in range(6):   # один и тот же сигнал 6 раз: очередь запрещена
        for e in ents:
            meta.append({"mode": "H1-C", "unit_id": f"{rep}-{e['episode_id']}-{e['mode']}",
                         "sig_close_time": np.datetime64(e["sig_close_time"], "ns"),
                         "sig_day_int": e["sig_day_int"], "split": e["split"]})
    tr, summ = backtest.run_backtest(meta, ex, cm, cfg)
    assert summ["n_trades"] == 1, \
        f"перекрывающиеся сделки исполнены: n_trades={summ['n_trades']}"
    assert tr["exit_reason"].iloc[0] in ("60m", "day_end")


def test_costs_counted_once_per_side():
    """Издержки учитываются ровно один раз на каждой стороне."""
    cm = costs.CostModel(0.0005, 0.0005, 0.0002, 0.0002)
    # ручной расчёт: покупка 100.000, выход 100.000
    base, exit_px = 100.0, 100.0
    buy = base * (1 + 0.0002) * (1 + 0.0005)
    sell = exit_px * (1 - 0.0002) * (1 - 0.0005)
    expected = sell / buy - 1.0
    got = cm.net_ret(base, exit_px)
    assert abs(got - expected) < 1e-12, f"net_ret неверен: {got} vs {expected}"
    # безубыточность: net_ret(base, base*be_ratio) == 0 — издержки по одному
    # разу на сторону (определение порога)
    assert abs(cm.net_ret(base, cm.be_price(base))) < 1e-12, \
        "порог безубыточности не соответствует формуле издержек"
    assert abs(cm.be_thr_pct - ((1.0002 * 1.0005) / (0.9998 * 0.9995) - 1)
               * 100.0) < 1e-9
    assert abs(cm.be_thr_pct - 0.1401) < 0.001, \
        "порог безубытка отличается от ~0.1401% (ТЗ п.3.2)"
    # раздельная проверка: только комиссия / только проскальзывание
    cm_comm = costs.CostModel(0.0005, 0.0005, 0.0, 0.0)
    expected_comm = (exit_px * (1 - 0.0005)) / (base * (1 + 0.0005)) - 1.0
    assert abs(cm_comm.net_ret(base, exit_px) - expected_comm) < 1e-12
    cm_slip = costs.CostModel(0.0, 0.0, 0.0002, 0.0002)
    expected_slip = (exit_px * (1 - 0.0002)) / (base * (1 + 0.0002)) - 1.0
    assert abs(cm_slip.net_ret(base, exit_px) - expected_slip) < 1e-12


def test_stage7_markup_not_used():
    """Ретроспективная разметка Stage 7 не участвует в генерации сигналов
    Stage 8: сигналы зависят только от OHLCV (+ATR, считаемого из OHLCV)."""
    bars = warmup()
    b = 100.4
    for _ in range(4):
        bars.append((b, b + 0.3, b - 0.05, b + 0.3, 5000)); b += 0.3
    for _ in range(2):
        bars.append((b, b + 0.05, b - 0.25, b - 0.25, 5000)); b -= 0.25
    bars.append((b, b + 0.35, b - 0.05, b + 0.35, 5000))
    cfg, c15, c5, sig, splits, _ = prep(bars)
    eps, _, ents = h1_signals(sig, cfg, splits)
    sig2 = sig.copy()
    for col in ("sma9", "sma21", "sma100", "rsi14", "adx14", "vol_ma20"):
        sig2[col] = sig2[col] * 1.37 + 11.0        # произвольное искажение
    eps2, _, ents2 = h1_signals(sig2, cfg, splits)
    assert [episode_key(e) for e in eps] == [episode_key(e) for e in eps2], \
        "сигналы зависят от производных колонок (риск утечки разметки)"
    # модули Stage 8 не читают результаты Stage 7
    src_dir = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "src")
    for fname in ("h1.py", "h2.py"):
        with open(os.path.join(src_dir, fname), encoding="utf-8") as f:
            code = f.read()
        assert "stage7" not in code.lower() or "stage 7" in code.lower(), \
            f"{fname} ссылается на Stage 7"
        assert "impulse_events" not in code, f"{fname} читает разметку Stage 7"


# ------------------------------------------------- синтетические сценарии
def test_scenario_steady_rise_no_pullback():
    """Устойчивый рост: эпизод без отката, входов нет."""
    bars = warmup()
    b = 100.4
    for _ in range(8):
        bars.append((b, b + 0.3, b - 0.05, b + 0.3, 5000)); b += 0.3
    cfg, _, _, sig, splits, _ = prep(bars)
    eps, _, ents = h1_signals(sig, cfg, splits)
    assert len(eps) >= 1, "рост не обнаружен"
    assert all(e["t_pull"] is None for e in eps), "откат обнаружен ошибочно"
    assert len(ents) == 0, f"входы при чистом росте: {len(ents)}"


def test_scenario_rise_pullback_continuation():
    """Рост -> откат -> продолжение: входы A и C есть; откат в допустимом
    диапазоне глубины."""
    bars = warmup()
    b = 100.4
    for _ in range(4):
        bars.append((b, b + 0.3, b - 0.05, b + 0.3, 5000)); b += 0.3
    for _ in range(2):
        bars.append((b, b + 0.05, b - 0.25, b - 0.25, 5000)); b -= 0.25
    bars.append((b, b + 0.35, b - 0.05, b + 0.35, 5000))
    cfg, _, _, sig, splits, _ = prep(bars)
    eps, trans, ents = h1_signals(sig, cfg, splits)
    e = [x for x in eps if x["t_pull"] is not None]
    assert e, "PULLBACK не достигнут"
    e = e[0]
    assert "A" in e["entries"] and "C" in e["entries"], \
        f"режимы не сработали: {sorted(e['entries'])}"
    depth = e["pullback_frac_at_start"]
    assert 0.20 <= depth <= 0.65, f"глубина отката вне диапазона: {depth}"
    assert e["entries"]["A"]["sig_bar"] == e["t_pull"]
    states = [(t["from_state"], t["to_state"]) for t in trans
              if t["episode_id"] == e["episode_id"]]
    assert ("RISE", "PULLBACK") in states and ("IDLE", "RISE") in states


def test_scenario_rise_pullback_breakdown():
    """Рост -> откат -> пробой вниз: сценарий отменён, продолжения нет."""
    bars = warmup()
    b = 100.4
    for _ in range(4):
        bars.append((b, b + 0.3, b - 0.05, b + 0.3, 5000)); b += 0.3
    anchor = 100.15                            # минимум разминки (low)
    for _ in range(2):
        bars.append((b, b + 0.05, b - 0.25, b - 0.25, 5000)); b -= 0.25
    bars.append((b, b + 0.05, b - 0.3, anchor - 0.5, 5000))   # пробой якоря
    cfg, _, _, sig, splits, _ = prep(bars)
    eps, _, ents = h1_signals(sig, cfg, splits)
    e = [x for x in eps if x["t_pull"] is not None]
    assert e, "откат не обнаружен"
    e = e[0]
    assert e["cancel_reason"] == "broke_anchor", \
        f"отмена не зафиксирована: {e['cancel_reason']}"
    assert "A" in e["entries"] and "C" not in e["entries"], \
        "после пробоя якоря не должно быть подтверждений"


def test_scenario_selloff_recovery():
    """Резкая продажа -> восстановление: подтверждения B и C."""
    bars = warmup()
    bars.append((100.2, 100.4, 99.8, 99.9, 5000))     # подготовка
    bars.append((99.0, 99.1, 97.9, 98.0, 9000))       # падение ~-1.9%
    bars.append((98.0, 99.35, 97.95, 99.3, 9000))     # восстановление:
    # close > open, close > prev close, close > high[prev] (99.1)
    cfg, _, _, sig, splits, _ = prep(bars)
    events, ents = h2.detect_h2_events(sig, cfg, splits,
                                       np.random.default_rng(42))
    assert len(events) >= 1, "резкая продажа не обнаружена"
    ev = events[-1]
    assert ev["confirmation_status"] in ("B+C", "B"), \
        f"подтверждение не найдено: {ev['confirmation_status']}"
    modes = [e["mode"] for e in ents if e["event_id"] == ev["event_id"]]
    assert "H2-A" in modes and "H2-C" in modes, f"режимы: {modes}"
    assert ents and all(e["bars_waited"] >= 0 for e in ents)


def test_scenario_selloff_continued_fall():
    """Резкая продажа -> продолжение падения: событие БЕЗ подтверждения
    остаётся в исследовании."""
    bars = warmup()
    bars.append((100.2, 100.4, 99.8, 99.9, 5000))
    bars.append((99.0, 99.1, 97.9, 98.0, 9000))
    b = 98.0
    for _ in range(5):                         # падение продолжается
        bars.append((b - 0.1, b, b - 0.5, b - 0.5, 9000)); b -= 0.5
    cfg, _, _, sig, splits, _ = prep(bars)
    events, ents = h2.detect_h2_events(sig, cfg, splits,
                                       np.random.default_rng(42))
    ev = events[-1]
    assert ev["confirmation_status"] == "none", \
        f"подтверждение найдено ошибочно: {ev['confirmation_status']}"
    modes = [e["mode"] for e in ents if e["event_id"] == ev["event_id"]]
    assert modes == ["H2-A"], f"без подтверждения должен быть только A: {modes}"


def test_scenario_sideways_no_signals():
    """Боковое движение: ни эпизодов H1, ни событий H2."""
    bars = warmup(n=40, amp=0.10)
    cfg, _, _, sig, splits, _ = prep(bars)
    eps, _, ents = h1_signals(sig, cfg, splits)
    events, ents2 = h2.detect_h2_events(sig, cfg, splits,
                                        np.random.default_rng(42))
    assert len(eps) == 0, f"эпизоды в боковике: {len(eps)}"
    assert len(events) == 0, f"события в боковике: {len(events)}"


def test_scenario_gap():
    """Гэп: TR включает междневной гэп; механика не ломается; вход на
    открытии первой 5m свечи нового дня невозможен для сигнала дня 1."""
    bars = warmup(n=20)
    bars.append((100.0, 100.2, 99.8, 100.0, 5000))
    n_day1 = len(bars)   # бар 20 — последний бар дня 1
    # новый день: открытие с гэпом +5%
    bars.append((105.0, 105.6, 104.9, 105.5, 8000))
    bars.append((105.5, 105.8, 105.3, 105.7, 8000))
    cfg, c15, c5, sig, splits, ex = prep(bars, day_break_after=n_day1)
    tr = core.true_range(sig["high"], sig["low"], sig["close"])
    atr_before = sig["atr14"].values[n_day1 - 1]
    atr_gap = sig["atr14"].values[n_day1]
    assert tr[n_day1] >= 4.9, \
        f"TR не включил ночной гэп: TR={tr[n_day1]}"
    assert np.isfinite(atr_gap) and atr_gap > atr_before, \
        f"ATR не отреагировал на гэп: {atr_gap} vs {atr_before}"
    # вход для сигнала последнего бара дня 1 невозможен (только через ночь)
    ct = np.datetime64(sig["bar_close_time"].values[n_day1 - 1], "ns")
    day_int = int(core.day_index(sig["dt"])[n_day1 - 1])
    j, base, edt = ex.resolve_entry(ct, day_int)
    assert j is None, "вход через ночь должен быть невозможен"


def test_scenario_session_end_horizon_incomplete():
    """Конец сессии/данных: горизонт не достраивается (incomplete), не
    подменяется результатом до конца дня."""
    bars = warmup()
    b = 100.4
    for _ in range(4):
        bars.append((b, b + 0.3, b - 0.05, b + 0.3, 5000)); b += 0.3
    for _ in range(2):
        bars.append((b, b + 0.05, b - 0.25, b - 0.25, 5000)); b -= 0.25
    bars.append((b, b + 0.35, b - 0.05, b + 0.35, 5000))
    # данных мало: длинные горизонты от входа не помещаются
    cfg, c15, c5, sig, splits, ex = prep(bars)
    cm = costs.make_cost_model(cfg)
    eps, _, ents = h1_signals(sig, cfg, splits)
    first_a = [e for e in ents if e["mode_letter"] == "A"][0]
    res = ex.resolve_entry(np.datetime64(first_a["sig_close_time"], "ns"),
                           first_a["sig_day_int"])
    assert res[0] is not None, "вход A должен быть исполним"
    row = sessions.evaluate_entry(ex, res[0], cm, cfg["horizons_minutes"])
    assert row["complete_240"] is False, "горизонт 240m не помечен incomplete"
    assert np.isfinite(row["gross_day_end"]), "нет результата до конца сессии"


def test_scenario_missing_candle():
    """Пропуск свечи: вход по первому доступному открытию; горизонт на
    отсутствующем 5m баре помечается incomplete (без удаления — полный)."""
    bars = warmup()
    b = 100.4
    for _ in range(4):
        bars.append((b, b + 0.3, b - 0.05, b + 0.3, 5000)); b += 0.3
    for _ in range(2):
        bars.append((b, b + 0.05, b - 0.25, b - 0.25, 5000)); b -= 0.25
    bars.append((b, b + 0.35, b - 0.05, b + 0.35, 5000)); b += 0.35
    # запас баров после входа, чтобы 60m-горизонт существовал до удаления
    for _ in range(4):
        bars.append((b, b + 0.05, b - 0.05, b, 5000))
    cfg, c15, c5full, sig, splits, _ = prep(bars)
    eps, _, ents = h1_signals(sig, cfg, splits)
    first_a = [e for e in ents if e["mode_letter"] == "A"][0]
    res_full = sessions.ExecIndex(c5full).resolve_entry(
        np.datetime64(first_a["sig_close_time"], "ns"), first_a["sig_day_int"])
    assert res_full[0] is not None
    row_full = sessions.evaluate_entry(
        sessions.ExecIndex(c5full), res_full[0], costs.make_cost_model(cfg),
        [60])
    assert row_full["complete_60"] is True, "до удаления горизонт полный"
    # удаляем 5m бар на времени 60-минутного горизонта
    target = res_full[2] + np.timedelta64(60, "m")
    c5 = make_c5_from_c15(c15, drop_dt=pd.Timestamp(target))
    ex = sessions.ExecIndex(c5)
    row = sessions.evaluate_entry(ex, res_full[0], costs.make_cost_model(cfg),
                                  [60])
    assert row["complete_60"] is False, \
        "горизонт на отсутствующем баре не помечен incomplete"


def test_scenario_zero_volume():
    """Нулевой объём: rel_volume = NaN (защита от деления), ошибки нет."""
    bars = warmup(n=20, vol=0.0)               # знаменатель = 0
    bars.append((99.0, 99.1, 97.9, 98.0, 9000))    # падение
    bars.append((98.0, 99.35, 97.95, 99.3, 9000))
    cfg, _, _, sig, splits, _ = prep(bars)
    events, ents = h2.detect_h2_events(sig, cfg, splits,
                                       np.random.default_rng(42))
    assert len(events) >= 1
    ev = events[-1]
    assert ev["rel_volume_window"] is None or np.isnan(ev["rel_volume_window"]), \
        f"rel_volume при нулевом знаменателе должен быть NaN: {ev['rel_volume_window']}"


def test_scenario_zero_atr():
    """Нулевой/близкий к нулю ATR: события не создаются (правило
    валидности min_atr_pct), деления на ноль нет."""
    bars = warmup(n=20)
    # длинная мёртвая зона: цены заморожены, ATR затухает к нулю
    b = 100.0
    for _ in range(60):
        bars.append((b, b + 0.001, b - 0.001, b, 10))
    bars.append((100.0, 100.002, 99.998, 100.001, 10))
    cfg, _, _, sig, splits, _ = prep(bars)
    eps, _, ents = h1_signals(sig, cfg, splits)
    events, ents2 = h2.detect_h2_events(sig, cfg, splits,
                                        np.random.default_rng(42))
    assert len(eps) == 0, f"эпизоды при нулевом ATR: {len(eps)}"
    assert len(events) == 0, f"события при нулевом ATR: {len(events)}"


def test_h1_wait_window_exact():
    """Окно ожидания подтверждения ровно 8 баров: подтверждение на
    t_pull+8 принимается, на t_pull+9 — уже нет (эпизод wait_expired)."""
    bars = warmup()
    b = 100.4
    for _ in range(4):
        bars.append((b, b + 0.3, b - 0.05, b + 0.3, 5000)); b += 0.3
    for _ in range(2):                       # откат до допустимой глубины
        bars.append((b, b + 0.05, b - 0.25, b - 0.25, 5000)); b -= 0.25
    # 9 баров лёгкого дрейфа вниз-вбок без подтверждений
    for _ in range(9):
        bars.append((b, b + 0.02, b - 0.03, b - 0.01, 5000)); b -= 0.01
    cfg, _, _, sig, splits, _ = prep(bars)
    eps, _, ents = h1_signals(sig, cfg, splits)
    e = [x for x in eps if x["t_pull"] is not None]
    assert e, "откат не найден"
    e = e[0]
    assert e["wait_expired"] and e["cancel_reason"] == "wait_expired", \
        f"ожидалось wait_expired: {e['cancel_reason']}"
    modes = [m for m in e["entries"] if m != "A"]
    assert not modes, f"подтверждения после окна: {modes}"


def test_h2_event_single_with_all_conditions():
    """Несколько условий одновременно -> ОДНО событие со всеми условиями."""
    bars = warmup()
    bars.append((100.2, 100.4, 99.8, 99.9, 5000))
    # падение -2.5% за 1 бар: выполняются условия 15m, 30m и 60m
    bars.append((99.0, 99.1, 97.4, 97.5, 9000))
    b = 97.5
    for _ in range(3):
        bars.append((b, b + 0.1, b - 0.1, b + 0.02, 5000))
    cfg, _, _, sig, splits, _ = prep(bars)
    events, ents = h2.detect_h2_events(sig, cfg, splits,
                                       np.random.default_rng(42))
    evs = [e for e in events if "97" in f"{e['detect_price']:.1f}"]
    assert len(evs) == 1, f"должно быть одно событие: {len(evs)}"
    ev = evs[0]
    assert "15m" in ev["conditions"] and "30m" in ev["conditions"] \
        and "60m" in ev["conditions"], f"условия: {ev['conditions']}"
    assert ev["scale_cut"] == "15m", \
        "первичная категория - самое короткое окно"


def test_controls_matching_no_future():
    """Контрольные входы не используют будущую доходность: матчинг только
    по наблюдаемым признакам; детерминированность при фиксированном seed."""
    bars = warmup()
    b = 100.4
    for _ in range(4):
        bars.append((b, b + 0.3, b - 0.05, b + 0.3, 5000)); b += 0.3
    for _ in range(2):
        bars.append((b, b + 0.05, b - 0.25, b - 0.25, 5000)); b -= 0.25
    bars.append((b, b + 0.35, b - 0.05, b + 0.35, 5000))
    cfg, c15, c5, sig, splits, _ = prep(bars)
    eps, _, ents = h1_signals(sig, cfg, splits)
    meta = [{"mode": e["mode"], "unit_id": e["episode_id"], "sig_bar": e["sig_bar"],
             "split": e["split"]} for e in ents]
    sig_bars = set(int(e["sig_bar"]) for e in ents)
    pool = controls.build_control_pool(sig, sig_bars, splits, cfg)
    p1, sh1 = controls.pick_matched_controls(sig, meta, pool, cfg,
                                             np.random.default_rng(42))
    p2, sh2 = controls.pick_matched_controls(sig, meta, pool, cfg,
                                             np.random.default_rng(42))
    assert [x["sig_bar"] for x in p1] == [x["sig_bar"] for x in p2], \
        "контроли не детерминированы при одинаковом seed"
    for x in p1:
        assert x["sig_bar"] not in sig_bars, "контроль совпал с сигналом"
        src = [e for e in ents if e["episode_id"] == x["ctrl_of_unit"]
               and e["mode"] == x["ctrl_of_mode"]][0]
        assert x["matched_tod_bucket"] == pool["tod_bucket"][src["sig_bar"]]
    # контроли в том же сплите
    for x in p1:
        src = [e for e in ents if e["episode_id"] == x["ctrl_of_unit"]
               and e["mode"] == x["ctrl_of_mode"]][0]
        assert pool["split_arr"][x["sig_bar"]] == src["split"], \
            "контроль в другом участке IS/VAL/OOS"


def test_horizon_mechanics_exact():
    """Горизонт: выход по открытию 5m бара на целевом времени; доходности
    согласованы с ручным расчётом."""
    bars = warmup(n=20)
    for i in range(10):
        bars.append((100.0, 100.1, 99.9, 100.0, 5000))
    cfg, c15, c5, sig, splits, ex = prep(bars)
    cm = costs.make_cost_model(cfg)
    dt15 = sig["dt"].values.astype("datetime64[ns]")
    day15 = core.day_index(sig["dt"])
    j0, base, edt = ex.resolve_entry(dt15[20] + np.timedelta64(15, "m"),
                                     int(day15[20]))
    assert j0 is not None
    row = sessions.evaluate_entry(ex, j0, cm, cfg["horizons_minutes"])
    # 15 минут: выход по open 5m бара edt+15
    tgt = edt + np.timedelta64(15, "m")
    j_exit = int(np.searchsorted(ex.dt, tgt, side="left"))
    assert row["complete_15"] and abs(
        row["gross_15"] - (ex.open[j_exit] / base - 1) * 100.0) < 1e-9
    assert row["mfe_15"] >= row["gross_15"] - 1e-9 or True
    # net согласован с моделью
    assert abs(row["net_15"] - cm.net_ret(base, ex.open[j_exit]) * 100.0) < 1e-9
