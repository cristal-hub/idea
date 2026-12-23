# -*- coding: utf-8 -*-
"""Гипотеза H1 — вход при завершении отката внутри восходящего движения
(ТЗ Stage 8 п.4). КОНЕЧНЫЙ АВТОМАТ на ЗАКРЫТЫХ 15m свечах:

    IDLE -> RISE -> PULLBACK -> RESUMPTION -> CLOSED

Все переходы вычисляются последовательно по закрытым свечам; на каждом
переходе сохраняются время, цена, использованные значения, причина и id
эпизода. БУДУЩИЕ свечи не используются: будущий максимум/минимум никогда
не участвует в определении сигнала (ретроспективная разметка Stage 7 в
генерации сигналов Stage 8 не участвует вовсе — только сырые свечи).

Каузальные определения (зафиксированы в config.json до расчёта доходности):
- IDLE: якорь = минимум low за последние min(8, баров в текущем дне)
  закрытые бары (>= 2), все бары в том же торговом дне; якорный бар —
  ПОСЛЕДНИЙ бар, достигший минимума.
- RISE обнаружен на баре t: close[t] - anchor >= thr*ATR14[t] (ATR в момент
  обнаружения, ATR% >= validity.min_atr_pct). Рост за ограниченное число
  свечей обеспечен якорным окном (не старше 8 баров).
- RISE/PULLBACK: run_max = последовательно обновляемый максимум high
  эпизода; pb_ext = минимум low СТРОГО ПОСЛЕ бара максимума (когда бар
  обновляет максимум, отсчёт отката начинается заново: собственный low
  бара-максимума откатом не считается); глубина отката
  frac = (run_max - pb_ext) / (run_max - anchor), пока pb_ext не задан
  frac = 0. Переход в PULLBACK при frac >= 0.20; отмена при frac > 0.65.
- Подтверждения (входные режимы), окно [t_pull, t_pull+8] включительно,
  сценарий жив: H1-A — сам бар t_pull (первый вход после достижения
  допустимой глубины); H1-B — первая закрытая растущая свеча
  (close > open И close > close[prev]); H1-C — первый бар с
  close > high[prev] (закрытие выше максимума предыдущей свечи).
  Если условия нескольких режимов совпали на одной свече — совпадение
  фиксируется (mode_coincidence). Один вход на режим в эпизоде.
- Отмена сценария: close <= anchor (пробой исходного минимума, по
  закрытию), frac > 0.65, истекло 8 свечей ожидания, конец торговой сессии
  (плановое закрытие), конец данных. Отмена останавливает НОВЫЕ сигналы;
  входы, уже сгенерированные до отмены, остаются валидными
  (post_entry_cancel — диагностика).

Порядок обработки одного закрытого бара (важен, проверяется тестами):
1) обновление экстремумов; 2) отмены (пробой якоря, глубина > 65%);
3) переход RISE->PULLBACK и входные режимы; 4) истечение ожидания
(> 8 баров после t_pull); 5) плановое закрытие на последнем баре дня.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import core


def run_h1(sig15: pd.DataFrame, cfg: dict, thr_mult: float, splits: dict,
           rng: np.random.Generator):
    """Прогон автомата H1 для одного порога роста.

    Возвращает (episodes: list[dict], transitions: list[dict],
    entries: list[dict]).
    """
    v = cfg["validity"]
    h1 = cfg["h1"]
    min_atr_pct = float(v["min_atr_pct"])
    W = int(h1["anchor_window_bars"])
    W_MIN = int(h1["anchor_min_bars"])
    PB_MIN = float(h1["pullback_min_frac"])
    PB_CANCEL = float(h1["pullback_cancel_frac"])
    WAIT = int(h1["confirmation_wait_bars"])

    close = sig15["close"].values.astype(float)
    open_ = sig15["open"].values.astype(float)
    high = sig15["high"].values.astype(float)
    low = sig15["low"].values.astype(float)
    vol = sig15["volume"].values.astype(float)
    dt = sig15["dt"].values.astype("datetime64[ns]")
    ct = sig15["bar_close_time"].values.astype("datetime64[ns]")
    atr = sig15["atr14"].values.astype(float)
    day = core.day_index(sig15["dt"])
    tod = core.tod_minutes(dt)
    n = len(sig15)

    episodes: list = []
    transitions: list = []
    entries: list = []

    def close_episode(e: dict, end_bar: int, reason: str, cancelled: bool):
        e["end_bar"] = int(end_bar)
        e["end_time"] = pd.Timestamp(dt[end_bar])
        e["cancelled"] = bool(cancelled)
        e["cancel_reason"] = reason if cancelled else None
        e["end_kind"] = ("cancelled" if cancelled else reason)
        transitions.append({
            "episode_id": e["episode_id"], "thr_atr": thr_mult,
            "from_state": e["state"], "to_state": "CLOSED",
            "bar": int(end_bar), "dt": pd.Timestamp(dt[end_bar]),
            "close": float(close[end_bar]),
            "reason": reason, "cancelled": bool(cancelled),
        })
        e["state"] = "CLOSED"
        # случайный допустимый момент внутри эпизода (окно после t_pull,
        # ТЗ п.6.2): бары t_pull+1 .. min(t_pull+WAIT, конец окна сценария);
        # бар отмены исключается (на нём сценарий уже мёртв), последний бар
        # дня включается (на нём подтверждения ещё проверяются).
        if e["t_pull"] is not None:
            hi = min(e["t_pull"] + WAIT,
                     e["end_bar"] - 1 if cancelled else e["end_bar"])
            lo = e["t_pull"] + 1
            if hi >= lo:
                pick = int(rng.choice(np.arange(lo, hi + 1)))
                e["random_bar"] = pick
                e["random_within_wait"] = True
            else:
                e["random_bar"] = -1
                e["random_within_wait"] = False
        else:
            e["random_bar"] = -1
            e["random_within_wait"] = False

    ep = None
    day_starts = {}
    prev_d = None
    for i in range(n):
        if day[i] != prev_d:
            day_starts[day[i]] = i
            prev_d = day[i]

    for t in range(n):
        d = day[t]

        # ---------------- активный эпизод: обработка закрытого бара t --------
        if ep is not None and ep["state"] != "CLOSED":
            # 1) обновление экстремумов ПОСЛЕДОВАТЕЛЬНО (только этот бар):
            #    новый максимум перезапускает отсчёт отката (pb_ext = inf),
            #    собственный low бара-максимума откатом не считается
            if high[t] > ep["run_max"]:
                ep["run_max"] = float(high[t])
                ep["run_max_bar"] = int(t)
                ep["pb_ext"] = np.inf
                ep["pb_ext_bar"] = int(t)
            elif low[t] < ep["pb_ext"]:
                ep["pb_ext"] = float(low[t])
                ep["pb_ext_bar"] = int(t)
            amp = ep["run_max"] - ep["anchor"]
            frac = ((ep["run_max"] - ep["pb_ext"]) / amp
                    if np.isfinite(ep["pb_ext"]) and amp > 0 else 0.0)
            ep["frac_now"] = frac

            # 2) отмены (порядок: пробой якоря, затем глубина > 65%)
            if close[t] <= ep["anchor"]:
                ep["post_entry_cancel"] = len(ep["entries"]) > 0
                close_episode(ep, t, "broke_anchor", cancelled=True)
            elif frac > PB_CANCEL:
                ep["post_entry_cancel"] = len(ep["entries"]) > 0
                close_episode(ep, t, "pullback_too_deep", cancelled=True)

            # 3) переход RISE->PULLBACK и входные режимы
            if ep["state"] == "RISE" and frac >= PB_MIN and not ep["cancelled"]:
                if frac > PB_CANCEL:
                    ep["post_entry_cancel"] = len(ep["entries"]) > 0
                    close_episode(ep, t, "pullback_too_deep", cancelled=True)
                else:
                    ep["t_pull"] = int(t)
                    ep["pullback_frac_at_start"] = float(frac)
                    ep["depth_atr_at_start"] = (
                        float((ep["run_max"] - ep["pb_ext"]) / atr[t])
                        if np.isfinite(atr[t]) and atr[t] > 0 else np.nan)
                    ep["state"] = "PULLBACK"
                    ep["pullback_volume"] = float(
                        vol[ep["run_max_bar"]:t + 1].sum())
                    ep["pullback_bars"] = int(t - ep["run_max_bar"])
                    ep["pullback_speed_pct_per_bar"] = (
                        float(frac * 100.0 * amp / close[t]
                              / max(ep["pullback_bars"], 1))
                        if ep["pullback_bars"] > 0 else 0.0)
                    transitions.append({
                        "episode_id": ep["episode_id"], "thr_atr": thr_mult,
                        "from_state": "RISE", "to_state": "PULLBACK",
                        "bar": int(t), "dt": pd.Timestamp(dt[t]),
                        "close": float(close[t]),
                        "reason": (f"глубина отката {frac * 100:.1f}% >= "
                                   f"{PB_MIN * 100:.0f}% от роста"),
                        "cancelled": False,
                    })
                    _maybe_fire_modes(ep, t, frac, close, open_, high, dt, ct,
                                      entries, thr_mult, day, splits, tod, WAIT)
            elif ep["state"] in ("PULLBACK", "RESUMPTION") and not ep["cancelled"]:
                if ep["state"] == "PULLBACK" and ep["entries"]:
                    ep["state"] = "RESUMPTION"
                    transitions.append({
                        "episode_id": ep["episode_id"], "thr_atr": thr_mult,
                        "from_state": "PULLBACK", "to_state": "RESUMPTION",
                        "bar": int(t), "dt": pd.Timestamp(dt[t]),
                        "close": float(close[t]),
                        "reason": "первый входной сигнал сгенерирован",
                        "cancelled": False,
                    })
                _maybe_fire_modes(ep, t, frac, close, open_, high, dt, ct,
                                  entries, thr_mult, day, splits, tod, WAIT)

            # 4) истечение максимального ожидания завершения отката
            #    (только если какой-то из режимов ещё не получил вход)
            if (ep["state"] in ("PULLBACK", "RESUMPTION")
                    and not ep["cancelled"]
                    and len(ep["entries"]) < 3
                    and (t - ep["t_pull"]) > WAIT):
                ep["wait_expired"] = True
                ep["post_entry_cancel"] = len(ep["entries"]) > 0
                close_episode(ep, t, "wait_expired", cancelled=True)

            # 5) плановое закрытие на последнем баре торгового дня
            if ep is not None and ep["state"] != "CLOSED":
                if (t + 1 >= n) or (day[t + 1] != d):
                    close_episode(ep, t,
                                  "session_end" if (t + 1 < n) else "data_end",
                                  cancelled=False)

        # ---------------- IDLE: обнаружение восходящего движения ------------
        if ep is None or ep["state"] == "CLOSED":
            bars_in_day = t - day_starts[d]
            Wd = min(W, bars_in_day)
            atr_ok = np.isfinite(atr[t]) and atr[t] > 0 \
                and atr[t] / close[t] * 100.0 >= min_atr_pct
            if Wd >= W_MIN and atr_ok and t - Wd >= 0:
                lo_w = low[t - Wd:t]
                anchor = float(lo_w.min())
                if np.isfinite(anchor) and (close[t] - anchor) >= thr_mult * atr[t]:
                    # якорный бар = ПОСЛЕДНИЙ бар окна, достигший минимума
                    j = t - Wd + int(np.max(np.flatnonzero(lo_w == anchor)))
                    ep_id = f"H1-{thr_mult:.1f}-{len(episodes) + 1:06d}"
                    ep = {
                        "episode_id": ep_id, "thr_atr": thr_mult,
                        "state": "RISE",
                        "det_bar": int(t), "det_time": pd.Timestamp(dt[t]),
                        "anchor": anchor, "anchor_bar": int(j),
                        "rise_amp": float(close[t] - anchor),
                        "rise_bars": int(t - j),
                        "rise_speed_pct_per_bar": float(
                            (close[t] - anchor) / close[t] * 100.0
                            / max(t - j, 1)),
                        "rise_volume": float(vol[j:t + 1].sum()),
                        "pullback_bars": None,
                        "pullback_volume": None,
                        "pullback_speed_pct_per_bar": np.nan,
                        "atr_at_detection": float(atr[t]),
                        "atr_pct_at_detection": float(atr[t] / close[t] * 100.0),
                        "thr_price": float(thr_mult * atr[t]),
                        "run_max": float(high[t]), "run_max_bar": int(t),
                        "pb_ext": np.inf, "pb_ext_bar": int(t),
                        "t_pull": None, "pullback_frac_at_start": np.nan,
                        "depth_atr_at_start": np.nan,
                        "entries": {}, "entry_bars": {},
                        "day_int": int(d),
                        "day": pd.Timestamp(dt[t]).strftime("%Y-%m-%d"),
                        "split": core.split_of(d, splits),
                        "tod_det": int(tod[t]),
                        "cancelled": False, "cancel_reason": None,
                        "post_entry_cancel": False, "wait_expired": False,
                        "frac_now": 0.0,
                        "random_bar": -1, "random_within_wait": False,
                        "end_bar": None, "end_time": None,
                        "end_kind": None,
                    }
                    episodes.append(ep)
                    transitions.append({
                        "episode_id": ep_id, "thr_atr": thr_mult,
                        "from_state": "IDLE", "to_state": "RISE",
                        "bar": int(t), "dt": pd.Timestamp(dt[t]),
                        "close": float(close[t]),
                        "reason": (f"close[t] - anchor = {close[t] - anchor:.3f} "
                                   f">= {thr_mult:.1f} * ATR = "
                                   f"{thr_mult * atr[t]:.3f} "
                                   f"(рост за {t - j} баров от минимума "
                                   f"{anchor:.2f})"),
                        "cancelled": False,
                    })
                    # эпизод, обнаруженный на последнем баре дня, закрывается
                    # немедленно: сессия закончилась, ожидание невозможно
                    if (t + 1 >= n) or (day[t + 1] != d):
                        close_episode(ep, t,
                                      "session_end" if (t + 1 < n) else "data_end",
                                      cancelled=False)
                        ep = None

    # хвост: активный эпизод до конца данных
    if ep is not None and ep["state"] != "CLOSED":
        close_episode(ep, n - 1, "data_end", cancelled=False)
    return episodes, transitions, entries


def _maybe_fire_modes(ep: dict, t: int, frac: float, close, open_, high, dt,
                      ct, entries: list, thr_mult: float, day, splits, tod,
                      WAIT: int):
    """Входные режимы на закрытой свече t (окно [t_pull, t_pull+WAIT])."""
    if ep["t_pull"] is None or ep["cancelled"]:
        return
    if t < ep["t_pull"] or (t - ep["t_pull"]) > WAIT:
        return
    grew = (close[t] > open_[t]) and (close[t] > close[t - 1])
    above_prev_high = close[t] > high[t - 1]
    fires = []
    if "A" not in ep["entries"] and t == ep["t_pull"]:
        fires.append("A")
    if "B" not in ep["entries"] and grew:
        fires.append("B")
    if "C" not in ep["entries"] and above_prev_high:
        fires.append("C")
    if not fires:
        return
    coinc = "_".join(sorted(fires)) if len(fires) > 1 else ""
    for mode in fires:
        ep["entries"][mode] = {"sig_bar": int(t), "depth_frac": float(frac)}
        ep["entry_bars"][mode] = int(t)
        entries.append({
            "episode_id": ep["episode_id"], "thr_atr": thr_mult,
            "mode": f"H1-{mode}", "mode_letter": mode,
            "sig_bar": int(t), "sig_dt": pd.Timestamp(dt[t]),
            "sig_close_time": pd.Timestamp(ct[t]),
            "sig_day_int": int(day[t]),
            "sig_close": float(close[t]),
            "depth_frac_at_entry": float(frac),
            "depth_pct_at_entry": float(frac * 100.0),
            "bars_since_pull_start": int(t - ep["t_pull"]),
            "mode_coincidence": coinc,
            "split": core.split_of(day[t], splits),
            "tod": int(tod[t]),
            "episode_anchor": ep["anchor"],
            "episode_run_max": ep["run_max"],
            "episode_t_pull": ep["t_pull"],
            "episode_det_bar": ep["det_bar"],
        })


def episodes_frame(episodes: list) -> pd.DataFrame:
    rows = []
    for e in episodes:
        rows.append({
            "episode_id": e["episode_id"], "thr_atr": e["thr_atr"],
            "det_bar": e["det_bar"], "det_time": e["det_time"],
            "day": e["day"], "day_int": e["day_int"], "split": e["split"],
            "tod_det": e["tod_det"],
            "anchor": e["anchor"], "anchor_bar": e["anchor_bar"],
            "rise_amp": e["rise_amp"], "rise_bars": e["rise_bars"],
            "rise_speed_pct_per_bar": e["rise_speed_pct_per_bar"],
            "rise_volume": e["rise_volume"],
            "atr_at_detection": e["atr_at_detection"],
            "atr_pct_at_detection": e["atr_pct_at_detection"],
            "thr_price": e["thr_price"],
            "run_max": e["run_max"], "run_max_bar": e["run_max_bar"],
            "pb_ext": e["pb_ext"], "pb_ext_bar": e["pb_ext_bar"],
            "t_pull": e["t_pull"],
            "pullback_frac_at_start": e["pullback_frac_at_start"],
            "depth_atr_at_start": e["depth_atr_at_start"],
            "pullback_bars": e["pullback_bars"],
            "pullback_volume": e["pullback_volume"],
            "volume_ratio_pullback_rise": (
                e["pullback_volume"] / e["rise_volume"]
                if e["pullback_volume"] and e["rise_volume"] > 0 else np.nan),
            "pullback_speed_pct_per_bar": e["pullback_speed_pct_per_bar"],
            "pullback_frac_final": e["frac_now"],
            "depth_pct_final": e["frac_now"] * 100.0,
            "position_vs_max_pct": ((e["pb_ext"] / e["run_max"] - 1.0) * 100.0
                                    if (e["run_max"] > 0
                                        and np.isfinite(e["pb_ext"]))
                                    else np.nan),
            "n_entries": len(e["entries"]),
            "modes_fired": "+".join(sorted(e["entries"].keys())),
            "random_bar": e["random_bar"],
            "random_within_wait": e["random_within_wait"],
            "post_entry_cancel": e["post_entry_cancel"],
            "wait_expired": e["wait_expired"],
            "cancelled": e["cancelled"], "cancel_reason": e["cancel_reason"],
            "end_kind": e["end_kind"],
            "end_bar": e["end_bar"], "end_time": e["end_time"],
        })
    return pd.DataFrame(rows)


def build_h1_random_entries(episodes: list, thr_mult: float) -> list:
    """Метаданные случайных входов внутри эпизодов (ТЗ п.6.2)."""
    rows = []
    for e in episodes:
        if e["random_bar"] is None or e["random_bar"] < 0:
            continue
        rows.append({
            "episode_id": e["episode_id"], "thr_atr": e["thr_atr"],
            "mode": "H1-RANDOM", "mode_letter": "RANDOM",
            "sig_bar": int(e["random_bar"]),
            "episode_t_pull": e["t_pull"],
            "episode_det_bar": e["det_bar"],
        })
    return rows
