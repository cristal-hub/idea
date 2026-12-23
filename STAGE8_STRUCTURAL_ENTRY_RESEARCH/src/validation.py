# -*- coding: utf-8 -*-
"""Проверка 2 ТЗ Stage 8 — качество данных и аномалии Stage 7.

Проверяется ДО основного исследования; результаты в
DATA_AND_STAGE7_VALIDATION.md. Решение о остановке зависимой части
исследования принимается по правилу ТЗ п.2.4: останавливаем ТОЛЬКО при
критической ошибке, влияющей на причинность или достоверность входных
данных (ошибки маскировкой выбросов не «лечатся»).

Проверки:
2.1 Временная шкала: пояс, торговый календарь/сессии, неторговые дни,
    переходы между сессиями, пропущенные свечи, дубликаты, 5m->15m.
2.2 ATR: формула TR, формула/период ATR, единицы, нулевой ATR, ночные
    гэпы, каузальность; ручное воспроизведение 10 самых аномальных
    movement_atr из Stage 7.
2.3 Относительный объём: знаменатель, окно, нулевые объёмы, малоликвидные
    свечи, время суток, использование только прошлых баров; ручное
    воспроизведение 10 максимальных значений Stage 7.
2.4 Влияние на выводы Stage 7 и правила Stage 8.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import core


def read_stage7_results(cfg: dict) -> dict:
    base = os.path.join(core.repo_root(), cfg["stage7_dir"], "results")
    out = {}
    p = os.path.join(base, "impulse_events.csv")
    out["impulse_events"] = pd.read_csv(p) if os.path.isfile(p) else None
    p2 = os.path.join(base, "sharp_selloff_events.csv")
    out["selloff_events"] = pd.read_csv(p2) if os.path.isfile(p2) else None
    return out


def instrument_meta(cfg: dict) -> dict:
    p = os.path.join(core.stage6_paths(cfg)["dir"], "data", "raw",
                     "instrument_meta.json")
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {"exchange": "n/a"}


# ------------------------------------------------------------------ 2.1 время
def temporal_checks(c15: pd.DataFrame, c5: pd.DataFrame, cfg: dict) -> dict:
    res = {}
    for name, df, tf in (("15m", c15, 15), ("5m", c5, 5)):
        d = df["dt"]
        day = core.day_index(df["dt"])
        n = len(df)
        diffs = d.diff()
        same_day = np.concatenate([[False], day[1:] == day[:-1]])
        intra = diffs[1:][same_day[1:]]
        sec = intra.dt.total_seconds()
        breaks = intra[(sec > tf * 60) & (sec % 300 == 0)
                       & (sec <= 9000)]
        anomalous = intra[(sec % 300 != 0) | (sec > 9000)]
        # позиции разрывов (время начала перерыва)
        idx_intra = np.flatnonzero(same_day[1:])
        break_pos = df["dt"].values[1:][idx_intra[(sec > tf * 60)
                                                  & (sec % 300 == 0)
                                                  & (sec <= 9000)]]
        break_hours = pd.Series(break_pos).dt.strftime("%H:%M").value_counts() \
            if len(break_pos) else pd.Series(dtype=int)
        days_arr = pd.Series(pd.to_datetime(df["dt"].dt.normalize().unique()))
        weekdays_missing = [str(x.date()) for x in
                            pd.date_range(days_arr.min(), days_arr.max(),
                                          freq="D")
                            if x.weekday() < 5
                            and x.normalize() not in set(days_arr)]
        weekend_days = sum(1 for x in days_arr if x.weekday() >= 5)
        per_day = d.groupby(day).agg(first="min", last="max", cnt="size")
        res[name] = {
            "rows": n,
            "n_days": int(day.max() - day.min() + 1) if n else 0,
            "n_trading_days": int(len(per_day)),
            "first": str(d.iloc[0]), "last": str(d.iloc[-1]),
            "duplicates": int(d.duplicated().sum()),
            "not_monotonic": int((diffs.dropna() <= pd.Timedelta(0)).sum()),
            "bad_prices": int((df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum()),
            "ohlc_violations": int(((df["high"] < df[["open", "close"]].max(axis=1) - 1e-9)
                                    | (df["low"] > df[["open", "close"]].min(axis=1) + 1e-9)
                                    | (df["high"] < df["low"] - 1e-9)).sum()),
            "zero_volume_bars": int((df["volume"] == 0).sum()),
            "negative_volume_bars": int((df["volume"] < 0).sum()),
            "incomplete_in_file": int((df["is_complete"] == 0).sum()),
            "intraday_session_breaks": int(len(breaks)),
            "break_length_hist": {str(pd.Timedelta(seconds=k)): int(v)
                                  for k, v in
                                  breaks.dt.total_seconds().value_counts().items()},
            "break_start_top5": {str(k): int(v) for k, v in
                                 break_hours.head(5).items()},
            "intraday_anomalous_gaps": int(len(anomalous)),
            "anomalous_gap_examples": [str(x) for x in anomalous.index[:10]],
            "missing_weekdays_holidays": weekdays_missing,
            "weekend_sessions_days": int(weekend_days),
            "weekend_session_dates_first5": [str(x.date()) for x in days_arr
                                             if x.weekday() >= 5][:5],
            "min_candles_per_day": int(per_day["cnt"].min()),
            "median_candles_per_day": float(per_day["cnt"].median()),
            "first_open_mode": per_day["first"].dt.strftime("%H:%M").mode().iloc[0],
            "last_open_mode": per_day["last"].dt.strftime("%H:%M").mode().iloc[0],
        }
    # сверка 5m -> 15m
    d5 = c5.copy()
    d5["win"] = d5["dt"].dt.floor("15min")
    d5["off"] = (d5["dt"] - d5["win"]).dt.total_seconds() / 60.0
    d5 = d5[d5["off"].isin([0.0, 5.0, 10.0])]
    g = d5.groupby("win").agg(open=("open", "first"), high=("high", "max"),
                              low=("low", "min"), close=("close", "last"),
                              volume=("volume", "sum"), n=("dt", "size"),
                              first_dt=("dt", "min"), last_dt=("dt", "max"))
    ok = (g["n"] == 3) & (g["first_dt"] == g.index) & \
         (g["last_dt"] == g.index + pd.Timedelta(minutes=10))
    agg = g[ok].reset_index().rename(columns={"win": "dt"})
    merged = c15[["dt", "open", "high", "low", "close", "volume"]].merge(
        agg, on="dt", suffixes=("_nat", "_agg"), how="inner")
    bad_rows = []
    price_bad = 0
    for f in ("open", "high", "low", "close"):
        dd = (merged[f + "_nat"] - merged[f + "_agg"]).abs()
        bad = dd > core.TICK / 2 + 1e-9
        price_bad += int(bad.sum())
        for _, r in merged[bad].head(4).iterrows():
            bad_rows.append({"dt": r["dt"], "field": f,
                             "native_15m": r[f + "_nat"],
                             "aggregated_5m": r[f + "_agg"]})
    vol_bad_mask = merged["volume_nat"] != merged["volume_agg"]
    vol_bad = int(vol_bad_mask.sum())
    for _, r in merged[vol_bad_mask].head(4).iterrows():
        bad_rows.append({"dt": r["dt"], "field": "volume",
                         "native_15m": r["volume_nat"],
                         "aggregated_5m": r["volume_agg"]})
    res["cross_5m_15m"] = {
        "n_compared": int(len(merged)),
        "n_price_mismatch": price_bad,
        "n_volume_mismatch": vol_bad,
        "mismatch_rate_pct": (price_bad + vol_bad) / max(len(merged), 1) * 100.0,
        "examples": bad_rows[:10],
    }
    return res


# --------------------------------------------------------------- 2.2 ATR/2.3 vol
def reproduce_stage7_anomalies(c15: pd.DataFrame, cfg: dict, s7: dict) -> dict:
    """Ручное воспроизведение 10 самых аномальных movement_atr и 10
    максимальных relative_volume из Stage 7 impulse_events.csv."""
    imp = s7["impulse_events"]
    if imp is None:
        return {"available": False}
    sig = core.compute_indicators(c15, cfg)
    dt = sig["dt"].values.astype("datetime64[ns]")
    close = sig["close"].values.astype(float)
    high = sig["high"].values.astype(float)
    low = sig["low"].values.astype(float)
    vol = sig["volume"].values.astype(float)
    day = core.day_index(sig["dt"])
    atr = sig["atr14"].values.astype(float)
    bar_of_dt = {pd.Timestamp(t): i for i, t in enumerate(pd.Series(dt))}

    def bar_of(ts):
        ts = pd.Timestamp(ts)
        if ts in bar_of_dt:
            return bar_of_dt[ts]
        # точное совпадение по времени открытия
        j = int(np.searchsorted(dt, np.datetime64(ts, "ns"), side="left"))
        return j if j < len(dt) and dt[j] == np.datetime64(ts, "ns") else None

    rows_atr = []
    top_atr = imp.reindex(imp["movement_atr"].abs().sort_values(
        ascending=False).index).head(10)
    for _, r in top_atr.iterrows():
        b = bar_of(r["end_time"])
        manual_atr = float(atr[b]) if b is not None else np.nan
        # Stage 7: movement_atr = (end_price - start_price) / ATR14[end_bar]
        manual_move = float(r["end_price"] - r["start_price"]) \
            if b is not None else np.nan
        manual_div = (manual_move / manual_atr
                      if np.isfinite(manual_atr) and manual_atr != 0 else np.nan)
        rows_atr.append({
            "impulse_id": r["impulse_id"], "method": r["method"],
            "start_time": r["start_time"], "end_time": r["end_time"],
            "end_weekday": pd.Timestamp(r["end_time"]).day_name(),
            "movement_pct": r["movement_pct"],
            "stage7_movement_atr": r["movement_atr"],
            "manual_recomputed_atr_rub": manual_atr,
            "manual_recomputed_atr_pct": (manual_atr / close[b] * 100.0
                                          if b is not None
                                          and np.isfinite(manual_atr)
                                          else np.nan),
            "movement_rub_manual": manual_move,
            "movement_div_manual_atr": manual_div,
            "atr_check_match": (bool(np.isfinite(manual_div)
                                     and abs(manual_div
                                             - float(r["movement_atr"]))
                                     < 1e-6 * max(1.0, abs(manual_div)))
                                if b is not None else False),
            "mean_volume_impulse": float(vol[int(r["start_bar"]):
                                             int(r["end_bar"]) + 1].mean())
            if b is not None else np.nan,
            "is_weekend_session": bool(b is not None
                                       and pd.Timestamp(r["end_time"]).weekday() >= 5),
        })
    rows_vol = []
    top_vol = imp.sort_values("relative_volume", ascending=False).head(10)
    for _, r in top_vol.iterrows():
        s = int(r["start_bar"])
        seg_mean = float(vol[s:r["end_bar"] + 1].mean())
        prev20 = vol[max(0, s - 20):s]
        denom = float(prev20.mean()) if len(prev20) else np.nan
        same_day_start = s
        while same_day_start > 0 and day[same_day_start - 1] == day[s]:
            same_day_start -= 1
        sd_prev = vol[max(same_day_start, s - 20):s]
        sd_denom = float(sd_prev.mean()) if len(sd_prev) else np.nan
        rows_vol.append({
            "impulse_id": r["impulse_id"], "method": r["method"],
            "start_time": r["start_time"], "end_time": r["end_time"],
            "start_weekday": pd.Timestamp(r["start_time"]).day_name(),
            "impulse_mean_volume": seg_mean,
            "stage7_denominator_prev20_mean": denom,
            "stage7_relative_volume": r["relative_volume"],
            "prev20_in_same_day": bool(s - 20 >= same_day_start),
            "same_day_denominator_mean": sd_denom,
            "same_day_relative_volume": (seg_mean / sd_denom
                                         if np.isfinite(sd_denom)
                                         and sd_denom > 0 else np.nan),
            "recomputed_matches_stage7": (bool(np.isfinite(denom)
                                               and abs(seg_mean / denom
                                                       - r["relative_volume"])
                                               < 1e-6)),
        })
    # ATR% распределение по типу сессии + доля ниже порога валидности
    valid_atr = sig.dropna(subset=["atr14"]).copy()
    valid_atr["atr_pct"] = valid_atr["atr14"] / valid_atr["close"] * 100.0
    valid_atr["is_weekend"] = valid_atr["dt"].dt.weekday >= 5
    min_atr_pct = float(cfg["validity"]["min_atr_pct"])
    atr_stats = {
        "weekday": {"n": int((~valid_atr["is_weekend"]).sum()),
                    "median_atr_pct": float(valid_atr[~valid_atr["is_weekend"]]["atr_pct"].median()),
                    "min_atr_pct": float(valid_atr[~valid_atr["is_weekend"]]["atr_pct"].min()),
                    "share_below_floor_pct": float(
                        (valid_atr[~valid_atr["is_weekend"]]["atr_pct"]
                         < min_atr_pct).mean() * 100.0)},
        "weekend": {"n": int(valid_atr["is_weekend"].sum()),
                    "median_atr_pct": float(valid_atr[valid_atr["is_weekend"]]["atr_pct"].median()),
                    "min_atr_pct": float(valid_atr[valid_atr["is_weekend"]]["atr_pct"].min()),
                    "share_below_floor_pct": float(
                        (valid_atr[valid_atr["is_weekend"]]["atr_pct"]
                         < min_atr_pct).mean() * 100.0)},
        "floor": min_atr_pct,
        "zero_volume_bars": int((sig["volume"] == 0).sum()),
    }
    # объём по времени суток (влияние на знаменатель rel_volume)
    by_hour = sig.groupby(sig["dt"].dt.hour)["volume"].median()
    return {
        "available": True,
        "atr_top10": pd.DataFrame(rows_atr),
        "relvol_top10": pd.DataFrame(rows_vol),
        "atr_stats": atr_stats,
        "volume_median_by_hour": {int(k): float(v) for k, v in by_hour.items()},
    }


def stage7_impact(s7: dict, c15: pd.DataFrame, cfg: dict, splits: dict) -> dict:
    """Влияние аномалий на выводы Stage 7 (количественно)."""
    imp = s7["impulse_events"]
    selloff = s7["selloff_events"]
    min_atr_pct = float(cfg["validity"]["min_atr_pct"])
    out = {}
    sig15 = core.compute_indicators(c15, cfg)
    atr = sig15["atr14"].values.astype(float)
    close = sig15["close"].values.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        atr_pct = atr / close * 100.0
    if imp is not None:
        for m in imp["method"].unique():
            sub = imp[imp["method"] == m]
            eb = sub["end_bar"].values.astype(int)
            eb_ok = eb[(eb >= 0) & (eb < len(atr_pct))]
            pct = atr_pct[eb_ok]
            share_dead = float(np.mean(~np.isfinite(pct) | (pct < min_atr_pct))
                                * 100.0)
            out[f"impulses_{m}"] = {
                "n": int(len(sub)),
                "share_end_bar_atr_below_floor_pct": share_dead,
                "share_end_weekend_pct": float(
                    (pd.to_datetime(sub["end_time"]).dt.weekday >= 5).mean()
                    * 100.0),
            }
    if selloff is not None and len(selloff):
        ev_dt = pd.to_datetime(selloff["event_time"]) \
            if "event_time" in selloff.columns else None
        out["selloff_events"] = {
            "n": int(len(selloff)),
            "share_weekend_pct": float((ev_dt.dt.weekday >= 5).mean() * 100.0)
            if ev_dt is not None else np.nan,
        }
    # доля баров выходных сессий среди сигналов E0-E5 (формулы Stage 6)
    ind = cfg["ind"]
    trend = (sig15["sma9"] > sig15["sma21"]) & (sig15["close"] > sig15["sma100"])
    adx_ok = sig15["adx14"] > ind["adx_min"]
    vol_ok = sig15["volume"] > ind["vol_ratio"] * sig15["vol_ma20"]
    rsi_ok = sig15["rsi14"] < ind["rsi_max"]
    e5 = (trend & adx_ok & vol_ok & rsi_ok).fillna(False).values
    e0 = trend.fillna(False).values
    wd = sig15["dt"].dt.weekday.values
    out["e0_e5_states"] = {
        "E0_bars": int(e0.sum()),
        "E5_bars": int(e5.sum()),
        "E0_weekend_share_pct": float((e0 & (wd >= 5)).sum() / max(e0.sum(), 1) * 100.0),
        "E5_weekend_share_pct": float((e5 & (wd >= 5)).sum() / max(e5.sum(), 1) * 100.0),
    }
    return out


def run_validation(c15: pd.DataFrame, c5: pd.DataFrame, cfg: dict,
                   splits: dict) -> dict:
    """Полный блок проверки п.2. Возвращает результаты для отчёта."""
    s7 = read_stage7_results(cfg)
    res = {
        "temporal": temporal_checks(c15, c5, cfg),
        "instrument_meta": instrument_meta(cfg),
        "reproduction": reproduce_stage7_anomalies(c15, cfg, s7),
        "impact": stage7_impact(s7, c15, cfg, splits),
    }
    # решение о критической ошибке (ТЗ п.2.4)
    rep = res["reproduction"]
    critical = False
    reasons = []
    if rep.get("available"):
        t = res["temporal"]
        if t["15m"]["intraday_anomalous_gaps"] > 0 or \
                t["5m"]["intraday_anomalous_gaps"] > 0:
            critical = True
            reasons.append("аномальные разрывы сетки свечей")
        if res["temporal"]["cross_5m_15m"]["mismatch_rate_pct"] >= 1.0:
            critical = True
            reasons.append("расхождение агрегации 5m->15m >= 1%")
        atr_match_bad = 0
        for _, r in rep["atr_top10"].iterrows():
            if not r["atr_check_match"]:
                atr_match_bad += 1
        if atr_match_bad > 0:
            critical = True
            reasons.append(f"ручной пересчёт ATR не совпал в {atr_match_bad}/10 "
                           "аномальных значений")
        vol_match_bad = sum(1 for _, r in rep["relvol_top10"].iterrows()
                            if not r["recomputed_matches_stage7"])
        if vol_match_bad > 0:
            critical = True
            reasons.append(f"ручной пересчёт rel_volume не совпал в "
                           f"{vol_match_bad}/10 максимальных значений")
    res["critical_error"] = bool(critical)
    res["critical_reasons"] = reasons
    return res
