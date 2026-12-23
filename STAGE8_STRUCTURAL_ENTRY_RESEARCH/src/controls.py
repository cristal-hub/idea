# -*- coding: utf-8 -*-
"""Контрольные группы (ТЗ Stage 8 п.6).

6.1 Сопоставимый случайный контроль для КАЖДОГО исследуемого входа:
- тот же инструмент;
- тот же участок IS/VAL/OOS (матчинг по сплиту, НЕ по тому же дню);
- та же корзина времени суток (30 минут, время закрытия сигнального бара);
- та же корзина ATR% (терцили по валидным барам пула; границы терцилей
  фиксируются до любых сравнений доходностей);
- та же корзина доступности последующих свечей (число 15m баров до конца
  дня: <4, 4-7, 8-15, >=16);
- контроли не совпадают с сигнальными барами никакой гипотезы (радиус 0,
  ТЗ п.6.1: контроль = сопоставимый случайный момент рынка);
- вход контрольного бара разрешается той же механикой (первое 5m открытие
  после закрытия сигнального бара в том же дне);
- фиксированный seed; подбор по будущей доходности НЕВОЗМОЖЕН по
  построению (отбор только по признакам, наблюдаемым на момент сигнала).
  Если точных совпадений корзин нет — используется ослабленный матчинг
  (тот же сплит и корзина времени суток), факт ослабления фиксируется в
  control_entries.csv.

6.2 Случайный допустимый момент внутри того же эпизода/события —
реализован в src/h1.py и src/h2.py (окно ожидания подтверждения); попарные
сравнения ведутся внутри одних и тех же эпизодов/событий. Все исходные
события, включая события без подтверждения, остаются в оценке пар
«немедленный вход vs случайный момент».

6.3 Уровни признания преимущества: положительная доходность; положительная
после издержек; преимущество перед сопоставимым контролем (bootstrap CI);
устойчивость на VAL и OOS. Только один признак недостаточен.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import core


def remaining_bars(sig15: pd.DataFrame) -> np.ndarray:
    """Число 15m баров того же дня ПОСЛЕ бара i (доступность последующих
    свечей)."""
    day = core.day_index(sig15["dt"])
    n = len(sig15)
    out = np.empty(n, dtype=np.int64)
    starts = {}
    prev = None
    for i in range(n):
        if day[i] != prev:
            starts[day[i]] = i
            prev = day[i]
    last_idx = {}
    for i in range(n - 1, -1, -1):
        if day[i] not in last_idx:
            last_idx[day[i]] = i
    for i in range(n):
        out[i] = last_idx[day[i]] - i
    return out


def build_control_pool(sig15: pd.DataFrame, signal_bars: set, splits: dict,
                       cfg: dict) -> dict:
    """Пул допустимых контрольных баров + корзины матчинга."""
    atr = sig15["atr14"].values.astype(float)
    close = sig15["close"].values.astype(float)
    dt = sig15["dt"].values.astype("datetime64[ns]")
    day = core.day_index(sig15["dt"])
    tod = core.tod_minutes(dt)
    rem = remaining_bars(sig15)
    min_atr_pct = float(cfg["validity"]["min_atr_pct"])
    with np.errstate(divide="ignore", invalid="ignore"):
        atr_pct = atr / close * 100.0
    valid = np.isfinite(atr_pct) & (atr_pct >= min_atr_pct)
    cand = np.array([i for i in range(len(sig15))
                     if valid[i] and (i not in signal_bars)], dtype=np.int64)
    buckets = list(cfg["control"]["remaining_bars_buckets"])
    rem_bucket = np.digitize(rem, buckets, right=False)
    tod_bucket = tod // int(cfg["control"]["tod_bucket_minutes"])
    # терцили ATR% по пулу (фиксируются до сравнения доходностей)
    q1 = float(np.percentile(atr_pct[cand], 100 / 3.0))
    q2 = float(np.percentile(atr_pct[cand], 200 / 3.0))
    atr_bucket = np.digitize(atr_pct, [q1, q2], right=False)
    split_arr = np.array([core.split_of(d, splits) for d in day], dtype=object)
    return {
        "cand": cand, "tod_bucket": tod_bucket, "atr_bucket": atr_bucket,
        "rem_bucket": rem_bucket, "day": day, "atr_pct": atr_pct,
        "atr_q": (q1, q2), "rem": rem, "split_arr": split_arr,
    }


def pick_matched_controls(sig15: pd.DataFrame, meta_rows: list,
                          pool: dict, cfg: dict, rng: np.random.Generator):
    """K сопоставленных контролей на каждый вход.

    meta_rows: list[dict] c ключами mode, unit_id, sig_bar, split.
    Возвращает (список метаданных контролей, список недоборов).
    """
    k_per = int(cfg["control"]["per_entry"])
    atr = sig15["atr14"].values.astype(float)
    close = sig15["close"].values.astype(float)
    dt = sig15["dt"].values.astype("datetime64[ns]")
    tod = core.tod_minutes(dt)
    with np.errstate(divide="ignore", invalid="ignore"):
        atr_pct = atr / close * 100.0
    cand = pool["cand"]
    cand_split = pool["split_arr"][cand]
    cand_tod = pool["tod_bucket"][cand]
    cand_atr = pool["atr_bucket"][cand]
    cand_rem = pool["rem_bucket"][cand]
    out = []
    shortfall = []
    for meta in meta_rows:
        sb = int(meta["sig_bar"])
        sp = pool["split_arr"][sb]
        tb = pool["tod_bucket"][sb]
        ab = pool["atr_bucket"][sb]
        rb = pool["rem_bucket"][sb]
        used_fallback = False
        m = (cand_split == sp) & (cand_tod == tb) & (cand_atr == ab) \
            & (cand_rem == rb)
        cands = cand[m]
        if len(cands) == 0:
            # ослабление: тот же сплит и корзина времени суток (фиксируется)
            m2 = (cand_split == sp) & (cand_tod == tb)
            cands = cand[m2]
            used_fallback = bool(len(cands) > 0)
            if len(cands) == 0:
                shortfall.append({"mode": meta["mode"],
                                  "unit_id": meta["unit_id"],
                                  "sig_bar": sb, "reason": "no_candidates"})
                continue
        kk = min(k_per, len(cands))
        picks = rng.choice(cands, size=kk, replace=False)
        for seq, p in enumerate(sorted(int(x) for x in picks), 1):
            out.append({
                "mode": meta["mode"] + "-CTRL", "mode_letter": "CTRL",
                "ctrl_of_mode": meta["mode"], "ctrl_of_unit": meta["unit_id"],
                "ctrl_seq": seq, "sig_bar": int(p),
                "sig_dt": pd.Timestamp(dt[p]),
                "sig_close_time": pd.Timestamp(dt[p]) + pd.Timedelta(minutes=15),
                "sig_day_int": int(pool["day"][p]),
                "sig_close": float(close[p]),
                "tod": int(tod[p]),
                "matched_tod_bucket": int(tb),
                "matched_atr_bucket": int(ab),
                "matched_rem_bucket": int(rb),
                "weakened_match": used_fallback,
            })
    return out, shortfall
