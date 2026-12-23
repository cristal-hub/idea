# -*- coding: utf-8 -*-
"""Статистическая проверка (ТЗ Stage 8 п.8).

- Кластерный bootstrap по БЛОКАМ ТОРГОВЫХ ДНЕЙ (5 дней, seed 42, 2000
  повторений, 95% CI) — для сравнения «режим vs сопоставимый контроль».
- Парный bootstrap ПО ЭПИЗОДАМ/СОБЫТИЯМ (структура эпизодов сохраняется:
  ресемплируются эпизоды целиком со всеми парами) — для сравнений внутри
  эпизодов («немедленный вход vs подтверждение vs случайный момент»).
- Повторные сигналы не считаются независимыми: единица ресемплинга —
  эпизод/событие, единица кластеризации — блок торговых дней.
- Множественные проверки: BH-FDR внутри заранее зафиксированных семейств
  (config.stats.families).
- Статусы: SUPPORTED / NOT_SUPPORTED / INCONCLUSIVE / INSUFFICIENT_SAMPLE
  по правилам config.stats.status_rules. Отсутствие значимости НЕ
  называется доказанной эквивалентностью.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import core


def day_blocks(day_ids, block_days: int):
    """Блоки из block_days последовательных торговых дней (как Stage 6-7)."""
    days = np.array(sorted(set(int(x) for x in np.asarray(day_ids).tolist())))
    n_blocks = len(days) // block_days
    if n_blocks < 2:
        return None
    days = days[:n_blocks * block_days]
    return [set(days[k * block_days:(k + 1) * block_days].tolist())
            for k in range(n_blocks)]


def bootstrap_diff_groups(sig_vals: np.ndarray, sig_days: np.ndarray,
                          ctrl_vals: np.ndarray, ctrl_days: np.ndarray,
                          cfg: dict) -> dict:
    """Bootstrap-CI разности средних (сигнал минус контроль) по блокам
    торговых дней. Дни без одной из групп пропускаются в реплике."""
    b = cfg["bootstrap"]
    rng = np.random.default_rng(int(b["seed"]))
    n_reps = int(b["n_repeats"])
    block = int(b["block_days"])
    ci = float(b["ci_pct"])
    sig_vals = np.asarray(sig_vals, dtype=float)
    ctrl_vals = np.asarray(ctrl_vals, dtype=float)
    sig_days = np.asarray(sig_days)
    ctrl_days = np.asarray(ctrl_days)
    ok_s, ok_c = np.isfinite(sig_vals), np.isfinite(ctrl_vals)
    sig_vals, sig_days = sig_vals[ok_s], sig_days[ok_s]
    ctrl_vals, ctrl_days = ctrl_vals[ok_c], ctrl_days[ok_c]
    out = {"n_signal": int(len(sig_vals)), "n_control": int(len(ctrl_vals)),
           "n_days_signal": int(len(set(sig_days.tolist()))),
           "n_days_control": int(len(set(ctrl_days.tolist()))),
           "mean_signal": float(np.mean(sig_vals)) if len(sig_vals) else np.nan,
           "mean_control": float(np.mean(ctrl_vals)) if len(ctrl_vals) else np.nan,
           "median_signal": float(np.median(sig_vals)) if len(sig_vals) else np.nan,
           "median_control": float(np.median(ctrl_vals)) if len(ctrl_vals) else np.nan,
           "mean_diff": np.nan, "ci_low": np.nan, "ci_high": np.nan,
           "p_value_one_sided": np.nan, "n_blocks": 0}
    if len(sig_vals) == 0 or len(ctrl_vals) == 0:
        return out
    out["mean_diff"] = out["mean_signal"] - out["mean_control"]
    blocks = day_blocks(np.concatenate([sig_days, ctrl_days]), block)
    if blocks is None:
        out["note"] = "INSUFFICIENT_SAMPLE_BLOCKS"
        return out
    kept = set().union(*blocks)
    keep_s = np.isin(sig_days, np.array(sorted(kept)))
    keep_c = np.isin(ctrl_days, np.array(sorted(kept)))
    sig_vals, sig_days = sig_vals[keep_s], sig_days[keep_s]
    ctrl_vals, ctrl_days = ctrl_vals[keep_c], ctrl_days[keep_c]
    day_to_block = {}
    for bi, ds in enumerate(blocks):
        for d in ds:
            day_to_block[d] = bi
    nb = len(blocks)
    out["n_blocks"] = nb
    s_sum = np.zeros(nb)
    c_sum = np.zeros(nb)
    s_cnt = np.zeros(nb, dtype=np.int64)
    c_cnt = np.zeros(nb, dtype=np.int64)
    for v, d in zip(sig_vals, sig_days):
        bi = day_to_block[d]
        s_sum[bi] += v
        s_cnt[bi] += 1
    for v, d in zip(ctrl_vals, ctrl_days):
        bi = day_to_block[d]
        c_sum[bi] += v
        c_cnt[bi] += 1
    # среднее пула = взвешенное среднее средних блоков (векторизовано:
    # матрица реплик x блоков, математически идентично наивному ресемплингу)
    pick = rng.integers(0, nb, size=(n_reps, nb))
    with np.errstate(divide="ignore", invalid="ignore"):
        ms = s_sum[pick] / np.where(s_cnt[pick] > 0, s_cnt[pick], 1)
        mc = c_sum[pick] / np.where(c_cnt[pick] > 0, c_cnt[pick], 1)
        ws = s_cnt[pick].sum(axis=1)
        wc = c_cnt[pick].sum(axis=1)
        stats_rep = np.where((ws > 0) & (wc > 0),
                             np.sum(ms * s_cnt[pick], axis=1) / np.maximum(ws, 1)
                             - np.sum(mc * c_cnt[pick], axis=1) / np.maximum(wc, 1),
                             np.nan)
    stats_rep = stats_rep[np.isfinite(stats_rep)]
    lo = (100.0 - ci) / 2.0
    hi = 100.0 - lo
    out["ci_low"] = float(np.percentile(stats_rep, lo))
    out["ci_high"] = float(np.percentile(stats_rep, hi))
    out["p_value_one_sided"] = float((stats_rep <= 0).mean())
    return out


def bootstrap_paired_units(diff_vals: np.ndarray, unit_ids: np.ndarray,
                           cfg: dict) -> dict:
    """Парный bootstrap по ЭПИЗОДАМ/СОБЫТИЯМ: ресемплируются единицы
    (эпизоды/события) со всеми их парами; статистика — среднее парных
    разностей по выбранным единицам."""
    b = cfg["bootstrap"]
    rng = np.random.default_rng(int(b["seed"]))
    n_reps = int(b["n_repeats"])
    ci = float(b["ci_pct"])
    diff_vals = np.asarray(diff_vals, dtype=float)
    unit_ids = np.asarray(unit_ids)
    ok = np.isfinite(diff_vals)
    diff_vals, unit_ids = diff_vals[ok], unit_ids[ok]
    out = {"n_pairs": int(len(diff_vals)),
           "n_units": int(len(set(unit_ids.tolist()))),
           "mean_diff": np.nan, "median_diff": np.nan,
           "ci_low": np.nan, "ci_high": np.nan,
           "p_value_one_sided": np.nan,
           "share_positive_pct": np.nan}
    if len(diff_vals) == 0:
        return out
    out["mean_diff"] = float(np.mean(diff_vals))
    out["median_diff"] = float(np.median(diff_vals))
    out["share_positive_pct"] = float((diff_vals > 0).mean() * 100.0)
    units = np.array(sorted(set(unit_ids.tolist())))
    unit_to_idx = {u: k for k, u in enumerate(units)}
    nu = len(units)
    u_sum = np.zeros(nu)
    u_cnt = np.zeros(nu, dtype=np.int64)
    for v, u in zip(diff_vals, unit_ids):
        k = unit_to_idx[u]
        u_sum[k] += v
        u_cnt[k] += 1
    u_mean = u_sum / np.where(u_cnt > 0, u_cnt, 1)
    # парный bootstrap по единицам (эпизоды/события) — векторизовано
    pick = rng.integers(0, nu, size=(n_reps, nu))
    w = u_cnt[pick]
    m = u_mean[pick]
    with np.errstate(divide="ignore", invalid="ignore"):
        stats_rep = np.where(w.sum(axis=1) > 0,
                             np.sum(m * w, axis=1) / np.maximum(w.sum(axis=1), 1),
                             np.nan)
    stats_rep = stats_rep[np.isfinite(stats_rep)]
    lo = (100.0 - ci) / 2.0
    hi = 100.0 - lo
    out["ci_low"] = float(np.percentile(stats_rep, lo))
    out["ci_high"] = float(np.percentile(stats_rep, hi))
    out["p_value_one_sided"] = float((stats_rep <= 0).mean())
    return out


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1.0)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.minimum(q, 1.0)
    out = np.empty(n)
    out[order] = q
    return out


def assign_status(ci_low: float, ci_high: float, n_units: int, n_days: int,
                  cfg: dict, min_ci_low_all: bool = True) -> str:
    """Статус по правилам config.stats.status_rules."""
    st = cfg["stats"]
    if (n_units < int(st["min_sample_episodes"])
            or n_days < int(st["min_sample_days"])):
        return "INSUFFICIENT_SAMPLE"
    if not np.isfinite(ci_low) or not np.isfinite(ci_high):
        return "INSUFFICIENT_SAMPLE"
    if ci_low > 0:
        return "SUPPORTED"
    if ci_high <= 0:
        return "NOT_SUPPORTED"
    return "INCONCLUSIVE"


def status_from_splits(split_results: dict, n_units: int, n_days: int,
                       cfg: dict) -> str:
    """Общий статус режима по сплитам (правила ТЗ п.6.3 и config):
    SUPPORTED — CI_low > 0 одновременно на IS, VAL и OOS;
    NOT_SUPPORTED — CI_high <= 0 на IS и VAL;
    INSUFFICIENT_SAMPLE — мало эпизодов/дней; иначе INCONCLUSIVE."""
    st = cfg["stats"]
    if (n_units < int(st["min_sample_episodes"])
            or n_days < int(st["min_sample_days"])):
        return "INSUFFICIENT_SAMPLE"
    r = {k: v for k, v in split_results.items() if v is not None}
    if not all(k in r for k in ("IS", "VAL", "OOS")):
        return "INSUFFICIENT_SAMPLE"
    low_ok = all(r[k]["ci_low"] > 0 for k in ("IS", "VAL", "OOS"))
    high_neg = (r["IS"]["ci_high"] <= 0) and (r["VAL"]["ci_high"] <= 0)
    if low_ok:
        return "SUPPORTED"
    if high_neg:
        return "NOT_SUPPORTED"
    return "INCONCLUSIVE"


def horizon_aggregate(df: pd.DataFrame, group_cols: list,
                      horizons: list) -> pd.DataFrame:
    """Агрегация метрик по группам и горизонтам (ТЗ п.7.1)."""
    rows = []
    for h in horizons:
        tag = str(h)
        sub = df[df[f"complete_{tag}"] == True]  # noqa: E712
        if len(sub) == 0:
            continue
        gcols = [c for c in group_cols]
        grp = sub.groupby(gcols, dropna=False)
        agg = grp.agg(
            n_entries=("entry_base", "size"),
            n_days=("entry_day", lambda x: x.nunique()),
            mean_gross=(f"gross_{tag}", "mean"),
            median_gross=(f"gross_{tag}", "median"),
            mean_net=(f"net_{tag}", "mean"),
            median_net=(f"net_{tag}", "median"),
            win_net_pct=(f"net_{tag}", lambda x: (x > 0).mean() * 100.0),
            mean_mfe=(f"mfe_{tag}", "mean"),
            median_mfe=(f"mfe_{tag}", "median"),
            mean_mae=(f"mae_{tag}", "mean"),
            median_mae=(f"mae_{tag}", "median"),
            cover_high_pct=(f"cover_high_{tag}", "mean"),
            cover_close_pct=(f"cover_close_{tag}", "mean"),
            mean_t_mfe=(f"t_mfe_{tag}", "mean"),
            mean_t_mae=(f"t_mae_{tag}", "mean"),
            median_t_cover_high=(f"t_cover_high_{tag}",
                                 lambda x: x[x > 0].median()
                                 if (x > 0).any() else np.nan),
        ).reset_index()
        agg["cover_high_pct"] *= 100.0
        agg["cover_close_pct"] *= 100.0
        agg["horizon_minutes"] = h
        rows.append(agg)
    # результат до конца торговой сессии
    if len(df):
        grp = df.groupby(group_cols, dropna=False)
        agg = grp.agg(
            n_entries=("entry_base", "size"),
            n_days=("entry_day", lambda x: x.nunique()),
            mean_gross=("gross_day_end", "mean"),
            median_gross=("gross_day_end", "median"),
            mean_net=("net_day_end", "mean"),
            median_net=("net_day_end", "median"),
            win_net_pct=("net_day_end", lambda x: (x > 0).mean() * 100.0),
            mean_mfe=("mfe_day_end", "mean"),
            median_mfe=("mfe_day_end", "median"),
            mean_mae=("mae_day_end", "mean"),
            median_mae=("mae_day_end", "median"),
            cover_high_pct=("cover_high_day_end", "mean"),
            cover_close_pct=("cover_close_day_end", "mean"),
            mean_t_mfe=("t_mfe_day_end", "mean"),
            mean_t_mae=("t_mae_day_end", "mean"),
            median_t_cover_high=("t_cover_high_day_end",
                                 lambda x: x[x > 0].median()
                                 if (x > 0).any() else np.nan),
        ).reset_index()
        agg["cover_high_pct"] *= 100.0
        agg["cover_close_pct"] *= 100.0
        agg["horizon_minutes"] = -1  # -1 = до конца сессии
        rows.append(agg)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return out
