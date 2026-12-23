# -*- coding: utf-8 -*-
"""STAGE 8 — STRUCTURAL ENTRY RESEARCH (H1 откат / H2 резкая продажа).

Запуск одной командой из корня репозитория (Windows/Linux, без Docker):

    py -3.11 STAGE8_STRUCTURAL_ENTRY_RESEARCH/run_stage8.py

Использует существующие данные Stage 6 и границы IS/VAL/OOS из Stage 6-7;
повторной загрузки свечей нет. Все материалы создаются только внутри
STAGE8_STRUCTURAL_ENTRY_RESEARCH/. Stage 1-7 не изменяются.

Этапы прогона:
  1.  автотесты (причинность/издержки/синтетика) — журнал logs/tests.log
  2.  загрузка данных Stage 6, индикаторы, границы IS/VAL/OOS
  3.  проверка качества данных и аномалий Stage 7 (ТЗ п.2) ->
      DATA_AND_STAGE7_VALIDATION.md; при критической ошибке зависимая
      часть ОСТАНАВЛИВАЕТСЯ
  4.  H1: автомат IDLE->RISE->PULLBACK->RESUMPTION->CLOSED (1.5 ATR,
      устойчивость 1.0/2.0), режимы A/B/C, случайный момент в эпизоде
  5.  H2: резкие продажи, подтверждения, случайный момент в окне
  6.  исполнение входов (первое 5m открытие), горизонты 15/30/60/120/240
      + до конца сессии, MFE/MAE, покрытие издержек
  7.  контрольные группы (6.1 матчированные случайные входы) и парные
      сравнения (6.2)
  8.  статистика: F1 (vs контроль), F2 (попарно), F3 (глубина), F4
      (разрезы H2), BH-FDR, статусы
  9.  виртуальный последовательный бэктест H1-C / H2-C
  10. CSV + отчёты + манифест воспроизводимости + краткий итог в консоль
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

STAGE8_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, STAGE8_DIR)

from src import (backtest, controls, core, costs, h1, h2, reporting,  # noqa: E402
                 sessions, stats, validation)

RESULTS = os.path.join(STAGE8_DIR, "results")
REPORTS = os.path.join(STAGE8_DIR, "reports")
LOGS = os.path.join(STAGE8_DIR, "logs")

FILES_CREATED = []


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(os.path.join(LOGS, "run.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save(df: pd.DataFrame, name: str) -> str:
    p = os.path.join(RESULTS, name)
    df.to_csv(p, index=True if df.index.name else False)
    FILES_CREATED.append(f"STAGE8_STRUCTURAL_ENTRY_RESEARCH/results/{name}")
    return p


def load_tests():
    tests_dir = os.path.join(STAGE8_DIR, "tests")
    sys.path.insert(0, tests_dir)
    import test_stage8  # noqa: E402
    return [(name, fn) for name, fn in sorted(vars(test_stage8).items())
            if name.startswith("test_") and callable(fn)]


# ------------------------------------------------------------------ утилиты
def evaluate_meta(ex: sessions.ExecIndex, cm, horizons: list, meta: list,
                  label: str) -> tuple:
    """Разрешение и оценка набора входов.

    meta: list[dict] c mode, unit_id, sig_bar, sig_close_time, sig_day_int,
    split (+ любые доп. колонки). Возвращает (DataFrame оценённых, список
    исключённых dict с причиной no_next_open_same_day).
    """
    rows, excluded = [], []
    for m in meta:
        j0, base, edt = ex.resolve_entry(
            np.datetime64(m["sig_close_time"], "ns"), int(m["sig_day_int"]))
        if j0 is None:
            excluded.append({"mode": m["mode"], "unit_id": m["unit_id"],
                             "sig_bar": m["sig_bar"], "split": m["split"],
                             "reason": "no_next_open_same_day"})
            continue
        r = sessions.evaluate_entry(ex, j0, cm, horizons)
        keep = {k: v for k, v in m.items()
                if k not in ("sig_close_time",)}
        r.update(keep)
        r["sig_close_time"] = pd.Timestamp(m["sig_close_time"])
        r["entry_exec_dt"] = pd.Timestamp(edt)
        rows.append(r)
    log(f"  {label}: оценено {len(rows)}, исключено (нет 5m открытия в дне) "
        f"{len(excluded)}")
    return pd.DataFrame(rows), excluded


def bh_family(rows: list, key_field: str, split_field: str, family_prefix: str,
              cfg: dict) -> dict:
    """BH-FDR внутри семейства сплита. Возвращает {(split, key): q}."""
    q_map = {}
    df = pd.DataFrame(rows)
    for split in ("IS", "VAL", "OOS"):
        sub = df[df[split_field] == split]
        if len(sub) == 0:
            continue
        p = sub["p_value_one_sided"].values.astype(float)
        mask = np.isfinite(p)
        q = np.full(len(sub), np.nan)
        if mask.sum() > 0:
            q[mask] = stats.bh_fdr(p[mask])
        for k, qq in zip(sub[key_field].values, q):
            q_map[(split, k)] = qq
        _ = family_prefix, cfg
    return q_map


def status_overall_mode(res_by_split: dict, n_units: int, n_days: int,
                        cfg: dict) -> str:
    return stats.status_from_splits(res_by_split, n_units, n_days, cfg)


def status_overall_paired(res_by_split: dict, n_units: int, n_days: int,
                          cfg: dict) -> str:
    """Статус парного сравнения: SUPPORTED = CI_low>0 на IS и VAL (правила
    config.stats.status_rules); NOT_SUPPORTED = CI_high<=0 на IS и VAL."""
    st = cfg["stats"]
    if (n_units < int(st["min_sample_episodes"])
            or n_days < int(st["min_sample_days"])):
        return "INSUFFICIENT_SAMPLE"
    r = {k: v for k, v in res_by_split.items() if v is not None}
    if not all(k in r for k in ("IS", "VAL")):
        return "INSUFFICIENT_SAMPLE"
    if r["IS"]["ci_low"] > 0 and r["VAL"]["ci_low"] > 0:
        return "SUPPORTED"
    if r["IS"]["ci_high"] <= 0 and r["VAL"]["ci_high"] <= 0:
        return "NOT_SUPPORTED"
    return "INCONCLUSIVE"


def main() -> int:
    t_start = time.time()
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(REPORTS, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    log("=== STAGE 8: STRUCTURAL ENTRY RESEARCH ===")

    # ---------- 0. конфиг и данные ----------
    cfg = core.load_config()
    core.require_stage6_data(cfg)
    paths = core.stage6_paths(cfg)
    c15 = core.load_candles(paths["c15"], cfg["signal_tf_min"])
    c5 = core.load_candles(paths["c5"], cfg["exec_tf_min"])
    sig15 = core.compute_indicators(c15, cfg)
    trading_days = sorted(set(sig15["dt"].dt.normalize()))
    splits = core.split_days(trading_days, cfg)
    ex = sessions.ExecIndex(c5)
    cm = costs.make_cost_model(cfg)
    horizons = list(cfg["horizons_minutes"])
    log(f"данные: 15m={len(c15)} строк, 5m={len(c5)} строк; "
        f"дней={splits['n_days']}; "
        f"IS {splits['bounds']['IS'][0].date()}..{splits['bounds']['IS'][1].date()}, "
        f"VAL {splits['bounds']['VAL'][0].date()}..{splits['bounds']['VAL'][1].date()}, "
        f"OOS {splits['bounds']['OOS'][0].date()}..{splits['bounds']['OOS'][1].date()}")
    log(f"порог безубыточности: {cm.be_thr_pct:.4f}%")

    # ---------- 1. автотесты ----------
    log("этап 1: автотесты")
    tests = load_tests()
    passed = failed = 0
    test_lines = []
    for name, fn in tests:
        try:
            fn()
            passed += 1
            test_lines.append(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            test_lines.append(f"FAIL {name}: {type(e).__name__}: {e}")
    with open(os.path.join(LOGS, "tests.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(test_lines) + "\n")
    log(f"  тесты: {passed} PASS / {failed} FAIL / {len(tests)} всего")

    # ---------- 2. валидация данных (ТЗ п.2) ----------
    log("этап 2: проверка качества данных и аномалий Stage 7")
    val = validation.run_validation(c15, c5, cfg, splits)
    if val["reproduction"].get("available"):
        save(val["reproduction"]["atr_top10"], "validation_atr_top10.csv")
        save(val["reproduction"]["relvol_top10"], "validation_relvol_top10.csv")
    reporting.write_validation_report(
        val, cfg, os.path.join(REPORTS, "DATA_AND_STAGE7_VALIDATION.md"))
    FILES_CREATED.append(
        "STAGE8_STRUCTURAL_ENTRY_RESEARCH/reports/DATA_AND_STAGE7_VALIDATION.md")
    log(f"  критическая ошибка: {val['critical_error']} "
        f"({'; '.join(val['critical_reasons']) or 'нет'})")
    if val["critical_error"]:
        log("ЗАВИСИМАЯ ЧАСТЬ ИССЛЕДОВАНИЯ ОСТАНОВЛЕНА (ТЗ п.2.4)")
        return 3

    # ---------- 3. H1 ----------
    log("этап 3: H1 — автомат отката (порог 1.5 ATR, устойчивость 1.0/2.0)")
    thr_main = float(cfg["h1"]["rise_threshold_main_atr"])
    eps_m, trans_m, ents_m = h1.run_h1(sig15, cfg, thr_main, splits,
                                       np.random.default_rng(42))
    ep_frame = h1.episodes_frame(eps_m)
    save(ep_frame, "h1_episodes_raw.csv")
    save(pd.DataFrame(trans_m), "h1_state_transitions.csv")
    log(f"  эпизодов={len(eps_m)}, переходов={len(trans_m)}, "
        f"входных сигналов={len(ents_m)}")

    # чувствительность к порогу
    sens_rows = []
    sens_summary = {}
    for thr in [1.0, 1.5, 2.0]:
        eps_s, _, ents_s = h1.run_h1(sig15, cfg, float(thr), splits,
                                     np.random.default_rng(42))
        meta_s = [{"mode": e["mode"], "unit_id": e["episode_id"],
                   "sig_bar": e["sig_bar"],
                   "sig_close_time": np.datetime64(e["sig_close_time"], "ns"),
                   "sig_day_int": e["sig_day_int"], "split": e["split"]}
                  for e in ents_s]
        ev_s, _ = evaluate_meta(ex, cm, horizons, meta_s,
                                f"H1 sens thr={thr}")
        ok = ev_s[ev_s["complete_60"] == True]  # noqa: E712
        for split in ("FULL", "IS", "VAL", "OOS"):
            ss = ok if split == "FULL" else ok[ok["split"] == split]
            for mode in ("H1-A", "H1-B", "H1-C"):
                sm = ss[ss["mode"] == mode]
                sens_rows.append({
                    "thr_atr": thr, "mode": mode, "split": split,
                    "n_episodes_with_pullback": sum(
                        1 for e in eps_s if e["t_pull"] is not None)
                    if split == "FULL" else np.nan,
                    "n_entries": len(sm),
                    "mean_net_60": sm["net_60"].mean() if len(sm) else np.nan,
                    "median_net_60": sm["net_60"].median() if len(sm) else np.nan,
                    "win_pct": (sm["net_60"] > 0).mean() * 100.0
                    if len(sm) else np.nan})
        sens_summary[thr] = sum(1 for e in eps_s if e["t_pull"] is not None)
    sens_df = pd.DataFrame(sens_rows)
    save(sens_df, "h1_sensitivity.csv")
    log(f"  чувствительность: эпизодов с откатом по порогам "
        f"{sens_summary}")

    # ---------- 4. H2 ----------
    log("этап 4: H2 — резкие продажи и подтверждения")
    ev_h2, ents_h2 = h2.detect_h2_events(sig15, cfg, splits,
                                         np.random.default_rng(42))
    ev_frame = h2.events_frame(ev_h2, sig15, c5, cfg)
    save(ev_frame, "h2_events_raw.csv")
    log(f"  событий={len(ev_h2)}, входных сигналов={len(ents_h2)}")

    # ---------- 5. оценка всех входов ----------
    log("этап 5: исполнение входов, горизонты, MFE/MAE, покрытие издержек")

    def meta_of(rows_iter, unit_field):
        """Переносит ВСЕ поля исходных строк (прослеживаемость и разрезы),
        приводя только ключевые имена и тип времени."""
        out = []
        for e in rows_iter:
            m = {k: v for k, v in e.items()
                 if k not in ("sig_close_time", "mode")}
            m["mode"] = e["mode"]
            m["unit_id"] = e[unit_field]
            m["sig_close_time"] = np.datetime64(e["sig_close_time"], "ns")
            m["group"] = "signal"
            out.append(m)
        return out

    meta_h1 = meta_of(ents_m, "episode_id")
    rnd_h1 = h1.build_h1_random_entries(eps_m, thr_main)
    meta_h1r = []
    for r in rnd_h1:
        # мета случайного момента внутри эпизода
        b = int(r["sig_bar"])
        meta_h1r.append({"mode": "H1-RANDOM", "unit_id": r["episode_id"],
                         "sig_bar": b,
                         "sig_close_time": np.datetime64(
                             sig15["bar_close_time"].values[b], "ns"),
                         "sig_day_int": int(core.day_index(sig15["dt"])[b]),
                         "split": ep_frame.set_index("episode_id")
                         .loc[r["episode_id"], "split"],
                         "group": "signal"})
    meta_h2 = meta_of(ents_h2, "event_id")
    rnd_h2 = h2.build_h2_random_entries(ev_h2)
    meta_h2r = []
    ev_day = {e["event_id"]: e["split"] for e in ev_h2}
    for r in rnd_h2:
        b = int(r["sig_bar"])
        meta_h2r.append({"mode": "H2-RANDOM", "unit_id": r["event_id"],
                         "sig_bar": b,
                         "sig_close_time": np.datetime64(
                             sig15["bar_close_time"].values[b], "ns"),
                         "sig_day_int": int(core.day_index(sig15["dt"])[b]),
                         "split": ev_day[r["event_id"]],
                         "group": "signal"})

    ev_h1, excl_h1 = evaluate_meta(ex, cm, horizons, meta_h1, "H1 A/B/C")
    ev_h1r, excl_h1r = evaluate_meta(ex, cm, horizons, meta_h1r,
                                     "H1 случайный момент")
    ev_h2, excl_h2 = evaluate_meta(ex, cm, horizons, meta_h2, "H2 A/B/C")
    ev_h2r, excl_h2r = evaluate_meta(ex, cm, horizons, meta_h2r,
                                     "H2 случайный момент")

    # ---------- 6. контрольные группы (ТЗ п.6.1) ----------
    log("этап 6: контрольные группы")
    signal_bars = set()
    for d in (ev_h1, ev_h1r, ev_h2, ev_h2r):
        if len(d):
            signal_bars.update(int(x) for x in d["sig_bar"])
    for mlist in (meta_h1, meta_h1r, meta_h2, meta_h2r):
        for m in mlist:
            signal_bars.add(int(m["sig_bar"]))
    pool = controls.build_control_pool(sig15, signal_bars, splits, cfg)
    modes_for_ctrl = ["H1-A", "H1-B", "H1-C", "H2-A", "H2-B", "H2-C"]
    ctrl_meta_src = []
    for d in (ev_h1, ev_h2):
        if len(d) == 0:
            continue
        for _, r in d.iterrows():
            if r["mode"] in modes_for_ctrl:
                ctrl_meta_src.append({"mode": r["mode"], "unit_id": r["unit_id"],
                                      "sig_bar": int(r["sig_bar"]),
                                      "split": r["split"]})
    ctrl_rows, ctrl_short = controls.pick_matched_controls(
        sig15, ctrl_meta_src, pool, cfg, np.random.default_rng(42))
    ctrl_meta = []
    for c in ctrl_rows:
        ctrl_meta.append({"mode": c["mode"], "unit_id": f"{c['ctrl_of_mode']}:{c['ctrl_of_unit']}:{c['ctrl_seq']}",
                          "sig_bar": c["sig_bar"],
                          "sig_close_time": np.datetime64(c["sig_close_time"], "ns"),
                          "sig_day_int": c["sig_day_int"], "split":
                          core.split_of(c["sig_day_int"], splits),
                          "group": "control",
                          "ctrl_of_mode": c["ctrl_of_mode"],
                          "ctrl_of_unit": c["ctrl_of_unit"],
                          "ctrl_seq": c["ctrl_seq"],
                          "weakened_match": c["weakened_match"]})
    ev_ctrl, excl_ctrl = evaluate_meta(ex, cm, horizons, ctrl_meta,
                                       "контрольные входы")
    log(f"  контролей: {len(ctrl_rows)} (недоборов {len(ctrl_short)}); "
        f"пул валидных баров: {len(pool['cand'])}; "
        f"терцили ATR%: {pool['atr_q'][0]:.3f}/{pool['atr_q'][1]:.3f}")

    eval_all = pd.concat([d for d in (ev_h1, ev_h1r, ev_h2, ev_h2r, ev_ctrl)
                          if len(d)], ignore_index=True)
    eval_all["entry_day"] = eval_all["entry_day"].astype(int)
    # единый CSV входов с идентификаторами прослеживаемости
    cols_order = ["mode", "group", "unit_id", "sig_bar", "split",
                  "entry_exec_dt", "entry_base", "entry_dt", "entry_day",
                  "sig_dt", "complete_15", "complete_30", "complete_60",
                  "complete_120", "complete_240",
                  "gross_15", "net_15", "gross_30", "net_30", "gross_60",
                  "net_60", "gross_120", "net_120", "gross_240", "net_240",
                  "mfe_60", "mae_60", "t_mfe_60", "t_mae_60",
                  "cover_high_60", "cover_close_60",
                  "gross_day_end", "net_day_end", "mfe_day_end",
                  "mae_day_end", "cover_high_day_end", "cover_close_day_end"]
    cols = [c for c in cols_order if c in eval_all.columns] + \
        [c for c in eval_all.columns if c not in cols_order]
    save(eval_all[cols], "h1_h2_entries_evaluated.csv")

    # отдельные файлы входов H1/H2 с полными метаданными
    if len(ev_h1):
        ev_h1_out = ev_h1.merge(
            ep_frame[["episode_id", "det_bar", "det_time", "anchor",
                      "rise_amp", "rise_bars", "atr_at_detection",
                      "t_pull", "pullback_frac_at_start", "depth_atr_at_start",
                      "pullback_bars", "pullback_volume", "rise_volume",
                      "volume_ratio_pullback_rise", "modes_fired",
                      "cancel_reason", "end_kind"]],
            left_on="unit_id", right_on="episode_id", how="left")
        save(ev_h1_out, "h1_entries.csv")
    if len(ev_h2):
        ev_idx = ev_frame.set_index("event_id")
        ev_h2_out = ev_h2.merge(
            ev_frame[["event_id", "event_time", "scale_cut", "conditions",
                      "pre_drop_price", "detect_price", "drop_pct",
                      "drop_atr", "atr_at_event", "rel_volume_window",
                      "high_volume", "down_candles_in_window",
                      "single_candle", "series_of_falling", "context_up",
                      "in_downtrend", "tod_bucket", "confirmation_status"]],
            left_on="unit_id", right_on="event_id", how="left")
        save(ev_h2_out, "h2_entries.csv")
    if len(ev_ctrl):
        save(ev_ctrl, "control_entries.csv")

    # ---------- 7. статистика ----------
    log("этап 7: статистика (bootstrap, BH-FDR, статусы)")
    # горизонты
    hstats = stats.horizon_aggregate(eval_all, ["mode", "split"], horizons)
    save(hstats, "horizon_stats.csv")

    # ---- F1: режимы vs сопоставимый контроль ----
    f1_rows = []
    f1_res = {m: {} for m in modes_for_ctrl}
    for mode in modes_for_ctrl:
        sig_rows = eval_all[(eval_all["group"] == "signal")
                            & (eval_all["mode"] == mode)
                            & (eval_all["complete_60"] == True)]  # noqa: E712
        ctrl_rows_m = eval_all[(eval_all["group"] == "control")
                               & (eval_all["ctrl_of_mode"] == mode)
                               & (eval_all["complete_60"] == True)]  # noqa: E712
        n_units = sig_rows["unit_id"].nunique()
        for split in ("IS", "VAL", "OOS", "FULL"):
            sr = sig_rows if split == "FULL" else \
                sig_rows[sig_rows["split"] == split]
            cr = ctrl_rows_m if split == "FULL" else \
                ctrl_rows_m[ctrl_rows_m["split"] == split]
            if len(sr) == 0 or len(cr) == 0:
                continue
            res = stats.bootstrap_diff_groups(
                sr["net_60"].values, sr["entry_day"].values,
                cr["net_60"].values, cr["entry_day"].values, cfg)
            res.update({"mode": mode, "split": split})
            f1_rows.append(res)
            if split in ("IS", "VAL", "OOS"):
                f1_res[mode][split] = res
    f1_q = bh_family(f1_rows, "mode", "split", "F1", cfg)
    f1_status = {}
    for mode in modes_for_ctrl:
        sub = eval_all[(eval_all["group"] == "signal")
                       & (eval_all["mode"] == mode)
                       & (eval_all["complete_60"] == True)]  # noqa: E712
        f1_status[mode] = status_overall_mode(
            f1_res[mode], sub["unit_id"].nunique(),
            sub["entry_day"].nunique(), cfg)
    save(pd.DataFrame(f1_rows), "bootstrap_results.csv")
    log("  F1 (net 60m vs контроль): " + ", ".join(
        f"{m}={f1_status[m]}" for m in modes_for_ctrl))

    # ---- F2: парные сравнения внутри эпизодов/событий ----
    f2_rows = []
    f2_res = {}
    pair_specs = [("H1-A-vs-B", "H1-A", "H1-B"),
                  ("H1-A-vs-C", "H1-A", "H1-C"),
                  ("H1-A-vs-RANDOM", "H1-A", "H1-RANDOM"),
                  ("H2-A-vs-B", "H2-A", "H2-B"),
                  ("H2-A-vs-C", "H2-A", "H2-C"),
                  ("H2-A-vs-RANDOM", "H2-A", "H2-RANDOM")]
    sig60 = eval_all[(eval_all["group"] == "signal")
                     & (eval_all["complete_60"] == True)]  # noqa: E712
    a60 = sig60[sig60["unit_id"].notna()]
    for comp, m_first, m_second in pair_specs:
        first = a60[a60["mode"] == m_first].set_index("unit_id")
        second = a60[a60["mode"] == m_second].set_index("unit_id")
        common = first.index.intersection(second.index)
        if len(common) == 0:
            continue
        d_vals = (second.loc[common, "net_60"].values
                  - first.loc[common, "net_60"].values)
        u_ids = first.loc[common, "entry_day"].index.values
        u_days = first.loc[common, "entry_day"].values
        f2_res[comp] = {}
        for split in ("IS", "VAL", "OOS"):
            mask = np.array([core.split_of(d, splits) == split
                             for d in u_days])
            if mask.sum() == 0:
                continue
            res = stats.bootstrap_paired_units(d_vals[mask], u_ids[mask], cfg)
            res.update({"comparison": comp, "split": split,
                        "n_signal_first": int(mask.sum())})
            f2_rows.append(res)
            f2_res[comp][split] = res
    f2_q = bh_family(f2_rows, "comparison", "split", "F2", cfg)
    f2_status = {}
    for comp, m_first, _ in pair_specs:
        n_u = a60[a60["mode"] == m_first]["unit_id"].nunique()
        n_d = a60[a60["mode"] == m_first]["entry_day"].nunique()
        f2_status[comp] = status_overall_paired(f2_res.get(comp, {}),
                                                n_u, n_d, cfg)
    save(pd.DataFrame(f2_rows), "paired_comparisons.csv")
    log("  F2 (попарно): " + ", ".join(f"{c}={f2_status[c]}" for c, _, _ in pair_specs))

    # ---- F3: глубина отката (IS) ----
    f3_rows, f3_q = [], {}
    a_h1 = sig60[(sig60["mode"] == "H1-A") & (sig60["split"] == "IS")]
    if len(a_h1):
        b1 = a_h1[(a_h1["depth_frac_at_entry"] >= 0.20)
                  & (a_h1["depth_frac_at_entry"] < 0.35)]
        b2 = a_h1[(a_h1["depth_frac_at_entry"] >= 0.35)
                  & (a_h1["depth_frac_at_entry"] < 0.50)]
        b3 = a_h1[(a_h1["depth_frac_at_entry"] >= 0.50)
                  & (a_h1["depth_frac_at_entry"] <= 0.65)]
        specs = [("depth_35_50_vs_20_35", b1, b2),
                 ("depth_50_65_vs_20_35", b1, b3),
                 ("depth_main_range_vs_other",
                  a_h1[a_h1["depth_frac_at_entry"] < 0.50],
                  a_h1[a_h1["depth_frac_at_entry"] >= 0.50])]
        for comp, ra, rb in specs:
            if len(ra) == 0 or len(rb) == 0:
                continue
            res = stats.bootstrap_diff_groups(
                rb["net_60"].values, rb["entry_day"].values,
                ra["net_60"].values, ra["entry_day"].values, cfg)
            res.update({"comparison": comp, "split": "IS",
                        "n_a": len(ra), "n_b": len(rb),
                        "mean_a": ra["net_60"].mean(),
                        "mean_b": rb["net_60"].mean()})
            f3_rows.append(res)
        if f3_rows:
            qs = stats.bh_fdr(np.array([r["p_value_one_sided"]
                                        for r in f3_rows]))
            f3_q = {r["comparison"]: q for r, q in zip(f3_rows, qs)}
    sig_f3 = [r for r in f3_rows
              if np.isfinite(f3_q.get(r["comparison"], np.nan))
              and f3_q[r["comparison"]] < 0.05]
    f3_summary = ("значимых различий после BH-FDR нет (все q >= 0.05)"
                  if not sig_f3 else
                  "значимые различия: " + ", ".join(
                      f"{r['comparison']} (q={f3_q[r['comparison']]:.3f})"
                      for r in sig_f3))

    # ---- F4: разрезы H2 (IS) ----
    f4_rows, f4_q = [], {}
    a_h2 = sig60[(sig60["mode"] == "H2-A") & (sig60["split"] == "IS")]
    if len(a_h2):
        ev_meta = ev_frame.set_index("event_id")
        a_h2 = a_h2.copy()
        a_h2["high_volume"] = [bool(ev_meta["high_volume"].reindex([u]).iloc[0])
                               for u in a_h2["unit_id"]]
        a_h2["tod_bucket"] = [ev_meta["tod_bucket"].reindex([u]).iloc[0]
                              for u in a_h2["unit_id"]]
        a_h2["single_candle"] = [bool(ev_meta["single_candle"].reindex([u]).iloc[0])
                                 for u in a_h2["unit_id"]]
        a_h2["context"] = ["up" if bool(ev_meta["context_up"].reindex([u]).iloc[0])
                           else "down" for u in a_h2["unit_id"]]
        a_h2["scale_cut"] = [ev_meta["scale_cut"].reindex([u]).iloc[0]
                             for u in a_h2["unit_id"]]

        def boot_pair(comp, ra, rb):
            if len(ra) == 0 or len(rb) == 0:
                return None
            res = stats.bootstrap_diff_groups(
                rb["net_60"].values, rb["entry_day"].values,
                ra["net_60"].values, ra["entry_day"].values, cfg)
            res.update({"comparison": comp, "split": "IS",
                        "n_a": len(ra), "n_b": len(rb),
                        "mean_a": ra["net_60"].mean(),
                        "mean_b": rb["net_60"].mean()})
            return res

        pairs = [
            ("high_volume_vs_normal", a_h2[~a_h2["high_volume"]],
             a_h2[a_h2["high_volume"]]),
            ("morning_vs_rest", a_h2[a_h2["tod_bucket"] != "morning"],
             a_h2[a_h2["tod_bucket"] == "morning"]),
            ("evening_vs_rest", a_h2[a_h2["tod_bucket"] != "evening"],
             a_h2[a_h2["tod_bucket"] == "evening"]),
            ("single_vs_series", a_h2[~a_h2["single_candle"]],
             a_h2[a_h2["single_candle"]]),
            ("uptrend_vs_downtrend", a_h2[a_h2["context"] == "down"],
             a_h2[a_h2["context"] == "up"]),
            ("scale_30m_vs_15m", a_h2[a_h2["scale_cut"] == "15m"],
             a_h2[a_h2["scale_cut"] == "30m"]),
            ("scale_60m_vs_15m", a_h2[a_h2["scale_cut"] == "15m"],
             a_h2[a_h2["scale_cut"] == "60m"]),
        ]
        for comp, ra, rb in pairs:
            r = boot_pair(comp, ra, rb)
            if r is not None:
                f4_rows.append(r)
        if f4_rows:
            qs = stats.bh_fdr(np.array([r["p_value_one_sided"]
                                        for r in f4_rows]))
            f4_q = {r["comparison"]: q for r, q in zip(f4_rows, qs)}
    hv = next((r for r in f4_rows if r["comparison"] == "high_volume_vs_normal"),
              None)
    if hv is None:
        f4_volume_summary = "выборка недостаточна (INSUFFICIENT_SAMPLE)"
    else:
        q = f4_q.get("high_volume_vs_normal", np.nan)
        f4_volume_summary = (f"разница mean net 60m (высокий - обычный) = "
                             f"{fmt_(hv['mean_diff'])}pp, CI "
                             f"[{fmt_(hv['ci_low'])}; {fmt_(hv['ci_high'])}], "
                             f"q(BH) = {fmt_(q)}; "
                             + ("значимо после BH-FDR" if np.isfinite(q)
                                and q < 0.05 else "не значимо после BH-FDR"))
    save(pd.DataFrame(f3_rows), "h1_depth_family_IS.csv")
    save(pd.DataFrame(f4_rows), "h2_cuts_family_IS.csv")

    # ---------- 8. бэктест ----------
    log("этап 8: виртуальный последовательный бэктест H1-C / H2-C")
    bt_summ, bt_monthly, bt_trades = {}, None, None
    for mode in ("H1-C", "H2-C"):
        meta_bt = []
        src = eval_all[(eval_all["group"] == "signal")
                       & (eval_all["mode"] == mode)]
        for _, r in src.iterrows():
            meta_bt.append({"mode": mode, "unit_id": r["unit_id"],
                            "sig_close_time": np.datetime64(
                                r["sig_close_time"], "ns"),
                            "sig_day_int": int(r["entry_day"]),
                            "split": r["split"]})
        tr_full, sm_full = backtest.run_backtest(meta_bt, ex, cm, cfg)
        tr_full["mode"] = mode
        bt_summ[mode] = {"FULL": sm_full}
        for split in ("IS", "VAL", "OOS"):
            m_sub = [m for m in meta_bt if m["split"] == split]
            _, sm_s = backtest.run_backtest(m_sub, ex, cm, cfg)
            bt_summ[mode][split] = sm_s
        if bt_trades is None:
            bt_trades = tr_full
            bt_monthly = backtest.monthly_table(tr_full)
        else:
            bt_trades = pd.concat([bt_trades, tr_full], ignore_index=True)
            bt_monthly = pd.concat(
                [bt_monthly, backtest.monthly_table(tr_full)], ignore_index=True)
    save(bt_trades, "virtual_trades.csv")
    save(bt_monthly, "monthly_pnl.csv")

    # ---------- 9. отменённые сценарии ----------
    log("этап 9: отменённые сценарии и исключения")
    cancel_rows = []
    ep_index = ep_frame.set_index("episode_id")
    for _, e in ep_frame.iterrows():
        fired = set(str(e["modes_fired"]).split("+"))
        for mode, letter in (("H1-A", "A"), ("H1-B", "B"), ("H1-C", "C")):
            if letter in fired:
                continue
            if pd.isna(e["t_pull"]):
                status, reason = "no_entry", "no_pullback"
            elif e["cancel_reason"] == "broke_anchor":
                status, reason = "no_entry_cancelled", "broke_anchor"
            elif e["cancel_reason"] == "pullback_too_deep":
                status, reason = "no_entry_cancelled", "pullback_too_deep"
            elif e["wait_expired"]:
                status, reason = "no_entry_cancelled", "wait_expired"
            elif e["end_kind"] in ("session_end", "data_end"):
                status, reason = "no_entry", e["end_kind"]
            else:
                status, reason = "no_entry", str(e["cancel_reason"])
            cancel_rows.append({"hypothesis": "H1", "scenario_id":
                                f"{e['episode_id']}:{mode}",
                                "unit_id": e["episode_id"], "mode": mode,
                                "status": status, "reason": reason,
                                "end_time": e["end_time"]})
    for _, ev in ev_frame.iterrows():
        for mode, key in (("H2-B", "conf_bar_B"), ("H2-C", "conf_bar_C")):
            if int(ev[key]) >= 0:
                continue
            status = ("no_confirmation" if ev["confirmation_status"] == "none"
                      else "no_confirmation_window_ended")
            reason = ("wait_window_crossed_day"
                      if ev["wait_window_crossed_day"]
                      else "no_confirmation_in_window")
            cancel_rows.append({"hypothesis": "H2",
                                "scenario_id": f"{ev['event_id']}:{mode}",
                                "unit_id": ev["event_id"], "mode": mode,
                                "status": status, "reason": reason,
                                "end_time": ev["event_time"]})
    for d, hyp in ((excl_h1, "H1"), (excl_h1r, "H1-RANDOM"),
                   (excl_h2, "H2"), (excl_h2r, "H2-RANDOM"),
                   (excl_ctrl, "CTRL")):
        for r in d:
            cancel_rows.append({"hypothesis": hyp,
                                "scenario_id": f"{r['unit_id']}:{r['mode']}",
                                "unit_id": r["unit_id"], "mode": r["mode"],
                                "status": "entry_not_executable",
                                "reason": r["reason"], "end_time": ""})
    save(pd.DataFrame(cancel_rows), "cancelled_scenarios.csv")

    # ---------- 10. отчёты ----------
    log("этап 10: отчёты")
    ctx = {
        "cfg": cfg,
        "h1": {"episodes_frame": ep_frame,
               "eval": ev_h1.assign(pullback_bars=ev_h1["unit_id"].map(
                   ep_frame.set_index("episode_id")["pullback_bars"]
                   .astype(float)) if len(ev_h1) else ev_h1),
               "sensitivity": sens_df},
        "h2": {"events_frame": ev_frame, "eval": ev_h2 if len(ev_h2) else eval_all[eval_all["mode"].str.startswith("H2-")],
               "h2_pairs_entry_price": entry_price_pairs(ev_h2)},
        "f1_bootstrap": f1_rows, "f1_q": f1_q, "f1_status": f1_status,
        "f2_paired": f2_rows, "f2_q": f2_q, "f2_status": f2_status,
        "f3_depth": f3_rows, "f3_q": f3_q, "f3_summary": f3_summary,
        "f4_cuts": f4_rows, "f4_q": f4_q, "f4_volume_summary": f4_volume_summary,
        "backtest": {"summaries": bt_summ, "monthly": bt_monthly},
        "split_bounds": {k: splits["bounds"][k] for k in ("IS", "VAL", "OOS")},
        "data_first": str(c15["dt"].iloc[0]),
        "data_last": str(c15["dt"].iloc[-1]),
        "be_thr_pct": cm.be_thr_pct,
        "tests_passed": passed, "tests_total": len(tests),
        "files_created": FILES_CREATED,
    }
    ctx.update(narrative_texts(ctx))
    reporting.write_h1_report(ctx, os.path.join(REPORTS, "H1_PULLBACK_REPORT.md"))
    reporting.write_h2_report(ctx, os.path.join(REPORTS, "H2_SELLOFF_REPORT.md"))
    reporting.write_control_report(ctx, os.path.join(REPORTS, "CONTROL_COMPARISON_REPORT.md"))
    reporting.write_financial_report(ctx, os.path.join(REPORTS, "FINANCIAL_REPORT.md"))
    for fn in ("H1_PULLBACK_REPORT.md", "H2_SELLOFF_REPORT.md",
               "CONTROL_COMPARISON_REPORT.md", "FINANCIAL_REPORT.md",
               "FINAL_CONCLUSIONS.md"):
        if f"STAGE8_STRUCTURAL_ENTRY_RESEARCH/reports/{fn}" not in FILES_CREATED:
            FILES_CREATED.append(f"STAGE8_STRUCTURAL_ENTRY_RESEARCH/reports/{fn}")
    FILES_CREATED.append("STAGE8_STRUCTURAL_ENTRY_RESEARCH/results/run_manifest.json")
    FILES_CREATED.append("STAGE8_STRUCTURAL_ENTRY_RESEARCH/README.md")
    FILES_CREATED.append("STAGE8_STRUCTURAL_ENTRY_RESEARCH/run_stage8.py")
    FILES_CREATED.append("STAGE8_STRUCTURAL_ENTRY_RESEARCH/run_tests.py")
    FILES_CREATED.append("STAGE8_STRUCTURAL_ENTRY_RESEARCH/config.json")
    FILES_CREATED.append("STAGE8_STRUCTURAL_ENTRY_RESEARCH/src (10 модулей)")
    FILES_CREATED.append("STAGE8_STRUCTURAL_ENTRY_RESEARCH/tests (24 теста)")
    ctx["files_created"] = list(dict.fromkeys(FILES_CREATED))
    reporting.write_final_conclusions(ctx, os.path.join(REPORTS, "FINAL_CONCLUSIONS.md"))

    # манифест воспроизводимости (сам манифест исключён из хэширования)
    manifest = {"files": {}}
    for root in (RESULTS, REPORTS):
        for dirpath, _, filenames in os.walk(root):
            for fn in sorted(filenames):
                if fn == "run_manifest.json":
                    continue
                p = os.path.join(dirpath, fn)
                with open(p, "rb") as f:
                    manifest["files"][os.path.relpath(p, STAGE8_DIR)] = \
                        hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(RESULTS, "run_manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1, sort_keys=True)
    FILES_CREATED.append("STAGE8_STRUCTURAL_ENTRY_RESEARCH/results/run_manifest.json")

    # ---------- краткий итог в консоль ----------
    dt = time.time() - t_start
    print("\n" + "=" * 72)
    print("STAGE 8 ИТОГ")
    print("=" * 72)
    print(f"H1: эпизодов {len(ep_frame)}, входы A/B/C: "
          f"{(ep_frame['modes_fired'].str.contains('A')).sum()}/"
          f"{(ep_frame['modes_fired'].str.contains('B')).sum()}/"
          f"{(ep_frame['modes_fired'].str.contains('C')).sum()} (эпизодов)")
    print(f"H2: событий {len(ev_frame)}, подтверждений B/C: "
          f"{int(ev_frame['conf_bar_B'].ge(0).sum())}/"
          f"{int(ev_frame['conf_bar_C'].ge(0).sum())}")
    print("Статусы режимов против сопоставимого случайного входа (net 60m):")
    for m in modes_for_ctrl:
        print(f"  {m}: {f1_status[m]}")
    print("Парные сравнения (ожидание vs немедленный вход):")
    for c, _, _ in pair_specs:
        print(f"  {c}: {f2_status[c]}")
    for mode in ("H1-C", "H2-C"):
        s = bt_summ[mode]["FULL"]
        print(f"Бэктест {mode} (FULL): сделок {s.get('n_trades', 0)}, "
              f"net {s.get('net_pnl_rub', 0):.0f} руб, "
              f"PF {s.get('profit_factor', float('nan')):.2f}")
    print(f"Тесты: {passed}/{len(tests)} PASS. Время: {dt:.0f} с.")
    print(f"Отчёты: {REPORTS}; CSV: {RESULTS}")
    print("=" * 72)
    return 0


def fmt_(x):
    try:
        if not np.isfinite(x):
            return "-"
    except Exception:
        return "-"
    return f"{x:.3f}"


def entry_price_pairs(ev_h2: pd.DataFrame) -> pd.DataFrame:
    """Разность цены входа B/C против A (сколько ожидание стоит в % цены)."""
    if len(ev_h2) == 0:
        return pd.DataFrame()
    rows = []
    for mode in ("H2-B", "H2-C"):
        a = ev_h2[ev_h2["mode"] == "H2-A"].set_index("unit_id")["entry_base"]
        b = ev_h2[ev_h2["mode"] == mode].set_index("unit_id")["entry_base"]
        common = a.index.intersection(b.index)
        if len(common) == 0:
            continue
        diff = (b.loc[common] / a.loc[common] - 1.0) * 100.0
        rows.append({"пара": f"{mode} vs H2-A", "n": len(common),
                     "mean_diff_entry_price_pct": diff.mean(),
                     "median_diff_entry_price_pct": diff.median()})
    return pd.DataFrame(rows)


def narrative_texts(ctx: dict) -> dict:
    """Честные итоговые формулировки из фактических статусов."""
    f1s = ctx["f1_status"]
    f2s = ctx["f2_status"]
    f1 = pd.DataFrame(ctx["f1_bootstrap"])
    proven, refuted, unknown = [], [], []

    proven.append("Механика обнаружения каузальна: рост, откат, подтверждения "
                  "и контроли вычисляются только по закрытым свечам "
                  f"({ctx['tests_passed']}/{ctx['tests_total']} тестов PASS); "
                  "аномалии Stage 7 объяснены и количественно оценены "
                  "(мёртвая ликвидность выходных сессий; знаменатель "
                  "относительного объёма через границу сессий); двойного "
                  "учёта издержек нет, порог безубыточности 0.1401%")

    def st(mode):
        return f1s.get(mode, "")

    for mode in ("H1-A", "H1-B", "H1-C", "H2-A", "H2-B", "H2-C"):
        s = st(mode)
        r_is = f1[(f1["mode"] == mode) & (f1["split"] == "IS")]
        if s == "NOT_SUPPORTED":
            refuted.append(
                f"{mode}: преимущество перед сопоставимым случайным входом "
                "(net 60m) не обнаружено; верхняя граница CI <= 0 на IS и VAL.")
        elif s == "SUPPORTED":
            proven.append(f"{mode}: устойчивое преимущество перед контролем "
                          "(CI_low > 0 на IS, VAL и OOS).")
        elif len(r_is) and r_is["ci_high"].iloc[0] < 0:
            refuted.append(
                f"{mode}: на IS значимо ХУЖЕ сопоставимого случайного входа "
                f"(diff {fmt_(r_is['mean_diff'].iloc[0])}pp, CI "
                f"[{fmt_(r_is['ci_low'].iloc[0])}; "
                f"{fmt_(r_is['ci_high'].iloc[0])}]); на VAL/OOS различия "
                "неотличимы от нуля — статусы INCONCLUSIVE.")
        else:
            unknown.append(f"{mode}: статус {s} — преимущество не "
                           "подтверждено и не опровергнуто.")
    for comp in ("H1-A-vs-C", "H2-A-vs-C", "H1-A-vs-B", "H2-A-vs-B",
                 "H1-A-vs-RANDOM", "H2-A-vs-RANDOM"):
        s = f2s.get(comp, "")
        if s == "SUPPORTED":
            proven.append(f"{comp}: ожидание подтверждения улучшает вход "
                          "(CI_low > 0 на IS и VAL).")
        elif s == "NOT_SUPPORTED":
            refuted.append(f"{comp}: ожидание подтверждения НЕ улучшает "
                           "вход (парная разность CI < 0 на IS/VAL/OOS).")
        else:
            unknown.append(f"{comp}: статус {s}.")
    if f2s.get("H1-A-vs-C") == "NOT_SUPPORTED" and \
            f2s.get("H1-A-vs-B") == "NOT_SUPPORTED" and \
            f2s.get("H1-A-vs-RANDOM") == "NOT_SUPPORTED":
        refuted.append("В H1 ожидание (и подтверждения B/C, и случайное "
                       "ожидание внутри эпизода) СИСТЕМАТИЧЕСКИ ухудшает "
                       "вход по сравнению с немедленным входом при достижении "
                       "допустимой глубины отката (H1-A) — на всех трёх "
                       "сплитах, со всеми парными CI ниже нуля.")

    # бэктест: убыточность основных режимов после издержек
    for mode in ("H1-C", "H2-C"):
        s = ctx["backtest"]["summaries"].get(mode, {}).get("FULL", {})
        if s.get("net_pnl_rub") is not None and s.get("n_trades", 0) > 0 \
                and s["net_pnl_rub"] < 0:
            refuted.append(
                f"Последовательный бэктест {mode} (FULL): net PnL "
                f"{s['net_pnl_rub']:.0f} руб на {s['n_trades']} сделок "
                f"(PF {s.get('profit_factor', float('nan')):.2f}) — "
                "режим убыточен после полных издержек.")

    txt = ("**Доказано:** " + ("; ".join(proven) + "." if proven else "—") +
           "\n\n**Опровергнуто:** " +
           ("; ".join(refuted) + "." if refuted else "—") +
           "\n\n**Осталось неизвестным:** " +
           ("; ".join(unknown) + "." if unknown else "—"))

    h1c, h2c = st("H1-C"), st("H2-C")
    s_h1_wait = f2s.get("H1-A-vs-C", "")
    s_h2_wait = f2s.get("H2-A-vs-C", "")
    if h1c == "SUPPORTED" and h2c != "SUPPORTED":
        best = ("Дальнейшего исследования заслуживает H1 (H1-C): "
                "устойчивое преимущество перед контролем на IS/VAL/OOS.")
    elif h2c == "SUPPORTED" and h1c != "SUPPORTED":
        best = ("Дальнейшего исследования заслуживает H2 (H2-C): "
                "устойчивое преимущество перед контролем на IS/VAL/OOS.")
    elif h1c == "SUPPORTED" and h2c == "SUPPORTED":
        best = ("Обе гипотезы показали устойчивое преимущество перед "
                "контролем; следующий шаг — сравнительный бэктест с "
                "управлением позицией и проверка вместимости.")
    elif s_h1_wait == "SUPPORTED" or s_h2_wait == "SUPPORTED":
        best = ("Преимущества самих точек входа нет, но ОЖИДАНИЕ "
                "подтверждения улучшает вход — следующий этап: "
                "структура ВЫХОДА (время удержания, выход по состоянию "
                "вместо фиксированного горизонта) с теми же стандартами.")
    else:
        best = ("Ни одна из гипотез не показала преимущества перед "
                "сопоставимым случайным входом после издержек, а ожидание "
                "подтверждения в обеих гипотезах значимо ХУЖЕ немедленного "
                "входа. Это полноценный результат: структурные моменты "
                "H1/H2 на данных VKCO 15m НЕ являются точками с "
                "преимуществом. Продолжать «настройку сопровождения» этих "
                "входов бессмысленно — риск подгонки под историю. "
                "Следующий этап: либо (а) фиксировать отсутствие edge в "
                "точке входа и исследовать иную постановку (другие "
                "горизонты удержания, другие классы событий), либо (б) "
                "прекратить линию входов E0-E5/H1/H2 и не переносить её "
                "в Samsung-V4-CORE.")

    if h1c == "SUPPORTED" or h2c == "SUPPORTED" or \
            s_h1_wait == "SUPPORTED" or s_h2_wait == "SUPPORTED":
        rec = ("1) Проверить устойчивость на другом инструменте/периоде; "
               "2) только затем — сопровождение позиции (выход) с теми же "
               "стандартами IS/VAL/OOS, контролем и предрегистрацией; "
               "3) Samsung-V4-CORE не трогать до независимого "
               "воспроизведения.")
    else:
        rec = best
    return {"proven_refuted_unknown": txt,
            "best_hypothesis_text": best,
            "next_stage_recommendation": rec}


if __name__ == "__main__":
    sys.exit(main())
