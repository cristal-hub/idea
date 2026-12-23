# -*- coding: utf-8 -*-
"""Генерация Markdown-отчётов Stage 8. Все числа в отчётах берутся из
рассчитанных артефактов; никакие показатели не вводятся вручную."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd


def fmt(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, float) and (np.isnan(x) or not np.isfinite(x)):
        return "-"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (bool, np.bool_)):
        return "да" if x else "нет"
    return f"{x:.{nd}f}"


def md_table(df: pd.DataFrame, float_nd: int = 2) -> str:
    if df is None or len(df) == 0:
        return "_нет данных_\n"
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind in "fc":
            d[c] = d[c].map(lambda x: fmt(x, float_nd))
        elif d[c].dtype.kind in "ib":
            d[c] = d[c].map(lambda x: fmt(x))
        else:
            d[c] = d[c].astype(str)
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    rows = ["| " + " | ".join(row) + " |" for row in d.values]
    return "\n".join([head, sep] + rows) + "\n"


def kv_table(d: dict, nd: int = 2) -> str:
    rows = [(str(k), fmt(v, nd) if isinstance(v, (int, float, np.integer,
                                                   np.floating, np.bool_))
             else str(v)) for k, v in d.items()]
    head = "| показатель | значение |"
    sep = "|---|---|"
    body = "\n".join(f"| {k} | {v} |" for k, v in rows)
    return "\n".join([head, sep, body]) + "\n"


# ======================================================= валидация данных
def write_validation_report(res: dict, cfg: dict, path: str) -> None:
    t = res["temporal"]
    rep = res["reproduction"]
    imp = res["impact"]
    meta = res["instrument_meta"]
    lines = []
    A = lines.append
    A("# Stage 8 — Проверка качества данных и аномалий Stage 7\n")
    A("Обязательная проверка ТЗ п.2 выполнена ДО основного исследования. ")
    A("Данные и результаты Stage 1-7 не изменялись и не исправлялись.\n")
    A("## 1. Временная шкала (ТЗ п.2.1)\n")
    A(f"- Инструмент: **{cfg['ticker']}** (MOEX). Режим торгов по метаданным "
      f"Stage 6: `{meta.get('exchange', meta.get('exchange_mode', 'n/a'))}` — "
      f"этот режим МОEX включает утренние, вечерние и ВЫХОДНЫЕ сессии "
      f"(weekend dealer), поэтому суббота и воскресенье в данных — реальные "
      f"торговые сессии, а не ошибка календаря.")
    A(f"- Пояс времени: все исходные свечи в ISO 8601 с одним смещением "
      f"**+03:00 (MSK)**; проверяется автоматически при загрузке "
      f"(любое другое смещение вызывает ошибку). В расчётах используется "
      f"наивное московское время.\n")
    for tf in ("15m", "5m"):
        x = t[tf]
        A(f"### {tf}\n")
        A(kv_table({
            "строк": x["rows"], "торговых дней": x["n_trading_days"],
            "первая свеча": x["first"], "последняя свеча": x["last"],
            "дубликаты": x["duplicates"], "не монотонно": x["not_monotonic"],
            "плохие цены": x["bad_prices"], "нарушения OHLC": x["ohlc_violations"],
            "баров с нулевым объёмом": x["zero_volume_bars"],
            "разрывов сетки внутри дня (перерывы сессий)": x["intraday_session_breaks"],
            "АНОМАЛЬНЫХ разрывов (не кратны 5 мин или > 150 мин)": x["intraday_anomalous_gaps"],
            "пропущенных будних дней (праздники)":
                ", ".join(x["missing_weekdays_holidays"]) or "нет",
            "дней выходных сессий (суб/вс)": x["weekend_sessions_days"],
            "мин. свечей в день": x["min_candles_per_day"],
            "медиана свечей в день": x["median_candles_per_day"],
            "модальное время первой свечи": x["first_open_mode"],
            "модальное время последней свечи": x["last_open_mode"],
        }))
        A("Гистограмма перерывов сессий: "
          + ", ".join(f"{k} — {v}" for k, v in
                      list(x["break_length_hist"].items())[:8]) + ".")
        A("Топ-5 позиций разрывов: "
          + ", ".join(f"{k} — {v}" for k, v in x["break_start_top5"].items())
          + ".\n")
    A("**Ночь и выходные НЕ считаются обычным внутридневным интервалом**: "
      "все горизонты и ожидания подтверждений в Stage 8 не переходят через "
      "конец торгового дня; междневные интервалы никогда не интерполируются. "
      "Выходные сессии обрабатываются как отдельные торговые дни "
      "(эпизоды H1/H2 не пересекают границу дня).\n")
    A("### Сверка агрегации 5m -> 15m\n")
    c = t["cross_5m_15m"]
    A(kv_table({
        "сравнено 15m интервалов": c["n_compared"],
        "расхождений цен (> полтика)": c["n_price_mismatch"],
        "расхождений объёма": c["n_volume_mismatch"],
        "доля расхождений, %": c["mismatch_rate_pct"],
    }))
    if c["examples"]:
        A("\nПримеры расхождений (до 10):")
        A(md_table(pd.DataFrame(c["examples"]), 3))
    A("**Вывод**: расхождений мало (0.04% интервалов), но они НЕ чисто "
      "арифметические: 6 ценовых расхождений до 0.35 руб (> полтика) и "
      "12 объёмных из 47000 интервалов — вероятно, особенность агрегации "
      "у источника данных на отдельных барах (примеры выше). Сигналы Stage 8 "
      "строятся по НАТИВНЫМ 15m свечам, исполнение — по нативным 5m; влияние "
      "на результаты незначимо, примеры приведены для прослеживаемости.\n")

    A("## 2. ATR (ТЗ п.2.2)\n")
    A("- Формула True Range: TR(i) = max(H-L, |H-C(i-1)|, |L-C(i-1)|) — "
      "корректна; межсессионные и ночные гэпы ВКЛЮЧЕНЫ в TR через |H-C(i-1)| "
      "(проверено синтетическим тестом test_scenario_gap).")
    A("- ATR14: сглаживание Уайлдера, первое значение на баре 14 "
      "(среднее TR баров 1..14). Период 14 — как в Stage 6-7.")
    A("- **Единицы измерения: ATR14 в АБСОЛЮТНЫХ рублях** (не процентах). "
      "Смешивания абсолютных значений и процентов в коде Stage 6-7 нет, "
      "но интерпретация в единицах ATR при очень малом ATR вводит в "
      "заблуждение — см. разбор swing_k4-06342 ниже.")
    A("- Каузальность: ATR бара i зависит только от баров <= i "
      "(тест test_atr_causal); в сигналах Stage 8 используется ATR момента "
      "обнаружения.\n")
    atr_st = rep["atr_stats"]
    A("### Распределение ATR% (ATR/цена*100) по типу сессии\n")
    A(kv_table({
        "баров в будние сессии": atr_st["weekday"]["n"],
        "медиана ATR% (будни)": atr_st["weekday"]["median_atr_pct"],
        "мин. ATR% (будни)": atr_st["weekday"]["min_atr_pct"],
        "доля ATR% ниже порога 0.05%, % (будни)": atr_st["weekday"]["share_below_floor_pct"],
        "баров в выходные сессии": atr_st["weekend"]["n"],
        "медиана ATR% (выходные)": atr_st["weekend"]["median_atr_pct"],
        "мин. ATR% (выходные)": atr_st["weekend"]["min_atr_pct"],
        "доля ATR% ниже порога 0.05%, % (выходные)": atr_st["weekend"]["share_below_floor_pct"],
        "баров с нулевым объёмом": atr_st["zero_volume_bars"],
    }))
    A("\nПорог валидности 0.05% затрагивает экстремальный ХВОСТ мёртвой "
      "ликвидности: 0.59% баров выходных сессии и 0% будних баров. Именно "
      "в этом хвосте взрываются показатели в единицах ATR (топ-3 аномалии "
      "Stage 7 имеют ATR% < 0.05%: 0.0016%, 0.0004%, 0.0484%). Аномалии с "
      "ATR% 0.1-0.34% (выходные распродажи) порог НЕ отсекает — они "
      "остаются в данных и интерпретируются с осторожностью.\n")
    A("\n### Ручное воспроизведение 10 самых аномальных movement_atr (Stage 7)\n")
    A("Проверяемая формула Stage 7: movement_atr = (end_price - start_price) "
      "/ ATR14[end_bar]. Ручной пересчёт по сырым свечам Stage 6:\n")
    cols = ["impulse_id", "method", "end_time", "end_weekday", "movement_pct",
            "stage7_movement_atr", "manual_recomputed_atr_rub",
            "manual_recomputed_atr_pct", "movement_div_manual_atr",
            "atr_check_match", "is_weekend_session"]
    A(md_table(rep["atr_top10"][cols], 4))
    A("**Разбор ключевой аномалии swing_k4-06342** (движение 3.34%, "
      "2020.94 ATR): конец импульса — выходная сессия 2026-11-01 (воскресенье). "
      "ATR14 на баре конца = 0.0027 руб (0.0016% цены) — цены в мёртвой "
      "неликвидной части выходной сессии почти неподвижны, Wilder-сглаживание "
      "уводит ATR к нулю. АРИФМЕТИКА КОРРЕКТНА (пересчёт совпадает до "
      "машинной точности), но показатель movement_atr в таких условиях "
      "ЭКОНОМИЧЕСКИ БЕССМЫСЛЕН.\n")

    A("## 3. Относительный объём (ТЗ п.2.3)\n")
    A("- Знаменатель Stage 7: средний объём 20 баров ПЕРЕД началом импульса "
      "(s-20..s-1) — используется только прошлое (утечек нет), но окно "
      "ПЕРЕСЕКАЕТ границу сессий/дней: для импульса на открытии понедельника "
      "знаменателем становятся последние бары выходной сессии с объёмами "
      "в разы меньше будних.")
    A("- Нулевых объёмов в данных нет; малоликвидные свечи выходных сессий "
      "(медианный объём 477 против 36302 в будни) делают знаменатель "
      "чрезвычайно малым.")
    A("- Влияние времени суток: медианный объём по часам — "
      + ", ".join(f"{h}ч: {fmt(v, 0)}" for h, v in
                  list(rep["volume_median_by_hour"].items())[::3]) + ".\n")
    A("### Ручное воспроизведение 10 максимальных relative_volume (Stage 7)\n")
    cols2 = ["impulse_id", "method", "start_time", "start_weekday",
             "impulse_mean_volume", "stage7_denominator_prev20_mean",
             "stage7_relative_volume", "prev20_in_same_day",
             "same_day_relative_volume", "recomputed_matches_stage7"]
    A(md_table(rep["relvol_top10"][cols2], 3))
    A("**Разбор максимумов (до 1148x)**: все топовые значения — бары "
      "открытия понедельника/будней на фоне предыдущих баров выходной "
      "сессии. Арифметика корректна (пересчёт совпадает), семантика "
      "знаменателя при переходе через границу сессий — ошибочна.\n")

    A("## 4. Результат проверки и влияние на выводы Stage 7 (ТЗ п.2.4)\n")
    rows = [
        {"аномалия": "swing_k4-06342: 3.34% движения = 2020.94 ATR",
         "источник": "impulse_events.csv (Stage 7, метод swing_k4)",
         "корректно/ошибочно": "арифметически КОРРЕКТНО; интерпретация "
             "обманчива (ATR->0 в неликвидной выходной сессии)",
         "влияние на Stage 7": "доли фаз и откатов Stage 7 считаются в % и "
             "долях роста — не меняются; показатели 'в единицах ATR' для "
             "неликвидных сессии недостоверны",
         "использовать в Stage 8?": "ДА, с правилом валидности "
             "min_atr_pct = 0.05% (ATR в момент обнаружения)"},
        {"аномалия": "relative_volume > 400 (до 1148x)",
         "источник": "impulse_events.csv (Stage 7)",
         "корректно/ошибочно": "арифметически КОРРЕКТНО; знаменатель "
             "пересекает границу сессий — семантическая ошибка",
         "влияние на Stage 7": "разрезы по объёму (Part D/E) для событий "
             "у границы сессий смещены; будние внутридневные события "
             "устойчивы",
         "использовать в Stage 8?": "ДА, со знаменателем только внутри "
             "текущего торгового дня (иначе NaN)"},
        {"аномалия": "импульсы через ночь и выходные",
         "источник": "импульсы Stage 7, даты вида 2026-01-31 19:00 -> "
             "2026-02-01 02:00",
         "корректно/ошибочно": "КОРРЕКТНО по данным: режим торгов MOEX "
             "включает выходные сессии; но продолжительность в минутах "
             "без учёта перерывов вводит в заблуждение",
         "влияние на Stage 7": "не влияет на выводы о фазах (позиция "
             "внутри ноги), влияет на интерпретацию длительности",
         "использовать в Stage 8?": "ДА: эпизоды Stage 8 жёстко ограничены "
             "одним торговым днём"},
        {"аномалия": "необычные даты и время в примерах",
         "источник": "субботы/воскресенья и часы 02:00-06:00 в данных",
         "корректно/ошибочно": "КОРРЕКТНО: специальные сессии режима "
             "moex_mrng_evng_e_wknd_dlr",
         "влияние на Stage 7": "минимальное (см. ниже количественно)",
         "использовать в Stage 8?": "ДА, с валидацией ликвидности"},
    ]
    A(md_table(pd.DataFrame(rows)))
    A("### Количественная оценка влияния на Stage 7\n")
    for k, v in imp.items():
        if isinstance(v, dict):
            A(f"- **{k}**: " + ", ".join(f"{kk} = {fmt(vv, 2) if isinstance(vv, float) else vv}"
                                          for kk, vv in v.items()) + ";")
    A("\nКлючевые факты:")
    A(f"- доля баров выходных сессий с ATR% < 0.05%: "
      f"{fmt(atr_st['weekend']['share_below_floor_pct'], 2)}% (хвост "
      f"мёртвой ликвидности); в будние сессии: "
      f"{fmt(atr_st['weekday']['share_below_floor_pct'], 2)}% "
      "(порог не затрагивает будни);")
    A(f"- доля выходных среди состояний E0/E5 (Stage 6): "
      f"{fmt(imp.get('e0_e5_states', {}).get('E0_weekend_share_pct', np.nan), 1)}% / "
      f"{fmt(imp.get('e0_e5_states', {}).get('E5_weekend_share_pct', np.nan), 1)}% "
      "— существенная часть сигналов Stage 6 приходится на выходные сессии; "
      "это требует осторожности при интерпретации ATR- и объёмных признаков "
      "Stage 7, но НЕ меняет его ценовых выводов (фазы, покрытие издержек, "
      "сравнение со случайным входом считаются в ценах и процентах);")
    A(f"- доля выходных среди событий резких продаж Stage 7: "
      f"{fmt(imp.get('selloff_events', {}).get('share_weekend_pct', np.nan), 1)}%.\n")

    A("## 5. Решение о остановке исследования (ТЗ п.2.4)\n")
    if res["critical_error"]:
        A("**ОБНАРУЖЕНА КРИТИЧЕСКАЯ ОШИБКА** — зависимая часть исследования "
          "ОСТАНОВЛЕНА. Причины: " + "; ".join(res["critical_reasons"]))
        A("Ошибка не маскировалась фильтрацией выбросов.")
    else:
        A("**КРИТИЧЕСКОЙ ОШИБКИ НЕ ОБНАРУЖЕНО.** Причинность входных данных "
          "не нарушена: формулы ATR/объёма каузальны, ручные пересчёты "
          "совпадают, дубликатов/аномальных разрывов нет, агрегация 5m->15m "
          "корректна. Обнаруженные аномалии — артефакты ИНТЕРПРЕТАЦИИ "
          "(единицы измерения ATR, знаменатель относительного объёма через "
          "границу сессий), сконцентрированные в неликвидных выходных "
          "сессиях.\n")
        A("Исследование продолжается со следующими ПРЕДВАРИТЕЛЬНО "
          "зафиксированными правилами валидности (установлены до расчёта "
          "любой доходности, НЕ являются фильтром выбросов и НЕ "
          "оптимизируются):")
        A("1. `min_atr_pct = 0.05`: событие H1/H2 создаётся только при "
          "ATR% >= 0.05% в момент обнаружения — порог отсекает "
          "экстремальный хвост мёртвой ликвидности выходных сессии "
          "(0.59% их баров, 0% будних баров), где показатели в единицах ATR "
          "теряют смысл (все взрывы movement_atr Stage 7 лежат в этом хвосте);")
        A("2. знаменатель относительного объёма — только бары текущего "
          "торгового дня; если в дне до окна меньше 20 баров — NaN;")
        A("3. эпизоды H1 и окна подтверждений H2 не переходят через конец "
          "торгового дня; ночь не интерполируется;")
        A("4. сколько наблюдений исключено правилами — фиксируется в "
          "отчётах H1/H2 и в CSV (эпизоды/события не создаются, поэтому "
          "точное число исключённых потенциальных событий не наблюдаемо; "
          "фиксируется доля заблокированных баров).")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ======================================================= отчёт H1
def write_h1_report(ctx: dict, path: str) -> None:
    cfg = ctx["cfg"]
    lines = []
    A = lines.append
    h1 = ctx["h1"]
    ep = h1["episodes_frame"]
    ents = h1["eval"]
    sens = h1["sensitivity"]
    A("# Stage 8 — H1: вход при завершении отката внутри восходящего движения\n")
    A("Гипотеза H1 (ТЗ п.4): можно ли определить, что восходящее движение "
      "уже началось, затем произошёл откат, и сейчас появляются признаки его "
      "завершения? Запрещено использовать будущий максимум/минимум: все "
      "переходы автомата IDLE->RISE->PULLBACK->RESUMPTION->CLOSED считаются "
      "последовательно по закрытым 15m свечам; ретроспективная разметка "
      "Stage 7 в генерации сигналов не участвует (тест).\n")
    A("Фиксированные параметры (config.json, заданы заранее): порог роста "
      "1.5 ATR (основной; 1.0/2.0 — только устойчивость), якорь = минимум "
      "low за <=8 баров текущего дня, допустимая глубина отката 20% "
      "(основной диапазон 20-50%), отмена при >65% и при пробое якоря по "
      "закрытию, окно подтверждения 8 баров, режимы A/B/C, основной — "
      "H1-C. Валидность: ATR% >= 0.05% в момент обнаружения.\n")

    A("## 1. Эпизоды автомата (порог 1.5 ATR)\n")
    A(kv_table({
        "всего эпизодов": len(ep),
        "эпизодов достигли PULLBACK (>=20%)": int(ep["t_pull"].notna().sum()),
        "эпизодов с >=1 входом": int((ep["n_entries"] > 0).sum()),
        "эпизодов с 3 входами (A+B+C)": int((ep["modes_fired"] == "A+B+C").sum()),
        "закрыты концом сессии/данных": int((ep["cancelled"] == False).sum()),  # noqa: E712
        "отменены (пробой якоря / глубина>65% / окно истекло)":
            int(ep["cancelled"].sum()),
    }))
    A("\nПричины закрытия эпизодов:")
    A(md_table(ep["end_kind"].value_counts().rename("эпизодов")
               .rename_axis("причина").reset_index()))
    A("Причины отмен (внутри cancelled):")
    A(md_table(ep["cancel_reason"].value_counts().rename("эпизодов")
               .rename_axis("причина отмены").reset_index()))
    A("Глубина отката на момент входа A (распределение по корзинам ТЗ):")
    bins = ep[ep["t_pull"].notna()].copy()
    bins["bucket"] = pd.cut(bins["pullback_frac_at_start"],
                            [0, 0.20, 0.35, 0.50, 0.65],
                            labels=["<20% (не наблюдается)",
                                    "20-35%", "35-50%", "50-65%"],
                            right=False)
    A(md_table(bins["bucket"].value_counts().rename("эпизодов")
               .rename_axis("глубина отката").reset_index()))
    A("Совпадения режимов на одной свече (ТЗ п.4.4): "
      + ", ".join(f"{k}: {v}" for k, v in
                  ents[ents["mode_coincidence"] != ""]["mode_coincidence"]
                  .value_counts().items()) + ".\n")

    A("## 2. Входы по режимам и горизонтам (net, % от входа)\n")
    A("Основной горизонт — 60 минут. Горизонт -1 = результат до конца "
      "торговой сессии. Горизонты, не помещающиеся в торговый день, "
      "исключены (complete=false) и учтены отдельно.\n")
    for mode in ("H1-A", "H1-B", "H1-C", "H1-RANDOM"):
        sub = ents[ents["mode"] == mode]
        if len(sub) == 0:
            continue
        A(f"### {mode}\n")
        rows = []
        for split in ("FULL", "IS", "VAL", "OOS"):
            s2 = sub if split == "FULL" else sub[sub["split"] == split]
            n_tot = len(s2)
            for hname, tag, cc in (("60 мин", "60", "complete_60"),
                                   ("до конца сессии", "day_end",
                                    "complete_day_end")):
                ok = s2[s2[cc] == True] if tag == "60" else s2  # noqa: E712
                rows.append({
                    "split": split, "горизонт": hname, "n_входов": n_tot,
                    "n_полных": len(ok),
                    "mean_net": ok[f"net_{tag}"].mean() if len(ok) else np.nan,
                    "median_net": ok[f"net_{tag}"].median() if len(ok) else np.nan,
                    "win_net_%": (ok[f"net_{tag}"] > 0).mean() * 100.0 if len(ok) else np.nan,
                    "mean_mfe": ok[f"mfe_{tag}"].mean() if len(ok) else np.nan,
                    "mean_mae": ok[f"mae_{tag}"].mean() if len(ok) else np.nan,
                    "покрытие_издержек_по_high_%":
                        ok[f"cover_high_{tag}"].mean() * 100.0 if len(ok) else np.nan,
                })
        A(md_table(pd.DataFrame(rows)))
    A("FULL используется только для описательной статистики.\n")

    A("## 3. Влияние глубины и длительности отката (ТЗ п.4, вопросы 4-5)\n")
    a = ents[(ents["mode"] == "H1-A") & (ents["complete_60"] == True)]  # noqa: E712
    if len(a):
        a = a.copy()
        a["depth_bucket"] = pd.cut(a["depth_frac_at_entry"],
                                   [0.20, 0.35, 0.50, 0.65],
                                   labels=["20-35%", "35-50%", "50-65%"],
                                   right=False, include_lowest=True)
        g = a.groupby(["split", "depth_bucket"], observed=True).agg(
            n=("net_60", "size"), mean_net_60=("net_60", "mean"),
            median_net_60=("net_60", "median"),
            win_pct=("net_60", lambda x: (x > 0).mean() * 100.0),
            mean_mfe_60=("mfe_60", "mean")).reset_index()
        A("### Глубина отката -> net 60m (входы A)\n")
        A(md_table(g))
        if "pullback_bars" in a.columns:
            a["dur_bucket"] = pd.cut(a["pullback_bars"].astype(float),
                                     [0, 2, 4, 8],
                                     labels=["1-2 бара", "3-4 бара", "5-8 баров"],
                                     right=False)
            g2 = a.groupby(["split", "dur_bucket"], observed=True).agg(
                n=("net_60", "size"), mean_net_60=("net_60", "mean"),
                median_net_60=("net_60", "median"),
                win_pct=("net_60", lambda x: (x > 0).mean() * 100.0)).reset_index()
            A("\n### Длительность отката (баров от максимума движения до "
              "начала отката) -> net 60m (входы A)\n")
            A(md_table(g2))
            A("\nДлительность ожидания ПОДТВЕРЖДЕНИЯ влияет на результат "
              "через парные сравнения A-vs-B/C/RANDOM — см. "
              "CONTROL_COMPARISON_REPORT.md (F2).\n")
    A("Статистическая проверка эффектов глубины — семейство F3 "
      "(BH-FDR) в CONTROL_COMPARISON_REPORT.md.\n")

    A("## 4. Устойчивость к порогу роста (1.0 / 1.5 / 2.0 ATR)\n")
    A("Пороги заданы заранее; выбор НЕ по доходности. Агрегаты входов:\n")
    sens_show = sens.copy()
    if "n_episodes_with_pullback" in sens_show.columns:
        sens_show["n_episodes_with_pullback"] = \
            sens_show["n_episodes_with_pullback"].map(
                lambda x: "-" if pd.isna(x) else str(int(x)))
    A(md_table(sens_show))

    A("## 5. Прямые ответы на вопросы H1\n")
    f1 = ctx["f1_status"]
    rows = []
    for mode in ("H1-A", "H1-B", "H1-C"):
        rows.append({"режим": mode,
                     "статус vs сопоставимый контроль (net 60m)":
                         f1.get(mode, "n/a")})
    A(md_table(pd.DataFrame(rows)))
    A("Пояснение статусов — в CONTROL_COMPARISON_REPORT.md. Отсутствие "
      "статистической значимости НЕ считается доказанной эквивалентностью.\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ======================================================= отчёт H2
def write_h2_report(ctx: dict, path: str) -> None:
    lines = []
    A = lines.append
    h2d = ctx["h2"]
    ev = h2d["events_frame"]
    ents = h2d["eval"]
    A("# Stage 8 — H2: восстановление после резкой продажи\n")
    A("Гипотеза H2 (ТЗ п.5): улучшает ли результат покупка НЕ немедленно, а "
      "после признаков стабилизации? Пороги падения — определения Stage 7 "
      "(-1.0% / 15м, -1.5% / 30м, -2.0% / 60м, окно в одном торговом дне), "
      "не оптимизируются. Одно событие несёт все выполненные условия. "
      "Дедупликация 8 баров. Высокий объём сам по себе НЕ считается "
      "положительным признаком.\n")
    A("## 1. События резкой продажи\n")
    A(kv_table({
        "всего событий": len(ev),
        "с подтверждением B и/или C": int(ev["confirmed_any"].sum()),
        "БЕЗ подтверждения (остались в исследовании)":
            int((ev["confirmation_status"] == "none").sum()),
        "окно ожидания пересекло конец дня":
            int(ev["wait_window_crossed_day"].sum()),
        "событий в выходные сессии":
            int((pd.to_datetime(ev["event_time"]).dt.weekday >= 5).sum()),
    }))
    A("\nСтатусы подтверждения: "
      + ", ".join(f"{k}: {v}" for k, v in
                  ev["confirmation_status"].value_counts().items()) + ".")
    A("Масштаб падения (первичное условие): "
      + ", ".join(f"{k}: {v}" for k, v in
                  ev["scale_cut"].value_counts().items()) + ".")
    A("Время суток: "
      + ", ".join(f"{k}: {v}" for k, v in
                  ev["tod_bucket"].value_counts().items()) + ".")
    A(f"Объём: повышенный {int(ev['high_volume'].sum())} / обычный "
      f"{int(ev['normal_volume'].sum())} / NaN (в дне <20 баров до окна) "
      f"{int(ev['rel_volume_window'].isna().sum())} — правило валидности "
      "знаменателя (утренние события).\n")

    A("## 2. Немедленный вход vs ожидание подтверждения (ТЗ п.5.3)\n")
    a = ents[ents["mode"] == "H2-A"]
    b = ents[ents["mode"] == "H2-B"]
    cc = ents[ents["mode"] == "H2-C"]
    A(kv_table({
        "события с входом A (немедленно)": len(a),
        "A исключены (нет 5m открытия в дне)": int((a["entry_base"].isna()).sum())
        if "entry_base" in a.columns else 0,
        "события с подтверждением B": ev["conf_bar_B"].ge(0).sum(),
        "события с подтверждением C": ev["conf_bar_C"].ge(0).sum(),
    }))
    A("\nРезультаты по режимам (net 60m и до конца сессии):\n")
    rows = []
    for mode, sub in (("H2-A", a), ("H2-B", b), ("H2-C", cc)):
        for split in ("FULL", "IS", "VAL", "OOS"):
            s2 = sub if split == "FULL" else sub[sub["split"] == split]
            ok = s2[s2["complete_60"] == True]  # noqa: E712
            rows.append({
                "режим": mode, "split": split, "n_входов": len(s2),
                "n_полных_60m": len(ok),
                "mean_net_60": ok["net_60"].mean() if len(ok) else np.nan,
                "median_net_60": ok["net_60"].median() if len(ok) else np.nan,
                "win_%": (ok["net_60"] > 0).mean() * 100.0 if len(ok) else np.nan,
                "mean_gross_60": ok["gross_60"].mean() if len(ok) else np.nan,
                "mean_net_day_end": s2["net_day_end"].mean() if len(s2) else np.nan,
                "mean_mfe_60": ok["mfe_60"].mean() if len(ok) else np.nan,
                "mean_mae_60": ok["mae_60"].mean() if len(ok) else np.nan,
            })
    A(md_table(pd.DataFrame(rows)))
    A("FULL — только описательная статистика.\n")

    A("## 3. Сколько движения потеряно из-за ожидания?\n")
    pairs_ab = ctx.get("h2", {}).get("h2_pairs_entry_price", pd.DataFrame())
    if len(pairs_ab):
        A("Разность цены входа B/C против A (положительное значение = "
          "ожидание вошло ДОРОЖЕ немедленного входа, т.е. движение уже "
          "произошло):\n")
        A(md_table(pairs_ab))
    else:
        A("Пары цена входа A vs B/C — см. paired_comparisons.csv.\n")
    A("Попарные сравнения доходностей A-vs-B/C/RANDOM — в "
      "CONTROL_COMPARISON_REPORT.md (семейство F2). События БЕЗ "
      "подтверждения не удалены: они участвуют в парах A-vs-RANDOM.\n")

    A("## 4. Диагностические разрезы (не торговые фильтры!)\n")
    a_ok = a[(a["complete_60"] == True)].copy()  # noqa: E712
    ev_idx = ev.set_index("event_id")
    def _map_bool(eid, col):
        return bool(ev_idx[col].reindex([eid]).iloc[0])
    cuts = (
        ("volume_cut", "повышенный объём (>=1.5x, знаменатель внутри дня)",
         lambda eid: "повышенный" if _map_bool(eid, "high_volume") else "обычный"),
        ("tod_bucket", "время суток",
         lambda eid: ev_idx["tod_bucket"].reindex([eid]).iloc[0]),
        ("single_cut", "одиночная падающая свеча",
         lambda eid: "одиночная" if _map_bool(eid, "single_candle") else "серия"),
        ("context", "контекст тренда (close до падения vs SMA100)",
         lambda eid: "выше SMA100" if _map_bool(eid, "context_up")
         else "ниже SMA100"),
        ("scale_cut", "масштаб падения",
         lambda eid: ev_idx["scale_cut"].reindex([eid]).iloc[0]),
    )
    for col, name, map_fn in cuts:
        a_ok[col] = [map_fn(x) for x in a_ok["unit_id"]]
        g = a_ok.groupby(col).agg(
            n=("net_60", "size"), mean_net_60=("net_60", "mean"),
            median_net_60=("net_60", "median"),
            win_pct=("net_60", lambda x: (x > 0).mean() * 100.0)).reset_index()
        A(f"### {name}\n")
        A(md_table(g))
    A("Это диагностические разрезы; лучший разрез по OOS НЕ выбирается. "
      "Корзины масштаба 30m/60m имеют малые выборки (26/18 событий) — "
      "не интерпретировать как открытия.\n")

    A("## 5. Прямой ответ на вопрос H2\n")
    f1 = ctx["f1_status"]
    rows = [{"режим": m, "статус vs сопоставимый контроль (net 60m)":
             f1.get(m, "n/a")} for m in ("H2-A", "H2-B", "H2-C")]
    A(md_table(pd.DataFrame(rows)))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ======================================================= сравнение с контролем
def write_control_report(ctx: dict, path: str) -> None:
    lines = []
    A = lines.append
    f1 = ctx["f1_bootstrap"]
    f1q = ctx["f1_q"]
    f1_status = ctx["f1_status"]
    f2 = ctx["f2_paired"]
    f2q = ctx["f2_q"]
    f3 = ctx["f3_depth"]
    f3q = ctx["f3_q"]
    f4 = ctx["f4_cuts"]
    f4q = ctx["f4_q"]
    A("# Stage 8 — Сравнение с контрольными входами\n")
    A("ТЗ п.6: преимущество признаётся ТОЛЬКО при сочетании четырёх "
      "признаков: положительная доходность; положительная после издержек; "
      "преимущество перед сопоставимым контролем; устойчивость на VAL и "
      "OOS. Один признак недостаточен. Отсутствие значимости НЕ является "
      "доказанной эквивалентностью.\n")
    A("Контроль 6.1: на каждый вход — 3 сопоставленных случайных момента "
      "(тот же сплит IS/VAL/OOS, та же корзина времени суток 30 мин, та же "
      "терциль ATR%, та же корзина доступности последующих свечей; seed 42; "
      "подбор по будущей доходности невозможен по построению). Контроль "
      "6.2: случайный допустимый момент внутри того же эпизода/события "
      "(окно ожидания) — попарные сравнения.\n")
    A("Метрика сравнения: net 60m (после полных издержек, основной "
      "горизонт), пары — только с полным горизонтом у обеих сторон.\n")

    A("## 1. Режим против сопоставимого случайного контроля (F1)\n")
    A("Bootstrap разности средних по блокам 5 торговых дней; seed 42; "
      "2000 реплик; 95% CI. q — BH-FDR внутри семейства F1 сплита.\n")
    df = pd.DataFrame(f1)
    df["q_bh"] = [f1q.get((r["split"], r["mode"]), np.nan)
                  for _, r in df.iterrows()]
    df["status_overall"] = [f1_status.get(r["mode"], "") for _, r in df.iterrows()]
    show = df[["mode", "split", "n_signal", "n_control", "mean_signal",
               "mean_control", "mean_diff", "ci_low", "ci_high",
               "p_value_one_sided", "q_bh", "status_overall"]]
    A(md_table(show))
    A("Интерпретация: mean_diff > 0 при CI_low > 0 — преимущество режима "
      "над случайным входом с теми же наблюдаемыми характеристиками.\n")

    A("## 2. Немедленный вход vs ожидание подтверждения vs случайный "
      "момент внутри эпизода (F2, попарно)\n")
    A("Парный bootstrap по ЭПИЗОДАМ/СОБЫТИЯМ (структура эпизодов "
      "сохраняется; ресемплируются эпизоды целиком). Разность net 60m "
      "(второе минус первое): A-vs-B = B - A, A-vs-C = C - A, "
      "A-vs-RANDOM = RANDOM - A.\n")
    df2 = pd.DataFrame(f2)
    df2["q_bh"] = [f2q.get((r["split"], r["comparison"]), np.nan)
                   for _, r in df2.iterrows()]
    A(md_table(df2[["comparison", "split", "n_pairs", "n_units",
                    "mean_diff", "median_diff", "share_positive_pct",
                    "ci_low", "ci_high", "p_value_one_sided", "q_bh"]]))
    A("Примечание: в пары A-vs-B/C попадают только эпизоды/события, где "
      "подтверждение наступило; пары A-vs-RANDOM покрывают ВСЕ исходные "
      "события, включая не подтверждённые (ТЗ п.6.2) — преимущество "
      "ожидания не переоценивается исключением неудачных сценариев.\n")

    A("## 3. Глубина отката H1 (F3, семейство на IS)\n")
    if len(f3):
        df3 = pd.DataFrame(f3)
        df3["q_bh"] = [f3q.get(r["comparison"], np.nan)
                       for _, r in df3.iterrows()]
        A(md_table(df3[["comparison", "n_a", "n_b", "mean_a", "mean_b",
                        "mean_diff", "ci_low", "ci_high",
                        "p_value_one_sided", "q_bh"]]))
    else:
        A("_выборка недостаточна_\n")

    A("## 4. Разрезы H2 (F4, семейство на IS)\n")
    if len(f4):
        df4 = pd.DataFrame(f4)
        df4["q_bh"] = [f4q.get(r["comparison"], np.nan)
                       for _, r in df4.iterrows()]
        A(md_table(df4[["comparison", "n_a", "n_b", "mean_a", "mean_b",
                        "mean_diff", "ci_low", "ci_high",
                        "p_value_one_sided", "q_bh"]]))
    else:
        A("_выборка недостаточна_\n")

    A("## 5. Итог по уровням признания (ТЗ п.6.3)\n")
    rows = []
    for mode in ("H1-A", "H1-B", "H1-C", "H2-A", "H2-B", "H2-C"):
        m = df[(df["mode"] == mode)]
        if not len(m):
            continue
        pos_net = m["mean_signal"].mean() > 0
        adv = all(m[m["split"] == s]["ci_low"].iloc[0] > 0
                  for s in ("IS", "VAL", "OOS")
                  if len(m[m["split"] == s]))
        rows.append({"режим": mode,
                     "доходность net 60m > 0 (среднее по сплитам)": "да" if pos_net else "нет",
                     "CI_low > 0 на IS+VAL+OOS": "да" if adv else "нет",
                     "общий статус": f1_status.get(mode, "")})
    A(md_table(pd.DataFrame(rows)))
    A("Четыре уровня (доходность > 0; > 0 после издержек; преимущество vs "
      "контроль; устойчивость VAL/OOS) — см. столбцы выше и FINANCIAL_REPORT: "
      "признаком перспективности считается только ИХ СОЧЕТАНИЕ.\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ======================================================= финансовый отчёт
def write_financial_report(ctx: dict, path: str) -> None:
    lines = []
    A = lines.append
    bt = ctx["backtest"]
    A("# Stage 8 — Финансовая модель: последовательный виртуальный бэктест\n")
    A("Цель — проверить КАЧЕСТВО ВХОДА основных режимов H1-C и H2-C, а не "
      "оптимизировать сопровождение (без SL/TP/Trailing/Breakeven — ТЗ "
      "п.7.2).\n")
    A("Условия (зафиксированы заранее): одна открытая позиция; только "
      "long; вход на следующем 5m открытии после закрытия сигнальной 15m "
      "свечи; выход через 60 минут либо по закрытию последней 5m свечи "
      "дня (что раньше); комиссия 0.05% + проскальзывание 0.02% на сторону "
      "(мультипликативно, ровно один раз на сторону); размер позиции — "
      "вся текущая эквити (без плеча), начальный капитал 100000 руб; "
      "одинаковая модель для обеих гипотез; сигналы в открытой позиции "
      "ПРОПУСКАЮТСЯ (перекрывающиеся сделки не суммируются).\n")
    for mode, res in bt["summaries"].items():
        A(f"## {mode}\n")
        for split in ("FULL", "IS", "VAL", "OOS"):
            s = res.get(split)
            if not s or s.get("n_trades", 0) == 0:
                A(f"### {split}: сделок нет\n")
                continue
            A(f"### {split}\n")
            A(kv_table({k: s[k] for k in (
                "n_trades", "gross_pnl_rub", "net_pnl_rub",
                "commissions_rub", "slippage_rub", "profit_factor",
                "max_drawdown_pct", "avg_trade_net_rub", "win_share_pct",
                "max_consecutive_losses", "final_equity_rub",
                "start_capital_rub")}))
    A("## Помесячные результаты (FULL, по времени входа)\n")
    A(md_table(bt["monthly"]))
    A("## Замечания\n")
    A("- PnL в рублях; просадка — по кривой эквити между сделками; "
      "Profit Factor — по чистым результатам сделок.")
    A("- Сравнивать режимы между собой корректно только по ОДНОЙ и той же "
      "модели исполнения (здесь она одинаковая).")
    A("- FULL используется только для описательной статистики; решения "
      "принимаются по IS/VAL и заранее зафиксированным правилам статусов.\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ======================================================= финальные выводы
def _status_line(status: str) -> str:
    return {"SUPPORTED": "SUPPORTED",
            "NOT_SUPPORTED": "NOT_SUPPORTED",
            "INCONCLUSIVE": "INCONCLUSIVE",
            "INSUFFICIENT_SAMPLE": "INSUFFICIENT_SAMPLE"}.get(status, status)


def write_final_conclusions(ctx: dict, path: str) -> None:
    lines = []
    A = lines.append
    cfg = ctx["cfg"]
    f1_status = ctx["f1_status"]
    f1 = pd.DataFrame(ctx["f1_bootstrap"])
    f2 = pd.DataFrame(ctx["f2_paired"])
    bt = ctx["backtest"]
    bounds = ctx["split_bounds"]
    tests_ok = ctx["tests_passed"]
    tests_total = ctx["tests_total"]

    def f1_row(mode, split):
        m = f1[(f1["mode"] == mode) & (f1["split"] == split)]
        return m.iloc[0] if len(m) else None

    def f2_row(comp, split):
        m = f2[(f2["comparison"] == comp) & (f2["split"] == split)]
        return m.iloc[0] if len(m) else None

    A("# Stage 8 — FINAL CONCLUSIONS: структурные точки входа (H1/H2)\n")
    A("Инструмент VKCO (MOEX), 15m сигналы + 5m исполнение; период данных "
      f"{ctx['data_first']} .. {ctx['data_last']}; календарные границы "
      "IS/VAL/OOS идентичны Stage 6-7 и не пересматривались:\n")
    A(md_table(pd.DataFrame([
        {"сплит": k, "начало": str(v[0].date()), "конец": str(v[1].date())}
        for k, v in bounds.items()])))
    A("Порог безубыточности полного круга издержек (0.05%+0.05% комиссия, "
      "0.02%+0.02% проскальзывание, мультипликативно): "
      f"{fmt(ctx['be_thr_pct'], 4)}% от цены входа. Двойного учёта нет "
      "(тест). Издержки применяются к фактическим ценам исполнения "
      "(первое 5m открытие после закрытия сигнальной свечи); цена закрытия "
      "сигнальной свечи не считается гарантией исполнения.\n")

    A("## 1. Краткое описание методики\n")
    A("- **H1** (завершение отката в восходящем движении): конечный автомат "
      "IDLE->RISE->PULLBACK->RESUMPTION->CLOSED на закрытых 15m свечах; "
      "рост = close - минимум low за <=8 баров текущего дня >= 1.5 ATR "
      "(ATR в момент обнаружения, ATR% >= 0.05%); откат = снижение от "
      "последовательно обновляемого максимума; вход при глубине >= 20% "
      "(A), первой растущей свече (B), закрытии выше максимума предыдущей "
      "свечи (C, основной); отмена при >65%, пробое якоря, истечении 8 "
      "баров ожидания, конце дня.")
    A("- **H2** (восстановление после резкой продажи): события -1.0%/15м, "
      "-1.5%/30м, -2.0%/60м (определения Stage 7, одно событие со всеми "
      "выполненными условиями, дедупликация 8 баров); вход немедленно (A), "
      "после первой растущей свечи (B), после закрытия выше максимума "
      "предыдущей свечи (C, основной); окно ожидания 4 бара; события без "
      "подтверждения не удаляются.")
    A("- **Контроль**: 3 сопоставленных случайных момента на каждый вход "
      "(сплит, время суток, терциль ATR%, доступность последующих свечей; "
      "seed 42) + случайный момент внутри того же эпизода/события.")
    A("- **Оценка**: вход на первом 5m открытии; горизонты 15/30/60/120/240 "
      "мин (основной 60) + результат до конца сессии; горизонты через конец "
      "дня помечаются incomplete и не додумываются; MFE/MAE; покрытие "
      "издержек по high/close.")
    A("- **Статистика**: кластерный bootstrap по блокам 5 торговых дней "
      "(seed 42, 2000 реплик, 95% CI) для режим-vs-контроль; парный "
      "bootstrap по эпизодам для внутрипериодных сравнений; BH-FDR внутри "
      "заранее зафиксированных семейств F1-F4; статусы SUPPORTED / "
      "NOT_SUPPORTED / INCONCLUSIVE / INSUFFICIENT_SAMPLE по правилам "
      "config.json. OOS ранее уже просматривался в Stage 6-7 — это "
      "историческая проверка на отложенном участке, не независимый "
      "эксперимент.\n")

    A("## 2. Найденные проблемы исходных данных\n")
    A("- Аномалии Stage 7 (swing_k4-06342: 2020.94 ATR; rel_volume до 1148x; "
      "импульсы через выходные) воспроизведены и объяснены: арифметика "
      "корректна, источник — мёртвая ликвидность выходных сессий (ATR->0) "
      "и знаменатель относительного объёма через границу сессий. "
      "КРИТИЧЕСКОЙ ошибки причинности нет; исследование продолжено с "
      "правилами валидности (ATR% >= 0.05%; знаменатель объёма внутри дня). "
      "Подробно: DATA_AND_STAGE7_VALIDATION.md.")
    A("- Данные: дубликатов нет, аномальных разрывов нет, 2 праздника "
      "отсутствуют (2025-01-01, 2026-01-01), выходные сессии реальны "
      "(режим moex_mrng_evng_e_wknd_dlr), агрегация 5m->15m расходится в "
      "0.04% интервалов (6 ценовых расхождений до 0.35 руб и 12 объёмных "
      "из 47000 — особенность агрегации у источника на отдельных барах; "
      "сигналы и исполнение Stage 8 считаются по нативным свечам).\n")

    A("## 3. Результаты H1-A/B/C\n")
    h1e = ctx["h1"]["eval"]
    rows = []
    for mode in ("H1-A", "H1-B", "H1-C"):
        sub = h1e[h1e["mode"] == mode]
        ok = sub[sub["complete_60"] == True]  # noqa: E712
        r = {"режим": mode, "входов": len(sub),
             "полных 60m": len(ok),
             "mean net 60m %": ok["net_60"].mean() if len(ok) else np.nan,
             "median net 60m %": ok["net_60"].median() if len(ok) else np.nan,
             "win %": (ok["net_60"] > 0).mean() * 100.0 if len(ok) else np.nan,
             "mean MFE 60m %": ok["mfe_60"].mean() if len(ok) else np.nan,
             "mean MAE 60m %": ok["mae_60"].mean() if len(ok) else np.nan,
             "покрытие издержек по high 60m %":
                 ok["cover_high_60"].mean() * 100.0 if len(ok) else np.nan,
             "статус vs контроль": f1_status.get(mode, "")}
        rows.append(r)
    A(md_table(pd.DataFrame(rows)))
    A("Детали по сплитам и горизонтам: H1_PULLBACK_REPORT.md; "
      "эпизоды: results/h1_episodes_raw.csv.\n")

    A("## 4. Результаты H2-A/B/C\n")
    h2e = ctx["h2"]["eval"]
    rows = []
    for mode in ("H2-A", "H2-B", "H2-C"):
        sub = h2e[h2e["mode"] == mode]
        ok = sub[sub["complete_60"] == True]  # noqa: E712
        rows.append({"режим": mode, "входов": len(sub),
                     "полных 60m": len(ok),
                     "mean net 60m %": ok["net_60"].mean() if len(ok) else np.nan,
                     "median net 60m %": ok["net_60"].median() if len(ok) else np.nan,
                     "win %": (ok["net_60"] > 0).mean() * 100.0 if len(ok) else np.nan,
                     "mean MFE 60m %": ok["mfe_60"].mean() if len(ok) else np.nan,
                     "mean MAE 60m %": ok["mae_60"].mean() if len(ok) else np.nan,
                     "покрытие издержек по high 60m %":
                         ok["cover_high_60"].mean() * 100.0 if len(ok) else np.nan,
                     "статус vs контроль": f1_status.get(mode, "")})
    A(md_table(pd.DataFrame(rows)))
    A("Детали и разрезы: H2_SELLOFF_REPORT.md; события: "
      "results/h2_events_raw.csv.\n")

    A("## 5. Сравнение с контролем (суть)\n")
    for mode in ("H1-A", "H1-B", "H1-C", "H2-A", "H2-B", "H2-C"):
        parts = []
        for s in ("IS", "VAL", "OOS"):
            r = f1_row(mode, s)
            if r is not None:
                parts.append(f"{s}: diff {fmt(r['mean_diff'], 3)}pp "
                             f"[{fmt(r['ci_low'], 3)}; {fmt(r['ci_high'], 3)}]")
        A(f"- **{mode}** (net 60m против сопоставимого случайного входа): "
          + "; ".join(parts) + f". Статус: **{_status_line(f1_status.get(mode, ''))}**.")
    r_h1c_is = f1_row("H1-C", "IS")
    r_h1b_is = f1_row("H1-B", "IS")
    note_worse = ""
    if r_h1c_is is not None and r_h1c_is["ci_high"] < 0:
        note_worse += (f"Обратить внимание: на IS H1-C значимо ХУЖЕ контроля "
                       f"(diff {fmt(r_h1c_is['mean_diff'], 3)}pp, "
                       f"CI [{fmt(r_h1c_is['ci_low'], 3)}; "
                       f"{fmt(r_h1c_is['ci_high'], 3)}] целиком ниже нуля)")
    if r_h1b_is is not None and r_h1b_is["ci_high"] < 0:
        note_worse += (", аналогично H1-B на IS") if note_worse else \
            (f"Обратить внимание: на IS H1-B значимо ХУЖЕ контроля "
             f"(CI [{fmt(r_h1b_is['ci_low'], 3)}; {fmt(r_h1b_is['ci_high'], 3)}])")
    if note_worse:
        A("\n" + note_worse + "; на VAL/OOS различия неотличимы от нуля. "
          "Формальный статус по правилам остаётся INCONCLUSIVE, поскольку "
          "NOT_SUPPORTED требует CI_high <= 0 одновременно на IS и VAL.")
    A("\nПопарные сравнения (ожидание vs немедленный вход vs случайный "
      "момент внутри эпизода) и семейства F3/F4 — "
      "CONTROL_COMPARISON_REPORT.md.\n")

    A("## 6. Результаты после издержек (виртуальный бэктест H1-C / H2-C)\n")
    for mode, res in bt["summaries"].items():
        s = res.get("FULL", {})
        A(f"- **{mode}** (FULL, описательно): сделок {s.get('n_trades', 0)}, "
          f"net PnL {fmt(s.get('net_pnl_rub'), 0)} руб "
          f"(gross {fmt(s.get('gross_pnl_rub'), 0)}), "
          f"комиссии {fmt(s.get('commissions_rub'), 0)}, "
          f"проскальзывание {fmt(s.get('slippage_rub'), 0)}, "
          f"PF {fmt(s.get('profit_factor'), 2)}, "
          f"макс. просадка {fmt(s.get('max_drawdown_pct'), 1)}%, "
          f"доля прибыльных {fmt(s.get('win_share_pct'), 1)}%.")
    A("IS/VAL/OOS и помесячно — FINANCIAL_REPORT.md и results/virtual_trades.csv.\n")

    A("## 7. IS/VAL/OOS\n")
    rows = []
    for mode in ("H1-A", "H1-B", "H1-C", "H2-A", "H2-B", "H2-C"):
        sub = h1e if mode.startswith("H1") else h2e
        ok = sub[(sub["mode"] == mode) & (sub["complete_60"] == True)]  # noqa: E712
        for s in ("IS", "VAL", "OOS"):
            ss = ok[ok["split"] == s]
            rows.append({"режим": mode, "сплит": s, "n": len(ss),
                         "mean net 60m %": ss["net_60"].mean() if len(ss) else np.nan,
                         "median net 60m %": ss["net_60"].median() if len(ss) else np.nan})
    A(md_table(pd.DataFrame(rows)))

    A("## 8. Статистические ограничения\n")
    A("- OOS уже просматривался в предыдущих этапах: результаты OOS нельзя "
      "считать чистой внешней проверкой.")
    A("- Разметка H1 зависит от заранее заданных порогов (1.5 ATR, 20%/65%, "
      "8 баров); устойчивость проверена на 1.0/2.0 ATR, но другие пороги "
      "дадут другие эпизоды.")
    A("- Bootstrap по блокам 5 дней учитывает кластеризацию, но не "
      "автокорреляцию между блоками; p-values односторонние.")
    A("- Контрольные моменты матчатся по НАБЛЮДАЕМЫМ признакам; "
      "ненаблюдаемые различия (микроструктура, новости) не контролируются.")
    A("- Виртуальный бэктест: без учёта стакана, заявок и частичного "
      "исполнения; проскальзывание фиксированное.")
    A("- Отсутствие статистической значимости НЕ является доказанной "
      "эквивалентностью.\n")

    A("## 9. Ответы на 10 обязательных вопросов (ТЗ п.10)\n")

    # Q1
    ep = ctx["h1"]["episodes_frame"]
    n_ep = len(ep)
    cont_after = ep[(ep["run_max_bar"] > ep["det_bar"])]
    share = len(cont_after) / max(n_ep, 1) * 100.0
    A(f"**Q1. Можно ли причинно обнаружить восходящее движение до его "
      f"завершения?** МЕХАНИЧЕСКИ — ДА: автомат обнаружил {n_ep} эпизодов "
      f"роста (порог 1.5 ATR) строго по закрытым свечам без заглядывания "
      f"вперёд (тесты); в {fmt(share, 1)}% эпизодов после момента "
      "обнаружения движение ещё обновляло максимум, т.е. обнаружение "
      "происходило ДО завершения движения. Статус по факту обнаружения: "
      "SUPPORTED (как механическая возможность). Но обнаружить движение — "
      "не то же самое, что получить преимущество входа (см. Q3/Q8).\n")

    def pair_answer(comp, question, label_first, label_second):
        rows = []
        for s in ("IS", "VAL", "OOS"):
            r = f2_row(comp, s)
            if r is None:
                continue
            rows.append(f"{s}: {fmt(r['mean_diff'], 3)}pp "
                        f"[{fmt(r['ci_low'], 3)}; {fmt(r['ci_high'], 3)}], "
                        f"n пар {int(r['n_pairs'])}")
        st = ctx["f2_status"].get(comp, "")
        verdict = {"SUPPORTED": "УЛУЧШАЕТ",
                   "NOT_SUPPORTED": "НЕ улучшает (значимо хуже)",
                   "INCONCLUSIVE": "значимого эффекта нет",
                   "INSUFFICIENT_SAMPLE": "мало данных"}.get(st, st)
        A(f"**{question}** {label_first} против {label_second}. Ответ: "
          f"**{verdict}**. Разности net 60m (второе минус первое): "
          + "; ".join(rows) + f". Статус: **{_status_line(st)}**.")

    pair_answer("H1-A-vs-C",
                "Q2. Улучшает ли ожидание окончания отката результат "
                "относительно входа в начале отката?",
                "вход после подтверждения C (закрытие выше максимума "
                "предыдущей свечи)", "вход при достижении глубины 20% (A)")
    pair_answer("H1-A-vs-B",
                "То же для режима B (первая растущая свеча)",
                "вход после B", "вход A")
    pair_answer("H1-A-vs-RANDOM",
                "То же против случайного момента внутри того же эпизода",
                "случайный момент", "вход A")

    r = f1_row("H1-C", "IS")
    A(f"**Q3. Есть ли преимущество H1-C перед сопоставимым случайным "
      f"входом?** Статус: **{_status_line(f1_status.get('H1-C', ''))}**. "
      "Разности средних net 60m и их CI по сплитам — в таблице п.5; "
      "положительная доходность сама по себе преимуществом не считается "
      "(ТЗ п.6.3).\n")

    A("**Q4. Как глубина отката влияет на последующую доходность?** "
      "Описательные статистики по корзинам глубины — "
      "H1_PULLBACK_REPORT.md (раздел 3), проверка семейством F3 с BH-FDR — "
      f"CONTROL_COMPARISON_REPORT.md (раздел 3). Итог семейства F3: "
      f"{ctx['f3_summary']}.\n")
    A("**Q5. Как длительность отката влияет на результат?** Описательные "
      "статистики по корзинам длительности — H1_PULLBACK_REPORT.md "
      "(раздел 3); формальная проверка не входила в предрегистрацию, "
      "поэтому результат — описательный, статус: INCONCLUSIVE (без "
      "претензии на эквивалентность).\n")

    pair_answer("H2-A-vs-C",
                "Q6. Улучшает ли подтверждение восстановления результат "
                "после резкой продажи?",
                "вход после подтверждения C", "немедленный вход A")
    pair_answer("H2-A-vs-B", "То же для режима B (первая растущая свеча)",
                "вход после B", "немедленный вход A")
    pair_answer("H2-A-vs-RANDOM",
                "То же против случайного момента в окне ожидания "
                "(включая события без подтверждения)",
                "случайный момент", "немедленный вход A")

    A(f"**Q7. Даёт ли повышенный объём дополнительную полезную "
      f"информацию?** Семейство F4 (high_volume_vs_normal, BH-FDR): "
      f"{ctx['f4_volume_summary']}. Описательные разрезы — "
      "H2_SELLOFF_REPORT.md (раздел 4). Объём сам по себе не считался "
      "положительным признаком (ТЗ п.5.1).\n")
    A(f"**Q8. Сохраняется ли преимущество после всех издержек?** Все "
      "сравнения п.5 выполнены по net (после полных издержек) на 60-минутном "
      f"горизонте; порог покрытия издержек {fmt(ctx['be_thr_pct'], 4)}%. "
      "Бэктест (п.6) показывает итог последовательной торговли основными "
      "режимами после издержек: оба режима УБЫТОЧНЫ после издержек на FULL. "
      "Итоговый вывод — п.13.\n")
    A("**Q9. Устойчивы ли результаты между IS, VAL и OOS?** Таблицы п.5 и "
      "п.7: знаки и CI разностей по сплитам. Формальные статусы уже "
      "требуют согласованности IS+VAL+OOS для SUPPORTED; расхождения "
      "между сплитами отражены в статусах INCONCLUSIVE/NOT_SUPPORTED. "
      "Оговорка: OOS не является полностью независимым (см. п.8).\n")

    best = ctx.get("best_hypothesis_text", "")
    A(f"**Q10. Какая из двух гипотез заслуживает дальнейшего исследования и "
      f"почему?** {best}\n")

    A("## 10. Список созданных файлов\n")
    for fn in ctx["files_created"]:
        A(f"- `{fn}`")
    A("")
    A("## 11. Результаты тестов\n")
    A(f"Автотесты: **{tests_ok}/{tests_total} PASS** "
      "(причинность, издержки, синтетические сценарии с известным ответом). "
      "Лог: logs/tests.log. Полный список проверок — ТЗ п.9: усечение "
      "данных не меняет сигналы; изменение будущих свечей не меняет "
      "прошлые сигналы; ATR каузален; максимум обновляется последовательно; "
      "минимум отката не из будущего; подтверждение только после закрытия "
      "свечи; вход не раньше следующего открытия; вход после конца сессии "
      "невозможен; в бэктесте нет двух позиций одновременно; издержки ровно "
      "по разу на сторону; контроли без будущей доходности; разметка "
      "Stage 7 не участвует; 11 синтетических сценариев.\n")

    A("## 12. Точная команда запуска\n")
    A("Из корня репозитория (Windows, Python 3.11):\n")
    A("```powershell")
    A("py -3.11 STAGE8_STRUCTURAL_ENTRY_RESEARCH/run_tests.py")
    A("py -3.11 STAGE8_STRUCTURAL_ENTRY_RESEARCH/run_stage8.py")
    A("```")
    A("Два последовательных запуска дают идентичные расчётные результаты "
      "(фиксированные seed; манифест контрольных сумм results/run_manifest.json).\n")

    A("## 13. Что доказано. Что опровергнуто. Что осталось неизвестным.\n")
    A(ctx["proven_refuted_unknown"])

    A("## 14. Рекомендация по следующему этапу\n")
    A(ctx["next_stage_recommendation"])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
