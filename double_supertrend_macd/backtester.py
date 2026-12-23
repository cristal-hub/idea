# -*- coding: utf-8 -*-
"""
Виртуальный бэктестер Samsung-V4-CORE (LONG, консервативная модель на минутных свечах).

Модель исполнения (ТЗ §6):
  * индикаторы считаются по закрытым свечам; вход — по открытию следующей свечи;
  * комиссия и проскальзывание на покупку и на продажу;
  * проскальзывание: покупка — цена worsening вверх (round up к шагу цены),
    продажа — worsening вниз (round down к шагу цены);
  * гэп через стоп: выход по цене открытия свечи (худшая цена для нас);
  * последовательность High/Low внутри свечи неизвестна: если на одной свече
    достижимы и защитный стоп, и уровень активации безубытка/трейлинга —
    СНАЧАЛА проверяется стоп (консервативно), обновления стопа не сохраняются;
  * обновлённый стоп вступает в силу со СЛЕДУЮЩЕЙ свечи (не исполняется
    задним числом внутри свечи, по максимуму которой рассчитан);
  * стоп никогда не двигается вниз; трейлинг не ухудшает безубыток (max);
  * учтены минимальный шаг цены и размер лота (целые лоты, дробных нет).
"""
import math
import numpy as np


def _round_step(x, step, up, decimals=2):
    """Округление к сетке минимального шага цены."""
    q = x / step
    q = math.ceil(q - 1e-9) if up else math.floor(q + 1e-9)
    return round(q * step, decimals)


class Backtester:
    def __init__(self, cfg):
        self.cfg = cfg
        self.fee = float(cfg["fee_side"])
        self.slip = float(cfg["slippage_side"])
        self.capital = float(cfg["capital"])
        self.lot = int(cfg["lot"])
        self.step = float(cfg["minstep"])
        self.dec = int(cfg.get("decimals", 2))
        self.be_act = float(cfg["be_activation_pct"])
        self.be_lvl = float(cfg["be_stop_level_pct"])
        self.tr_act = float(cfg["trail_activation_pct"])
        self.tr_step = float(cfg["trail_step_pct"])
        self.tr_fact = float(cfg["trail_factor"])

    # ------------------------------------------------------------------ #
    def run(self, df, ind):
        o = df["open"].to_numpy(dtype=float)
        h = df["high"].to_numpy(dtype=float)
        l = df["low"].to_numpy(dtype=float)
        times = df["begin"].to_numpy()

        up_flip = ind["up_flip_slow"]
        fast_up = ind["fast_up"]
        macd_bull = ind["macd_bull"]
        st_line = ind["st_slow_line"]

        ws = np.datetime64(self.cfg["window_start"]) if self.cfg.get("window_start") else None
        we = np.datetime64(self.cfg["window_end"]) + np.timedelta64(1, "D") if self.cfg.get("window_end") else None

        trades = []          # закрытые сделки
        rejections = []      # отклонённые/пропущенные сигналы
        open_position = None
        position = None
        pending = None
        n = len(df)

        for i in range(n):
            t = times[i]
            in_window = True
            if ws is not None and t < ws:
                in_window = False
            if we is not None and t >= we:
                in_window = False

            # ---------- 1. исполнение отложенного входа по open этой свечи ---------- #
            if pending is not None:
                exec_price = _round_step(o[i] * (1.0 + self.slip), self.step, True, self.dec)
                st_val = pending["st_line"]
                qty = int(math.floor(self.capital / (exec_price * (1.0 + self.fee)) / self.lot)) * self.lot
                if qty < self.lot:
                    rejections.append({
                        "signal_time": pending["signal_time"], "reason": "insufficient_funds",
                        "st_slow_line": st_val, "ref_price": exec_price,
                        "comment": "недостаточно капитала минимум на 1 лот",
                    })
                    pending = None
                elif st_val >= exec_price:
                    rejections.append({
                        "signal_time": pending["signal_time"], "reason": "stop_ge_entry",
                        "st_slow_line": st_val, "ref_price": exec_price,
                        "comment": "первоначальный стоп выше/на уровне фактической цены покупки — вход пропущен (ТЗ §4)",
                    })
                    pending = None
                else:
                    comm_buy = exec_price * qty * self.fee
                    slip_buy = (exec_price - o[i]) * qty
                    position = {
                        "signal_bar": pending["signal_bar"], "signal_time": pending["signal_time"],
                        "entry_bar": i, "entry_time": t, "entry_exec": exec_price, "qty": qty,
                        "initial_stop": st_val, "stop": st_val, "stop_source": "initial_stop",
                        "max_price": exec_price, "max_time": t,
                        "be_active": False, "be_time": None,
                        "be_level": _round_step(exec_price * (1.0 + self.be_lvl), self.step, False, self.dec),
                        "trail_active": False, "trail_time": None, "trail_k": 0, "trail_stop": None,
                        "comm_buy": comm_buy, "slip_buy": slip_buy,
                    }
                    pending = None

            # ---------- 2. сопровождение позиции ---------- #
            if position is not None:
                act_stop = position["stop"]
                exit_ref = None
                exit_kind = None
                if position["entry_bar"] != i and o[i] <= act_stop:
                    exit_ref = o[i]
                    exit_kind = "gap"
                elif l[i] <= act_stop:
                    exit_ref = act_stop
                    exit_kind = "stop"
                if exit_ref is not None:
                    exec_sell = _round_step(exit_ref * (1.0 - self.slip), self.step, False, self.dec)
                    comm_sell = exec_sell * position["qty"] * self.fee
                    slip_sell = (exit_ref - exec_sell) * position["qty"]
                    gross = (exec_sell - position["entry_exec"]) * position["qty"]
                    net = gross - position["comm_buy"] - comm_sell
                    trades.append({
                        "signal_time": position["signal_time"], "entry_time": position["entry_time"],
                        "entry_price": position["entry_exec"], "qty": position["qty"],
                        "initial_stop": position["initial_stop"],
                        "be_time": position["be_time"], "trail_time": position["trail_time"],
                        "max_price": position["max_price"], "max_time": position["max_time"],
                        "final_stop": position["stop"], "exit_time": t, "exit_price": exec_sell,
                        "exit_reason": position["stop_source"], "exit_kind": exit_kind,
                        "gross": gross, "comm_buy": position["comm_buy"], "comm_sell": comm_sell,
                        "slip_buy": position["slip_buy"], "slip_sell": slip_sell, "net": net,
                    })
                    position = None
                else:
                    # максимум и новые стопы (вступают в силу со следующей свечи)
                    if h[i] > position["max_price"]:
                        position["max_price"] = h[i]
                        position["max_time"] = t
                    e = position["entry_exec"]
                    if not position["be_active"] and h[i] >= e * (1.0 + self.be_act):
                        position["be_active"] = True
                        position["be_time"] = t
                    # ступени трейлинга: e*(1+tr_act + k*tr_step), k = 0,1,2,...
                    prev_k = position["trail_k"]
                    while h[i] >= e * (1.0 + self.tr_act + self.tr_step * position["trail_k"]):
                        position["trail_k"] += 1
                        if not position["trail_active"]:
                            position["trail_active"] = True
                            position["trail_time"] = t
                    if position["trail_k"] > prev_k:
                        # пересчёт ТОЛЬКО при достижении очередной ступени (ступенчатый
                        # трейлинг); максимум цены УЖЕ включает high этой свечи
                        position["trail_stop"] = _round_step(
                            position["max_price"] * self.tr_fact, self.step, False, self.dec)
                    # итоговый стоп: max(предыдущий, безубыток, трейлинг) — только вверх
                    candidates = []
                    if position["be_active"]:
                        candidates.append((position["be_level"], "breakeven"))
                    if position["trail_stop"] is not None:
                        candidates.append((position["trail_stop"], "trailing"))
                    new_stop = position["stop"]
                    new_src = position["stop_source"]
                    for val, src in candidates:
                        if val > new_stop:
                            new_stop = val
                            new_src = src
                    if new_stop > position["stop"]:
                        position["stop"] = new_stop
                        position["stop_source"] = new_src

            # ---------- 3. сигнал медленного Supertrend (одноразовый) ---------- #
            if position is None and pending is None and in_window and up_flip[i]:
                conf_fast = bool(fast_up[i])
                conf_macd = bool(macd_bull[i])
                if conf_fast and conf_macd:
                    if i >= n - 1:
                        rejections.append({
                            "signal_time": t, "reason": "no_next_candle",
                            "st_slow_line": _round_step(st_line[i], self.step, False, self.dec),
                            "ref_price": None,
                            "comment": "сигнал на последней свече данных — входить некуда",
                        })
                    else:
                        pending = {
                            "signal_bar": i, "signal_time": t,
                            "st_line": _round_step(st_line[i], self.step, False, self.dec),
                        }
                else:
                    reasons = []
                    if not conf_fast:
                        reasons.append("fast_supertrend_not_up")
                    if not conf_macd:
                        reasons.append("macd_not_above_signal")
                    rejections.append({
                        "signal_time": t, "reason": "+".join(reasons),
                        "st_slow_line": _round_step(st_line[i], self.step, False, self.dec),
                        "ref_price": None,
                        "comment": "переключение медленного ST без подтверждения — сигнал пропущен (одноразовый)",
                    })

        if position is not None:
            open_position = position

        return trades, rejections, open_position
