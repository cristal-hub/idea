# -*- coding: utf-8 -*-
"""
Движок CLOSED_BAR double_supertrend_macd_v2 (ТЗ §5, режим 1).

Контрольный режим на минутных свечах:
  * все сигналы рассчитываются ТОЛЬКО по закрытым свечам;
  * после подтверждённого сигнала БСТ покупка происходит по открытию
    СЛЕДУЮЩЕЙ доступной свечи: entry = ceil_to_tick(open_next * (1+slip));
  * запрещено использовать открытие сигнальной свечи (сигнал известен только
    после её закрытия) и будущие High/Low/Close при принятии решения;
  * новый стоп действует со СЛЕДУЮЩЕЙ свечи (не исполняется задним числом);
  * гэп через стоп: выход по открытию свечи (первая доступная цена);
  * консервативный порядок внутри свечи: сначала стоп (гэп по open, затем
    low), только потом активации БУ/трейлинга по high этой свечи.
"""
import numpy as np

from core.execution import (buy_exec_price, sell_exec_price, buy_quantity,
                            round_step)
from core.position import Position
from core.signals import SignalProcessor
from core.state_machine import IN_POSITION


def _dir(x):
    """Направление Supertrend из object-array: None в зоне прогрева."""
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return None
        return str(x)
    except Exception:
        return None


class OpenSignalEngine:
    MODE = "BST_OPEN"

    def __init__(self, cfg):
        self.cfg = cfg
        self.fee = float(cfg["fee_side"])
        self.slip = float(cfg["slippage_side"])
        self.step = float(cfg["minstep"])
        self.dec = int(cfg.get("decimals", 2))

    def run(self, df, ind, journal):
        cfg = self.cfg
        o = df["open"].to_numpy(dtype=float)
        h = df["high"].to_numpy(dtype=float)
        l = df["low"].to_numpy(dtype=float)
        c = df["close"].to_numpy(dtype=float)
        times = df["begin"].to_numpy()

        slow_dir = ind["st_slow_dir"]
        fast_dir = ind["st_fast_dir"]
        slow_line = ind["st_slow_line"]
        m_line = ind["macd_line"]
        m_sig = ind["macd_signal"]

        ws = np.datetime64(cfg["window_start"]) if cfg.get("window_start") else None
        we = np.datetime64(cfg["window_end"]) + np.timedelta64(1, "D") if cfg.get("window_end") else None

        proc = SignalProcessor(journal)
        sm = proc.sm
        position = None
        pending = None
        from diagnose_bst_open import opening_states
        _, opening_fast = opening_states(h, l, c, o, int(cfg["st_fast_atr_length"]), float(cfg["st_fast_factor"]))
        n = len(df)

        for i in range(n):
            t = times[i]
            in_window = True
            if ws is not None and t < ws:
                in_window = False
            if we is not None and t >= we:
                in_window = False

            # БСТ на первом тике; МСТ и MACD обработаны на предыдущем закрытии.
            if i > 0:
                prev_fast = _dir(fast_dir[i - 1])
                cur_fast = _dir(opening_fast[i])
                if prev_fast is not None and cur_fast is not None and prev_fast != cur_fast:
                    if cur_fast == "up":
                        def entry_handler(_t, signal_times, st_line, price):
                            nonlocal pending
                            pending = {"signal_times": signal_times, "st_line": st_line,
                                       "signal_price": price}
                        proc.bst(t, o[i], prev_fast, cur_fast,
                                 round_step(slow_line[i-1], self.step, False, self.dec),
                                 in_window, position is not None, entry_handler,
                                 "вход по открытию сигнальной свечи")
                    else:
                        proc.bst(t, o[i], prev_fast, cur_fast, None, in_window,
                                 position is not None, None, "")

            # ---------- 1. исполнение отложенного входа по open этой свечи ---------- #
            if pending is not None:
                exec_price = buy_exec_price(o[i], self.slip, self.step, self.dec)
                st_val = pending["st_line"]
                qty = buy_quantity(cfg["capital"], exec_price, self.fee, int(cfg["lot"]))
                if qty < int(cfg["lot"]):
                    journal.log_bst_signal(
                        t, None, 0, "rejected_at_execution",
                        {"mst_up": True, "mst_gate_open": True, "macd_armed": True,
                         "position_open": False, "cycle_locked": False, "in_window": True,
                         "machine_state": sm.state},
                        ["insufficient_funds"], sm.state,
                        "недостаточно капитала минимум на 1 лот — вход отменён")
                    pending = None
                elif st_val >= exec_price:
                    journal.log_bst_signal(
                        t, None, 0, "rejected_at_execution",
                        {"mst_up": True, "mst_gate_open": True, "macd_armed": True,
                         "position_open": False, "cycle_locked": False, "in_window": True,
                         "machine_state": sm.state},
                        ["stop_ge_entry"], sm.state,
                        "первоначальный стоп (линия МСТ) на уровне цены покупки или выше — "
                        "вход отклонён (ТЗ §8)")
                    pending = None
                else:
                    position = Position(cfg, pending["signal_times"],
                                        pending["signal_price"],
                                        entry_time=t, entry_ref=o[i],
                                        entry_exec=exec_price, qty=qty,
                                        initial_stop=st_val)
                    sm.on_entry()
                    journal.log_event(t, "SYSTEM", "ENTRY_EXECUTED", "ARMED", IN_POSITION,
                                      "ARMED", sm.state, exec_price, "position_opened",
                                      f"qty={qty}, exec={exec_price}, initial_stop={st_val}")
                    pending = None

            # ---------- 2. сопровождение позиции ---------- #
            if position is not None:
                act_stop = position.stop
                exit_ref = None
                exit_kind = None
                if position.entry_time != t and o[i] <= act_stop:
                    exit_ref = o[i]          # гэп: выход по первой доступной цене
                    exit_kind = "gap"
                elif l[i] <= act_stop:
                    exit_ref = act_stop
                    exit_kind = "stop"
                if exit_ref is not None:
                    exit_exec = sell_exec_price(exit_ref, self.slip, self.step, self.dec)
                    costs = position.close_costs(exit_ref, exit_exec)
                    journal.add_trade({
                        "mst_signal_time": position.signal_time["mst"],
                        "macd_cross_time": position.signal_time["macd"],
                        "bst_signal_time": position.signal_time["bst"],
                        "signal_price": position.signal_price,
                        "entry_time": position.entry_time, "entry_ref": position.entry_ref,
                        "entry_exec": position.entry_exec, "qty": position.qty,
                        "initial_stop": position.initial_stop,
                        "be_time": position.be_time, "trail_time": position.trail_time,
                        "max_price": position.max_price, "max_time": position.max_time,
                        "final_stop": position.stop, "exit_time": t,
                        "exit_ref": exit_ref, "exit_exec": exit_exec,
                        "exit_reason": position.stop_source, "exit_kind": exit_kind,
                        "comm_buy": position.comm_buy, "slip_buy": position.slip_buy,
                        "comm_sell": costs["sell_fee"], "slip_sell": costs["sell_slip"],
                        "gross": costs["gross"], "net": costs["net"],
                    })
                    journal.log_event(t, "SYSTEM", "POSITION_CLOSED", IN_POSITION, "WAIT_MST",
                                      sm.state, "WAIT_MST", exit_exec,
                                      f"exit_{position.stop_source}",
                                      f"kind={exit_kind}, net={costs['net']:.2f}")
                    sm.on_exit()
                    position = None
                else:
                    position.update_protections(h[i], t)

            # ---------- 3. события индикаторов на ЗАКРЫТОЙ свече i ---------- #
            # (сигналы известны только после закрытия свечи; вход — на следующей)
            if i == 0:
                continue
            prev_slow, cur_slow = _dir(slow_dir[i - 1]), _dir(slow_dir[i])
            prev_fast, cur_fast = _dir(fast_dir[i - 1]), _dir(fast_dir[i])

            # --- 3a. медленный Supertrend --- #
            if prev_slow is None and cur_slow is not None:
                proc.mst_initial(cur_slow)
            elif cur_slow is not None and prev_slow != cur_slow:
                proc.mst(t, c[i], prev_slow, cur_slow)

            # --- 3b. MACD --- #
            if (not np.isnan(m_line[i]) and not np.isnan(m_sig[i])
                    and not np.isnan(m_line[i - 1]) and not np.isnan(m_sig[i - 1])):
                proc.macd(t, c[i], m_line[i - 1], m_sig[i - 1], m_line[i], m_sig[i])

            # --- 3c. быстрый Supertrend --- #
            if cur_fast is not None and prev_fast is not None and prev_fast != cur_fast:
                if cur_fast == "up":
                    if i >= n - 1:
                        # сигнал на последней свече данных — исполнять некуда
                        decision, reasons, flags = sm.evaluate_bst_flip_up(
                            position_open=True, in_window=in_window)
                        journal.log_bst_signal(t, c[i], 0, "rejected", flags,
                                               ["no_next_candle"], sm.state,
                                               "сигнал на последней свече данных — входить некуда")
                        journal.log_event(t, "BST", "flip_up", prev_fast, cur_fast,
                                          flags["machine_state"], sm.state, c[i],
                                          "reject", "no_next_candle")
                    else:
                        def entry_handler(_t, signal_times, st_line, price, _i=i):
                            nonlocal pending
                            pending = {
                                "signal_times": signal_times,
                                "st_line": round_step(slow_line[_i], self.step, False, self.dec),
                                "signal_price": price,
                            }
                        proc.bst(t, c[i], prev_fast, cur_fast,
                                 round_step(slow_line[i], self.step, False, self.dec),
                                 in_window,
                                 position_open=(position is not None) or (pending is not None),
                                 entry_handler=entry_handler,
                                 exec_comment="вход одобрен; исполнение по открытию следующей свечи")
                else:
                    proc.bst(t, c[i], prev_fast, cur_fast, None, in_window, False,
                             entry_handler=None, exec_comment="")

        journal.open_position = _open_position_info(position, df)
        return journal


def _open_position_info(position, df):
    if position is None:
        return None
    last_close = float(df["close"].iloc[-1])
    unrealized = (last_close - position.entry_exec) * position.qty
    return {
        "entry_time": position.entry_time,
        "entry_ref": position.entry_ref,
        "entry_exec": position.entry_exec,
        "qty": position.qty,
        "mst_signal_time": position.signal_time["mst"],
        "macd_cross_time": position.signal_time["macd"],
        "bst_signal_time": position.signal_time["bst"],
        "signal_price": position.signal_price,
        "initial_stop": position.initial_stop,
        "be_time": position.be_time, "trail_time": position.trail_time,
        "max_price": position.max_price, "max_time": position.max_time,
        "final_stop": position.stop, "stop_source": position.stop_source,
        "last_close": last_close,
        "unrealized_pnl_gross_est": unrealized,
        "comm_buy": position.comm_buy, "slip_buy": position.slip_buy,
        "note": "позиция оставлена открытой (решение пользователя); нереализованный "
                "результат НЕ включён в чистую прибыль",
    }
        journal.open_position = _open_position_info(position, df)
        return journal


def _open_position_info(position, df):
    if position is None:
        return None
    last_close = float(df["close"].iloc[-1])
    unrealized = (last_close - position.entry_exec) * position.qty
    return {
        "entry_time": position.entry_time,
        "entry_ref": position.entry_ref,
        "entry_exec": position.entry_exec,
        "qty": position.qty,
        "mst_signal_time": position.signal_time["mst"],
        "macd_cross_time": position.signal_time["macd"],
        "bst_signal_time": position.signal_time["bst"],
        "signal_price": position.signal_price,
        "initial_stop": position.initial_stop,
        "be_time": position.be_time, "trail_time": position.trail_time,
        "max_price": position.max_price, "max_time": position.max_time,
        "final_stop": position.stop, "stop_source": position.stop_source,
        "last_close": last_close,
        "unrealized_pnl_gross_est": unrealized,
        "comm_buy": position.comm_buy, "slip_buy": position.slip_buy,
        "note": "позиция оставлена открытой (решение пользователя); нереализованный "
                "результат НЕ включён в чистую прибыль",
    }
