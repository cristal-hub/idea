# -*- coding: utf-8 -*-
"""
Движок INTRABAR double_supertrend_macd_v2 (ТЗ §5, режим 2).

Основной исследовательский режим: воспроизводит появление сигнала БСТ внутри
формирующейся минутной свечи по РЕАЛЬНЫМ тиковым данным сделок.

На каждом новом тике:
  1. обновляется текущая формирующаяся минутная свеча;
  2. пересчитываются ПРЕДВАРИТЕЛЬНЫЕ состояния индикаторов относительно
     состояния последней закрытой свечи (формирующаяся минута НЕ считается
     отдельной минутной свечой);
  3. проверяется состояние МСТ, MACD и появление нового сигнала БСТ;
  4. при выполнении условий фиксируется первый момент появления сигнала и
     выполняется покупка по первой доступной цене ПОСЛЕ сигнала (следующий
     тик) с учётом проскальзывания и округления вверх до шага цены.

Правила:
  * будущие тики не используются; окончательные значения незакрытой свечи
    не используются;
  * если предварительный сигнал БСТ исчез к закрытию свечи, уже открытая
    позиция остаётся открытой; такие случаи помечаются в журнале
    (bst_signal_vanished_by_close = yes);
  * новый стоп действует только ПОСЛЕ события его установки (проверка тика
    выполняется по стопу, известному ДО этого тика);
  * гэп через стоп: выход по цене первого тика за стопом.
"""
import numpy as np

from core.execution import (buy_exec_price, sell_exec_price, buy_quantity,
                            round_step)
from core.position import Position
from core.signals import SignalProcessor
from core.state_machine import IN_POSITION
from core.incremental import SupertrendInc, MacdInc


class _Forming:
    """Формирующаяся минутная свеча (черновая, из тиков)."""
    __slots__ = ("minute", "o", "h", "l", "c", "vol", "n")

    def __init__(self, minute, price, volume=0):
        self.minute = minute
        self.o = price
        self.h = price
        self.l = price
        self.c = price
        self.vol = volume
        self.n = 0


class IntrabarEngine:
    MODE = "INTRABAR"

    def __init__(self, cfg):
        self.cfg = cfg
        self.fee = float(cfg["fee_side"])
        self.slip = float(cfg["slippage_side"])
        self.step = float(cfg["minstep"])
        self.dec = int(cfg.get("decimals", 2))
        self.st_slow = SupertrendInc(int(cfg["st_slow_atr_length"]), float(cfg["st_slow_factor"]))
        self.st_fast = SupertrendInc(int(cfg["st_fast_atr_length"]), float(cfg["st_fast_factor"]))
        self.macd_inc = MacdInc(int(cfg["macd_fast"]), int(cfg["macd_slow"]), int(cfg["macd_signal"]))

    # ------------------------------------------------------------------ #
    def run(self, ticks, warmup_df, journal):
        """ticks: DataFrame [time, price, volume, tradeno] — реальные тики ОКНА
        (time — наивное время биржи MSK, отсортировано по времени и номеру).
        warmup_df: минутные свечи ДО окна (прогрев) — могут отсутствовать."""
        cfg = self.cfg
        proc = SignalProcessor(journal)
        sm = proc.sm
        position = None
        pending = None
        vanish_watch = {}          # минута сигнала -> [trade, ...] для проверки исчезновения

        # ---------- 1. прогрев: закрытые свечи до окна ---------- #
        last_conf_macd = (None, None)
        if warmup_df is not None and len(warmup_df) > 0:
            from core.indicators import supertrend as st_batch, macd as macd_batch
            wo = warmup_df["open"].to_numpy(dtype=float)
            wh = warmup_df["high"].to_numpy(dtype=float)
            wl = warmup_df["low"].to_numpy(dtype=float)
            wc = warmup_df["close"].to_numpy(dtype=float)
            wt = warmup_df["begin"].to_numpy()
            wsl_line, wsl_dir = st_batch(wh, wl, wc, int(cfg["st_slow_atr_length"]), float(cfg["st_slow_factor"]))
            wft_line, wft_dir = st_batch(wh, wl, wc, int(cfg["st_fast_atr_length"]), float(cfg["st_fast_factor"]))
            wml, wms = macd_batch(wc, int(cfg["macd_fast"]), int(cfg["macd_slow"]), int(cfg["macd_signal"]))
            for i in range(len(warmup_df)):
                self.st_slow.update(wo[i], wh[i], wl[i], wc[i])
                self.st_fast.update(wo[i], wh[i], wl[i], wc[i])
                line, sig = self.macd_inc.update(wo[i], wh[i], wl[i], wc[i])
                last_conf_macd = (line, sig)
                if i == 0:
                    continue
                ps, cs = _d(wsl_dir[i - 1]), _d(wsl_dir[i])
                pf, cf = _d(wft_dir[i - 1]), _d(wft_dir[i])
                if ps is None and cs is not None:
                    proc.mst_initial(cs)
                elif cs is not None and ps != cs:
                    proc.mst(wt[i], wc[i], ps, cs)
                if line is not None and sig is not None and wml[i - 1] is not None \
                        and not np.isnan(wml[i - 1]) and not np.isnan(wms[i - 1]) \
                        and not np.isnan(wml[i]) and not np.isnan(wms[i]):
                    proc.macd(wt[i], wc[i], wml[i - 1], wms[i - 1], wml[i], wms[i])
                if cf is not None and pf is not None and pf != cf:
                    # входы в прогреве запрещены: in_window=False => всегда reject
                    proc.bst(wt[i], wc[i], pf, cf, None, False, False,
                             entry_handler=None, exec_comment="")

        last_obs_mst = self.st_slow.prev_dir
        last_obs_fast = self.st_fast.prev_dir
        rel_above = (last_conf_macd[0] is not None and last_conf_macd[1] is not None
                     and last_conf_macd[0] > last_conf_macd[1])
        last_obs_rel = "above" if rel_above else ("not_above" if last_conf_macd[0] is not None else None)

        ws = np.datetime64(cfg["window_start"]) if cfg.get("window_start") else None
        we = np.datetime64(cfg["window_end"]) + np.timedelta64(1, "D") if cfg.get("window_end") else None

        forming = None
        cur_minute = None
        times = ticks["time"].to_numpy()
        prices = ticks["price"].to_numpy(dtype=float)
        vols = ticks["volume"].to_numpy()

        # ---------- 2. основной тиковый цикл ---------- #
        for j in range(len(ticks)):
            ts = times[j]
            price = float(prices[j])
            vol = int(vols[j])
            minute = _floor_minute(ts)
            in_window = True
            if ws is not None and ts < ws:
                in_window = False
            if we is not None and ts >= we:
                in_window = False
            # То же окно входа, что в BST_OPEN_INTRADAY (MSK).
            import pandas as pd
            clock = pd.Timestamp(ts)
            in_window = in_window and (7, 0) <= (clock.hour, clock.minute) < (22, 59)

            # --- 2a. закрытие предыдущей формирующейся минуты --- #
            if cur_minute is None:
                cur_minute = minute
                forming = _Forming(minute, price)
            elif minute != cur_minute:
                self._confirm_candle(forming, cur_minute, vanish_watch)
                last_obs_mst = self.st_slow.prev_dir
                last_obs_fast = self.st_fast.prev_dir
                last_obs_rel = self._macd_rel_confirmed()
                cur_minute = minute
                forming = _Forming(minute, price)

            # --- 2b. исполнение отложенного входа по ПЕРВОМУ тику после сигнала --- #
            if pending is not None and j > pending["signal_tick_index"]:
                exec_price = buy_exec_price(price, self.slip, self.step, self.dec)
                st_val = pending["st_line"]
                qty = buy_quantity(cfg["capital"], exec_price, self.fee, int(cfg["lot"]))
                if not in_window:
                    journal.log_bst_signal(ts, price, 0, "rejected_at_execution",
                        {"in_window": False, "machine_state": sm.state}, ["out_of_window"],
                        sm.state, "исполнение вне торгового окна отменено")
                    pending = None
                elif qty < int(cfg["lot"]):
                    journal.log_bst_signal(
                        ts, price, 0, "rejected_at_execution",
                        {"mst_up": True, "mst_gate_open": True, "macd_armed": True,
                         "position_open": False, "cycle_locked": False,
                         "in_window": True, "machine_state": sm.state},
                        ["insufficient_funds"], sm.state,
                        "недостаточно капитала минимум на 1 лот — вход отменён")
                    pending = None
                elif st_val >= exec_price:
                    journal.log_bst_signal(
                        ts, price, 0, "rejected_at_execution",
                        {"mst_up": True, "mst_gate_open": True, "macd_armed": True,
                         "position_open": False, "cycle_locked": False,
                         "in_window": True, "machine_state": sm.state},
                        ["stop_ge_entry"], sm.state,
                        "первоначальный стоп (линия МСТ) на уровне цены покупки или выше — "
                        "вход отклонён (ТЗ §8)")
                    pending = None
                else:
                    position = Position(cfg, pending["signal_times"], pending["signal_price"],
                                        entry_time=ts, entry_ref=price,
                                        entry_exec=exec_price, qty=qty, initial_stop=st_val)
                    position.signal_tick_time = pending["signal_tick_ts"]
                    position.execution_tick_time = ts
                    position.execution_delay_sec = float((ts - pending["signal_tick_ts"]) / np.timedelta64(1, "s"))
                    position.bst_vanished = None
                    sm.on_entry()
                    journal.log_event(ts, "SYSTEM", "ENTRY_EXECUTED", "ARMED", IN_POSITION,
                                      "ARMED", sm.state, exec_price, "position_opened",
                                      f"qty={qty}, exec={exec_price}, initial_stop={st_val}, "
                                      f"delay={position.execution_delay_sec:.1f}s")
                    vanish_watch.setdefault(pending["signal_minute"], []).append(position)
                    pending = None

            # --- 2c. сопровождение позиции по тикам --- #
            if position is not None:
                act_stop = position.stop
                if price <= act_stop:
                    exit_ref = price      # первая доступная цена (гэп или касание)
                    exit_kind = "gap" if price < act_stop else "stop"
                    exit_exec = sell_exec_price(exit_ref, self.slip, self.step, self.dec)
                    costs = position.close_costs(exit_ref, exit_exec)
                    trade = {
                        "mst_signal_time": position.signal_time["mst"],
                        "macd_cross_time": position.signal_time["macd"],
                        "bst_signal_time": position.signal_time["bst"],
                        "signal_price": position.signal_price,
                        "entry_time": position.entry_time, "entry_ref": position.entry_ref,
                        "entry_exec": position.entry_exec, "qty": position.qty,
                        "initial_stop": position.initial_stop,
                        "be_time": position.be_time, "trail_time": position.trail_time,
                        "max_price": position.max_price, "max_time": position.max_time,
                        "final_stop": position.stop, "exit_time": ts,
                        "exit_ref": exit_ref, "exit_exec": exit_exec,
                        "exit_reason": position.stop_source, "exit_kind": exit_kind,
                        "comm_buy": position.comm_buy, "slip_buy": position.slip_buy,
                        "comm_sell": costs["sell_fee"], "slip_sell": costs["sell_slip"],
                        "gross": costs["gross"], "net": costs["net"],
                        "signal_tick_time": position.signal_tick_time,
                        "execution_time": position.execution_tick_time,
                        "execution_delay_sec": position.execution_delay_sec,
                        "bst_vanished": position.bst_vanished,
                    }
                    position._trade_ref = trade   # для отложенной отметки об исчезновении
                    journal.add_trade(trade)
                    journal.log_event(ts, "SYSTEM", "POSITION_CLOSED", IN_POSITION, "WAIT_MST",
                                      sm.state, "WAIT_MST", exit_exec,
                                      f"exit_{position.stop_source}",
                                      f"kind={exit_kind}, net={costs['net']:.2f}")
                    sm.on_exit()
                    position = None
                else:
                    position.update_protections(price, ts)

            # --- 2d. предварительный пересчёт индикаторов по формирующейся свече --- #
            forming.h = max(forming.h, price)
            forming.l = min(forming.l, price)
            forming.c = price
            forming.vol += vol
            forming.n += 1

            slow_line_t, slow_dir_t = self.st_slow.tentative(forming.o, forming.h, forming.l, price)
            fast_line_t, fast_dir_t = self.st_fast.tentative(forming.o, forming.h, forming.l, price)
            macd_t, sig_t = self.macd_inc.tentative(forming.o, forming.h, forming.l, price)

            # --- 2e. события МСТ по тикам --- #
            if slow_dir_t is not None and slow_dir_t != last_obs_mst:
                if last_obs_mst is None:
                    proc.mst_initial(slow_dir_t)
                else:
                    proc.mst(ts, price, last_obs_mst, slow_dir_t,
                             comment="предварительное переключение МСТ внутри свечи (по тикам)")
                last_obs_mst = slow_dir_t

            # --- 2f. события MACD по тикам --- #
            if macd_t is not None and sig_t is not None:
                rel = "above" if macd_t > sig_t else "not_above"
                if last_obs_rel is not None and rel != last_obs_rel:
                    proc.macd_rel(ts, price, last_obs_rel, rel)
                last_obs_rel = rel

            # --- 2g. события БСТ по тикам --- #
            if fast_dir_t is not None and fast_dir_t != last_obs_fast:
                if last_obs_fast is None:
                    last_obs_fast = fast_dir_t     # первое валидное — без события
                else:
                    st_line = round_step(slow_line_t, self.step, False, self.dec) \
                        if slow_line_t is not None else None
                    if fast_dir_t == "up":
                        def entry_handler(_t, signal_times, st_line_, price_, _ts=ts, _mn=cur_minute,
                                          _slow_line=st_line):
                            nonlocal pending
                            pending = {
                                "signal_times": signal_times,
                                "st_line": st_line_,
                                "signal_price": price_,
                                "signal_tick_ts": _ts,
                                "signal_tick_index": j,
                                "signal_minute": _mn,
                            }
                        proc.bst(ts, price, last_obs_fast, fast_dir_t, st_line, in_window,
                                 position_open=(position is not None) or (pending is not None),
                                 entry_handler=entry_handler,
                                 exec_comment="вход одобрен; исполнение по первому тику после сигнала")
                    else:
                        proc.bst(ts, price, last_obs_fast, fast_dir_t, None, in_window,
                                 False, entry_handler=None, exec_comment="")
                    last_obs_fast = fast_dir_t

        # ---------- 3. конец данных ---------- #
        if pending is not None:
            journal.log_bst_signal(
                pending["signal_tick_ts"], pending["signal_price"], 0, "rejected",
                {"mst_up": True, "mst_gate_open": True, "macd_armed": True,
                 "position_open": False, "cycle_locked": False, "in_window": True,
                 "machine_state": sm.state},
                ["no_next_tick"], sm.state,
                "сигнальный тик последний в данных — исполнить вход некуда")
        if position is not None:
            last_close = float(prices[-1])
            journal.open_position = {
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
                "unrealized_pnl_gross_est": (last_close - position.entry_exec) * position.qty,
                "comm_buy": position.comm_buy, "slip_buy": position.slip_buy,
                "signal_tick_time": getattr(position, "signal_tick_time", None),
                "bst_vanished": getattr(position, "bst_vanished", None),
                "note": "позиция оставлена открытой (решение пользователя); нереализованный "
                        "результат НЕ включён в чистую прибыль",
            }
        return journal

    # ------------------------------------------------------------------ #
    def _confirm_candle(self, forming, minute_key, vanish_watch):
        """Закрытие формирующейся минуты: подтверждение индикаторов и проверка
        исчезновения предварительного сигнала БСТ."""
        self.st_slow.update(forming.o, forming.h, forming.l, forming.c)
        _, fast_dir_conf = self.st_fast.update(forming.o, forming.h, forming.l, forming.c)
        self.macd_inc.update(forming.o, forming.h, forming.l, forming.c)
        # проверка «сигнал исчез к закрытию свечи» — отмечается и в позиции,
        # и в уже записанной сделке (если она закрылась раньше закрытия свечи)
        vanished = (fast_dir_conf != "up")
        for pos in vanish_watch.get(minute_key, []):
            pos.bst_vanished = vanished
            ref = getattr(pos, "_trade_ref", None)
            if ref is not None:
                ref["bst_vanished"] = vanished
        if minute_key in vanish_watch:
            del vanish_watch[minute_key]

    def _macd_rel_confirmed(self):
        if self.macd_inc.line_valid_count < self.macd_inc.signal:
            return None
        line = self.macd_inc.ema_fast - self.macd_inc.ema_slow
        sig = self.macd_inc.ema_sig
        return "above" if line > sig else "not_above"


def _d(x):
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return None
        return str(x)
    except Exception:
        return None


def _floor_minute(ts):
    import pandas as pd
    return pd.Timestamp(ts).floor("min")
