# -*- coding: utf-8 -*-
"""Журналы double_supertrend_macd_v2 (ТЗ §9, §10).

Файлы:
  signal_events.csv   — все события МСТ/MACD/БСТ и переходы автомата;
  rejected_entries.csv — все потенциальные сигналы БСТ вверх с причиной отказа;
  trades.csv          — полный журнал сделок (поля ТЗ §10);
  trades_v1style.csv  — дублирующий журнал в формате V1 (для наглядного
                        сравнения со старым прогоном).

Время во всех журналах выводится с явно указанным часовым поясом биржи
(MOEX = MSK, UTC+03:00): 2026-10-01T10:00:00+03:00.
"""
import csv
import os

MSK_SUFFIX = "+03:00"

SIGNAL_EVENT_COLUMNS = [
    "время", "индикатор", "событие", "предыдущее_состояние", "новое_состояние",
    "автомат_до", "автомат_после", "цена_в_момент_события", "решение", "причина_комментарий",
]

REJECTED_COLUMNS = [
    "время", "цена_сигнала_бст", "покупка", "решение",
    "мст_вверх", "мст_разрешил", "macd_готов", "позиция_открыта",
    "цикл_мст_использован", "в_окне", "причины", "автомат_после", "комментарий",
]

TRADE_COLUMNS = [
    "trade_id", "profile", "execution_mode",
    "mst_signal_time", "macd_cross_time", "bst_signal_time",
    "signal_price", "entry_time", "entry_reference_price", "entry_exec_price",
    "quantity", "initial_stop", "breakeven_activation_time", "trailing_activation_time",
    "max_price", "final_stop", "exit_time", "exit_reference_price", "exit_exec_price",
    "exit_reason", "exit_kind",
    "gross_pnl", "buy_commission", "sell_commission",
    "buy_slippage", "sell_slippage", "net_pnl",
    # доп. поля INTRABAR (пусто для CLOSED_BAR)
    "signal_tick_time", "execution_time", "execution_delay_sec", "bst_signal_vanished_by_close",
]

TRADE_COLUMNS_V1 = [
    "вариант", "сделка", "сигнал_время", "вход_время", "вход_цена", "количество",
    "первоначальный_стоп", "время_активации_безубытка", "время_активации_трейлинга",
    "макс_цена", "макс_цена_время", "итоговый_стоп", "выход_время", "выход_цена",
    "причина_выхода", "тип_выхода", "валовый_результат", "комиссия_покупка",
    "комиссия_продажа", "проскальзывание_покупка", "проскальзывание_продажа",
    "чистый_результат",
]


def fmt_ts(x):
    """Метка времени с явным часовым поясом MSK (+03:00). None -> пусто."""
    if x is None:
        return ""
    try:
        import pandas as pd
        ts = pd.Timestamp(x)
        if ts is pd.NaT:
            return ""
        return ts.strftime("%Y-%m-%dT%H:%M:%S") + MSK_SUFFIX
    except Exception:
        return str(x)


def fmt_num(x, nd=4):
    if x is None:
        return ""
    return round(float(x), nd)


class RunJournal:
    """Накопитель событий одного прогона + запись CSV."""

    def __init__(self, profile, execution_mode):
        self.profile = profile
        self.execution_mode = execution_mode
        self.events = []        # signal_events
        self.rejections = []    # rejected_entries (все потенциальные БСТ вверх)
        self.trades = []        # закрытые сделки (dict)
        self.open_position = None

    # --------------------- signal_events --------------------- #
    def log_event(self, time, indicator, event, prev_state, new_state,
                  machine_before, machine_after, price, decision, comment=""):
        self.events.append([
            fmt_ts(time), indicator, event,
            prev_state if prev_state is not None else "",
            new_state if new_state is not None else "",
            machine_before, machine_after,
            fmt_num(price) if price is not None else "",
            decision, comment,
        ])

    # ------------------- rejected_entries -------------------- #
    def log_bst_signal(self, time, price, bought, decision, flags, reasons,
                       machine_after, comment=""):
        self.rejections.append([
            fmt_ts(time), fmt_num(price),
            1 if bought else 0, decision,
            int(bool(flags.get("mst_up"))), int(bool(flags.get("mst_gate_open"))),
            int(bool(flags.get("macd_armed"))), int(bool(flags.get("position_open"))),
            int(bool(flags.get("cycle_locked"))), int(bool(flags.get("in_window"))),
            "+".join(reasons) if reasons else "",
            machine_after, comment,
        ])

    # ------------------------ trades ------------------------- #
    def add_trade(self, t):
        self.trades.append(t)

    def write(self, report_dir):
        os.makedirs(report_dir, exist_ok=True)
        outs = {}
        # signal_events.csv
        p = os.path.join(report_dir, "signal_events.csv")
        with open(p, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(SIGNAL_EVENT_COLUMNS)
            w.writerows(self.events)
        outs["signal_events_csv"] = p
        # rejected_entries.csv
        p = os.path.join(report_dir, "rejected_entries.csv")
        with open(p, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(REJECTED_COLUMNS)
            w.writerows(self.rejections)
        outs["rejected_entries_csv"] = p
        # trades.csv (ТЗ §10)
        p = os.path.join(report_dir, "trades.csv")
        with open(p, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(TRADE_COLUMNS)
            w.writerows(self._trade_rows())
        outs["trades_csv"] = p
        # trades_v1style.csv
        p = os.path.join(report_dir, "trades_v1style.csv")
        with open(p, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(TRADE_COLUMNS_V1)
            w.writerows(self._trade_rows_v1())
        outs["trades_v1style_csv"] = p
        return outs

    # ----------------------- строки -------------------------- #
    def _trade_rows(self):
        rows = []
        for k, t in enumerate(self.trades, 1):
            rows.append([
                k, self.profile, self.execution_mode,
                fmt_ts(t.get("mst_signal_time")), fmt_ts(t.get("macd_cross_time")),
                fmt_ts(t.get("bst_signal_time")),
                fmt_num(t.get("signal_price")),
                fmt_ts(t.get("entry_time")),
                fmt_num(t.get("entry_ref")),
                fmt_num(t.get("entry_exec")),
                int(t["qty"]),
                fmt_num(t.get("initial_stop")),
                fmt_ts(t.get("be_time")), fmt_ts(t.get("trail_time")),
                fmt_num(t.get("max_price")),
                fmt_num(t.get("final_stop")),
                fmt_ts(t.get("exit_time")),
                fmt_num(t.get("exit_ref")),
                fmt_num(t.get("exit_exec")),
                t.get("exit_reason", ""), t.get("exit_kind", ""),
                fmt_num(t.get("gross"), 2), fmt_num(t.get("comm_buy"), 2),
                fmt_num(t.get("comm_sell"), 2),
                fmt_num(t.get("slip_buy"), 2), fmt_num(t.get("slip_sell"), 2),
                fmt_num(t.get("net"), 2),
                fmt_ts(t.get("signal_tick_time")) if self.execution_mode == "INTRABAR" else "",
                fmt_ts(t.get("execution_time")) if self.execution_mode == "INTRABAR" else "",
                fmt_num(t.get("execution_delay_sec"), 1) if self.execution_mode == "INTRABAR" else "",
                ("" if t.get("bst_vanished") is None else
                 ("yes" if t.get("bst_vanished") else "no")) if self.execution_mode == "INTRABAR" else "",
            ])
        op = self.open_position
        if op is not None:
            rows.append([
                len(self.trades) + 1, self.profile, self.execution_mode,
                fmt_ts(op.get("mst_signal_time")), fmt_ts(op.get("macd_cross_time")),
                fmt_ts(op.get("bst_signal_time")),
                fmt_num(op.get("signal_price")),
                fmt_ts(op.get("entry_time")),
                fmt_num(op.get("entry_ref")),
                fmt_num(op.get("entry_exec")),
                int(op["qty"]),
                fmt_num(op.get("initial_stop")),
                fmt_ts(op.get("be_time")), fmt_ts(op.get("trail_time")),
                fmt_num(op.get("max_price")),
                fmt_num(op.get("final_stop")),
                "", "", "",
                "open_position", "конец данных — позиция оставлена открытой",
                "", fmt_num(op.get("comm_buy"), 2),
                "", fmt_num(op.get("slip_buy"), 2), "", "",
                "", "", "", "",
            ])
        return rows

    def _trade_rows_v1(self):
        rows = []
        for k, t in enumerate(self.trades, 1):
            rows.append([
                self.profile, k,
                fmt_ts(t.get("bst_signal_time")), fmt_ts(t.get("entry_time")),
                fmt_num(t.get("entry_exec"), 4), int(t["qty"]),
                fmt_num(t.get("initial_stop"), 4),
                fmt_ts(t.get("be_time")), fmt_ts(t.get("trail_time")),
                fmt_num(t.get("max_price"), 4),
                fmt_ts(t.get("max_time")),
                fmt_num(t.get("final_stop"), 4),
                fmt_ts(t.get("exit_time")), fmt_num(t.get("exit_exec"), 4),
                t.get("exit_reason", ""), t.get("exit_kind", ""),
                fmt_num(t.get("gross"), 2), fmt_num(t.get("comm_buy"), 2),
                fmt_num(t.get("comm_sell"), 2),
                fmt_num(t.get("slip_buy"), 2), fmt_num(t.get("slip_sell"), 2),
                fmt_num(t.get("net"), 2),
            ])
        op = self.open_position
        if op is not None:
            rows.append([
                self.profile, len(self.trades) + 1,
                fmt_ts(op.get("bst_signal_time")), fmt_ts(op.get("entry_time")),
                fmt_num(op.get("entry_exec"), 4), int(op["qty"]),
                fmt_num(op.get("initial_stop"), 4),
                fmt_ts(op.get("be_time")), fmt_ts(op.get("trail_time")),
                fmt_num(op.get("max_price"), 4),
                fmt_ts(op.get("max_time")),
                fmt_num(op.get("final_stop"), 4),
                "", "", "open_position", "конец данных — позиция оставлена открытой",
                "", fmt_num(op.get("comm_buy"), 2),
                "", fmt_num(op.get("slip_buy"), 2), "", "",
            ])
        return rows
