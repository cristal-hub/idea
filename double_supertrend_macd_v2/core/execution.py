# -*- coding: utf-8 -*-
"""Модель исполнения double_supertrend_macd_v2 (ТЗ §7).

Комиссия 0,05% и проскальзывание 0,02% на каждую сторону.
Проскальзывание входит в фактическую цену исполнения (покупка — вверх,
продажа — вниз) и НЕ вычитается повторно из результата.
Покупка округляется ВВЕРХ до шага цены, продажа — ВНИЗ.
net_pnl = (sell_exec - buy_exec) * qty - buy_fee - sell_fee.
"""
import math


def round_step(x, step, up, decimals=2):
    """Округление к сетке минимального шага цены."""
    q = x / step
    q = math.ceil(q - 1e-9) if up else math.floor(q + 1e-9)
    return round(q * step, decimals)


def buy_exec_price(ref_price, slippage, step, decimals=2):
    """Фактическая цена покупки: ref * (1+slip), округление ВВЕРХ до шага."""
    return round_step(ref_price * (1.0 + slippage), step, True, decimals)


def sell_exec_price(ref_price, slippage, step, decimals=2):
    """Фактическая цена продажи: ref * (1-slip), округление ВНИЗ до шага."""
    return round_step(ref_price * (1.0 - slippage), step, False, decimals)


def buy_quantity(capital, exec_price, fee, lot):
    """Сколько целых лотов можно купить с учётом комиссии за покупку."""
    if exec_price <= 0:
        return 0
    qty = int(math.floor(capital / (exec_price * (1.0 + fee)) / lot)) * int(lot)
    return qty


class TradeCosts:
    """Расчёт издержек и чистого результата одной сделки."""

    @staticmethod
    def compute(entry_ref, entry_exec, exit_ref, exit_exec, qty, fee):
        buy_fee = entry_exec * qty * fee
        sell_fee = exit_exec * qty * fee
        buy_slip = (entry_exec - entry_ref) * qty      # >0: заплатили дороже референса
        sell_slip = (exit_ref - exit_exec) * qty       # >0: продали дешевле референса
        gross = (exit_exec - entry_exec) * qty
        net = gross - buy_fee - sell_fee
        return {
            "buy_fee": buy_fee, "sell_fee": sell_fee,
            "buy_slip": buy_slip, "sell_slip": sell_slip,
            "gross": gross, "net": net,
        }
