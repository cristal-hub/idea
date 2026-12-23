# -*- coding: utf-8 -*-
"""Модель издержек Stage 8 (ТЗ п.3.2) — копия формул Stage 7 costs.py.

Издержки на сторону: комиссия 0.05%, проскальзывание 0.02% (покупка и
продажа). Применяются к ФАКТИЧЕСКИМ ценам исполнения, мультипликативно:

    P_buy_eff  = P_entry_open * (1 + slippage_buy)
    P_sell_eff = P_exit       * (1 - slippage_sell)
    R_net = P_sell_eff * (1 - commission_sell)
            / (P_buy_eff * (1 + commission_buy)) - 1

Порог безубыточного движения исходной цены (base = открытие без
проскальзывания):

    be_ratio = (1 + slip_buy)(1 + comm_buy) / ((1 - slip_s)(1 - comm_s))
    be_thr_pct = (be_ratio - 1) * 100 = 0.140101...%

Двойной учёт издержек исключён по построению: проскальзывание входит в
эффективную цену РОВНО один раз на сторону, комиссия — ровно один раз на
сторону (проверяется синтетическим тестом с ручным расчётом).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    commission_buy: float
    commission_sell: float
    slippage_buy: float
    slippage_sell: float

    @property
    def be_ratio(self) -> float:
        return ((1.0 + self.slippage_buy) * (1.0 + self.commission_buy)
                / ((1.0 - self.slippage_sell) * (1.0 - self.commission_sell)))

    @property
    def be_thr_pct(self) -> float:
        return (self.be_ratio - 1.0) * 100.0

    def be_price(self, base: float) -> float:
        return base * self.be_ratio

    def net_ret(self, base: float, exit_price: float) -> float:
        """Чистая доходность полного круга относительно base (доли)."""
        sell_net = (exit_price * (1.0 - self.slippage_sell)
                    * (1.0 - self.commission_sell))
        buy_cost = (base * (1.0 + self.slippage_buy)
                    * (1.0 + self.commission_buy))
        return sell_net / buy_cost - 1.0

    def gross_ret(self, base: float, exit_price: float) -> float:
        return exit_price / base - 1.0


def make_cost_model(cfg: dict) -> CostModel:
    c = cfg["costs"]
    return CostModel(c["commission_buy"], c["commission_sell"],
                     c["slippage_buy"], c["slippage_sell"])
