"""Fill prices: slippage, commissions and fees.

Slippage is pluggable. Anything with `option(price, quantity)` and
`stock(price, quantity)` methods returning a per-share amount works; the
engine always applies it against the trade (buys pay more, sells get less,
never below zero).
"""

from __future__ import annotations

from typing import Protocol

from backtester.config import ExecutionSettings, SlippageSettings

#: Bar field each fill mode prices at.
FILL_FIELDS = {"close": "close", "next_open": "open", "next_vwap": "vwap"}


class SlippageModel(Protocol):
    def option(self, price: float, quantity: int) -> float: ...

    def stock(self, price: float, quantity: int) -> float: ...


class ConfigSlippage:
    """The slippage model from config: fixed, percent of price, or the max/min of both."""

    def __init__(self, settings: SlippageSettings) -> None:
        self.settings = settings

    def option(self, price: float, quantity: int) -> float:
        s = self.settings
        fixed, percent = s.fixed, s.percent * abs(price)
        if s.model == "fixed":
            return fixed
        if s.model == "percent":
            return percent
        if s.model == "max":
            return max(fixed, percent)
        return min(fixed, percent)

    def stock(self, price: float, quantity: int) -> float:
        return self.settings.stock_fixed


def slipped(price: float, quantity: int, slippage: float) -> float:
    """`price` moved against a trade of signed `quantity` by `slippage`, at least zero."""
    return price + slippage if quantity > 0 else max(price - slippage, 0.0)


def option_fees(settings: ExecutionSettings, quantity: int) -> float:
    return (settings.option_commission + settings.option_fees) * abs(quantity)


def stock_fees(settings: ExecutionSettings, quantity: int) -> float:
    return settings.stock_commission * abs(quantity)
