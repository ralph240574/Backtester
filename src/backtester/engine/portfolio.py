"""Cash, option positions and stock holdings, with realized and unrealized P&L.

Prices are per share; values multiply by the contract multiplier. A position is
the set of option legs one opening order created (a spread, a condor), so exit
rules and the trade log work per position. Shares are held at the portfolio
level, so a covered call's shares can come from a stock order or an assignment.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field

import pandas as pd

from backtester.engine.orders import ExitRules, Fill

GREEKS = ("delta", "gamma", "theta", "vega", "rho")


def _trade(quantity: int, average: float, change: int, price: float) -> tuple[int, float, float]:
    """Apply a signed quantity change at `price` to a holding.

    Returns the new quantity, the new average price and the realized P&L per
    unit (before the multiplier) of whatever the change closed.
    """
    new = quantity + change
    if quantity == 0 or (quantity > 0) == (change > 0):
        return new, (average * abs(quantity) + price * abs(change)) / abs(new), 0.0
    closed = min(abs(change), abs(quantity))
    realized = (price - average) * closed * (1 if quantity > 0 else -1)
    if new == 0:
        return 0, 0.0, realized
    if (new > 0) != (quantity > 0):
        return new, price, realized
    return new, average, realized


@dataclass
class HeldOption:
    """An option leg of a position. `mark_source` says where `mark` came from:
    "trade" (the contract's bar close in this step), "model" (BSM at its last
    known IV and the current underlying price), "intrinsic" (at or past expiry)
    or "last_trade" (no IV known, so the last close, at least intrinsic)."""

    symbol: str
    type: str
    strike: float
    expiration: dt.date
    multiplier: float
    quantity: int = 0
    entry_price: float = 0.0
    mark: float = math.nan
    mark_source: str = ""
    last_close: float = math.nan
    last_iv: float = math.nan
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0
    rho: float = 0.0

    @property
    def is_call(self) -> bool:
        return self.type == "call"

    def intrinsic(self, spot: float) -> float:
        return max(spot - self.strike, 0.0) if self.is_call else max(self.strike - spot, 0.0)

    @property
    def value(self) -> float:
        return self.mark * self.quantity * self.multiplier

    @property
    def unrealized(self) -> float:
        return (self.mark - self.entry_price) * self.quantity * self.multiplier


@dataclass
class Position:
    """Option legs opened by one order. P&L is gross of fees unless it says net."""

    id: int
    tag: str
    opened_at: pd.Timestamp
    exit_rules: ExitRules | None = None
    legs: dict[str, HeldOption] = field(default_factory=dict)
    #: Net premium of the opening order, sum of price x quantity x multiplier (negative for a credit).
    entry_value: float = 0.0
    realized: float = 0.0
    fees: float = 0.0
    closed_at: pd.Timestamp | None = None
    exit_reason: str = ""
    entry_greeks: dict[str, float] = field(default_factory=dict)
    entry_underlying: float = math.nan
    #: The underlying's price when it closed: the step's price, or the official close at settlement.
    exit_underlying: float = math.nan
    #: Splits the position was converted through, e.g. "10-for-1 on 2024-06-10".
    splits: list[str] = field(default_factory=list)

    @property
    def is_open(self) -> bool:
        return any(leg.quantity != 0 for leg in self.legs.values())

    @property
    def open_legs(self) -> list[HeldOption]:
        return [leg for leg in self.legs.values() if leg.quantity != 0]

    @property
    def is_credit(self) -> bool:
        return self.entry_value < 0

    @property
    def value(self) -> float:
        """What the open legs are worth at their marks (negative when short)."""
        return sum(leg.value for leg in self.open_legs)

    @property
    def unrealized(self) -> float:
        return sum(leg.unrealized for leg in self.open_legs)

    @property
    def pnl(self) -> float:
        return self.realized + self.unrealized

    @property
    def net_pnl(self) -> float:
        return self.pnl - self.fees

    @property
    def nearest_expiration(self) -> dt.date | None:
        legs = self.open_legs
        return min(leg.expiration for leg in legs) if legs else None

    @property
    def greeks(self) -> dict[str, float]:
        """Position greeks: delta and gamma in shares, theta in $ per day, vega and rho in $ per point."""
        return {g: sum(getattr(leg, g) * leg.quantity * leg.multiplier for leg in self.open_legs) for g in GREEKS}

    @property
    def model_marked(self) -> list[str]:
        return [leg.symbol for leg in self.open_legs if leg.mark_source != "trade"]


@dataclass
class StockHolding:
    symbol: str
    shares: int = 0
    average_cost: float = 0.0
    realized: float = 0.0
    fees: float = 0.0
    mark: float = math.nan

    @property
    def value(self) -> float:
        return self.shares * self.mark if self.shares else 0.0

    @property
    def unrealized(self) -> float:
        return (self.mark - self.average_cost) * self.shares if self.shares else 0.0


class Portfolio:
    def __init__(self, cash: float) -> None:
        self.initial_cash = float(cash)
        self.cash = float(cash)
        self.positions: dict[int, Position] = {}
        self.closed: list[Position] = []
        self.stock: dict[str, StockHolding] = {}
        self.fees = 0.0
        self.dividends = 0.0

    # Changes

    def apply_option(self, position: Position, leg: HeldOption, fill: Fill) -> None:
        """Apply an option fill to `leg`, which belongs to `position`."""
        position.legs.setdefault(leg.symbol, leg)
        leg.quantity, leg.entry_price, realized = _trade(leg.quantity, leg.entry_price, fill.quantity, fill.price)
        position.realized += realized * leg.multiplier
        position.fees += fill.fees
        self._cash(fill)

    def apply_stock(self, fill: Fill) -> None:
        holding = self.stock.setdefault(fill.symbol, StockHolding(fill.symbol))
        holding.shares, holding.average_cost, realized = _trade(
            holding.shares, holding.average_cost, fill.quantity, fill.price
        )
        holding.realized += realized
        holding.fees += fill.fees
        if math.isnan(holding.mark):
            holding.mark = fill.price
        self._cash(fill)

    def credit_dividend(self, symbol: str, per_share: float) -> float:
        """Pay (or charge, when short) a cash dividend on the shares held. Returns the amount."""
        amount = self.shares(symbol) * per_share
        self.cash += amount
        self.dividends += amount
        return amount

    def _cash(self, fill: Fill) -> None:
        self.cash += fill.cash_flow
        self.fees += fill.fees

    def close_position(self, position: Position, when: pd.Timestamp, reason: str, underlying: float = math.nan) -> None:
        if position.id in self.positions and not position.is_open:
            del self.positions[position.id]
            position.closed_at = when
            position.exit_reason = reason
            position.exit_underlying = underlying
            self.closed.append(position)

    # Views

    def shares(self, symbol: str) -> int:
        holding = self.stock.get(symbol)
        return holding.shares if holding else 0

    @property
    def options_value(self) -> float:
        return sum(p.value for p in self.positions.values())

    @property
    def stock_value(self) -> float:
        return sum(h.value for h in self.stock.values())

    @property
    def equity(self) -> float:
        return self.cash + self.options_value + self.stock_value

    @property
    def realized(self) -> float:
        """Gross realized P&L of options (open and closed positions) and stock."""
        options = sum(p.realized for p in self.positions.values()) + sum(p.realized for p in self.closed)
        return options + sum(h.realized for h in self.stock.values())

    @property
    def unrealized(self) -> float:
        return sum(p.unrealized for p in self.positions.values()) + sum(h.unrealized for h in self.stock.values())

    @property
    def greeks(self) -> dict[str, float]:
        """Portfolio greeks: delta and gamma in shares, theta in $ per day, vega and rho in $ per point."""
        totals = dict.fromkeys(GREEKS, 0.0)
        for position in self.positions.values():
            for name, value in position.greeks.items():
                totals[name] += value
        totals["delta"] += sum(h.shares for h in self.stock.values())
        return totals
