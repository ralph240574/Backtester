"""Orders, legs, fills and per-position exit rules."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

import pandas as pd

OrderKind = Literal["open", "close", "adjust", "stock"]


@dataclass(frozen=True)
class Leg:
    """One leg of an order. `symbol` is an OCC option symbol or the underlying's
    ticker for shares. `quantity` is signed: positive buys, negative sells. It's a
    ratio; the order's quantity multiplies it."""

    symbol: str
    quantity: int

    def __post_init__(self) -> None:
        if not isinstance(self.quantity, int) or isinstance(self.quantity, bool) or self.quantity == 0:
            raise ValueError(f"Leg quantity must be a non-zero integer, got {self.quantity!r} for {self.symbol}.")


def buy(symbol: str, quantity: int = 1) -> Leg:
    """A buying leg: `quantity` contracts (or shares, for the underlying)."""
    if quantity <= 0:
        raise ValueError("buy() takes a positive quantity; use sell() to sell.")
    return Leg(symbol, quantity)


def sell(symbol: str, quantity: int = 1) -> Leg:
    """A selling leg: `quantity` contracts (or shares, for the underlying)."""
    if quantity <= 0:
        raise ValueError("sell() takes a positive quantity; use buy() to buy.")
    return Leg(symbol, -quantity)


@dataclass(frozen=True)
class ExitRules:
    """When the engine closes a position, checked at every step before the strategy runs.

    Rules trigger on the step's marks (bar closes, or model prices for legs that
    didn't trade) and the close order fills like any other order. Hourly bars
    don't show the path inside a step, so a target or stop that was touched and
    reversed within the step won't trigger.

    - profit_target: close when the profit reaches this fraction of the entry
      credit or debit (0.5 = half the credit kept, or half the debit gained).
    - stop_loss: close when the loss reaches this multiple of the entry credit or
      debit (2.0 = lost twice the credit).
    - close_at_dte: close at the first step when the nearest leg's days to
      expiration is at most this.
    - close_at_time: close at the first step ending at or after this New York
      time on the nearest leg's expiration day, or every day with
      close_at_time_every_day.
    - close_at_expiry: close at the last step of the expiration day instead of
      letting the legs settle (avoids exercise and assignment).

    Profit and loss are gross of fees, against the opening order's net premium.
    """

    profit_target: float | None = None
    stop_loss: float | None = None
    close_at_dte: int | None = None
    close_at_time: dt.time | None = None
    close_at_time_every_day: bool = False
    close_at_expiry: bool = False

    def __post_init__(self) -> None:
        if self.profit_target is not None and self.profit_target <= 0:
            raise ValueError("profit_target must be positive (e.g. 0.5 for 50%).")
        if self.stop_loss is not None and self.stop_loss <= 0:
            raise ValueError("stop_loss must be positive (e.g. 2.0 for a loss of twice the credit).")
        if self.close_at_dte is not None and self.close_at_dte < 0:
            raise ValueError("close_at_dte can't be negative.")
        if isinstance(self.close_at_time, str):
            object.__setattr__(self, "close_at_time", dt.time.fromisoformat(self.close_at_time))
        if self.close_at_time_every_day and self.close_at_time is None:
            raise ValueError("close_at_time_every_day needs close_at_time.")


class OrderStatus(str, Enum):
    PENDING = "pending"
    FILLED = "filled"
    REJECTED = "rejected"


@dataclass(frozen=True)
class Fill:
    """One leg's fill. Prices are per share; `slippage` is how far the price
    moved against the trade from `base_price`. `fees` covers the whole leg.
    Settlement fills (expiration, exercise, assignment) have no order id."""

    order_id: int | None
    position_id: int | None
    time: pd.Timestamp
    symbol: str
    quantity: int
    multiplier: float
    price: float
    base_price: float
    source: str
    slippage: float
    fees: float

    @property
    def cash_flow(self) -> float:
        """Cash in (positive) or out (negative), fees included."""
        return -self.price * self.quantity * self.multiplier - self.fees


@dataclass
class Order:
    """A multi-leg order that fills atomically: every leg fills or none do."""

    id: int
    legs: tuple[Leg, ...]
    quantity: int
    kind: OrderKind
    submitted_at: pd.Timestamp
    position_id: int | None = None
    tag: str = ""
    reason: str = ""
    exit_rules: ExitRules | None = None
    status: OrderStatus = OrderStatus.PENDING
    filled_at: pd.Timestamp | None = None
    message: str = ""
    fills: list[Fill] = field(default_factory=list)

    @property
    def scaled_legs(self) -> list[Leg]:
        return [Leg(leg.symbol, leg.quantity * self.quantity) for leg in self.legs]

    @property
    def filled(self) -> bool:
        return self.status is OrderStatus.FILLED

    @property
    def rejected(self) -> bool:
        return self.status is OrderStatus.REJECTED

    def describe(self) -> str:
        legs = ", ".join(f"{leg.quantity * self.quantity:+d} {leg.symbol}" for leg in self.legs)
        return f"order {self.id} ({self.kind}{', ' + self.tag if self.tag else ''}: {legs})"
