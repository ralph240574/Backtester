"""An option chain with helpers for picking contracts.

`MarketData.get_chain` (and so `ctx.chain`) returns a `Chain`: a DataFrame with
the columns described there, plus methods. Filters return a smaller Chain, so
they can be chained; pickers return one contract as a row (a Series), or None
when nothing qualifies:

    puts = ctx.chain.puts().traded_this_step().nearest_dte(45, within=10)
    short = puts.nearest_delta(0.30)
    long = puts.nearest_delta(0.20)
    if short is not None and long is not None:
        ctx.open([sell(short.symbol), buy(long.symbol)])
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Literal

import pandas as pd

OptionType = Literal["call", "put"]


class Chain(pd.DataFrame):
    """An option chain as of one step. `attrs` holds as_of, step_start, session,
    step, underlying_price, rate and dividend_yield."""

    @property
    def _constructor(self) -> type[Chain]:
        return Chain

    # What's in it

    @property
    def spot(self) -> float:
        """The underlying's price at the chain's step end."""
        return float(self.attrs.get("underlying_price", math.nan))

    @property
    def expirations(self) -> list[dt.date]:
        return sorted(set(self["expiration"]))

    @property
    def strikes(self) -> list[float]:
        return sorted(set(self["strike"]))

    # Filters

    def calls(self) -> Chain:
        return self[self["type"] == "call"]

    def puts(self) -> Chain:
        return self[self["type"] == "put"]

    def of_type(self, type: OptionType) -> Chain:
        if type not in ("call", "put"):
            raise ValueError(f"Option type must be 'call' or 'put', got {type!r}.")
        return self[self["type"] == type]

    def expiring(self, expiration: dt.date) -> Chain:
        """Contracts expiring on `expiration`."""
        return self[self["expiration"] == expiration]

    def dte_between(self, low: int, high: int) -> Chain:
        """Contracts with low <= days to expiration <= high (0 = expiring today)."""
        return self[self["dte"].between(low, high)]

    def nearest_dte(self, days: int, *, within: int | None = None) -> Chain:
        """Contracts of the one expiration whose days to expiration is nearest
        `days` (0 = expiring today). Ties go to the later expiration. Empty when
        no expiration is within `within` days of the target."""
        if self.empty:
            return self
        by_expiration = self.drop_duplicates("expiration")[["expiration", "dte"]]
        distance = (by_expiration["dte"] - days).abs()
        best = by_expiration.assign(distance=distance).sort_values(
            ["distance", "expiration"], ascending=[True, False], kind="stable"
        ).iloc[0]
        if within is not None and best["distance"] > within:
            return self.iloc[0:0]
        return self.expiring(best["expiration"])

    def strikes_between(self, low: float | None = None, high: float | None = None) -> Chain:
        keep = pd.Series(True, index=self.index)
        if low is not None:
            keep &= self["strike"] >= low
        if high is not None:
            keep &= self["strike"] <= high
        return self[keep]

    def min_volume(self, volume: int) -> Chain:
        """Contracts whose latest step bar traded at least `volume` contracts."""
        return self[self["volume"] >= volume]

    def min_trades(self, trades: int) -> Chain:
        """Contracts whose latest step bar had at least `trades` trades."""
        return self[self["trade_count"] >= trades]

    def traded_this_step(self) -> Chain:
        """Contracts that traded in the chain's own step. With fill_price "close",
        an order fills at this step's bar, so only these can fill now."""
        start = self.attrs.get("step_start")
        if start is None:
            raise ValueError("This chain has no step_start in attrs; build it with MarketData.get_chain.")
        return self[self["bar_start"] >= start]

    def with_greeks(self) -> Chain:
        """Contracts with an IV and greeks (see the `note` column for why others have none)."""
        return self[self["delta"].notna()]

    # Pickers

    def nearest_delta(self, delta: float, type: OptionType | None = None) -> pd.Series | None:
        """The contract whose delta is nearest `delta` in size: 0.30 and -0.30
        both mean a 30-delta put among puts. Without `type`, a chain holding one
        type uses it; otherwise a negative `delta` means puts and a positive one
        calls. Contracts without greeks are skipped."""
        candidates = self._typed(type, sign=delta).with_greeks()
        return _nearest(candidates, (candidates["delta"].abs() - abs(delta)).abs())

    def nearest_strike(self, strike: float, type: OptionType | None = None) -> pd.Series | None:
        """The contract with the strike nearest `strike`. Ties go to the lower strike."""
        candidates = self._typed(type)
        return _nearest(candidates, (candidates["strike"] - strike).abs())

    def nearest_moneyness(self, ratio: float, type: OptionType | None = None) -> pd.Series | None:
        """The contract with the strike nearest `ratio` times the underlying's
        price: 0.95 is a strike 5% below it."""
        return self.nearest_strike(self.spot * ratio, type)

    def atm(self, type: OptionType | None = None) -> pd.Series | None:
        """The contract with the strike nearest the underlying's price."""
        return self.nearest_strike(self.spot, type)

    def at_strike(self, strike: float, type: OptionType) -> pd.Series | None:
        """The contract at exactly `strike`, or None. With several expirations in
        the chain, narrow it to one first."""
        match = self.of_type(type)
        match = match[(match["strike"] - strike).abs() < 1e-6]
        if len(match) > 1:
            raise ValueError(f"{len(match)} {type}s at strike {strike:g}; narrow the chain to one expiration first.")
        return None if match.empty else match.iloc[0]

    def atm_strike(self) -> float | None:
        """The strike nearest the underlying's price that has both a call and a
        put in the chain, for straddles. None if no strike has both."""
        both = self.groupby("strike")["type"].nunique()
        both = both[both == 2].index.to_series()
        if both.empty:
            return None
        return float(both.iloc[(both - self.spot).abs().argsort(kind="stable").iloc[0]])

    def _typed(self, type: OptionType | None, sign: float = 0.0) -> Chain:
        if type is not None:
            return self.of_type(type)
        present = set(self["type"])
        if len(present) <= 1:
            return self
        if sign < 0:
            return self.puts()
        if sign > 0:
            return self.calls()
        raise ValueError("The chain holds calls and puts; pass type='call' or type='put'.")


def _nearest(candidates: Chain, distance: pd.Series) -> pd.Series | None:
    if candidates.empty:
        return None
    order = candidates.assign(_distance=distance).sort_values(["_distance", "strike"], kind="stable")
    return candidates.loc[order.index[0]]
