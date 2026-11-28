"""Simplified buying-power rules for a cash account.

Buying power is cash minus what open positions reserve. Premium received is
already in cash, so a position reserves the most its option legs can lose at
expiry, from intrinsic values alone:

- The payoff is checked at each short leg's expiration, counting only legs that
  expire then or later (a long that expires first can't cover a short), at an
  underlying price of 0 and at every strike.
- Short calls beyond the top strike need cover: long calls in the same position,
  or shares the portfolio holds. Shares go to positions in the order they opened.

So a vertical reserves its width, a cash-secured put its strike x 100, a covered
call nothing, an iron condor its wider wing, and a calendar nothing beyond the
debit it paid. Short calls with no cover are undefined risk. They're rejected
unless margin.naked_options is on, which reserves the CBOE naked requirement
for them instead and caps every position's requirement at it. Short stock, which
only comes from exercise or assignment, reserves its market value. Long options
and long stock are paid in full.

Long legs in one position never cover short legs in another.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from backtester.config import MarginSettings
from backtester.engine.portfolio import HeldOption, Portfolio


@dataclass(frozen=True)
class PositionRequirement:
    amount: float
    #: Shares of the underlying that cover this position's short calls.
    covered_shares: int
    #: Short calls with no cover, in shares.
    uncovered_shares: int


@dataclass(frozen=True)
class MarginState:
    cash: float
    reserved: float
    positions: dict[int, PositionRequirement]
    #: Positions with uncovered short calls while naked options aren't allowed.
    undefined: tuple[int, ...]

    @property
    def buying_power(self) -> float:
        return self.cash - self.reserved


def expiry_loss(legs: Iterable[HeldOption]) -> tuple[float, int]:
    """The most the legs can lose at expiry (intrinsic values, premium excluded),
    ignoring losses from short calls above the top strike, and how many shares
    those short calls need for cover."""
    legs = [leg for leg in legs if leg.quantity != 0]
    shorts = [leg for leg in legs if leg.quantity < 0]
    worst, need = 0.0, 0
    for expiration in sorted({leg.expiration for leg in shorts}):
        alive = [leg for leg in legs if leg.expiration >= expiration]
        grid = [0.0, *sorted({leg.strike for leg in alive})]
        payoff = min(sum(leg.intrinsic(s) * leg.quantity * leg.multiplier for leg in alive) for s in grid)
        worst = max(worst, -payoff)
        slope = sum(leg.quantity * leg.multiplier for leg in alive if leg.is_call)
        need = max(need, int(round(-slope)))
    return worst, need


def naked_requirement(legs: Iterable[HeldOption], spot: float, settings: MarginSettings) -> float:
    """CBOE naked requirement summed over short legs: the option's value plus
    naked_pct of the underlying less the out-of-the-money amount, at least
    naked_min_pct of the underlying (calls) or the strike (puts)."""
    total = 0.0
    for leg in legs:
        if leg.quantity >= 0:
            continue
        value = leg.mark if leg.mark == leg.mark else leg.intrinsic(spot)
        if leg.is_call:
            otm, floor = max(leg.strike - spot, 0.0), settings.naked_min_pct * spot
        else:
            otm, floor = max(spot - leg.strike, 0.0), settings.naked_min_pct * leg.strike
        total += (value + max(settings.naked_pct * spot - otm, floor)) * -leg.quantity * leg.multiplier
    return total


def margin_state(portfolio: Portfolio, underlying: str, spot: float, settings: MarginSettings) -> MarginState:
    """Reserved cash and buying power for the portfolio at underlying price `spot`."""
    shares = portfolio.shares(underlying)
    available = max(shares, 0)
    reserved = 0.0
    requirements: dict[int, PositionRequirement] = {}
    undefined: list[int] = []
    for position_id in sorted(portfolio.positions):
        legs = portfolio.positions[position_id].open_legs
        loss, need = expiry_loss(legs)
        covered = min(need, available)
        available -= covered
        uncovered = need - covered
        if uncovered:
            amount = naked_requirement(legs, spot, settings)
            if not settings.naked_options:
                undefined.append(position_id)
        elif settings.naked_options:
            amount = min(loss, naked_requirement(legs, spot, settings))
        else:
            amount = loss
        requirements[position_id] = PositionRequirement(amount, covered, uncovered)
        reserved += amount
    if shares < 0:
        reserved += -shares * spot
    return MarginState(portfolio.cash, reserved, requirements, tuple(undefined))
