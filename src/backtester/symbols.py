"""OCC option symbols, e.g. SPY240315C00500000."""

from __future__ import annotations

import datetime as dt
from typing import Literal, NamedTuple

OptionType = Literal["call", "put"]


class OccSymbol(NamedTuple):
    root: str
    expiration: dt.date
    type: OptionType
    strike: float


def occ_symbol(root: str, expiration: dt.date, option_type: OptionType, strike: float) -> str:
    """Build an OCC symbol the way Alpaca writes it (root without padding)."""
    flag = {"call": "C", "put": "P"}[option_type]
    return f"{root}{expiration:%y%m%d}{flag}{round(strike * 1000):08d}"


def parse_occ(symbol: str) -> OccSymbol:
    """Split an OCC symbol into root, expiration, type and strike."""
    if len(symbol) < 16:
        raise ValueError(f"Not an OCC option symbol: {symbol!r}")
    root, date_part, flag, strike_part = symbol[:-15], symbol[-15:-9], symbol[-9], symbol[-8:]
    if flag not in ("C", "P") or not date_part.isdigit() or not strike_part.isdigit():
        raise ValueError(f"Not an OCC option symbol: {symbol!r}")
    expiration = dt.datetime.strptime(date_part, "%y%m%d").date()
    return OccSymbol(root, expiration, "call" if flag == "C" else "put", int(strike_part) / 1000)
