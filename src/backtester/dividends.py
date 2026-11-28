"""Cash dividends per share by ex-date.

They come from the cache (downloaded from Alpaca with the bars) or from a CSV
you supply with columns underlying, ex_date and amount. Each source says which
ex-dates it's complete for, so a backtest can tell "no dividend" apart from
"no data".
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from backtester.config import ConfigError
from backtester.data.cache import Cache


class Dividends:
    """Cash dividends keyed by underlying and ex-date.

    `coverage` maps an underlying to the first and last ex-dates the table is
    complete for. None means complete for every date (a table or CSV you supply).
    """

    def __init__(
        self,
        table: Mapping[tuple[str, dt.date], float] | None = None,
        source: str = "",
        coverage: Mapping[str, tuple[dt.date, dt.date]] | None = None,
    ) -> None:
        self._table = {(underlying.upper(), day): float(amount) for (underlying, day), amount in (table or {}).items()}
        self.source = source
        self._coverage = None if coverage is None else {u.upper(): span for u, span in coverage.items()}

    @classmethod
    def unknown(cls) -> Dividends:
        """No dividend data for any date."""
        return cls(coverage={})

    @classmethod
    def from_csv(cls, path: Path) -> Dividends:
        if not path.exists():
            raise ConfigError(f"Dividends file not found: {path}")
        df = pd.read_csv(path)
        missing = {"underlying", "ex_date", "amount"} - set(df.columns)
        if missing:
            raise ConfigError(f"{path} needs columns underlying, ex_date and amount; missing {sorted(missing)}.")
        dates = pd.to_datetime(df["ex_date"], errors="coerce")
        amounts = pd.to_numeric(df["amount"], errors="coerce")
        bad = dates.isna() | amounts.isna() | (amounts < 0)
        if bad.any():
            raise ConfigError(f"{path} row {int(bad.idxmax()) + 2} has an unreadable ex_date or amount.")
        return cls(_sum_by_key(df["underlying"].str.upper(), dates.dt.date, amounts), source=str(path))

    @classmethod
    def from_cache(cls, cache: Cache, underlying: str) -> Dividends:
        """The dividends `download` fetched for `underlying`, or unknown() if it hasn't."""
        underlying = underlying.upper()
        coverage = cache.dividend_coverage(underlying)
        if coverage is None:
            return cls.unknown()
        df = cache.dividends(underlying)
        return cls(
            _sum_by_key(df["symbol"], df["ex_date"], df["amount"]),
            source=str(cache.dividends_file(underlying)),
            coverage={underlying: (coverage.covered_from, coverage.covered_through)},
        )

    def coverage(self, underlying: str) -> tuple[dt.date, dt.date] | None:
        """First and last ex-dates covered, or None when the data is complete for every date."""
        if self._coverage is None:
            return None
        return self._coverage.get(underlying.upper(), (dt.date.max, dt.date.min))

    def covers(self, underlying: str, day: dt.date) -> bool:
        span = self.coverage(underlying)
        return span is None or span[0] <= day <= span[1]

    def describe_coverage(self, underlying: str) -> str:
        span = self.coverage(underlying)
        if span is None:
            return f"from {self.source or 'a table'}"
        if span[0] > span[1]:
            return "none"
        return f"ex-dates {span[0]} to {span[1]}"

    def amount(self, underlying: str, ex_date: dt.date) -> float:
        """Dividend per share going ex on `ex_date` (0 if none)."""
        return self._table.get((underlying.upper(), ex_date), 0.0)

    def ex_dates(self, underlying: str, after: dt.date, through: dt.date) -> list[dt.date]:
        """Ex-dates after `after`, up to and including `through`, in order."""
        underlying = underlying.upper()
        return sorted(day for (u, day) in self._table if u == underlying and after < day <= through)

    def between(self, underlying: str, after: dt.date, through: dt.date) -> float:
        """Dividends per share with ex-dates after `after`, up to and including
        `through`. An ex-date that isn't a trading day counts toward the next session."""
        underlying = underlying.upper()
        return sum(
            amount for (u, day), amount in self._table.items() if u == underlying and after < day <= through
        )


def _sum_by_key(underlyings, days, amounts) -> dict[tuple[str, dt.date], float]:
    table: dict[tuple[str, dt.date], float] = {}
    for underlying, day, amount in zip(underlyings, days, amounts):
        key = (str(underlying).upper(), day)
        table[key] = table.get(key, 0.0) + float(amount)
    return table
