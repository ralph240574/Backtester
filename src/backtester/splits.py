"""Stock splits by ex-date, from the cache (download fetches them with the dividends).

Prices stay raw across a split, as strikes need. After a whole-number forward
split (2-for-1, 10-for-1) OCC turns each open contract into `ratio` contracts at
strike / ratio under a renamed symbol (often one that meant another contract
before the split), and the engine converts held options and shares the same way,
so P&L carries through. Reverse splits and other ratios (3-for-2) leave adjusted
contracts with non-100-share deliverables, which the cache leaves out, so the
engine stops a backtest that holds anything across one. Like Dividends, Splits
knows which ex-dates it's complete for, so a backtest can tell "no split" apart
from "no data".
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from backtester.data.cache import Cache


@dataclass(frozen=True)
class Split:
    underlying: str
    ex_date: dt.date
    old_rate: float
    new_rate: float

    @property
    def ratio(self) -> float:
        """New shares per old share: 10 for a 10-for-1 split, 0.02 for 1-for-50."""
        return self.new_rate / self.old_rate

    @property
    def converts(self) -> bool:
        """Whether held options carry through: only whole-number forward splits
        keep standard 100-share contracts (each becomes `ratio` of them)."""
        return self.ratio > 1 and float(self.ratio).is_integer()

    def describe(self) -> str:
        return f"{self.new_rate:g}-for-{self.old_rate:g}"


class Splits:
    """Splits keyed by underlying. `coverage` maps an underlying to the first and
    last ex-dates the data is complete for; None means complete for every date."""

    def __init__(
        self,
        splits: Iterable[Split] = (),
        source: str = "",
        coverage: Mapping[str, tuple[dt.date, dt.date]] | None = None,
    ) -> None:
        self._splits = sorted(
            (Split(s.underlying.upper(), s.ex_date, s.old_rate, s.new_rate) for s in splits),
            key=lambda s: (s.underlying, s.ex_date),
        )
        self.source = source
        self._coverage = None if coverage is None else {u.upper(): span for u, span in coverage.items()}

    @classmethod
    def unknown(cls) -> Splits:
        """No split data for any date."""
        return cls(coverage={})

    @classmethod
    def from_cache(cls, cache: Cache, underlying: str) -> Splits:
        """The splits `download` fetched for `underlying`, or unknown() if it hasn't."""
        underlying = underlying.upper()
        coverage = cache.split_coverage(underlying)
        if coverage is None:
            return cls.unknown()
        df = cache.splits(underlying)
        return cls(
            (Split(r.symbol, r.ex_date, r.old_rate, r.new_rate) for r in df.itertuples()),
            source=str(cache.splits_file(underlying)),
            coverage={underlying: (coverage.covered_from, coverage.covered_through)},
        )

    def coverage(self, underlying: str) -> tuple[dt.date, dt.date] | None:
        """First and last ex-dates covered, or None when the data is complete for every date."""
        if self._coverage is None:
            return None
        return self._coverage.get(underlying.upper(), (dt.date.max, dt.date.min))

    def covers(self, underlying: str, start: dt.date, end: dt.date) -> bool:
        span = self.coverage(underlying)
        return span is None or (span[0] <= start and end <= span[1])

    def describe_coverage(self, underlying: str) -> str:
        span = self.coverage(underlying)
        if span is None:
            return f"from {self.source or 'a table'}"
        if span[0] > span[1]:
            return "none"
        return f"ex-dates {span[0]} to {span[1]}"

    def between(self, underlying: str, after: dt.date, through: dt.date) -> list[Split]:
        """Splits with ex-dates after `after`, up to and including `through`. An
        ex-date that isn't a trading day counts toward the next session."""
        underlying = underlying.upper()
        return [s for s in self._splits if s.underlying == underlying and after < s.ex_date <= through]
