"""NYSE trading calendar, session steps and New York time helpers.

Alpaca stamps every bar with the UTC start of its interval and builds 30-minute
and 5-minute bars on clock boundaries (9:30, 9:35, ...). A session's steps start
at the open and are `step` long; the last one is cut short at the close, so a
regular day with 1-hour steps runs 9:30, 10:30, ..., 15:30-16:00 and an early
close ends at 13:00. Steps that are a multiple of 30 minutes are built from the
cache's 30-minute bars, shorter ones from its 5-minute bars (bars_for_step). A
step is only known once it has ended.
"""

from __future__ import annotations

import bisect
import datetime as dt
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")
UTC = dt.timezone.utc

StepSize = Literal["5Min", "10Min", "15Min", "30Min", "1Hour"]
STEP_SIZES: dict[str, pd.Timedelta] = {
    "5Min": pd.Timedelta(minutes=5),
    "10Min": pd.Timedelta(minutes=10),
    "15Min": pd.Timedelta(minutes=15),
    "30Min": pd.Timedelta(minutes=30),
    "1Hour": pd.Timedelta(hours=1),
}
#: Sizes of the intraday bars the cache can hold. Steps are built from these.
BarSize = Literal["5Min", "30Min"]
BAR_SIZES: dict[str, pd.Timedelta] = {"5Min": pd.Timedelta(minutes=5), "30Min": pd.Timedelta(minutes=30)}
#: The cache's standard intraday bars, downloaded for every month.
BAR = BAR_SIZES["30Min"]
REGULAR_CLOSE = dt.time(16, 0)


@lru_cache(maxsize=1)
def nyse() -> xcals.ExchangeCalendar:
    return xcals.get_calendar("XNYS")


def trading_days(start: dt.date, end: dt.date) -> list[dt.date]:
    """NYSE sessions from start to end, inclusive."""
    if end < start:
        return []
    sessions = nyse().sessions_in_range(pd.Timestamp(start), pd.Timestamp(end))
    return [ts.date() for ts in sessions]


def ny_midnight_utc(day: dt.date) -> dt.datetime:
    """Midnight in New York at the start of `day`, as a UTC datetime."""
    return dt.datetime.combine(day, dt.time(0), tzinfo=NY).astimezone(UTC)


def day_start_iso(day: dt.date) -> str:
    """RFC-3339 UTC instant for the start of `day` in New York."""
    return _iso(ny_midnight_utc(day))


def day_end_iso(day: dt.date) -> str:
    """RFC-3339 UTC instant for the last second of `day` in New York."""
    return _iso(ny_midnight_utc(day + dt.timedelta(days=1)) - dt.timedelta(seconds=1))


def _iso(ts: dt.datetime) -> str:
    return ts.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# Sessions and steps


@dataclass(frozen=True)
class Session:
    """One NYSE session. `open` and `close` are UTC timestamps."""

    day: dt.date
    open: pd.Timestamp
    close: pd.Timestamp

    @property
    def early_close(self) -> bool:
        return self.close.tz_convert(NY).time() < REGULAR_CLOSE


@dataclass(frozen=True)
class Step:
    """One decision step of a session, from `start` to `end` (UTC)."""

    day: dt.date
    index: int
    count: int
    start: pd.Timestamp
    end: pd.Timestamp

    @property
    def is_first(self) -> bool:
        return self.index == 0

    @property
    def is_last(self) -> bool:
        return self.index == self.count - 1


@dataclass(frozen=True)
class _Schedule:
    days: list[dt.date]
    opens: pd.DatetimeIndex
    closes: pd.DatetimeIndex
    by_day: dict[dt.date, int]


@lru_cache(maxsize=1)
def _schedule() -> _Schedule:
    sched = nyse().schedule
    days = [ts.date() for ts in sched.index]
    return _Schedule(
        days=days,
        opens=pd.DatetimeIndex(sched["open"]),
        closes=pd.DatetimeIndex(sched["close"]),
        by_day={day: i for i, day in enumerate(days)},
    )


def is_session(day: dt.date) -> bool:
    return day in _schedule().by_day


def previous_session(day: dt.date) -> dt.date:
    """The last NYSE session before `day` (which needn't be a session itself)."""
    days = _schedule().days
    i = bisect.bisect_left(days, day)
    if i == 0:
        raise ValueError(f"The NYSE calendar has no session before {day}.")
    return days[i - 1]


def session(day: dt.date) -> Session:
    """The NYSE session on `day`. Raises ValueError if the market is closed that day."""
    sched = _schedule()
    i = sched.by_day.get(day)
    if i is None:
        raise ValueError(f"{day} is not an NYSE trading day.")
    return Session(day, sched.opens[i], sched.closes[i])


def session_close(day: dt.date) -> pd.Timestamp:
    """When trading ends on `day`: the session close (13:00 ET on early closes),
    or 16:00 ET if `day` isn't a trading day."""
    i = _schedule().by_day.get(day)
    if i is not None:
        return _schedule().closes[i]
    return pd.Timestamp(dt.datetime.combine(day, REGULAR_CLOSE, tzinfo=NY)).tz_convert(UTC)


def session_steps(sess: Session, step: StepSize) -> list[Step]:
    """The steps of a session: start at the open, `step` long, the last one cut at the close."""
    size = _step_size(step)
    starts = []
    start = sess.open
    while start < sess.close:
        starts.append(start)
        start = start + size
    count = len(starts)
    return [Step(sess.day, i, count, s, min(s + size, sess.close)) for i, s in enumerate(starts)]


def step_at_or_before(ts: pd.Timestamp | dt.datetime, step: StepSize) -> Step | None:
    """The latest step that had ended by `ts`, or None if no session had a finished step yet.
    Before the first step of a session ends, this is the previous session's last step."""
    ts = to_utc(ts)
    sched = _schedule()
    i = int(sched.opens.searchsorted(ts, side="right")) - 1
    while i >= 0:
        steps = session_steps(Session(sched.days[i], sched.opens[i], sched.closes[i]), step)
        done = [s for s in steps if s.end <= ts]
        if done:
            return done[-1]
        i -= 1
    return None


def to_utc(ts: pd.Timestamp | dt.datetime) -> pd.Timestamp:
    """A timezone-aware timestamp in UTC. Naive times are rejected: they're ambiguous."""
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        raise ValueError(f"Timestamp {ts} has no timezone. Pass a UTC or America/New_York time.")
    return ts.tz_convert(UTC)


def bars_for_step(step: StepSize) -> BarSize:
    """The cached bars a step is built from: 30-minute bars for steps that are a
    multiple of 30 minutes (so existing runs read what they always did), else 5-minute."""
    return "30Min" if _step_size(step) % BAR_SIZES["30Min"] == pd.Timedelta(0) else "5Min"


def _bar_size(bar: str) -> pd.Timedelta:
    try:
        return BAR_SIZES[bar]
    except KeyError:
        raise ValueError(f"Unknown bar size {bar!r}; expected one of {sorted(BAR_SIZES)}") from None


def _step_size(step: str) -> pd.Timedelta:
    try:
        return STEP_SIZES[step]
    except KeyError:
        raise ValueError(f"Unknown step {step!r}; expected one of {sorted(STEP_SIZES)}") from None


# Bars


def _session_bounds(dates: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Each row's session open and close (UTC), NaT where the date isn't a session."""
    sched = _schedule()
    unique = pd.unique(dates)
    position = {day: sched.by_day.get(day, -1) for day in unique}
    rows = dates.map(position).to_numpy(dtype="int64")
    found = rows >= 0
    take = np.where(found, rows, 0)
    open_ = sched.opens.take(take).where(found)
    close = sched.closes.take(take).where(found)
    return pd.Series(open_, index=dates.index), pd.Series(close, index=dates.index)


def regular_hours(bars: pd.DataFrame, bar: BarSize = "30Min") -> pd.DataFrame:
    """Keep only `bar` bars that lie inside their session: drops pre-market,
    after-hours and anything after an early close. Expects the cache's bar columns."""
    if bars.empty:
        return bars.copy()
    size = _bar_size(bar)
    ts = bars["timestamp"]
    minutes = int(size / pd.Timedelta(minutes=1))
    misaligned = (ts.dt.second != 0) | (ts.dt.minute % minutes != 0)
    if misaligned.any():
        raise ValueError(
            f"{int(misaligned.sum())} bars don't start on a {minutes}-minute boundary "
            f"(first: {ts[misaligned].iloc[0]}); expected {bar} bars."
        )
    open_, close = _session_bounds(bars["date"])
    keep = (ts >= open_) & (ts + size <= close)
    return bars[keep.to_numpy()].reset_index(drop=True)


STEP_BAR_COLUMNS = [
    "symbol", "date", "step", "start", "end", "open", "high", "low", "close",
    "volume", "trade_count", "vwap", "last_bar_end",
]


def aggregate_steps(bars: pd.DataFrame, step: StepSize, bar: BarSize = "30Min") -> pd.DataFrame:
    """Combine regular-hours `bar` bars into session steps.

    One row per symbol and step that had trades: open of the first bar, high and
    low over the step, close of the last bar, summed volume and trade count, and
    volume-weighted VWAP. `last_bar_end` is the end of the last bar with trades,
    so the close is a trade from before that time. Rows are sorted by step end,
    then symbol. The step must be a whole number of bars.
    """
    size, bar_size = _step_size(step), _bar_size(bar)
    if size % bar_size != pd.Timedelta(0):
        raise ValueError(f"{step} steps can't be built from {bar} bars.")
    if bars.empty:
        return pd.DataFrame({c: pd.Series(dtype=_STEP_DTYPES.get(c, "float64")) for c in STEP_BAR_COLUMNS})
    open_, close = _session_bounds(bars["date"])
    ts = bars["timestamp"]
    if ((ts < open_) | (ts + bar_size > close)).any():
        raise ValueError("aggregate_steps needs regular-hours bars; filter with regular_hours() first.")
    index = ((ts - open_) // size).astype("int64")
    start = open_ + index * size
    end = (start + size).where(start + size <= close, close)
    df = pd.DataFrame(
        {
            "symbol": bars["symbol"].to_numpy(),
            "date": bars["date"].to_numpy(),
            "step": index.to_numpy(),
            # .array keeps tz-aware datetimes vectorized; .to_numpy() would box them.
            "start": start.array,
            "end": end.array,
            "timestamp": ts.array,
            "open": bars["open"].to_numpy(),
            "high": bars["high"].to_numpy(),
            "low": bars["low"].to_numpy(),
            "close": bars["close"].to_numpy(),
            "volume": bars["volume"].to_numpy(),
            "trade_count": bars["trade_count"].to_numpy(),
            "pv": (bars["vwap"] * bars["volume"]).to_numpy(),
        }
    )
    df = df.sort_values(["symbol", "timestamp"], kind="stable")
    out = df.groupby(["symbol", "date", "step"], sort=False).agg(
        start=("start", "first"),
        end=("end", "first"),
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        trade_count=("trade_count", "sum"),
        pv=("pv", "sum"),
        last_bar_end=("timestamp", "max"),
    )
    out = out.reset_index()
    out["vwap"] = np.where(out["volume"] > 0, out["pv"] / out["volume"].where(out["volume"] > 0), np.nan)
    out["last_bar_end"] = out["last_bar_end"] + bar_size
    out = out.sort_values(["end", "symbol"], kind="stable").reset_index(drop=True)
    return out[STEP_BAR_COLUMNS]


_STEP_DTYPES = {
    "symbol": "str",
    "date": "object",
    "step": "int64",
    "start": "datetime64[ns, UTC]",
    "end": "datetime64[ns, UTC]",
    "volume": "int64",
    "trade_count": "int64",
    "last_bar_end": "datetime64[ns, UTC]",
}
