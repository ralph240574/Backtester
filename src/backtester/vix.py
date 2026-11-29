"""VIX, the Cboe Volatility Index: its daily closes, for strategies to filter on.

Alpaca has no index levels, so `download-vix` fetches Cboe's free daily file
(open, high, low and close since 1990) into the cache's indexes/VIX.parquet.

VIX's daily close is set at 16:15 New York time, after the last regular-hours
step, so no step can know its own session's close. A strategy sees the closes of
earlier sessions only: `ctx.vix` on any step of a session is the close of the
NYSE session before it.

Cboe's file also has rows for days NYSE is closed (values from Cboe's extended
session on holidays like Thanksgiving). The cache keeps them as downloaded;
reading keeps only NYSE sessions from 2006 on, where the calendar starts.
"""

from __future__ import annotations

import bisect
import datetime as dt
import io
import logging

import httpx
import numpy as np
import pandas as pd

from backtester.data.cache import Cache
from backtester.data.market import DataNotCachedError
from backtester.sessions import nyse, previous_session, trading_days

log = logging.getLogger(__name__)

CBOE_VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
DOWNLOAD_HINT = "Run `python -m backtester download-vix` to fetch it."
_COLUMNS = ["DATE", "OPEN", "HIGH", "LOW", "CLOSE"]


class VixDownloadError(RuntimeError):
    """Cboe's file couldn't be fetched."""


def fetch_vix(
    *, url: str = CBOE_VIX_URL, transport: httpx.BaseTransport | None = None, timeout: float = 30.0
) -> pd.DataFrame:
    """Download Cboe's daily VIX file and parse it (see parse_cboe_csv)."""
    try:
        with httpx.Client(
            transport=transport, timeout=timeout, follow_redirects=True, headers={"User-Agent": "backtester"}
        ) as client:
            response = client.get(url)
    except httpx.HTTPError as exc:
        raise VixDownloadError(f"Couldn't reach Cboe for the VIX file ({type(exc).__name__}): {url}") from exc
    if response.status_code != 200:
        raise VixDownloadError(f"Cboe returned HTTP {response.status_code} for {url}.")
    return parse_cboe_csv(response.text, source=url)


def parse_cboe_csv(text: str, source: str = "the VIX file") -> pd.DataFrame:
    """Cboe's DATE (MM/DD/YYYY), OPEN, HIGH, LOW, CLOSE rows as a frame matching
    INDEX_SCHEMA, sorted by date. Raises ValueError on anything unreadable."""
    df = pd.read_csv(io.StringIO(text), dtype=str)
    df.columns = [str(c).strip().upper() for c in df.columns]
    missing = [c for c in _COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{source} has no {', '.join(missing)} column; its header is {list(df.columns)}.")
    if df.empty:
        raise ValueError(f"{source} has no rows.")
    dates = pd.to_datetime(df["DATE"].str.strip(), format="%m/%d/%Y", errors="coerce")
    values = df[_COLUMNS[1:]].apply(lambda col: pd.to_numeric(col.str.strip(), errors="coerce"))
    bad = dates.isna() | values.isna().any(axis=1) | (values <= 0).any(axis=1)
    if bad.any():
        row = int(np.argmax(bad.to_numpy()))
        raise ValueError(f"{source} line {row + 2} has an unreadable date or value: {','.join(df.iloc[row].astype(str))}")
    frame = pd.DataFrame({"date": dates.dt.date, **{c.lower(): values[c].astype(float) for c in _COLUMNS[1:]}})
    if frame["date"].duplicated().any():
        day = frame.loc[frame["date"].duplicated(), "date"].iloc[0]
        raise ValueError(f"{source} has {day} more than once.")
    return frame.sort_values("date", ignore_index=True)


class Vix:
    """VIX's daily closes on NYSE sessions, oldest first."""

    def __init__(self, frame: pd.DataFrame, source: str = "") -> None:
        frame = frame.sort_values("date")
        first_calendar_day = nyse().first_session.date()
        in_calendar = frame["date"] >= first_calendar_day
        sessions = set(trading_days(first_calendar_day, frame["date"].max())) if in_calendar.any() else set()
        keep = ~in_calendar | frame["date"].isin(sessions)
        #: Rows dropped because NYSE was closed that day.
        self.skipped_days: list[dt.date] = list(frame.loc[~keep, "date"])
        frame = frame[keep]
        self._dates: list[dt.date] = list(frame["date"])
        self._closes = frame["close"].to_numpy(dtype=float)
        self.source = source
        self._warned: set[dt.date] = set()

    @classmethod
    def from_cache(cls, cache: Cache) -> Vix:
        frame = cache.index_values("VIX")
        if frame is None or frame.empty:
            raise DataNotCachedError(f"No VIX data is cached in {cache.root}. {DOWNLOAD_HINT}")
        return cls(frame, source=str(cache.index_file("VIX")))

    @property
    def first(self) -> dt.date:
        return self._dates[0]

    @property
    def last(self) -> dt.date:
        return self._dates[-1]

    def closes_before(self, day: dt.date, n: int = 1) -> pd.Series:
        """The last `n` closes of sessions before `day`, oldest first, indexed by date.

        Raises DataNotCachedError when the data ends before the previous session or
        has fewer than `n` closes before `day`. A session missing inside the data is
        skipped with a warning, so the newest close is then older than expected.
        """
        if n < 1:
            raise ValueError(f"Ask for at least one VIX close, not {n}.")
        expected = previous_session(day)
        if not self._dates or expected > self.last:
            ends = f"ends on {self.last}" if self._dates else "is empty"
            raise DataNotCachedError(
                f"The VIX data ({self.source or 'a table'}) {ends}, but {day} needs the close of {expected}. "
                + DOWNLOAD_HINT.replace("fetch it", "update it")
            )
        end = bisect.bisect_left(self._dates, day)  # how many dates are before `day`
        if end < n:
            raise DataNotCachedError(
                f"The VIX data ({self.source or 'a table'}) starts on {self.first}, "
                f"so {day} doesn't have {n} close(s) before it."
            )
        newest = self._dates[end - 1]
        if newest != expected and expected not in self._warned:
            self._warned.add(expected)
            log.warning("The VIX data has no close for %s; using %s's (%.2f) on %s.",
                        expected, newest, self._closes[end - 1], day)
        return pd.Series(self._closes[end - n:end], index=pd.Index(self._dates[end - n:end], name="date"), name="vix")
