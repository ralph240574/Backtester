"""Look-ahead-safe reads of the cache: session steps, underlying prices and option chains.

Everything is asked for "as of" a timestamp, which snaps back to the latest step
that had ended by then. Only bars of that step's session that had closed by the
step's end are visible.

Steps that are a multiple of 30 minutes are built from the cache's 30-minute
bars, shorter steps (5, 10, 15 minutes) from its 5-minute bars.

Implied volatility is solved once per option step bar: the bar's close against
the underlying's close in the same intraday bar (30- or 5-minute) as the option's
last trade, with time to expiry from that bar's end. A chain then prices greeks at its own time,
with the underlying's price then, using each contract's IV from its latest bar.
IV and greeks are NaN when that bar's last trade is older than
`pricing.max_trade_age_minutes`, so a chain only shows greeks for contracts that
traded recently.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtester.chain import Chain
from backtester.config import Config
from backtester.data.cache import Cache, MonthEntry
from backtester.data.download import fingerprint
from backtester.data.frames import BAR_SCHEMA, empty_frame
from backtester.pricing import MINUTES_PER_YEAR, SECONDS_PER_YEAR, BlackScholesMerton, Pricer
from backtester.rates import RateCurve
from backtester.sessions import (
    BAR_SIZES,
    UTC,
    Session,
    Step,
    aggregate_steps,
    bars_for_step,
    regular_hours,
    session,
    session_close,
    session_steps,
    step_at_or_before,
    trading_days,
)

log = logging.getLogger(__name__)

DAILY_STOCK_DATASET = "stock_bars_1Day"

CHAIN_COLUMNS = [
    "symbol", "type", "strike", "expiration", "dte", "multiplier",
    "bar_start", "last_bar_end", "age",
    "open", "high", "low", "close", "volume", "trade_count", "vwap",
    "underlying", "tte", "iv", "delta", "gamma", "theta", "vega", "rho", "note",
]

#: Why a chain row has no IV or greeks.
NOTES = {
    "stale": "the contract's last trade is older than max_trade_age_minutes",
    "expiring": "less time to expiry than min_time_to_expiry_minutes",
    "below_intrinsic": "the close is below intrinsic value against the paired underlying price",
    "no_underlying": "no underlying price for the bar's last trade",
    "no_solution": "no volatility within iv_min..iv_max reproduces the close",
}


class DataNotCachedError(LookupError):
    """The cache doesn't cover the requested underlying and day."""


@dataclass
class _Day:
    session: Session
    steps: list[Step]
    underlying: pd.DataFrame
    options: pd.DataFrame


class MarketData:
    """Read-only view of cached bars by session step. Never calls Alpaca."""

    def __init__(
        self,
        cache: Cache,
        config: Config,
        *,
        pricer: Pricer | None = None,
        rates: RateCurve | None = None,
        cached_days: int = 3,
        cached_months: int = 2,
    ) -> None:
        self.cache = cache
        self.config = config
        self.step = config.session.step
        #: The cached intraday bars the steps are built from: "30Min" or "5Min".
        self.bars = bars_for_step(self.step)
        self._bar = BAR_SIZES[self.bars]
        self._option_dataset = f"option_bars_{self.bars}"
        self._stock_dataset = f"stock_bars_{self.bars}"
        p = config.pricing
        self.min_tte_years = p.min_time_to_expiry_minutes / MINUTES_PER_YEAR
        self.max_trade_age = pd.Timedelta(minutes=p.max_trade_age_minutes)
        self.pricer: Pricer = pricer or BlackScholesMerton(
            min_tte_years=self.min_tte_years, vol_bounds=(p.iv_min, p.iv_max)
        )
        self.rates = rates or RateCurve.from_settings(p)
        self._fingerprint = fingerprint(config)
        self._cached_days = cached_days
        self._cached_months = cached_months
        self._days: OrderedDict[tuple[str, dt.date], _Day] = OrderedDict()
        self._months: OrderedDict[tuple[str, str, str], dict[dt.date, pd.DataFrame]] = OrderedDict()
        self._contracts: dict[str, pd.DataFrame] = {}
        self._daily: dict[tuple[str, str, str], dict[dt.date, float]] = {}
        self._manifests: dict[tuple[str, str], dict[str, MonthEntry]] = {}
        self._warned_months: set[tuple[str, str]] = set()

    # Calendar

    def sessions(self, start: dt.date, end: dt.date) -> list[Session]:
        return [session(day) for day in trading_days(start, end)]

    def steps(self, day: dt.date) -> list[Step]:
        return session_steps(session(day), self.step)

    def step_at(self, timestamp: pd.Timestamp | dt.datetime) -> Step:
        """The latest step that had ended by `timestamp`."""
        step = step_at_or_before(timestamp, self.step)
        if step is None:
            raise ValueError(f"No trading session had a finished step by {timestamp}.")
        return step

    # Underlying

    def underlying_bars(self, underlying: str, timestamp: pd.Timestamp | dt.datetime) -> pd.DataFrame:
        """The underlying's regular-hours step bars in the session, up to the step at `timestamp`."""
        step = self.step_at(timestamp)
        bars = self._day(underlying, step.day).underlying
        return bars[bars["end"] <= step.end].reset_index(drop=True)

    def underlying_price(self, underlying: str, timestamp: pd.Timestamp | dt.datetime) -> float:
        """The underlying's close at the step at `timestamp` (NaN if it hasn't traded yet that session)."""
        step = self.step_at(timestamp)
        return self._spot(underlying, self._day(underlying, step.day), step.end)

    def underlying_bar(self, underlying: str, step: Step) -> pd.Series | None:
        """The underlying's bar for exactly this step, or None if it had no trades."""
        bars = self._day(underlying, step.day).underlying
        hit = bars[bars["end"] == step.end]
        return None if hit.empty else hit.iloc[-1]

    def official_close(self, underlying: str, day: dt.date) -> float:
        """The underlying's official close on `day` from the raw daily bar (it includes
        the closing auction). NaN if there's no daily bar."""
        key = (underlying.upper(), DAILY_STOCK_DATASET, f"{day:%Y-%m}")
        closes = self._daily.get(key)
        if closes is None:
            first = dt.date(day.year, day.month, 1)
            last = (pd.Timestamp(first) + pd.offsets.MonthEnd(0)).date()
            bars = self.cache.read(key[0], DAILY_STOCK_DATASET, first, last)
            closes = self._daily[key] = dict(zip(bars["date"], bars["close"].astype(float)))
        return float(closes.get(day, float("nan")))

    # Options

    def option_bars(self, underlying: str, step: Step) -> pd.DataFrame:
        """Option step bars of the step's session that had ended by the step's end,
        sorted by end then symbol, with the contract fields and each bar's IV (see
        the module docstring). A contract traded in the step if its bar's `end`
        equals the step's end."""
        bars = self._day(underlying, step.day).options
        return bars[bars["end"] <= step.end]

    def contract(self, underlying: str, symbol: str) -> pd.Series:
        """Type, strike, expiration and multiplier of a cached contract. KeyError if unknown."""
        table = self._contract_table(underlying.upper())
        if symbol not in table.index:
            raise KeyError(f"{symbol} isn't in the cached {underlying.upper()} contracts.")
        return table.loc[symbol]

    def check_cached(self, underlying: str, start: dt.date, end: dt.date) -> None:
        """Raise DataNotCachedError if any session from start to end isn't cached."""
        for day in trading_days(start, end):
            self._check_cached(underlying.upper(), day)

    # Chain

    def get_chain(self, underlying: str, timestamp: pd.Timestamp | dt.datetime) -> Chain:
        """Option chain as of the latest step that had ended by `timestamp`.

        One row per contract that traded in the session by then, from its latest
        step bar: prices, volume and trade count are that bar's. `last_bar_end`
        is the end of the bar's last intraday interval with trades and `age` is
        the time from then to the chain's step end. `underlying`, `tte` and the
        greeks are at the step end. `note` says why IV or greeks are missing; see
        NOTES. `attrs` holds as_of, step_start, session, step, underlying_price,
        rate, dividend_yield and bars (the intraday bar size the steps came from). A Chain is a DataFrame with helpers for picking
        contracts; see backtester.chain.
        """
        step = self.step_at(timestamp)
        day = self._day(underlying, step.day)
        as_of = step.end
        bars = day.options
        latest = bars[bars["end"] <= as_of].drop_duplicates("symbol", keep="last")
        spot = self._spot(underlying, day, as_of)
        rate = self.rates.rate(step.day)
        div_yield = self.config.pricing.dividend_yield(underlying)

        tte = ((latest["expiry_close"] - as_of).dt.total_seconds() / SECONDS_PER_YEAR).to_numpy()
        tte = np.maximum(tte, 0.0)
        age = as_of - latest["last_bar_end"]
        stale = (age > self.max_trade_age).to_numpy()
        expiring = tte < self.min_tte_years
        iv = np.where(stale, np.nan, latest["iv"].to_numpy())
        greeks = self.pricer.greeks(
            spot, latest["strike"].to_numpy(), tte, rate, div_yield, iv, (latest["type"] == "call").to_numpy()
        )
        note = np.where(stale, "stale", np.where(expiring, "expiring", latest["iv_note"].to_numpy()))

        chain = Chain(
            {
                "symbol": latest["symbol"].to_numpy(),
                "type": latest["type"].to_numpy(),
                "strike": latest["strike"].to_numpy(),
                "expiration": latest["expiration"].to_numpy(),
                "dte": latest["dte"].to_numpy(),
                "multiplier": latest["multiplier"].to_numpy(),
                "bar_start": latest["start"].to_numpy(),
                "last_bar_end": latest["last_bar_end"].to_numpy(),
                "age": age.to_numpy(),
                "open": latest["open"].to_numpy(),
                "high": latest["high"].to_numpy(),
                "low": latest["low"].to_numpy(),
                "close": latest["close"].to_numpy(),
                "volume": latest["volume"].to_numpy(),
                "trade_count": latest["trade_count"].to_numpy(),
                "vwap": latest["vwap"].to_numpy(),
                "underlying": np.full(len(latest), spot),
                "tte": tte,
                "iv": np.where(expiring, np.nan, iv),
                "delta": greeks.delta,
                "gamma": greeks.gamma,
                "theta": greeks.theta,
                "vega": greeks.vega,
                "rho": greeks.rho,
                "note": note,
            },
            columns=CHAIN_COLUMNS,
        )
        chain = chain.sort_values(["expiration", "type", "strike"], kind="stable").reset_index(drop=True)
        chain.attrs.update(
            underlying=underlying.upper(),
            as_of=as_of,
            step_start=step.start,
            session=step.day,
            step=step.index,
            underlying_price=spot,
            rate=rate,
            dividend_yield=div_yield,
            bars=self.bars,
        )
        return chain

    # Loading

    def _day(self, underlying: str, day: dt.date) -> _Day:
        key = (underlying.upper(), day)
        cached = self._days.get(key)
        if cached is not None:
            self._days.move_to_end(key)
            return cached
        self._check_cached(key[0], day)
        sess = session(day)
        und = self._month_bars(key[0], self._stock_dataset, day).get(day, _empty_bars())
        opt = self._month_bars(key[0], self._option_dataset, day).get(day, _empty_bars())
        loaded = _Day(
            session=sess,
            steps=session_steps(sess, self.step),
            underlying=aggregate_steps(und, self.step, self.bars),
            options=self._prepare_options(key[0], sess, opt, und),
        )
        self._days[key] = loaded
        while len(self._days) > self._cached_days:
            self._days.popitem(last=False)
        return loaded

    def _manifest(self, underlying: str, bars: str) -> dict[str, MonthEntry]:
        key = (underlying, bars)
        if key not in self._manifests:
            self._manifests[key] = self.cache.load_manifest(underlying, bars)
        return self._manifests[key]

    def _check_cached(self, underlying: str, day: dt.date) -> None:
        month = f"{day:%Y-%m}"
        entry = self._manifest(underlying, "30Min").get(month)
        if entry is None or not entry.covered_from <= day <= entry.covered_through:
            raise DataNotCachedError(
                f"No cached {underlying} data for {day}. Download it first, e.g.: "
                f"python -m backtester download -u {underlying} --start {day:%Y-%m}-01 --end {day}"
                + (" --bars 5Min" if self.bars == "5Min" else "")
            )
        if self.bars == "5Min":
            fine = self._manifest(underlying, "5Min").get(month)
            if fine is None or fine.fingerprint != entry.fingerprint or not fine.covered_from <= day <= fine.covered_through:
                raise DataNotCachedError(
                    f"{self.step} steps need 5-minute bars, and {underlying} has none cached for {day}"
                    + (" that match its 30-minute download" if fine is not None else "")
                    + f". Download them, e.g.: python -m backtester download -u {underlying} "
                    f"--start {day:%Y-%m}-01 --end {day} --bars 5Min"
                )
        if entry.fingerprint != self._fingerprint and (underlying, month) not in self._warned_months:
            self._warned_months.add((underlying, month))
            log.warning(
                "%s %s was downloaded with different universe settings than the current config; "
                "the chain only has what was downloaded then. Re-download with --force to match.",
                underlying, month,
            )

    def _month_bars(self, underlying: str, dataset: str, day: dt.date) -> dict[dt.date, pd.DataFrame]:
        """Regular-hours intraday bars (30- or 5-minute, per `self.bars`) for the day's month, split by date."""
        month = f"{day:%Y-%m}"
        key = (underlying, dataset, month)
        cached = self._months.get(key)
        if cached is not None:
            self._months.move_to_end(key)
            return cached
        first = dt.date(day.year, day.month, 1)
        last = (pd.Timestamp(first) + pd.offsets.MonthEnd(0)).date()
        bars = regular_hours(self.cache.read(underlying, dataset, first, last), self.bars)
        by_day = {d: g.reset_index(drop=True) for d, g in bars.groupby("date", sort=False)}
        self._months[key] = by_day
        while len(self._months) > 2 * self._cached_months:
            self._months.popitem(last=False)
        return by_day

    def _contract_table(self, underlying: str) -> pd.DataFrame:
        table = self._contracts.get(underlying)
        if table is None:
            table = self.cache.contracts(underlying)
            if table.empty:
                raise DataNotCachedError(f"No cached contracts for {underlying}. Run the download command first.")
            table = table.set_index("symbol")
            self._contracts[underlying] = table
        return table

    def _prepare_options(
        self, underlying: str, sess: Session, bars: pd.DataFrame, und: pd.DataFrame
    ) -> pd.DataFrame:
        steps = aggregate_steps(bars, self.step, self.bars)
        contracts = self._contract_table(underlying)
        # get_indexer, not isin: isin on Arrow-backed strings against ~200k contracts takes ~0.5 s.
        rows = contracts.index.get_indexer(steps["symbol"])
        known = rows >= 0
        if not known.all():
            unknown = steps.loc[~known, "symbol"].unique()
            log.warning(
                "%s %s: skipped bars for %d symbols missing from contracts.parquet (e.g. %s).",
                underlying, sess.day, len(unknown), unknown[0],
            )
            steps = steps[known]
            rows = rows[known]
        info = contracts.iloc[rows][["type", "strike", "expiration", "multiplier"]]
        steps = steps.reset_index(drop=True)
        for column in info.columns:
            steps[column] = info[column].to_numpy()
        expired = steps["expiration"] < sess.day
        if expired.any():
            log.warning(
                "%s %s: skipped %d bars of contracts that had already expired.",
                underlying, sess.day, int(expired.sum()),
            )
            steps = steps[~expired.to_numpy()].reset_index(drop=True)
        expirations = pd.Index(pd.unique(steps["expiration"]))
        codes = expirations.get_indexer(steps["expiration"])
        dte = np.array([(exp - sess.day).days for exp in expirations], dtype="int64")
        closes = pd.DatetimeIndex([session_close(exp) for exp in expirations], tz=UTC)
        steps["dte"] = dte[codes] if len(expirations) else np.zeros(0, dtype="int64")
        steps["expiry_close"] = closes.take(codes) if len(expirations) else pd.DatetimeIndex([], tz=UTC)

        # The underlying's price at each bar's last trade: its close in the same intraday bar.
        steps["pair_spot"] = _price_at(und, steps["last_bar_end"], self._bar)
        tte = ((steps["expiry_close"] - steps["last_bar_end"]).dt.total_seconds() / SECONDS_PER_YEAR).to_numpy()
        is_call = (steps["type"] == "call").to_numpy()
        price = steps["close"].to_numpy()
        spot = steps["pair_spot"].to_numpy()
        strike = steps["strike"].to_numpy()
        rate = self.rates.rate(sess.day)
        div_yield = self.config.pricing.dividend_yield(underlying)
        iv = self.pricer.implied_vol(price, spot, strike, tte, rate, div_yield, is_call)
        intrinsic = np.where(is_call, np.maximum(spot - strike, 0), np.maximum(strike - spot, 0))
        steps["iv"] = iv
        steps["iv_note"] = np.select(
            [~np.isfinite(spot), tte < self.min_tte_years, price < intrinsic, ~np.isfinite(iv)],
            ["no_underlying", "expiring", "below_intrinsic", "no_solution"],
            default="",
        )
        log.debug(
            "%s %s: %d option step bars, %d with IV.",
            underlying, sess.day, len(steps), int(np.isfinite(iv).sum()),
        )
        return steps

    def _spot(self, underlying: str, day: _Day, as_of: pd.Timestamp) -> float:
        bars = day.underlying[day.underlying["end"] <= as_of]
        if bars.empty:
            log.warning("%s has no regular-hours bar by %s; underlying price is NaN.", underlying, as_of)
            return float("nan")
        return float(bars["close"].iloc[-1])


def _price_at(und: pd.DataFrame, times: pd.Series, bar: pd.Timedelta) -> np.ndarray:
    """The underlying's close of the latest intraday bar ending at or before each time."""
    if und.empty or times.empty:
        return np.full(len(times), np.nan)
    ends = (und["timestamp"] + bar).to_numpy()
    order = np.argsort(ends, kind="stable")
    ends = ends[order]
    closes = und["close"].to_numpy()[order]
    idx = np.searchsorted(ends, times.dt.tz_convert(UTC).to_numpy(), side="right") - 1
    out = np.where(idx >= 0, closes[np.clip(idx, 0, None)], np.nan)
    return out.astype(float)


def _empty_bars() -> pd.DataFrame:
    return empty_frame(BAR_SCHEMA)
