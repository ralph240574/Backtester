"""Downloads one underlying's options data, a month at a time, into the cache.

For each month:

1. The underlying's raw daily and 30-minute bars (SIP feed by default).
2. The contract universe: active and expired contracts expiring inside the DTE
   window, with strikes inside the band around the month's price range.
3. Pass 1: daily bars for every contract while its DTE is inside the window.
4. Pick the contract-days that traded, with a strike inside the band around
   that day's underlying low/high.
5. Pass 2: 30-minute bars, only for contracts picked in step 4, over the span
   of days they were picked.

A month is recorded in the manifest only after all its files are written, so
an interrupted download resumes at the month it stopped in.

Before the months, cash dividends and stock splits for the whole range are
fetched (one request) unless the cache already covers both.

With bars="5Min", each month also gets 5-minute bars, after its 30-minute
download (or straight away when that's cached): the same contract-days, picked
again from the cached daily bars, so only the stock bars and pass 2 run again,
at 5 minutes. The manifest's "months_5Min" section records them, with the
fingerprint of the 30-minute month they were built on.
"""

from __future__ import annotations

import bisect
import datetime as dt
import hashlib
import json
import logging
import math
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import TypeVar

import pandas as pd

from backtester.config import Config
from backtester.data.cache import CACHE_SCHEMA_VERSION, Cache, ExDateCoverage, MonthEntry
from backtester.data.client import MAX_OPTION_SYMBOLS, AlpacaClient
from backtester.data.frames import (
    BAR_SCHEMA,
    bars_to_frame,
    contracts_to_frame,
    dividends_to_frame,
    empty_frame,
    splits_to_frame,
)
from backtester.sessions import day_end_iso, day_start_iso, trading_days

log = logging.getLogger(__name__)

DAILY = "1Day"
INTRADAY = "30Min"
#: Intraday bar sizes `download` can fetch: the standard 30-minute bars, plus 5-minute ones on request.
BAR_CHOICES = ("30Min", "5Min")
_BAR_WORDS = {"30Min": "30-minute", "5Min": "5-minute"}

# Alpaca filters corporate actions on the process date, which for a cash dividend
# is the payable date: about six weeks after the ex-date for SPY (for a split it's
# the ex-date). Ask for process dates from a little before the range to well after
# it, then keep the ex-dates inside.
ACTION_PROCESS_LEAD = dt.timedelta(days=31)
ACTION_PROCESS_LAG = dt.timedelta(days=120)
ACTION_TYPES = ("cash_dividend", "forward_split", "reverse_split")

T = TypeVar("T")


@dataclass(frozen=True)
class MonthSpan:
    month: str  # "YYYY-MM"
    start: dt.date
    end: dt.date


@dataclass
class MonthResult:
    span: MonthSpan
    skipped: bool
    stats: dict[str, float] = field(default_factory=dict)
    #: The 5-minute add-on, with bars="5Min": whether it was already cached, and its stats.
    #: None when 5-minute bars weren't asked for.
    fine_skipped: bool | None = None
    fine_stats: dict[str, float] = field(default_factory=dict)


@dataclass
class DownloadReport:
    underlying: str
    months: list[MonthResult]

    @property
    def requests(self) -> int:
        base = sum(int(m.stats.get("requests", 0)) for m in self.months if not m.skipped)
        fine = sum(int(m.fine_stats.get("requests", 0)) for m in self.months if m.fine_skipped is False)
        return base + fine


def month_spans(start: dt.date, end: dt.date) -> list[MonthSpan]:
    """Split start..end (inclusive) into calendar-month pieces."""
    spans = []
    cursor = start
    while cursor <= end:
        next_month = (cursor.replace(day=1) + dt.timedelta(days=32)).replace(day=1)
        spans.append(MonthSpan(f"{cursor:%Y-%m}", cursor, min(end, next_month - dt.timedelta(days=1))))
        cursor = next_month
    return spans


def fingerprint(config: Config) -> str:
    """Hash of every setting that changes what gets downloaded. A cached month
    with a different fingerprint is downloaded again."""
    payload = {
        "cache_schema": CACHE_SCHEMA_VERSION,
        "intraday": INTRADAY,
        "stock_feed": config.alpaca.stock_feed,
        "universe": config.universe.model_dump(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def chunked(items: Sequence[T], size: int) -> Iterator[list[T]]:
    for i in range(0, len(items), size):
        yield list(items[i : i + size])


def _has_session(sessions: Sequence[dt.date], start: dt.date, end: dt.date) -> bool:
    i = bisect.bisect_left(sessions, start)
    return i < len(sessions) and sessions[i] <= end


def eligible_windows(
    contracts: pd.DataFrame,
    sessions: Sequence[dt.date],
    start: dt.date,
    end: dt.date,
    *,
    dte_min: int,
    dte_max: int,
) -> pd.DataFrame:
    """For each contract, the dates inside start..end when its DTE is inside the
    window. Contracts whose window holds no trading session are dropped."""
    rows = []
    for symbol, expiration, strike in zip(contracts["symbol"], contracts["expiration"], contracts["strike"]):
        window_start = max(start, expiration - dt.timedelta(days=dte_max))
        window_end = min(end, expiration - dt.timedelta(days=dte_min))
        if window_start <= window_end and _has_session(sessions, window_start, window_end):
            rows.append((symbol, expiration, strike, window_start, window_end))
    return pd.DataFrame(rows, columns=["symbol", "expiration", "strike", "window_start", "window_end"])


def select_contract_days(
    option_daily: pd.DataFrame,
    contracts: pd.DataFrame,
    stock_daily: pd.DataFrame,
    *,
    strike_band: float,
    dte_min: int,
    dte_max: int,
) -> pd.DataFrame:
    """Contract-days that traded, with DTE inside the window and a strike inside
    the band around that day's underlying low/high."""
    columns = ["symbol", "date", "expiration", "strike"]
    traded = option_daily.loc[option_daily["volume"] > 0, ["symbol", "date"]]
    if traded.empty:
        return pd.DataFrame(columns=columns)
    df = traded.merge(contracts[["symbol", "expiration", "strike"]], on="symbol")
    df = df.merge(stock_daily[["date", "low", "high"]], on="date")
    if df.empty:
        return pd.DataFrame(columns=columns)
    dte = (pd.to_datetime(df["expiration"]) - pd.to_datetime(df["date"])).dt.days
    in_band = (df["strike"] >= df["low"] * (1 - strike_band)) & (df["strike"] <= df["high"] * (1 + strike_band))
    keep = dte.between(dte_min, dte_max) & in_band
    return df.loc[keep, columns].reset_index(drop=True)


class Downloader:
    def __init__(self, client: AlpacaClient, cache: Cache, config: Config) -> None:
        self.client = client
        self.cache = cache
        self.config = config

    def download(
        self, underlying: str, start: dt.date, end: dt.date, *, force: bool = False, bars: str = INTRADAY
    ) -> DownloadReport:
        """Download start..end month by month, skipping months already cached
        with the same settings. `force` downloads them again anyway. bars="5Min"
        adds 5-minute bars to each month as well (see the module docstring)."""
        if bars not in BAR_CHOICES:
            raise ValueError(f"Unknown bar size {bars!r}; expected one of {', '.join(BAR_CHOICES)}.")
        underlying = underlying.upper()
        self._corporate_actions(underlying, start, end, force=force)
        current = fingerprint(self.config)
        manifest = self.cache.load_manifest(underlying)
        fine = self.cache.load_manifest(underlying, "5Min") if bars == "5Min" else {}
        results: list[MonthResult] = []
        for span in month_spans(start, end):
            entry = manifest.get(span.month)
            if not force and entry is not None and entry.covers(current, span.start, span.end):
                log.info("%s %s: already cached, skipping", underlying, span.month)
                result = MonthResult(span, skipped=True, stats=entry.stats)
            else:
                fetch = span
                if entry is not None and entry.fingerprint == current:
                    # Re-download the union, so a wider request never drops days already covered.
                    fetch = MonthSpan(
                        span.month, min(span.start, entry.covered_from), max(span.end, entry.covered_through)
                    )
                stats = self._download_month(underlying, fetch)
                entry = manifest[span.month] = MonthEntry(
                    fingerprint=current,
                    covered_from=fetch.start,
                    covered_through=fetch.end,
                    completed_at=_now(),
                    stats=stats,
                )
                self.cache.save_manifest(underlying, manifest)
                result = MonthResult(fetch, skipped=False, stats=stats)
            if bars == "5Min":
                self._add_5min(underlying, span.month, entry, fine, result, force=force)
            results.append(result)
        return DownloadReport(underlying, results)

    def _add_5min(
        self,
        underlying: str,
        month: str,
        base: MonthEntry,
        fine: dict[str, MonthEntry],
        result: MonthResult,
        *,
        force: bool,
    ) -> None:
        """Give a cached month 5-minute bars for the days its 30-minute download covers."""
        existing = fine.get(month)
        if not force and existing is not None and existing.covers(base.fingerprint, base.covered_from, base.covered_through):
            log.info("%s %s: 5-minute bars already cached, skipping", underlying, month)
            result.fine_skipped, result.fine_stats = True, existing.stats
            return
        span = MonthSpan(month, base.covered_from, base.covered_through)
        stats = self._download_month_5min(underlying, span)
        fine[month] = MonthEntry(
            fingerprint=base.fingerprint,
            covered_from=span.start,
            covered_through=span.end,
            completed_at=_now(),
            stats=stats,
        )
        self.cache.save_manifest(underlying, fine, "5Min")
        result.fine_skipped, result.fine_stats = False, stats

    def _download_month_5min(self, underlying: str, span: MonthSpan) -> dict[str, float]:
        """5-minute stock bars and pass 2 at 5 minutes, for the contract-days the
        month's 30-minute download picked (chosen again from its cached daily bars)."""
        universe = self.config.universe
        requests_before = self.client.stats.requests
        started = time.monotonic()
        sessions = trading_days(span.start, span.end)
        log.info("%s %s: 5-minute bars for %s to %s (%d trading days)", underlying, span.month, span.start,
                 span.end, len(sessions))
        stock_daily = self.cache.read(underlying, "stock_bars_1Day", span.start, span.end)
        option_daily = self.cache.read(underlying, "option_bars_1Day", span.start, span.end)
        if stock_daily.empty:
            stock_intraday = option_intraday = empty_frame(BAR_SCHEMA)
            selected = pd.DataFrame(columns=["symbol", "date", "expiration", "strike"])
        else:
            stock_intraday = self._stock_bars(underlying, "5Min", span)
            log.info("  underlying: %s 5-minute bars", f"{len(stock_intraday):,}")
            selected = select_contract_days(
                option_daily, self.cache.contracts(underlying), stock_daily,
                strike_band=universe.strike_band, dte_min=universe.dte_min, dte_max=universe.dte_max,
            )
            option_intraday = self._option_intraday(selected, "5Min")
        size = self.cache.write_month(underlying, "stock_bars_5Min", span.month, stock_intraday)
        size += self.cache.write_month(underlying, "option_bars_5Min", span.month, option_intraday)
        stats: dict[str, float] = {
            "trading_days": len(sessions),
            "requests": self.client.stats.requests - requests_before,
            "seconds": round(time.monotonic() - started, 2),
            "contract_days_selected": len(selected),
            "bars_stock_5Min": len(stock_intraday),
            "bars_option_5Min": len(option_intraday),
            "bytes": size,
        }
        log.info(
            "  done: %s requests in %.0fs, %s 5-minute option bars",
            f"{int(stats['requests']):,}", stats["seconds"], f"{int(stats['bars_option_5Min']):,}",
        )
        return stats

    def _corporate_actions(self, underlying: str, start: dt.date, end: dt.date, *, force: bool) -> None:
        """Fetch cash dividends and splits with ex-dates in start..end, in one request,
        widened to keep each cached coverage one unbroken range. Skipped when the
        cache already covers both."""
        coverages = [self.cache.dividend_coverage(underlying), self.cache.split_coverage(underlying)]
        if not force and all(c is not None and c.covers(start, end) for c in coverages):
            log.info("%s: dividends and splits already cached for %s to %s", underlying, start, end)
            return
        for coverage in coverages:
            if coverage is not None:
                start, end = min(start, coverage.covered_from), max(end, coverage.covered_through)
        actions = self.client.corporate_actions(
            underlying, ACTION_TYPES, start - ACTION_PROCESS_LEAD, end + ACTION_PROCESS_LAG
        )
        fetched_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        coverage = ExDateCoverage(start, end, fetched_at)

        def inside(frame: pd.DataFrame) -> pd.DataFrame:
            keep = (frame["symbol"] == underlying) & (frame["ex_date"] >= start) & (frame["ex_date"] <= end)
            return frame[keep].reset_index(drop=True)

        dividends = inside(dividends_to_frame(actions.get("cash_dividends", [])))
        splits = inside(splits_to_frame(actions.get("forward_splits", []), actions.get("reverse_splits", [])))
        self.cache.write_dividends(underlying, dividends, coverage)
        self.cache.write_splits(underlying, splits, coverage)
        described = ", ".join(
            f"{row.new_rate:g}-for-{row.old_rate:g} on {row.ex_date}" for row in splits.itertuples()
        )
        log.info(
            "%s: %d cash dividends with ex-dates from %s to %s (%.4f a share in all); %s",
            underlying, len(dividends), start, end, dividends["amount"].sum(),
            f"splits: {described}" if described else "no splits",
        )

    def _download_month(self, underlying: str, span: MonthSpan) -> dict[str, float]:
        universe = self.config.universe
        requests_before = self.client.stats.requests
        started = time.monotonic()
        sessions = trading_days(span.start, span.end)
        log.info(
            "%s %s: downloading %s to %s (%d trading days)",
            underlying, span.month, span.start, span.end, len(sessions),
        )

        stock_daily = self._stock_bars(underlying, DAILY, span)
        stock_intraday = self._stock_bars(underlying, INTRADAY, span)
        log.info("  underlying: %d daily and %s 30-minute bars", len(stock_daily), f"{len(stock_intraday):,}")

        if stock_daily.empty:
            log.warning("  no %s bars in this range, so no options to look up", underlying)
            contracts = contracts_to_frame([])
            option_daily = empty_frame(BAR_SCHEMA)
            option_intraday = empty_frame(BAR_SCHEMA)
            selected = pd.DataFrame(columns=["symbol", "date", "expiration", "strike"])
        else:
            contracts = self._contracts(underlying, span, stock_daily)
            windows = eligible_windows(
                contracts, sessions, span.start, span.end,
                dte_min=universe.dte_min, dte_max=universe.dte_max,
            )
            option_daily = self._option_daily(windows)
            selected = select_contract_days(
                option_daily, contracts, stock_daily,
                strike_band=universe.strike_band, dte_min=universe.dte_min, dte_max=universe.dte_max,
            )
            option_intraday = self._option_intraday(selected)

        written = {
            "stock_bars_1Day": stock_daily,
            "stock_bars_30Min": stock_intraday,
            "option_bars_1Day": option_daily,
            "option_bars_30Min": option_intraday,
        }
        size = sum(self.cache.write_month(underlying, name, span.month, frame) for name, frame in written.items())
        stats: dict[str, float] = {
            "trading_days": len(sessions),
            "requests": self.client.stats.requests - requests_before,
            "seconds": round(time.monotonic() - started, 2),
            "contracts": len(contracts),
            "contracts_expired": int((contracts["status"] == "inactive").sum()),
            "contract_days_traded": int((option_daily["volume"] > 0).sum()),
            "contract_days_selected": len(selected),
            "bars_stock_1Day": len(stock_daily),
            "bars_stock_30Min": len(stock_intraday),
            "bars_option_1Day": len(option_daily),
            "bars_option_30Min": len(option_intraday),
            "bytes": size,
        }
        log.info(
            "  done: %s requests in %.0fs, %s 30-minute option bars",
            f"{int(stats['requests']):,}", stats["seconds"], f"{int(stats['bars_option_30Min']):,}",
        )
        return stats

    def _stock_bars(self, underlying: str, timeframe: str, span: MonthSpan) -> pd.DataFrame:
        bars = self.client.stock_bars(
            underlying, timeframe, day_start_iso(span.start), day_end_iso(span.end),
            feed=self.config.alpaca.stock_feed,
        )
        frame = bars_to_frame({underlying: bars})
        frame = frame[(frame["date"] >= span.start) & (frame["date"] <= span.end)]
        return frame.reset_index(drop=True)

    def _contracts(self, underlying: str, span: MonthSpan, stock_daily: pd.DataFrame) -> pd.DataFrame:
        universe = self.config.universe
        strike_gte = math.floor(stock_daily["low"].min() * (1 - universe.strike_band))
        strike_lte = math.ceil(stock_daily["high"].max() * (1 + universe.strike_band))
        expiration_gte = span.start + dt.timedelta(days=universe.dte_min)
        expiration_lte = span.end + dt.timedelta(days=universe.dte_max)
        statuses = ("active", "inactive") if universe.include_expired else ("active",)
        records = []
        for status in statuses:
            records.extend(
                self.client.option_contracts(
                    underlying,
                    expiration_gte=expiration_gte,
                    expiration_lte=expiration_lte,
                    status=status,
                    strike_gte=strike_gte,
                    strike_lte=strike_lte,
                )
            )
        contracts = contracts_to_frame(records)
        contracts = contracts[contracts["underlying_symbol"] == underlying]
        adjusted = int((~contracts["standard"].astype(bool)).sum())
        if universe.standard_only:
            contracts = contracts[contracts["standard"].astype(bool)]
        contracts = contracts.reset_index(drop=True)
        self.cache.upsert_contracts(underlying, contracts)
        log.info(
            "  contracts: %s expiring %s to %s with strikes %d to %d (%s expired%s)",
            f"{len(contracts):,}", expiration_gte, expiration_lte, strike_gte, strike_lte,
            f"{int((contracts['status'] == 'inactive').sum()):,}",
            f", {adjusted:,} adjusted skipped" if universe.standard_only and adjusted else "",
        )
        return contracts

    def _option_daily(self, windows: pd.DataFrame) -> pd.DataFrame:
        if windows.empty:
            return empty_frame(BAR_SCHEMA)
        batches = []
        ordered = windows.sort_values(["window_start", "window_end", "expiration", "strike"], kind="stable")
        for (window_start, window_end), group in ordered.groupby(["window_start", "window_end"], sort=True):
            for symbols in chunked(group["symbol"].tolist(), MAX_OPTION_SYMBOLS):
                batches.append((symbols, window_start, window_end))
        log.info("  pass 1: daily bars for %s contracts in %d batches", f"{len(windows):,}", len(batches))
        return self._fetch_option_batches(batches, DAILY, "pass 1")

    def _option_intraday(self, selected: pd.DataFrame, timeframe: str = INTRADAY) -> pd.DataFrame:
        if selected.empty:
            log.info("  pass 2: no contract-days traded inside the band")
            return empty_frame(BAR_SCHEMA)
        batches = []
        contract_count = 0
        for _, group in selected.groupby("expiration", sort=True):
            per_symbol = (
                group.assign(day=pd.to_datetime(group["date"]))
                .groupby("symbol")
                .agg(strike=("strike", "first"), first_day=("day", "min"), last_day=("day", "max"))
                .sort_values("strike", kind="stable")
            )
            contract_count += len(per_symbol)
            for chunk in chunked(list(per_symbol.itertuples()), MAX_OPTION_SYMBOLS):
                window_start = min(row.first_day for row in chunk).date()
                window_end = max(row.last_day for row in chunk).date()
                batches.append(([row.Index for row in chunk], window_start, window_end))
        log.info(
            "  pass 2: %s bars for %s contracts (%s contract-days) in %d batches",
            _BAR_WORDS[timeframe], f"{contract_count:,}", f"{len(selected):,}", len(batches),
        )
        return self._fetch_option_batches(batches, timeframe, "pass 2")

    def _fetch_option_batches(
        self, batches: list[tuple[list[str], dt.date, dt.date]], timeframe: str, label: str
    ) -> pd.DataFrame:
        frames = []
        report_every = max(1, -(-len(batches) // 4))  # about four progress lines per pass
        for i, (symbols, window_start, window_end) in enumerate(batches, start=1):
            bars = self.client.option_bars(symbols, timeframe, day_start_iso(window_start), day_end_iso(window_end))
            frame = bars_to_frame(bars)
            if not frame.empty:
                frames.append(frame)
            if len(batches) > 4 and (i % report_every == 0 or i == len(batches)):
                log.info(
                    "    %s: %d of %d batches (%s requests so far)",
                    label, i, len(batches), f"{self.client.stats.requests:,}",
                )
        if not frames:
            return empty_frame(BAR_SCHEMA)
        df = pd.concat(frames, ignore_index=True).drop_duplicates(["symbol", "timestamp"], keep="last")
        return df.sort_values(["symbol", "timestamp"], kind="stable").reset_index(drop=True)


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
