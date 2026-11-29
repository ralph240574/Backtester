"""A tiny synthetic cache for MarketData tests.

Two sessions around the March 2024 DST change: Friday 2024-03-08 (EST, opens
14:30 UTC) and Monday 2024-03-11 (EDT, opens 13:30 UTC). The underlying's k-th
regular-hours 30-minute bar closes at 500 + k; extended-hours bars close at
999 so any leak is obvious. Option bars are priced with BSM at VOL against the
underlying's close in the same bar, so the chain should recover VOL exactly.
Option bars outside regular hours close at 99. The daily bar's close (the
official close, with the closing auction) is OFFICIAL_CLOSE_OFFSET above the
last regular-hours 30-minute close, so settlement tests can tell them apart.

build_market_cache(..., five_minute=True) also writes 5-minute bars (and their
"months_5Min" manifest entry) on the same price path: the underlying's bar
starting t minutes after the open closes at 500 + t / 30, so a 30-minute bar
closes where it always did and 5-minute bars step by 1/6 in between. Option bars
are priced with BSM at VOL against the same bar's close, as at 30 minutes.

build_market_cache(..., split=2) makes Monday the ex-date of a 2-for-1 split:
Monday's regular-hours stock bars and official close are halved, and every
contract trading on Monday does so under its renamed symbol (strike / 2) at half
the price, as OCC adjusts them. BSM scales with spot and strike, so those prices
are exactly the unsplit ones halved, and a backtest across the split should end
with the same equity as one without it (with no fees or slippage).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from backtester.config import Config
from backtester.data.cache import Cache, MonthEntry
from backtester.data.download import fingerprint
from backtester.data.frames import BAR_SCHEMA, contracts_to_frame
from backtester.pricing import SECONDS_PER_YEAR, BlackScholesMerton
from backtester.sessions import NY, UTC, session, session_close
from backtester.symbols import occ_symbol, parse_occ

DAYS = [dt.date(2024, 3, 8), dt.date(2024, 3, 11)]
THIRTY = pd.Timedelta(minutes=30)
FIVE = pd.Timedelta(minutes=5)
VOL = 0.20
EXTENDED_STOCK = 999.0
EXTENDED_OPTION = 99.0
OFFICIAL_CLOSE_OFFSET = 0.5

#: symbol -> sessions it trades in (regular-hours bars), or a list of NY bar times on 2024-03-11.
CONTRACTS: dict[str, list[dt.date] | list[dt.time]] = {
    "SPY240308C00500000": [dt.date(2024, 3, 8)],           # 0DTE on Friday
    "SPY240311C00505000": DAYS,                            # 0DTE on Monday
    "SPY240311P00500000": DAYS,
    "SPY240311P00520000": DAYS,                            # in the money at Monday's close
    "SPY240419C00510000": DAYS,
    # Trades only in the 9:30 bar on Monday, so it goes stale later that day.
    "SPY240419P00490000": [dt.time(9, 30)],
}
#: Extended-hours option bars (NY times on Monday) that must never reach a chain.
EXTENDED_OPTION_BARS = {"SPY240419C00510000": [dt.time(7, 30), dt.time(16, 0)]}


def stock_close(day: dt.date, start: pd.Timestamp, bar: pd.Timedelta = THIRTY) -> float:
    """Close of the underlying's `bar` bar starting at `start`: 500 plus a dollar per
    30 minutes since the open (whole dollars for 30-minute bars)."""
    sess = session(day)
    if start < sess.open or start + bar > sess.close:
        return EXTENDED_STOCK
    return 500.0 + (start - sess.open) / THIRTY


def _bar(symbol: str, start: pd.Timestamp, day: dt.date, close: float, volume: int = 10) -> dict:
    return {
        "symbol": symbol, "timestamp": start, "date": day,
        "open": close, "high": close, "low": close, "close": close,
        "volume": volume, "trade_count": 2, "vwap": close,
    }


def _ny(day: dt.date, time: dt.time) -> pd.Timestamp:
    return pd.Timestamp(dt.datetime.combine(day, time, tzinfo=NY)).tz_convert(UTC)


def stock_bars(bar: pd.Timedelta = THIRTY) -> pd.DataFrame:
    rows = []
    for day in DAYS:
        start = _ny(day, dt.time(4, 0))
        while start < _ny(day, dt.time(20, 0)):
            rows.append(_bar("SPY", start, day, stock_close(day, start, bar), volume=1000))
            start += bar
    return pd.DataFrame(rows)


def official_close(day: dt.date) -> float:
    """The daily bar's close: the last regular-hours close plus OFFICIAL_CLOSE_OFFSET."""
    sess = session(day)
    return stock_close(day, sess.close - pd.Timedelta(minutes=30)) + OFFICIAL_CLOSE_OFFSET


def daily_bars() -> pd.DataFrame:
    rows = [_bar("SPY", _ny(day, dt.time(0, 0)), day, official_close(day), volume=50_000) for day in DAYS]
    for row, day in zip(rows, DAYS):
        row["open"], row["low"] = 500.0, 500.0
    return pd.DataFrame(rows)


def option_price(symbol: str, day: dt.date, start: pd.Timestamp, config: Config, bar: pd.Timedelta = THIRTY) -> float:
    occ = parse_occ(symbol)
    end = start + bar
    tte = (session_close(occ.expiration) - end).total_seconds() / SECONDS_PER_YEAR
    spot = stock_close(day, start, bar)
    price = BlackScholesMerton().price(
        spot, occ.strike, tte, config.pricing.risk_free_rate, config.pricing.dividend_yield("SPY"),
        VOL, occ.type == "call",
    )
    return float(price)


def wide_contracts() -> dict[str, list[dt.date]]:
    """A fuller chain for strategy tests: $1 strikes from 485 to 530 for the
    expirations this week and next, $5 strikes from 450 to 560 out to 49 days.
    Every contract trades in every regular-hours bar until it expires."""
    contracts: dict[str, list[dt.date]] = {}
    near = [dt.date(2024, 3, 8), dt.date(2024, 3, 11), dt.date(2024, 3, 15)]
    far = [dt.date(2024, 4, 5), dt.date(2024, 4, 12), dt.date(2024, 4, 19), dt.date(2024, 4, 26)]
    for expirations, strikes in ((near, range(485, 531)), (far, range(450, 561, 5))):
        for expiration in expirations:
            for strike in strikes:
                for kind in ("call", "put"):
                    contracts[occ_symbol("SPY", expiration, kind, strike)] = [d for d in DAYS if d <= expiration]
    return contracts


def option_bars(config: Config, contracts: dict | None = None, bar: pd.Timedelta = THIRTY) -> pd.DataFrame:
    rows = []
    for symbol, when in (CONTRACTS if contracts is None else contracts).items():
        if when and isinstance(when[0], dt.time):
            day = DAYS[1]
            starts = [(day, _ny(day, t)) for t in when]
        else:
            starts = []
            for day in when:
                sess = session(day)
                start = sess.open
                while start < sess.close:
                    starts.append((day, start))
                    start += bar
        rows += [_bar(symbol, start, day, option_price(symbol, day, start, config, bar)) for day, start in starts]
    for symbol, times in EXTENDED_OPTION_BARS.items():
        rows += [_bar(symbol, _ny(DAYS[1], t), DAYS[1], EXTENDED_OPTION) for t in times]
    return pd.DataFrame(rows).sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def contract_records(contracts: dict | None = None) -> list[dict]:
    records = []
    for symbol in CONTRACTS if contracts is None else contracts:
        occ = parse_occ(symbol)
        records.append({
            "symbol": symbol, "underlying_symbol": "SPY", "root_symbol": "SPY", "type": occ.type,
            "style": "american", "strike_price": str(occ.strike), "expiration_date": occ.expiration.isoformat(),
            "multiplier": "100", "size": "100", "status": "inactive",
        })
    return records


def build_market_cache(
    root: Path,
    config: Config,
    *,
    mutate: Callable[[pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]] | None = None,
    mutate_daily: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    contracts: dict | None = None,
    split: int | None = None,
    five_minute: bool = False,
) -> Cache:
    """Write the synthetic month into a cache at `root`. `mutate(options, stock)` can
    edit the 30-minute bars first, and `mutate_daily(daily)` the daily stock bars.
    `contracts` replaces CONTRACTS, e.g. with wide_contracts(). `split` makes Monday
    the ex-date of a `split`-for-1 split, and `five_minute` adds 5-minute bars (see
    the module docstring); `mutate` edits those too."""
    cache = Cache(root)
    options, stock, daily = option_bars(config, contracts), stock_bars(), daily_bars()
    records = contract_records(contracts)
    if split:
        options, stock, daily, records = _split_monday(options, stock, daily, records, split)
    if mutate is not None:
        options, stock = mutate(options, stock)
    if mutate_daily is not None:
        daily = mutate_daily(daily)
    for frame in (options, stock, daily):
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    cache.write_month("SPY", "option_bars_30Min", "2024-03", options[BAR_SCHEMA.names])
    cache.write_month("SPY", "stock_bars_30Min", "2024-03", stock[BAR_SCHEMA.names])
    cache.write_month("SPY", "stock_bars_1Day", "2024-03", daily[BAR_SCHEMA.names])
    cache.upsert_contracts("SPY", contracts_to_frame(records))
    entry = MonthEntry(fingerprint(config), dt.date(2024, 3, 1), dt.date(2024, 3, 15), "2024-03-16T00:00:00+00:00")
    cache.save_manifest("SPY", {"2024-03": entry})
    if five_minute:
        options5, stock5 = option_bars(config, contracts, FIVE), stock_bars(FIVE)
        if mutate is not None:
            options5, stock5 = mutate(options5, stock5)
        for frame in (options5, stock5):
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        cache.write_month("SPY", "option_bars_5Min", "2024-03", options5[BAR_SCHEMA.names])
        cache.write_month("SPY", "stock_bars_5Min", "2024-03", stock5[BAR_SCHEMA.names])
        cache.save_manifest("SPY", {"2024-03": entry}, "5Min")
    return cache


def split_symbol(symbol: str, ratio: int) -> str:
    """The contract `symbol` becomes after a `ratio`-for-1 split."""
    occ = parse_occ(symbol)
    return occ_symbol(occ.root, occ.expiration, occ.type, round(occ.strike / ratio, 3))


def _split_monday(options, stock, daily, records, ratio):
    monday = DAYS[1]
    prices = ["open", "high", "low", "close", "vwap"]
    regular = (stock["date"] == monday) & (stock["close"] != EXTENDED_STOCK)
    stock.loc[regular, prices] /= ratio
    daily.loc[daily["date"] == monday, prices] /= ratio
    renamed = (options["date"] == monday) & (options["close"] != EXTENDED_OPTION)
    options.loc[renamed, prices] /= ratio
    new_symbols = options.loc[renamed, "symbol"].map(lambda s: split_symbol(s, ratio))
    options.loc[renamed, "symbol"] = new_symbols
    by_symbol = {r["symbol"]: r for r in records}
    for symbol in sorted(set(new_symbols)):
        occ = parse_occ(symbol)
        records.append({**next(iter(by_symbol.values())), "symbol": symbol, "type": occ.type,
                        "strike_price": str(occ.strike), "expiration_date": occ.expiration.isoformat()})
    return options, stock, daily, records
