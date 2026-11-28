from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest
from market_fixture import EXTENDED_OPTION, EXTENDED_STOCK, VOL, build_market_cache, stock_close
from typer.testing import CliRunner

from backtester.cli import app
from backtester.config import Config, DataSettings, SessionSettings
from backtester.data.market import CHAIN_COLUMNS, DataNotCachedError, MarketData
from backtester.sessions import NY, UTC

MONDAY = "2024-03-11"


def ny(day: str, time: str) -> pd.Timestamp:
    return pd.Timestamp(f"{day} {time}", tz=NY)


@pytest.fixture
def config(tmp_path) -> Config:
    return Config(data=DataSettings(cache_dir=tmp_path / "cache"))


@pytest.fixture
def market(config) -> MarketData:
    return MarketData(build_market_cache(config.data.cache_dir, config), config)


def test_chain_shows_only_bars_closed_by_the_step(market):
    chain = market.get_chain("SPY", ny(MONDAY, "10:30"))
    assert list(chain.columns) == CHAIN_COLUMNS
    assert chain.attrs["as_of"] == ny(MONDAY, "10:30").tz_convert(UTC)
    assert chain.attrs["step"] == 0 and chain.attrs["session"] == dt.date(2024, 3, 11)
    assert (chain["bar_start"] == ny(MONDAY, "09:30").tz_convert(UTC)).all()
    # Monday's contracts only; Friday's 0DTE has expired.
    assert sorted(chain["symbol"]) == [
        "SPY240311C00505000", "SPY240311P00500000", "SPY240311P00520000", "SPY240419C00510000",
        "SPY240419P00490000",
    ]
    # The underlying's price is the close of the 10:00-10:30 bar, its second of the day.
    assert chain.attrs["underlying_price"] == 501.0
    assert (chain["underlying"] == 501.0).all()


def test_mid_step_timestamp_snaps_back(market):
    chain = market.get_chain("SPY", ny(MONDAY, "11:29"))
    assert chain.attrs["as_of"] == ny(MONDAY, "10:30").tz_convert(UTC)


def test_before_the_first_step_uses_the_previous_close(market):
    chain = market.get_chain("SPY", ny(MONDAY, "10:29"))
    assert chain.attrs["session"] == dt.date(2024, 3, 8)
    assert chain.attrs["as_of"] == ny("2024-03-08", "16:00").tz_convert(UTC)
    # Friday is still EST: the close is 21:00 UTC.
    assert chain.attrs["as_of"].strftime("%H:%M") == "21:00"
    assert chain.attrs["underlying_price"] == 512.0  # 13th regular-hours bar


def test_chain_recovers_the_volatility_and_prices_greeks_at_the_step(market):
    chain = market.get_chain("SPY", ny(MONDAY, "12:30"))
    fresh = chain[chain["note"] == ""]
    assert len(fresh) == 3
    np.testing.assert_allclose(fresh["iv"], VOL, atol=1e-8)
    greeks = market.pricer.greeks(
        chain.attrs["underlying_price"], fresh["strike"].to_numpy(), fresh["tte"].to_numpy(),
        chain.attrs["rate"], chain.attrs["dividend_yield"], fresh["iv"].to_numpy(),
        (fresh["type"] == "call").to_numpy(),
    )
    np.testing.assert_allclose(fresh["delta"], greeks.delta)
    np.testing.assert_allclose(fresh["vega"], greeks.vega)
    calls, puts = fresh[fresh["type"] == "call"], fresh[fresh["type"] == "put"]
    assert (calls["delta"] > 0).all() and (puts["delta"] < 0).all()
    # Time to expiry runs to 16:00 New York time on the expiration date.
    zero_dte = fresh[fresh["symbol"] == "SPY240311C00505000"].iloc[0]
    assert zero_dte["dte"] == 0
    assert zero_dte["tte"] == pytest.approx(3.5 / (365 * 24))


def test_stale_contracts_keep_their_last_bar_but_lose_greeks(market):
    early = market.get_chain("SPY", ny(MONDAY, "10:30")).set_index("symbol").loc["SPY240419P00490000"]
    assert early["age"] == pd.Timedelta(minutes=30) and early["note"] == ""
    assert early["iv"] == pytest.approx(VOL)

    late = market.get_chain("SPY", ny(MONDAY, "11:30")).set_index("symbol").loc["SPY240419P00490000"]
    assert late["note"] == "stale" and late["age"] == pd.Timedelta(minutes=90)
    assert np.isnan(late["iv"]) and np.isnan(late["delta"])
    assert late["close"] == early["close"]
    assert late["last_bar_end"] == ny(MONDAY, "10:00").tz_convert(UTC)


def test_zero_dte_through_the_last_step(market):
    last_full = market.get_chain("SPY", ny(MONDAY, "15:30")).set_index("symbol").loc["SPY240311C00505000"]
    assert last_full["tte"] == pytest.approx(0.5 / (365 * 24))
    assert np.isfinite(last_full["delta"])
    at_close = market.get_chain("SPY", ny(MONDAY, "16:00")).set_index("symbol").loc["SPY240311C00505000"]
    assert at_close["tte"] == 0 and at_close["note"] == "expiring"
    assert np.isnan(at_close["iv"]) and np.isnan(at_close["delta"])


def test_extended_hours_bars_never_reach_the_chain(market):
    for time in ["10:30", "13:30", "16:00", "20:00"]:
        chain = market.get_chain("SPY", ny(MONDAY, time))
        assert (chain["close"] != EXTENDED_OPTION).all()
        assert (chain["high"] != EXTENDED_OPTION).all()
        assert chain.attrs["underlying_price"] != EXTENDED_STOCK
    bars = market.underlying_bars("SPY", ny(MONDAY, "20:00"))
    assert len(bars) == 7 and (bars["high"] < EXTENDED_STOCK).all()
    # The first step opens at the 9:30 bar, not the pre-market.
    assert bars.iloc[0]["open"] == bars.iloc[0]["low"] == 500.0


def test_changing_later_bars_does_not_change_the_chain(tmp_path, config):
    """Look-ahead check: rewriting every bar that closes after the chain's time,
    and adding new ones, leaves the chain unchanged."""
    as_of = ny(MONDAY, "12:30").tz_convert(UTC)
    base = MarketData(build_market_cache(tmp_path / "a", config), config)
    expected = base.get_chain("SPY", as_of)

    def rewrite_future(options, stock):
        options, stock = options.copy(), stock.copy()
        later = options["timestamp"] + pd.Timedelta(minutes=30) > as_of
        options.loc[later, ["open", "high", "low", "close", "vwap"]] *= 3
        later = stock["timestamp"] + pd.Timedelta(minutes=30) > as_of
        stock.loc[later, ["open", "high", "low", "close", "vwap"]] += 40
        extra = options.iloc[[0]].assign(
            symbol="SPY240419P00490000", timestamp=ny(MONDAY, "12:30").tz_convert(UTC), date=dt.date(2024, 3, 11)
        )
        return pd.concat([options, extra], ignore_index=True), stock

    changed = MarketData(build_market_cache(tmp_path / "b", config, mutate=rewrite_future), config)
    actual = changed.get_chain("SPY", as_of)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.attrs == expected.attrs


def test_thirty_minute_steps(tmp_path):
    config = Config(data=DataSettings(cache_dir=tmp_path / "cache"), session=SessionSettings(step="30Min"))
    market = MarketData(build_market_cache(config.data.cache_dir, config), config)
    chain = market.get_chain("SPY", ny(MONDAY, "10:00"))
    assert chain.attrs["as_of"] == ny(MONDAY, "10:00").tz_convert(UTC)
    assert chain.attrs["underlying_price"] == 500.0
    assert len(market.steps(dt.date(2024, 3, 11))) == 13


def test_uncached_days_and_naive_times_are_errors(market):
    with pytest.raises(DataNotCachedError, match="download"):
        market.get_chain("SPY", ny("2024-03-18", "12:00"))
    with pytest.raises(ValueError, match="no timezone"):
        market.get_chain("SPY", dt.datetime(2024, 3, 11, 12, 0))


def test_fixture_prices_follow_the_session():
    assert stock_close(dt.date(2024, 3, 11), ny(MONDAY, "09:00").tz_convert(UTC)) == EXTENDED_STOCK
    assert stock_close(dt.date(2024, 3, 11), ny(MONDAY, "15:30").tz_convert(UTC)) == 512.0


def test_chain_command(tmp_path, config):
    build_market_cache(config.data.cache_dir, config)
    path = tmp_path / "c.yaml"
    path.write_text(f"data:\n  cache_dir: {config.data.cache_dir}\n")
    result = CliRunner().invoke(app, ["chain", "--at", f"{MONDAY} 12:45", "--dte", "39", "-c", str(path)])
    assert result.exit_code == 0, result.output
    assert "SPY chain as of 2024-03-11 12:30 ET (end of step 3 of 7), underlying 505.00" in result.output
    assert "Expiration 2024-04-19 (39 DTE)" in result.output
    assert "20.0%" in result.output and "stale" in result.output

    missing = CliRunner().invoke(app, ["chain", "--at", "2024-03-18 12:00", "-c", str(path)])
    assert missing.exit_code == 1 and "No cached SPY data" in missing.output
