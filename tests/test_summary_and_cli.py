from __future__ import annotations

import datetime as dt

from typer.testing import CliRunner

from backtester.cli import app
from backtester.config import EARLIEST_OPTIONS_DATE
from backtester.data.cache import Cache
from backtester.data.download import Downloader
from backtester.data.summary import estimate_full_range, format_summary, human_bytes, human_duration, summarize
from backtester.sessions import trading_days
from backtester.symbols import occ_symbol, parse_occ


def test_summary_counts_and_estimate(make_client, config, cache):
    with make_client() as client:
        Downloader(client, cache, config).download("SPY", dt.date(2024, 3, 1), dt.date(2024, 3, 15))
    summary = summarize(cache, "SPY")
    rows = {d.name: d.rows for d in summary.datasets}
    assert rows["stock_bars_1Day"] == 11
    assert rows["option_bars_30Min"] == len(cache.read("SPY", "option_bars_30Min"))
    assert summary.contracts > 0 and 0 < summary.contracts_expired < summary.contracts

    end = dt.date(2026, 11, 25)
    estimate = estimate_full_range(summary, end=end)
    assert estimate is not None
    entry = summary.months["2024-03"]
    days = len(trading_days(EARLIEST_OPTIONS_DATE, end))
    assert estimate.trading_days == days
    assert estimate.requests == round(entry.stats["requests"] / 11 * days)

    text = format_summary(summary, estimate)
    assert "Estimate for the full range" in text and "option_bars_30Min" in text
    assert "Dividends: 1 cash dividend (1.5949 a share) with ex-dates from 2024-03-01 to 2024-03-15" in text
    assert "Splits: none, with ex-dates from 2024-03-01 to 2024-03-15" in text

    covered = estimate_full_range(summary, start=dt.date(2024, 3, 1), end=dt.date(2024, 3, 15))
    text = format_summary(summary, covered)
    assert "is cached" in text and "Estimate" not in text


def test_estimate_needs_a_downloaded_month(tmp_path):
    summary = summarize(Cache(tmp_path), "SPY")
    assert summary.is_empty
    assert estimate_full_range(summary) is None
    assert "No data cached" in format_summary(summary, None)


def test_cli_rejects_dates_before_february_2024(tmp_path):
    config = tmp_path / "c.yaml"
    config.write_text(f"data:\n  cache_dir: {tmp_path / 'cache'}\n")
    result = CliRunner().invoke(app, ["download", "--start", "2023-06-01", "--end", "2023-06-30", "-c", str(config)])
    assert result.exit_code == 1
    assert "February 2024" in result.output


def test_cli_summary_on_empty_cache(tmp_path):
    config = tmp_path / "c.yaml"
    config.write_text(f"data:\n  cache_dir: {tmp_path / 'cache'}\n")
    result = CliRunner().invoke(app, ["summary", "-c", str(config)])
    assert result.exit_code == 0
    assert "No data cached for SPY" in result.output


def test_occ_symbols_round_trip():
    symbol = occ_symbol("SPY", dt.date(2024, 3, 15), "put", 502.5)
    assert symbol == "SPY240315P00502500"
    assert parse_occ(symbol) == ("SPY", dt.date(2024, 3, 15), "put", 502.5)


def test_human_formats():
    assert human_bytes(512) == "512 B"
    assert human_bytes(1536) == "1.5 KB"
    assert human_duration(42) == "42s"
    assert human_duration(201) == "3m 21s"
    assert human_duration(7200) == "2.0 h"
