from __future__ import annotations

import datetime as dt
import json

import pandas as pd
import pytest
from fake_alpaca import FakeAlpaca

from backtester.config import Config, UniverseSettings
from backtester.data.cache import Cache
from backtester.data.download import Downloader, eligible_windows, month_spans, select_contract_days
from backtester.sessions import trading_days

MARCH_1 = dt.date(2024, 3, 1)
MARCH_15 = dt.date(2024, 3, 15)


def run(make_client, config: Config, start=MARCH_1, end=MARCH_15, *, target=None, force=False, bars="30Min"):
    with make_client(target=target) as client:
        return Downloader(client, Cache(config.data.cache_dir), config).download(
            "SPY", start, end, force=force, bars=bars
        )


def test_month_spans_split_on_calendar_months():
    spans = month_spans(dt.date(2024, 2, 20), dt.date(2024, 4, 3))
    assert [(s.month, s.start, s.end) for s in spans] == [
        ("2024-02", dt.date(2024, 2, 20), dt.date(2024, 2, 29)),
        ("2024-03", dt.date(2024, 3, 1), dt.date(2024, 3, 31)),
        ("2024-04", dt.date(2024, 4, 1), dt.date(2024, 4, 3)),
    ]


def test_download_writes_every_dataset(make_client, config, cache):
    report = run(make_client, config)
    assert [m.skipped for m in report.months] == [False]

    sessions = trading_days(MARCH_1, MARCH_15)
    stock_daily = cache.read("SPY", "stock_bars_1Day")
    assert list(stock_daily["date"]) == sessions  # 2024-03-10 DST change handled
    stock_intraday = cache.read("SPY", "stock_bars_30Min")
    assert len(stock_intraday) == len(sessions) * 32  # extended hours kept in the raw cache

    contracts = cache.contracts("SPY")
    assert set(contracts["status"]) == {"active", "inactive"}
    assert contracts["standard"].all()
    assert "SPY1240315C00500000" not in set(contracts["symbol"])
    assert contracts["strike"].between(420, 581).all()  # 495 * 0.85 .. 505 * 1.15

    option_daily = cache.read("SPY", "option_bars_1Day")
    option_intraday = cache.read("SPY", "option_bars_30Min")
    assert not option_daily.empty and not option_intraday.empty
    known = set(contracts["symbol"])
    assert set(option_daily["symbol"]) <= known
    assert set(option_intraday["symbol"]) <= known

    expirations = contracts.set_index("symbol")["expiration"]
    for frame in (option_daily, option_intraday):
        dte = (pd.to_datetime(frame["symbol"].map(expirations)) - pd.to_datetime(frame["date"])).dt.days
        assert dte.between(0, 90).all()

    # Pass 2 only holds contract-days that pass 1 saw trade.
    daily_days = set(zip(option_daily["symbol"], option_daily["date"]))
    intraday_days = set(zip(option_intraday["symbol"], option_intraday["date"]))
    assert intraday_days <= daily_days


def test_contracts_queried_for_active_and_expired_with_explicit_bounds(make_client, config, fake):
    run(make_client, config)
    calls = fake.calls_to("/v2/options/contracts")
    assert {c["status"] for c in calls} == {"active", "inactive"}
    assert all("expiration_date_gte" in c and "expiration_date_lte" in c for c in calls)


def test_stock_bars_use_sip_and_raw_prices(make_client, config, fake):
    run(make_client, config)
    calls = fake.calls_to("/v2/stocks/bars")
    assert {c["timeframe"] for c in calls} == {"1Day", "30Min"}
    assert all(c["feed"] == "sip" and c["adjustment"] == "raw" for c in calls)


def test_option_requests_stay_within_100_symbols(make_client, config, fake):
    run(make_client, config)
    sizes = [len(c["symbols"].split(",")) for c in fake.calls_to("/v1beta1/options/bars")]
    assert max(sizes) == 100  # 162 contracts per expiration, so batching kicks in
    assert all(size <= 100 for size in sizes)


def test_pass_two_requests_only_contracts_that_traded(make_client, config, fake, cache):
    run(make_client, config)
    option_daily = cache.read("SPY", "option_bars_1Day")
    traded = set(option_daily.loc[option_daily["volume"] > 0, "symbol"])
    intraday_calls = [c for c in fake.calls_to("/v1beta1/options/bars") if c["timeframe"] == "30Min"]
    requested = {s for c in intraday_calls for s in c["symbols"].split(",")}
    assert requested and requested <= traded


def test_download_fetches_dividends_by_ex_date(make_client, config, cache, fake):
    run(make_client, config)
    (call,) = fake.calls_to("/v1/corporate-actions")
    # Alpaca filters on the process date, weeks after the ex-date, so the window is wider.
    assert (call["start"], call["end"]) == ("2024-01-30", "2024-07-13")
    dividends = cache.dividends("SPY")
    # 2023-12-15 came back too (processed 2024-01-31) but went ex before the range.
    assert list(dividends["ex_date"]) == [dt.date(2024, 3, 15)]
    assert list(dividends["amount"]) == [1.594937]
    coverage = cache.dividend_coverage("SPY")
    assert (coverage.covered_from, coverage.covered_through) == (MARCH_1, MARCH_15)


def test_dividend_coverage_grows_in_one_piece(make_client, config, cache, fake):
    run(make_client, config)
    run(make_client, config, start=dt.date(2024, 6, 17), end=dt.date(2024, 6, 28))
    coverage = cache.dividend_coverage("SPY")
    assert (coverage.covered_from, coverage.covered_through) == (MARCH_1, dt.date(2024, 6, 28))
    assert list(cache.dividends("SPY")["ex_date"]) == [dt.date(2024, 3, 15), dt.date(2024, 6, 21)]
    # A range inside the coverage doesn't ask again.
    run(make_client, config, start=dt.date(2024, 4, 1), end=dt.date(2024, 4, 5))
    assert len(fake.calls_to("/v1/corporate-actions")) == 2


def test_download_fetches_splits_with_the_dividends(make_client, config, cache):
    fake = FakeAlpaca(splits=[("2024-02-26", 1, 3), ("2024-03-11", 1, 10), ("2024-06-24", 4, 1)])
    run(make_client, config, target=fake)
    (call,) = fake.calls_to("/v1/corporate-actions")  # one request for both
    assert call["types"] == "cash_dividend,forward_split,reverse_split"
    splits = cache.splits("SPY")
    # 2024-02-26 and 2024-06-24 came back too (inside the process-date window) but went ex outside the range.
    assert splits[["kind", "ex_date", "old_rate", "new_rate"]].values.tolist() == [
        ["forward", dt.date(2024, 3, 11), 1.0, 10.0]
    ]
    coverage = cache.split_coverage("SPY")
    assert (coverage.covered_from, coverage.covered_through) == (MARCH_1, MARCH_15)
    assert cache.dividend_coverage("SPY") == coverage
    assert list(cache.dividends("SPY")["ex_date"]) == [dt.date(2024, 3, 15)]


def test_a_cache_from_before_splits_fetches_them_once(make_client, config, cache, fake):
    run(make_client, config)
    # A cache downloaded before splits were: dividends covered, no split coverage.
    manifest = cache.manifest_file("SPY")
    payload = json.loads(manifest.read_text())
    del payload["splits"]
    manifest.write_text(json.dumps(payload))
    cache.splits_file("SPY").unlink()

    report = run(make_client, config)
    assert [m.skipped for m in report.months] == [True]
    assert len(fake.calls_to("/v1/corporate-actions")) == 2
    assert cache.split_coverage("SPY").covers(MARCH_1, MARCH_15) and cache.splits("SPY").empty
    run(make_client, config)
    assert len(fake.calls_to("/v1/corporate-actions")) == 2


def test_rerun_uses_the_cache(make_client, config, fake):
    run(make_client, config)
    calls_after_first = len(fake.calls)
    report = run(make_client, config)
    assert len(fake.calls) == calls_after_first
    assert [m.skipped for m in report.months] == [True]


def test_changed_settings_download_again(make_client, config, fake, cache):
    run(make_client, config)
    calls_after_first = len(fake.calls)
    narrower = config.model_copy(update={"universe": UniverseSettings(strike_band=0.05)})
    report = run(make_client, narrower)
    assert len(fake.calls) > calls_after_first
    assert [m.skipped for m in report.months] == [False]
    assert cache.contracts("SPY")["strike"].min() >= 420  # earlier contracts are kept


def test_wider_range_extends_coverage_without_losing_days(make_client, config, cache):
    run(make_client, config, start=dt.date(2024, 3, 11), end=MARCH_15)
    run(make_client, config, start=MARCH_1, end=dt.date(2024, 3, 5))
    entry = cache.load_manifest("SPY")["2024-03"]
    assert (entry.covered_from, entry.covered_through) == (MARCH_1, MARCH_15)
    assert list(cache.read("SPY", "stock_bars_1Day")["date"]) == trading_days(MARCH_1, MARCH_15)

    report = run(make_client, config, start=dt.date(2024, 3, 4), end=dt.date(2024, 3, 8))
    assert [m.skipped for m in report.months] == [True]


def test_range_across_months_records_each_month(make_client, config, cache):
    run(make_client, config, start=dt.date(2024, 2, 26), end=dt.date(2024, 3, 5))
    manifest = cache.load_manifest("SPY")
    assert sorted(manifest) == ["2024-02", "2024-03"]
    assert manifest["2024-02"].stats["trading_days"] == 4
    assert manifest["2024-03"].stats["trading_days"] == 3


def test_force_downloads_again(make_client, config, fake):
    run(make_client, config)
    calls_after_first = len(fake.calls)
    run(make_client, config, force=True)
    assert len(fake.calls) > calls_after_first


def test_eligible_windows_clip_to_dte_and_skip_weekends():
    contracts = pd.DataFrame(
        {
            "symbol": ["A", "B", "C"],
            "expiration": [dt.date(2024, 3, 8), dt.date(2024, 6, 28), dt.date(2024, 6, 30)],
            "strike": [500.0, 500.0, 500.0],
        }
    )
    sessions = trading_days(MARCH_1, dt.date(2024, 3, 31))
    windows = eligible_windows(contracts, sessions, MARCH_1, dt.date(2024, 3, 31), dte_min=0, dte_max=90)
    by_symbol = windows.set_index("symbol")
    assert (by_symbol.loc["A", "window_start"], by_symbol.loc["A", "window_end"]) == (MARCH_1, dt.date(2024, 3, 8))
    # B enters the 90-day window on 2024-03-30, a Saturday, and the month ends Sunday: no session, dropped.
    assert "B" not in by_symbol.index
    assert "C" not in by_symbol.index


@pytest.mark.parametrize(
    ("strike", "volume", "expected"),
    [(500.0, 10, True), (500.0, 0, False), (400.0, 10, False), (580.0, 10, True), (581.0, 10, False)],
)
def test_select_contract_days_needs_trades_and_band(strike, volume, expected):
    day = dt.date(2024, 3, 4)
    option_daily = pd.DataFrame({"symbol": ["X"], "date": [day], "volume": [volume]})
    contracts = pd.DataFrame({"symbol": ["X"], "expiration": [dt.date(2024, 3, 15)], "strike": [strike]})
    stock_daily = pd.DataFrame({"date": [day], "low": [495.0], "high": [505.0]})
    selected = select_contract_days(option_daily, contracts, stock_daily, strike_band=0.15, dte_min=0, dte_max=90)
    assert (len(selected) == 1) is expected


# 5-minute bars


def test_5_minute_bars_reuse_the_cached_months_contract_days(make_client, config, cache, fake):
    run(make_client, config)
    first_calls = len(fake.calls)
    pass2_30 = {s for c in fake.calls_to("/v1beta1/options/bars") if c["timeframe"] == "30Min"
                for s in c["symbols"].split(",")}
    report = run(make_client, config, bars="5Min")
    new_calls = fake.calls[first_calls:]
    # No contracts, pass-1 daily bars or corporate actions: only 5-minute stock bars and pass 2.
    assert {(path, params["timeframe"]) for path, params in new_calls} == {
        ("/v2/stocks/bars", "5Min"), ("/v1beta1/options/bars", "5Min"),
    }
    pass2_5 = {s for path, c in new_calls if path == "/v1beta1/options/bars" for s in c["symbols"].split(",")}
    assert pass2_5 == pass2_30  # the same contract-days, picked again from the cached daily bars

    (month,) = report.months
    assert month.skipped and month.fine_skipped is False and month.fine_stats["bars_option_5Min"] > 0
    stock = cache.read("SPY", "stock_bars_5Min")
    assert len(stock) == len(trading_days(MARCH_1, MARCH_15)) * 192  # 4:00 to 19:55, extended hours kept
    options = cache.read("SPY", "option_bars_5Min")
    times = set(options["timestamp"].dt.tz_convert("America/New_York").dt.strftime("%H:%M"))
    assert times == {"09:30", "09:35", "12:00", "15:55"}
    base, fine = cache.load_manifest("SPY")["2024-03"], cache.load_manifest("SPY", "5Min")["2024-03"]
    assert (fine.fingerprint, fine.covered_from, fine.covered_through) == (
        base.fingerprint, base.covered_from, base.covered_through,
    )

    calls = len(fake.calls)
    again = run(make_client, config, bars="5Min")
    assert len(fake.calls) == calls and again.months[0].fine_skipped is True


def test_5_minute_bars_for_an_uncached_month_download_it_first(make_client, config, cache, fake):
    report = run(make_client, config, bars="5Min")
    (month,) = report.months
    assert not month.skipped and month.fine_skipped is False
    assert report.requests == month.stats["requests"] + month.fine_stats["requests"]
    assert not cache.read("SPY", "option_bars_30Min").empty and not cache.read("SPY", "option_bars_5Min").empty


def test_new_settings_make_the_5_minute_bars_download_again(make_client, config, cache, fake):
    run(make_client, config, bars="5Min")
    narrower = config.model_copy(update={"universe": UniverseSettings(strike_band=0.05)})
    run(make_client, narrower)  # 30-minute only: the 5-minute month no longer matches it
    base, fine = cache.load_manifest("SPY")["2024-03"], cache.load_manifest("SPY", "5Min")["2024-03"]
    assert fine.fingerprint != base.fingerprint
    report = run(make_client, narrower, bars="5Min")
    assert report.months[0].skipped and report.months[0].fine_skipped is False
    assert cache.load_manifest("SPY", "5Min")["2024-03"].fingerprint == base.fingerprint
