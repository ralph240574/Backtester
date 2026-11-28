from __future__ import annotations

import datetime as dt

import pandas as pd

from backtester.data.cache import Cache, ExDateCoverage, MonthEntry
from backtester.data.frames import bars_to_frame, contracts_to_frame, dividends_to_frame, splits_to_frame


def _bars(day: str, close: float) -> dict:
    return {"t": f"{day}T05:00:00Z", "o": close, "h": close, "l": close, "c": close, "v": 1, "n": 1, "vw": close}


def test_bars_round_trip_and_filter_by_date(tmp_path):
    cache = Cache(tmp_path)
    feb = bars_to_frame({"SPY": [_bars("2024-02-28", 1.0), _bars("2024-02-29", 2.0)]})
    mar = bars_to_frame({"SPY": [_bars("2024-03-01", 3.0)]})
    cache.write_month("SPY", "stock_bars_1Day", "2024-02", feb)
    cache.write_month("SPY", "stock_bars_1Day", "2024-03", mar)

    everything = cache.read("SPY", "stock_bars_1Day")
    assert list(everything["close"]) == [1.0, 2.0, 3.0]
    assert str(everything["timestamp"].dtype) == "datetime64[ns, UTC]"

    window = cache.read("SPY", "stock_bars_1Day", start=dt.date(2024, 2, 29), end=dt.date(2024, 3, 1))
    assert list(window["date"]) == [dt.date(2024, 2, 29), dt.date(2024, 3, 1)]


def test_bar_dates_are_new_york_dates():
    # 2024-03-08 is EST (midnight = 05:00Z); 2024-03-11 is EDT (midnight = 04:00Z).
    frame = bars_to_frame(
        {"SPY": [{"t": "2024-03-08T05:00:00Z", "c": 1}, {"t": "2024-03-11T04:00:00Z", "c": 1}]}
    )
    assert list(frame["date"]) == [dt.date(2024, 3, 8), dt.date(2024, 3, 11)]
    assert list(frame["volume"]) == [0, 0]  # missing fields don't break the schema


def test_empty_month_round_trips(tmp_path):
    cache = Cache(tmp_path)
    cache.write_month("SPY", "option_bars_30Min", "2024-03", bars_to_frame({}))
    frame = cache.read("SPY", "option_bars_30Min")
    assert frame.empty and "timestamp" in frame.columns


def _contract(symbol: str, status: str) -> dict:
    return {
        "symbol": symbol,
        "underlying_symbol": "SPY",
        "root_symbol": "SPY",
        "type": "call",
        "style": "american",
        "strike_price": "500",
        "expiration_date": "2024-03-15",
        "multiplier": "100",
        "size": "100",
        "status": status,
    }


def test_upsert_contracts_keeps_newest(tmp_path):
    cache = Cache(tmp_path)
    cache.upsert_contracts("SPY", contracts_to_frame([_contract("A", "active"), _contract("B", "active")]))
    total = cache.upsert_contracts("SPY", contracts_to_frame([_contract("A", "inactive")]))
    contracts = cache.contracts("SPY").set_index("symbol")
    assert total == 2
    assert contracts.loc["A", "status"] == "inactive"
    assert contracts.loc["B", "status"] == "active"


def test_adjusted_contracts_are_flagged():
    adjusted = _contract("SPY1240315C00500000", "active") | {"root_symbol": "SPY1", "size": "50"}
    frame = contracts_to_frame([_contract("A", "active"), adjusted]).set_index("symbol")
    assert bool(frame.loc["A", "standard"]) is True
    assert bool(frame.loc["SPY1240315C00500000", "standard"]) is False


def test_zero_multiplier_falls_back_to_size():
    # Alpaca sends multiplier "0" for SPY contracts that expired before 2024-04-29.
    frame = contracts_to_frame([_contract("A", "inactive") | {"multiplier": "0"}]).set_index("symbol")
    assert frame.loc["A", "multiplier"] == 100
    assert bool(frame.loc["A", "standard"]) is True


def test_manifest_round_trip(tmp_path):
    cache = Cache(tmp_path)
    entry = MonthEntry("abc", dt.date(2024, 3, 1), dt.date(2024, 3, 15), "2026-11-26T00:00:00+00:00", {"requests": 3})
    cache.save_manifest("SPY", {"2024-03": entry})
    loaded = cache.load_manifest("SPY")["2024-03"]
    assert loaded == entry
    assert loaded.covers("abc", dt.date(2024, 3, 4), dt.date(2024, 3, 15))
    assert not loaded.covers("abc", dt.date(2024, 3, 1), dt.date(2024, 3, 20))
    assert not loaded.covers("other", dt.date(2024, 3, 4), dt.date(2024, 3, 8))


def test_read_missing_dataset_is_empty(tmp_path):
    frame = Cache(tmp_path).read("SPY", "option_bars_1Day")
    assert isinstance(frame, pd.DataFrame) and frame.empty


def test_dividends_round_trip_and_keep_their_coverage_when_months_are_saved(tmp_path):
    cache = Cache(tmp_path)
    assert cache.dividend_coverage("SPY") is None and cache.dividends("SPY").empty
    frame = dividends_to_frame(
        [
            {"id": "b", "symbol": "SPY", "ex_date": "2024-03-15", "payable_date": "2024-04-30", "rate": 1.59},
            {"id": "a", "symbol": "SPY", "ex_date": "2023-12-15", "rate": 1.91, "special": True},
            {"id": "c", "symbol": "SPY", "ex_date": None, "rate": 9.0},  # incomplete: no ex-date
        ]
    )
    coverage = ExDateCoverage(dt.date(2023, 12, 1), dt.date(2024, 3, 31), "2024-04-01T00:00:00+00:00")
    cache.write_dividends("SPY", frame, coverage)
    cache.save_manifest("SPY", {"2024-03": MonthEntry("fp", dt.date(2024, 3, 1), dt.date(2024, 3, 31), "")})

    assert cache.dividend_coverage("SPY") == coverage
    assert list(cache.load_manifest("SPY")) == ["2024-03"]
    stored = cache.dividends("SPY")
    assert list(stored["ex_date"]) == [dt.date(2023, 12, 15), dt.date(2024, 3, 15)]
    assert list(stored["amount"]) == [1.91, 1.59] and list(stored["special"]) == [True, False]
    assert stored["payable_date"].isna().tolist() == [True, False]


def test_splits_round_trip_with_their_own_coverage(tmp_path):
    cache = Cache(tmp_path)
    assert cache.split_coverage("NVDA") is None and cache.splits("NVDA").empty
    frame = splits_to_frame(
        [{"id": "f", "symbol": "NVDA", "ex_date": "2024-06-10", "old_rate": 1, "new_rate": 10},
         {"id": "x", "symbol": "NVDA", "ex_date": None, "old_rate": 1, "new_rate": 2}],  # incomplete: no ex-date
        [{"id": "r", "symbol": "NVDA", "ex_date": "2024-02-05", "old_rate": 50, "new_rate": 1}],
    )
    coverage = ExDateCoverage(dt.date(2024, 2, 1), dt.date(2024, 6, 30), "2024-07-01T00:00:00+00:00")
    cache.write_dividends("NVDA", dividends_to_frame([]), ExDateCoverage(dt.date(2024, 1, 1), dt.date(2024, 6, 30)))
    cache.write_splits("NVDA", frame, coverage)
    cache.save_manifest("NVDA", {"2024-06": MonthEntry("fp", dt.date(2024, 6, 1), dt.date(2024, 6, 30), "")})

    assert cache.split_coverage("NVDA") == coverage
    assert cache.dividend_coverage("NVDA").covered_from == dt.date(2024, 1, 1)
    stored = cache.splits("NVDA")
    assert stored[["kind", "ex_date", "old_rate", "new_rate"]].values.tolist() == [
        ["reverse", dt.date(2024, 2, 5), 50.0, 1.0],
        ["forward", dt.date(2024, 6, 10), 1.0, 10.0],
    ]
