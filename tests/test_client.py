from __future__ import annotations

import datetime as dt

import pytest
from conftest import TEST_KEY_ID, TEST_SECRET
from fake_alpaca import FakeAlpaca

from backtester.config import AlpacaSettings
from backtester.data.client import AlpacaError, RateLimiter


def test_sends_auth_headers(make_client, fake):
    with make_client() as client:
        client.stock_bars("SPY", "1Day", "2024-03-01T05:00:00Z", "2024-03-02T04:59:59Z", feed="sip")
    headers = fake.request_headers[0]
    assert headers["APCA-API-KEY-ID"] == TEST_KEY_ID
    assert headers["APCA-API-SECRET-KEY"] == TEST_SECRET


def test_contracts_follow_pagination(make_client):
    fake = FakeAlpaca(page_size=25)
    with make_client(target=fake) as client:
        contracts = client.option_contracts(
            "SPY",
            expiration_gte=dt.date(2024, 3, 1),
            expiration_lte=dt.date(2024, 3, 31),
            status="inactive",
            strike_gte=490,
            strike_lte=510,
        )
    # Expired (before 2024-03-20) March Fridays: 1st, 8th and 15th, plus the adjusted 2024-03-15 contract.
    expected = 3 * 11 * 2 + 1
    assert len(contracts) == expected
    assert len(fake.calls) == -(-expected // 25)
    assert {c["status"] for c in contracts} == {"inactive"}


def test_cash_dividends_follow_pages_and_filter_on_process_date(make_client):
    fake = FakeAlpaca(page_size=1)
    with make_client(target=fake) as client:
        actions = client.corporate_actions("SPY", ["cash_dividend"], dt.date(2024, 3, 1), dt.date(2024, 8, 1))
        # The 2024-03-15 ex-date is inside this window, but its process date (2024-04-30) isn't.
        none = client.corporate_actions("SPY", ["cash_dividend"], dt.date(2024, 3, 14), dt.date(2024, 3, 16))
    rows = actions["cash_dividends"]
    assert [(r["ex_date"], r["rate"]) for r in rows] == [("2024-03-15", 1.594937), ("2024-06-21", 1.759024)]
    assert none == {}
    calls = fake.calls_to("/v1/corporate-actions")
    assert len(calls) == 3  # two one-item pages, then the empty window
    assert all(c["types"] == "cash_dividend" and c["symbols"] == "SPY" for c in calls)


def test_corporate_actions_merge_types_across_pages(make_client):
    # Two items a page: the dividend processed 2024-04-30 shares a page with the 2-for-1 split.
    fake = FakeAlpaca(page_size=2, splits=[("2024-03-11", 1, 2), ("2024-05-20", 4, 1)])
    types = ["cash_dividend", "forward_split", "reverse_split"]
    with make_client(target=fake) as client:
        actions = client.corporate_actions("SPY", types, dt.date(2024, 3, 1), dt.date(2024, 8, 1))
        splits_only = client.corporate_actions("SPY", ["forward_split"], dt.date(2024, 3, 1), dt.date(2024, 8, 1))
    assert [r["ex_date"] for r in actions["cash_dividends"]] == ["2024-03-15", "2024-06-21"]
    assert [(r["old_rate"], r["new_rate"]) for r in actions["forward_splits"]] == [(1, 2)]
    assert [(r["old_rate"], r["new_rate"]) for r in actions["reverse_splits"]] == [(4, 1)]
    assert list(splits_only) == ["forward_splits"]
    assert fake.calls_to("/v1/corporate-actions")[0]["types"] == "cash_dividend,forward_split,reverse_split"


def test_option_bars_merge_pages_per_symbol(make_client):
    fake = FakeAlpaca(page_size=5)
    symbols = ["SPY240322C00500000", "SPY240322P00500000", "SPY240322C00502000"]
    with make_client(target=fake) as client:
        bars = client.option_bars(symbols, "30Min", "2024-03-18T04:00:00Z", "2024-03-23T03:59:59Z")
    assert len(fake.calls) > 1
    for symbol in symbols:
        stamps = [bar["t"] for bar in bars.get(symbol, [])]
        assert stamps == sorted(stamps)
        assert len(stamps) == len(set(stamps))
    traded_days = {
        symbol: sum(FakeAlpaca.trades_on(strike, dt.date(2024, 3, d)) for d in range(18, 23))
        for symbol, strike in zip(symbols, (500, 500, 502))
    }
    for symbol, days in traded_days.items():
        assert len(bars.get(symbol, [])) == days * 3


def test_rejects_more_than_100_symbols(make_client):
    with make_client() as client, pytest.raises(ValueError, match="at most 100"):
        client.option_bars([f"SYM{i}" for i in range(101)], "1Day", "a", "b")


def test_retries_429_after_rate_limit_reset(make_client, sleeps):
    fake = FakeAlpaca(fail_first=1)
    with make_client(target=fake) as client:
        bars = client.stock_bars("SPY", "1Day", "2024-03-01T05:00:00Z", "2024-03-02T04:59:59Z", feed="sip")
        assert client.stats.retries == 1
        assert client.stats.requests == 2
    assert len(bars) == 1
    # X-RateLimit-Reset is 1000 and the fake clock says 995.
    assert 5.0 in sleeps


def test_gives_up_after_max_retries(make_client):
    fake = FakeAlpaca(fail_first=100)
    settings = AlpacaSettings(requests_per_minute=10_000_000, max_retries=2)
    with make_client(settings=settings, target=fake) as client, pytest.raises(AlpacaError, match="429"):
        client.stock_bars("SPY", "1Day", "2024-03-01T05:00:00Z", "2024-03-02T04:59:59Z", feed="sip")
    assert len(fake.calls) == 3


def test_403_error_is_explained_without_leaking_keys(make_client):
    fake = FakeAlpaca(fail_first=1, fail_status=403)
    with make_client(target=fake) as client, pytest.raises(AlpacaError) as excinfo:
        client.stock_bars("SPY", "1Day", "2024-03-01T05:00:00Z", "2024-03-02T04:59:59Z", feed="sip")
    message = str(excinfo.value)
    assert "403" in message and "slow down" in message and "paper vs live" in message
    assert TEST_SECRET not in message and TEST_KEY_ID not in message


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_rate_limiter_spaces_requests():
    clock = FakeClock()
    limiter = RateLimiter(60, sleep=clock.sleep, monotonic=clock.monotonic, wall_clock=lambda: 0.0)
    assert limiter.before_request() == 0.0
    clock.now += 0.25
    assert limiter.before_request() == pytest.approx(0.75)
    clock.now += 5
    assert limiter.before_request() == 0.0
    assert clock.sleeps == [pytest.approx(0.75)]


def test_rate_limiter_waits_when_budget_is_used_up():
    clock = FakeClock()
    limiter = RateLimiter(60, sleep=clock.sleep, monotonic=clock.monotonic, wall_clock=lambda: 1000.0)
    assert limiter.after_response({"X-RateLimit-Remaining": "5", "X-RateLimit-Reset": "1030"}) == 0.0
    assert limiter.after_response({"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1030"}) == 30.0
    assert clock.sleeps == [30.0]
