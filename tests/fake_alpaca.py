"""In-memory stand-in for the Alpaca endpoints the downloader calls.

The underlying trades flat at 500 (daily low 495, high 505). Contracts expire
every Friday from 2024-02-02, strikes 400-600. A contract trades on a day when
(strike // 2 + day ordinal) % 3 != 0, so about two days in three. Each trading
day has three 30-minute option bars (9:30, 12:00, 15:30 New York) and 30-minute
stock bars from 4:00 to 19:30, extended hours included, like the real feed. At 5
minutes: option bars at 9:30, 9:35, 12:00 and 15:55, stock bars from 4:00 to 19:55.

Cash dividends are SPY's real ones around 2024. Like Alpaca, the corporate-actions
endpoint filters on the process date (the payable date), not the ex-date. SPY has
never split; pass `splits` to add some (a split's process date is its ex-date, as
at Alpaca). Prices don't change at a split: the engine's guard only needs the record.
"""

from __future__ import annotations

import bisect
import datetime as dt
from collections.abc import Sequence
from typing import Any

import httpx

from backtester.sessions import NY, UTC, trading_days
from backtester.symbols import occ_symbol

UNDERLYING = "SPY"
#: Contracts expiring before this date are "inactive" (expired).
FAKE_TODAY = dt.date(2024, 3, 20)
# Contracts expiring before this get multiplier "0", mimicking Alpaca's early-2024 records.
EARLY_MULTIPLIER_CUTOFF = dt.date(2024, 3, 1)
PRICE = 500.0
#: (ex_date, process_date, amount) of SPY's cash dividends, as Alpaca reports them.
DIVIDENDS = [
    ("2023-12-15", "2024-01-31", 1.906073),
    ("2024-03-15", "2024-04-30", 1.594937),
    ("2024-06-21", "2024-07-31", 1.759024),
    ("2024-09-20", "2024-10-31", 1.745531),
]


class FakeAlpaca:
    def __init__(
        self,
        *,
        page_size: int = 1000,
        strike_step: int = 2,
        fail_first: int = 0,
        fail_status: int = 429,
        splits: Sequence[tuple[str, float, float]] = (),
    ) -> None:
        self.page_size = page_size
        #: (ex_date, old_rate, new_rate): ("2024-03-11", 1, 2) is a 2-for-1 split.
        self.splits = list(splits)
        self.fail_first = fail_first
        self.fail_status = fail_status
        self.calls: list[tuple[str, dict[str, str]]] = []
        self.request_headers: list[httpx.Headers] = []

        first_friday = dt.date(2024, 2, 2)
        self.expirations = [first_friday + dt.timedelta(weeks=i) for i in range(35)]
        self.contracts: list[dict[str, Any]] = []
        for expiration in self.expirations:
            for strike in range(400, 601, strike_step):
                for kind in ("call", "put"):
                    self.contracts.append(self._contract(occ_symbol(UNDERLYING, expiration, kind, strike), expiration, kind, strike))
        # An adjusted contract (different root, 50-share deliverable) that standard_only drops.
        adjusted = self._contract("SPY1240315C00500000", dt.date(2024, 3, 15), "call", 500)
        adjusted.update(root_symbol="SPY1", size="50")
        self.contracts.append(adjusted)
        self.by_symbol = {c["symbol"]: c for c in self.contracts}
        self.sessions = trading_days(dt.date(2024, 1, 2), dt.date(2024, 12, 31))

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def calls_to(self, path: str) -> list[dict[str, str]]:
        return [params for call_path, params in self.calls if call_path == path]

    @staticmethod
    def trades_on(strike: float, day: dt.date) -> bool:
        return (int(strike) // 2 + day.toordinal()) % 3 != 0

    # Routing

    def _handle(self, request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        self.calls.append((request.url.path, params))
        self.request_headers.append(request.headers)
        if self.fail_first > 0:
            self.fail_first -= 1
            return httpx.Response(
                self.fail_status,
                headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1000"},
                json={"message": "slow down"},
            )
        routes = {
            "/v2/options/contracts": self._contracts,
            "/v1beta1/options/bars": self._option_bars,
            "/v2/stocks/bars": self._stock_bars,
            "/v1/corporate-actions": self._corporate_actions,
        }
        handler = routes.get(request.url.path)
        if handler is None:
            return httpx.Response(404, json={"message": "not found"})
        return handler(params)

    # Endpoints

    def _contracts(self, p: dict[str, str]) -> httpx.Response:
        if "expiration_date_lte" not in p or "expiration_date_gte" not in p:
            return httpx.Response(400, json={"message": "fake requires explicit expiration bounds"})
        gte = dt.date.fromisoformat(p["expiration_date_gte"])
        lte = dt.date.fromisoformat(p["expiration_date_lte"])
        strike_gte = float(p.get("strike_price_gte", "-inf"))
        strike_lte = float(p.get("strike_price_lte", "inf"))
        status = p.get("status", "active")
        underlyings = p["underlying_symbols"].split(",")
        items = [
            c
            for c in self.contracts
            if c["underlying_symbol"] in underlyings
            and c["status"] == status
            and gte <= dt.date.fromisoformat(c["expiration_date"]) <= lte
            and strike_gte <= float(c["strike_price"]) <= strike_lte
        ]
        page, token = self._page(items, p)
        return httpx.Response(200, json={"option_contracts": page, "next_page_token": token})

    def _option_bars(self, p: dict[str, str]) -> httpx.Response:
        symbols = p["symbols"].split(",")
        if len(symbols) > 100:
            return httpx.Response(400, json={"message": "too many symbols"})
        start, end, timeframe = _parse_ts(p["start"]), _parse_ts(p["end"]), p["timeframe"]
        rows = []
        for symbol in sorted(symbols):
            contract = self.by_symbol.get(symbol)
            if contract is None:
                continue
            expiration = dt.date.fromisoformat(contract["expiration_date"])
            strike = float(contract["strike_price"])
            for day in self._sessions_between(start, end):
                if day > expiration or not self.trades_on(strike, day):
                    continue
                for ts in _bar_times(day, timeframe, extended=False):
                    if start <= ts <= end:
                        rows.append((symbol, _bar(ts, 2.0)))
        return self._bars_response(rows, p)

    def _stock_bars(self, p: dict[str, str]) -> httpx.Response:
        start, end, timeframe = _parse_ts(p["start"]), _parse_ts(p["end"]), p["timeframe"]
        rows = []
        for symbol in sorted(p["symbols"].split(",")):
            if symbol != UNDERLYING:
                continue
            for day in self._sessions_between(start, end):
                for ts in _bar_times(day, timeframe, extended=True):
                    if start <= ts <= end:
                        rows.append((symbol, _bar(ts, PRICE)))
        return self._bars_response(rows, p)

    def _corporate_actions(self, p: dict[str, str]) -> httpx.Response:
        start, end = dt.date.fromisoformat(p["start"]), dt.date.fromisoformat(p["end"])
        symbols = p["symbols"].split(",")
        types = p.get("types", "cash_dividend,forward_split,reverse_split").split(",")
        items: list[tuple[str, dict[str, Any]]] = []  # (response key, record), sorted by process date
        if UNDERLYING in symbols and "cash_dividend" in types:
            for i, (ex_date, process_date, rate) in enumerate(DIVIDENDS):
                record = {
                    "id": f"div-{i}", "symbol": UNDERLYING, "cusip": "78462F103", "ex_date": ex_date,
                    "record_date": ex_date, "payable_date": process_date, "process_date": process_date,
                    "rate": rate, "special": False, "foreign": False,
                }
                items.append(("cash_dividends", record))
        if UNDERLYING in symbols:
            for i, (ex_date, old_rate, new_rate) in enumerate(self.splits):
                kind = "forward_split" if new_rate > old_rate else "reverse_split"
                if kind in types:
                    record = {
                        "id": f"split-{i}", "symbol": UNDERLYING, "cusip": "78462F103", "ex_date": ex_date,
                        "process_date": ex_date, "old_rate": old_rate, "new_rate": new_rate,
                    }
                    items.append((kind + "s", record))
        items = [i for i in items if start <= dt.date.fromisoformat(i[1]["process_date"]) <= end]
        items.sort(key=lambda i: i[1]["process_date"])
        page, token = self._page(items, p)  # the limit counts every type together, as at Alpaca
        actions: dict[str, list[dict[str, Any]]] = {}
        for key, record in page:
            actions.setdefault(key, []).append(record)
        return httpx.Response(200, json={"corporate_actions": actions, "next_page_token": token})

    # Helpers

    def _contract(self, symbol: str, expiration: dt.date, kind: str, strike: float) -> dict[str, Any]:
        return {
            "id": symbol,
            "symbol": symbol,
            "name": symbol,
            "status": "active" if expiration >= FAKE_TODAY else "inactive",
            "tradable": expiration >= FAKE_TODAY,
            "expiration_date": expiration.isoformat(),
            "root_symbol": UNDERLYING,
            "underlying_symbol": UNDERLYING,
            "underlying_asset_id": "fake-spy",
            "type": kind,
            "style": "american",
            "strike_price": str(strike),
            # Like Alpaca, which reports "0" for contracts that expired before 2024-04-29.
            "multiplier": "0" if expiration < EARLY_MULTIPLIER_CUTOFF else "100",
            "size": "100",
            "ppind": True,
        }

    def _sessions_between(self, start: dt.datetime, end: dt.datetime) -> list[dt.date]:
        first = (start - dt.timedelta(days=1)).date()
        last = (end + dt.timedelta(days=1)).date()
        lo = bisect.bisect_left(self.sessions, first)
        hi = bisect.bisect_right(self.sessions, last)
        return self.sessions[lo:hi]

    def _page(self, items: list[Any], p: dict[str, str]) -> tuple[list[Any], str | None]:
        offset = int(p.get("page_token") or 0)
        limit = min(int(p.get("limit", 1000)), self.page_size)
        page = items[offset : offset + limit]
        token = str(offset + limit) if offset + limit < len(items) else None
        return page, token

    def _bars_response(self, rows: list[tuple[str, dict[str, Any]]], p: dict[str, str]) -> httpx.Response:
        page, token = self._page(rows, p)
        bars: dict[str, list[dict[str, Any]]] = {}
        for symbol, bar in page:
            bars.setdefault(symbol, []).append(bar)
        return httpx.Response(200, json={"bars": bars, "next_page_token": token})


def _parse_ts(value: str) -> dt.datetime:
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))


def _bar_times(day: dt.date, timeframe: str, *, extended: bool) -> list[dt.datetime]:
    def at(hour: int, minute: int) -> dt.datetime:
        return dt.datetime.combine(day, dt.time(hour, minute), tzinfo=NY).astimezone(UTC)

    if timeframe == "1Day":
        return [at(0, 0)]
    if timeframe == "30Min":
        if extended:
            return [at(4 + i // 2, 30 * (i % 2)) for i in range(32)]  # 4:00 to 19:30
        return [at(9, 30), at(12, 0), at(15, 30)]
    if timeframe == "5Min":
        if extended:
            return [at(4 + i // 12, 5 * (i % 12)) for i in range(16 * 12)]  # 4:00 to 19:55
        return [at(9, 30), at(9, 35), at(12, 0), at(15, 55)]
    raise ValueError(f"fake does not serve timeframe {timeframe}")


def _bar(ts: dt.datetime, price: float) -> dict[str, Any]:
    return {
        "t": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "o": price,
        "h": price * 1.01,
        "l": price * 0.99,
        "c": price,
        "v": 1000,
        "n": 10,
        "vw": price,
    }
