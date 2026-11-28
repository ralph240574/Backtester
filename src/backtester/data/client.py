"""HTTP client for the four Alpaca endpoints the backtester reads.

It calls the REST API directly (not through alpaca-py) so it can read the
X-RateLimit-* headers, pace itself under the per-minute budget, and be tested
against an in-memory fake. It only ever sends GET requests: it never places orders.
"""

from __future__ import annotations

import datetime as dt
import logging
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from backtester.config import AlpacaSettings, Credentials

log = logging.getLogger(__name__)

MAX_PAGE_LIMIT = 10_000
MAX_OPTION_SYMBOLS = 100
MAX_CORPORATE_ACTIONS = 1000
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_BACKOFF_SECONDS = 60.0


class AlpacaError(RuntimeError):
    """Alpaca returned an error, or kept failing after retries."""


@dataclass
class RequestStats:
    requests: int = 0
    retries: int = 0
    wait_seconds: float = 0.0


class RateLimiter:
    """Spaces requests evenly under a per-minute budget and honours X-RateLimit-* headers."""

    def __init__(
        self,
        requests_per_minute: float,
        *,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self._interval = 60.0 / requests_per_minute
        self._sleep = sleep
        self._monotonic = monotonic
        self._wall_clock = wall_clock
        self._next_allowed: float | None = None

    def before_request(self) -> float:
        """Sleep until the next request fits the budget. Returns the seconds slept."""
        now = self._monotonic()
        delay = 0.0 if self._next_allowed is None else max(0.0, self._next_allowed - now)
        if delay > 0:
            self._sleep(delay)
        self._next_allowed = now + delay + self._interval
        return delay

    def seconds_until_reset(self, headers: Mapping[str, str]) -> float | None:
        reset = _header_int(headers, "X-RateLimit-Reset")
        if reset is None:
            return None
        return max(1.0, reset - self._wall_clock())

    def after_response(self, headers: Mapping[str, str]) -> float:
        """If the server says the budget is used up, sleep until it resets."""
        if _header_int(headers, "X-RateLimit-Remaining") != 0:
            return 0.0
        delay = self.seconds_until_reset(headers)
        if delay is None:
            return 0.0
        log.info("Rate limit used up; waiting %.0fs for it to reset.", delay)
        self._sleep(delay)
        return delay


def _header_int(headers: Mapping[str, str], name: str) -> int | None:
    value = headers.get(name)
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


class AlpacaClient:
    """Read-only access to option contracts, option bars, stock bars and corporate actions."""

    def __init__(
        self,
        credentials: Credentials,
        settings: AlpacaSettings,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self._settings = settings
        self._trading_url = settings.trading_base_url.rstrip("/")
        self._data_url = settings.data_base_url.rstrip("/")
        self._sleep = sleep
        self._limiter = RateLimiter(
            settings.requests_per_minute, sleep=sleep, monotonic=monotonic, wall_clock=wall_clock
        )
        self._http = httpx.Client(
            headers={
                "APCA-API-KEY-ID": credentials.key_id.get_secret_value(),
                "APCA-API-SECRET-KEY": credentials.secret_key.get_secret_value(),
                "Accept": "application/json",
            },
            timeout=settings.timeout_seconds,
            transport=transport,
        )
        self.stats = RequestStats()

    def __enter__(self) -> AlpacaClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    # Endpoints

    def option_contracts(
        self,
        underlying: str,
        *,
        expiration_gte: dt.date,
        expiration_lte: dt.date,
        status: str,
        strike_gte: float | None = None,
        strike_lte: float | None = None,
    ) -> list[dict[str, Any]]:
        """GET /v2/options/contracts. Both expiration bounds are required: by default
        Alpaca only returns contracts expiring before next weekend."""
        params = {
            "underlying_symbols": underlying,
            "status": status,
            "expiration_date_gte": expiration_gte.isoformat(),
            "expiration_date_lte": expiration_lte.isoformat(),
            "strike_price_gte": strike_gte,
            "strike_price_lte": strike_lte,
            "limit": MAX_PAGE_LIMIT,
        }
        contracts: list[dict[str, Any]] = []
        for page in self._paginate(f"{self._trading_url}/v2/options/contracts", params):
            contracts.extend(page.get("option_contracts") or [])
        return contracts

    def option_bars(
        self, symbols: Sequence[str], timeframe: str, start: str, end: str
    ) -> dict[str, list[dict[str, Any]]]:
        """GET /v1beta1/options/bars for up to 100 contracts. start/end are RFC-3339."""
        if not symbols:
            return {}
        if len(symbols) > MAX_OPTION_SYMBOLS:
            raise ValueError(f"Alpaca accepts at most {MAX_OPTION_SYMBOLS} symbols per request, got {len(symbols)}")
        params = {
            "symbols": ",".join(symbols),
            "timeframe": timeframe,
            "start": start,
            "end": end,
            "limit": MAX_PAGE_LIMIT,
            "sort": "asc",
        }
        return self._collect_bars(f"{self._data_url}/v1beta1/options/bars", params)

    def stock_bars(
        self, symbol: str, timeframe: str, start: str, end: str, *, feed: str, adjustment: str = "raw"
    ) -> list[dict[str, Any]]:
        """GET /v2/stocks/bars. Raw (unadjusted) prices by default, so they match strikes."""
        params = {
            "symbols": symbol,
            "timeframe": timeframe,
            "start": start,
            "end": end,
            "adjustment": adjustment,
            "feed": feed,
            "limit": MAX_PAGE_LIMIT,
            "sort": "asc",
        }
        return self._collect_bars(f"{self._data_url}/v2/stocks/bars", params).get(symbol, [])

    def corporate_actions(
        self, symbol: str, types: Sequence[str], start: dt.date, end: dt.date
    ) -> dict[str, list[dict[str, Any]]]:
        """GET /v1/corporate-actions for `types` (e.g. "cash_dividend", "forward_split"),
        merged across pages and keyed like Alpaca's response ("cash_dividends",
        "forward_splits"...). Alpaca filters on the process date, not the ex-date: for a
        cash dividend that's usually the payable date, weeks after the ex-date; for a
        split it's the ex-date."""
        params = {
            "symbols": symbol,
            "types": ",".join(types),
            "start": start.isoformat(),
            "end": end.isoformat(),
            "limit": MAX_CORPORATE_ACTIONS,
            "sort": "asc",
        }
        actions: dict[str, list[dict[str, Any]]] = {}
        for page in self._paginate(f"{self._data_url}/v1/corporate-actions", params):
            for kind, records in (page.get("corporate_actions") or {}).items():
                actions.setdefault(kind, []).extend(records or [])
        return actions

    # Plumbing

    def _collect_bars(self, url: str, params: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
        merged: dict[str, list[dict[str, Any]]] = {}
        for page in self._paginate(url, params):
            for symbol, bars in (page.get("bars") or {}).items():
                merged.setdefault(symbol, []).extend(bars)
        return merged

    def _paginate(self, url: str, params: dict[str, Any]) -> Iterator[dict[str, Any]]:
        base = {key: value for key, value in params.items() if value is not None}
        token: str | None = None
        while True:
            page_params = dict(base)
            if token:
                page_params["page_token"] = token
            body = self._get(url, page_params)
            yield body
            token = body.get("next_page_token")
            if not token:
                return

    def _get(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        path = httpx.URL(url).path
        attempt = 0
        while True:
            self.stats.wait_seconds += self._limiter.before_request()
            try:
                response = self._http.get(url, params=params)
            except httpx.TransportError as exc:
                if attempt >= self._settings.max_retries:
                    raise AlpacaError(f"Network error calling {path}: {exc}") from exc
                self._backoff(attempt, None, f"network error ({exc.__class__.__name__})")
                attempt += 1
                continue

            self.stats.requests += 1
            if response.status_code in RETRY_STATUSES and attempt < self._settings.max_retries:
                wait = self._limiter.seconds_until_reset(response.headers) if response.status_code == 429 else None
                self._backoff(attempt, wait, f"HTTP {response.status_code}")
                attempt += 1
                continue
            if response.is_error:
                raise AlpacaError(_describe_error(response, path))
            self.stats.wait_seconds += self._limiter.after_response(response.headers)
            return response.json()

    def _backoff(self, attempt: int, wait: float | None, reason: str) -> None:
        delay = wait if wait is not None else min(MAX_BACKOFF_SECONDS, 2.0**attempt)
        log.warning("Alpaca %s; retrying in %.0fs (attempt %d of %d).", reason, delay, attempt + 1, self._settings.max_retries)
        self.stats.retries += 1
        self.stats.wait_seconds += delay
        self._sleep(delay)


def _describe_error(response: httpx.Response, path: str) -> str:
    try:
        message = response.json().get("message") or response.text
    except ValueError:
        message = response.text
    text = f"Alpaca returned HTTP {response.status_code} for {path}: {message}".strip()
    if response.status_code in (401, 403):
        text += (
            ". Check APCA_API_KEY_ID / APCA_API_SECRET_KEY, that trading_base_url matches "
            "your keys (paper vs live), and that your data plan covers this request."
        )
    return text
