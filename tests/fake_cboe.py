"""Stand-in for Cboe's daily VIX file.

Like the real one, the file's URL answers with a 307 redirect to another host
(cdn.cboe.com -> cdn-api.cboe.com), dates are MM/DD/YYYY, and there can be rows
for days NYSE is closed (Cboe's holiday sessions).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping

import httpx

from backtester.vix import CBOE_VIX_URL

REDIRECTED_URL = CBOE_VIX_URL.replace("cdn.cboe.com", "cdn-api.cboe.com")


def cboe_csv(closes: Mapping[dt.date, float]) -> str:
    """Cboe's layout, with open, high and low around each close."""
    lines = ["DATE,OPEN,HIGH,LOW,CLOSE"]
    for day, close in closes.items():
        lines.append(f"{day:%m/%d/%Y},{close + 0.5:.6f},{close + 1:.6f},{close - 1:.6f},{close:.6f}")
    return "\n".join(lines) + "\n"


class FakeCboe:
    def __init__(self, text: str, *, status: int = 200) -> None:
        self.text = text
        self.status = status
        self.requests: list[httpx.Request] = []

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if str(request.url) == CBOE_VIX_URL:
            return httpx.Response(307, headers={"Location": REDIRECTED_URL})
        if str(request.url) == REDIRECTED_URL:
            return httpx.Response(self.status, text=self.text if self.status == 200 else "<html>denied</html>")
        return httpx.Response(404)
