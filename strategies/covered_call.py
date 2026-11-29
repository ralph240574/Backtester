"""SPY covered call.

Hold 100 shares and keep a 30-delta call sold against them, in the expiration
nearest 30 days out. It sells one call per 100 shares held, so after a split
multiplies the shares (1,000 after NVDA's 10-for-1) the calls multiply too. At 21 days to expiration an exit rule buys the call back,
and the strategy sells a new one in the same step: that's the roll. If the
shares are called away, it buys them back and sells a new call.

Short calls are only assigned early before an ex-dividend date when
settlement.early_assignment is on in the config.

    python -m backtester run strategies/covered_call.py --start 2024-03-01 --end 2025-12-31
"""

from __future__ import annotations

import datetime as dt
import logging

from backtester.engine import Context, ExitRules, Strategy, sell

log = logging.getLogger(__name__)


class CoveredCall(Strategy):
    underlying = "SPY"
    call_delta = 0.30
    dte = 30
    #: Wait if no expiration is within this many days of `dte`.
    dte_within = 10
    close_at_dte = 21
    #: Trade at the first step ending at or after this time of day.
    entry_time = dt.time(10, 30)
    #: 100 shares and one call per lot.
    lots = 1

    def on_bar(self, ctx: Context) -> None:
        if ctx.clock < self.entry_time:
            return
        shares = 100 * self.lots
        if ctx.shares < shares:
            ctx.trade_stock(shares - ctx.shares, tag="shares")
        if ctx.positions:
            return
        calls = (
            ctx.chain.calls()
            .traded_this_step()
            .dte_between(self.close_at_dte + 1, 10_000)
            .nearest_dte(self.dte, within=self.dte_within)
        )
        call = calls.nearest_delta(self.call_delta)
        # One call per 100 shares: `lots` of them, or more after a split multiplied the shares.
        contracts = max(ctx.shares, shares) // 100
        if call is None:
            log.info("%s: no %g-delta call near %d DTE traded; trying again next step.",
                     ctx.time_ny, self.call_delta, self.dte)
            return
        ctx.open(
            [sell(call.symbol)],
            contracts,
            exit=ExitRules(close_at_dte=self.close_at_dte),
            tag=f"{call.expiration} {call.strike:g}C",
        )
