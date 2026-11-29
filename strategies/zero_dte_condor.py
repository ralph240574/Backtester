"""SPY 0DTE iron condor.

At 10:30 New York time, sell the 10-delta put and the 10-delta call expiring
today and buy wings $5 further out. Close when the loss reaches twice the
credit, or at 15:30. With max_vix set, skip days when VIX closed above it the
session before (needs download-vix).

If a close can't fill (a leg didn't trade) and the condor is assigned at the
close, the shares are sold at the next step.

    python -m backtester run strategies/zero_dte_condor.py --start 2024-03-01 --end 2025-12-31
"""

from __future__ import annotations

import datetime as dt
import logging

from backtester.engine import Context, ExitRules, Strategy, buy, sell

log = logging.getLogger(__name__)


class ZeroDteIronCondor(Strategy):
    underlying = "SPY"
    short_delta = 0.10
    wing_width = 5.0
    entry_time = dt.time(10, 30)
    #: Close when the loss reaches this multiple of the credit.
    stop_loss = 2.0
    close_at = dt.time(15, 30)
    quantity = 1
    #: Skip the day when VIX closed above this the session before; 0 means no filter.
    max_vix = 0.0

    def on_bar(self, ctx: Context) -> None:
        if ctx.shares and not ctx.pending_orders:
            ctx.trade_stock(-ctx.shares, tag="assigned shares")
        if ctx.clock != self.entry_time or ctx.positions:
            return
        if self.max_vix and ctx.vix > self.max_vix:
            log.info("%s: VIX closed at %.2f the session before, above %g; skipping.", ctx.session, ctx.vix, self.max_vix)
            return
        today = ctx.chain.traded_this_step().nearest_dte(0, within=0)
        short_put = today.puts().nearest_delta(self.short_delta)
        short_call = today.calls().nearest_delta(self.short_delta)
        if short_put is None or short_call is None:
            log.info("%s: no %g-delta contracts expiring today traded; skipping.", ctx.session, self.short_delta)
            return
        long_put = today.at_strike(short_put.strike - self.wing_width, "put")
        long_call = today.at_strike(short_call.strike + self.wing_width, "call")
        if long_put is None or long_call is None:
            log.info("%s: a $%g wing (%g put or %g call) didn't trade; skipping.", ctx.session, self.wing_width,
                     short_put.strike - self.wing_width, short_call.strike + self.wing_width)
            return
        ctx.open(
            [sell(short_put.symbol), buy(long_put.symbol), sell(short_call.symbol), buy(long_call.symbol)],
            self.quantity,
            exit=ExitRules(stop_loss=self.stop_loss, close_at_time=self.close_at),
            tag=f"{long_put.strike:g}/{short_put.strike:g}P {short_call.strike:g}/{long_call.strike:g}C",
        )
