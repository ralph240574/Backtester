"""SPY put credit spread.

At 10:30 New York time, sell the 30-delta put and buy the 20-delta put in the
expiration nearest 45 days out. Close at half the credit, or at 21 days to
expiration. One spread at a time.

    python -m backtester run strategies/put_spread.py --start 2024-03-01 --end 2025-12-31
"""

from __future__ import annotations

import datetime as dt
import logging

from backtester.engine import Context, ExitRules, Strategy, buy, sell

log = logging.getLogger(__name__)


class PutSpread(Strategy):
    underlying = "SPY"
    short_delta = 0.30
    long_delta = 0.20
    dte = 45
    #: Skip the day if no expiration is within this many days of `dte`.
    dte_within = 10
    entry_time = dt.time(10, 30)
    #: Close when the profit reaches this fraction of the credit.
    profit_target = 0.5
    close_at_dte = 21
    max_positions = 1
    quantity = 1

    def on_bar(self, ctx: Context) -> None:
        if ctx.clock != self.entry_time or len(ctx.positions) >= self.max_positions:
            return
        # Only contracts that traded in this step can fill at its close, and an
        # expiration at or inside close_at_dte would be closed straight away.
        puts = (
            ctx.chain.puts()
            .traded_this_step()
            .dte_between(self.close_at_dte + 1, 10_000)
            .nearest_dte(self.dte, within=self.dte_within)
        )
        short = puts.nearest_delta(self.short_delta)
        long = puts.nearest_delta(self.long_delta)
        if short is None or long is None or long.strike >= short.strike:
            log.info("%s: no %g/%g-delta put spread near %d DTE traded; skipping.",
                     ctx.session, self.short_delta, self.long_delta, self.dte)
            return
        ctx.open(
            [sell(short.symbol), buy(long.symbol)],
            self.quantity,
            exit=ExitRules(profit_target=self.profit_target, close_at_dte=self.close_at_dte),
            tag=f"{short.expiration} {short.strike:g}/{long.strike:g}P",
        )
