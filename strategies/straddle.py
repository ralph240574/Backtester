"""SPY long straddle, a long-volatility sanity check.

At 10:30 New York time, buy the at-the-money call and put in the expiration
nearest 30 days out, and sell them at 7 days to expiration. One straddle at a
time.

    python -m backtester run strategies/straddle.py --start 2024-03-01 --end 2025-12-31
"""

from __future__ import annotations

import datetime as dt
import logging

from backtester.engine import Context, ExitRules, Strategy, buy

log = logging.getLogger(__name__)


class LongStraddle(Strategy):
    underlying = "SPY"
    dte = 30
    #: Skip the day if no expiration is within this many days of `dte`.
    dte_within = 10
    close_at_dte = 7
    entry_time = dt.time(10, 30)
    max_positions = 1
    quantity = 1

    def on_bar(self, ctx: Context) -> None:
        if ctx.clock != self.entry_time or len(ctx.positions) >= self.max_positions:
            return
        chain = (
            ctx.chain.traded_this_step()
            .dte_between(self.close_at_dte + 1, 10_000)
            .nearest_dte(self.dte, within=self.dte_within)
        )
        strike = chain.atm_strike()
        if strike is None:
            log.info("%s: no strike near %d DTE had both a call and a put trade; skipping.", ctx.session, self.dte)
            return
        call, put = chain.at_strike(strike, "call"), chain.at_strike(strike, "put")
        ctx.open(
            [buy(call.symbol), buy(put.symbol)],
            self.quantity,
            exit=ExitRules(close_at_dte=self.close_at_dte),
            tag=f"{call.expiration} {strike:g} straddle",
        )
