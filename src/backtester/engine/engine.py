"""The backtest loop. One step at a time, with no look-ahead.

At the end of each step, in this order:

1. On a session's first step, carry the portfolio through any split since the
   previous session: convert held options and shares after a whole-number forward
   split, or stop with SplitError if anything is held across another kind; reject
   orders still waiting to fill; put the buy-and-hold shares on the new basis.
   Then pay dividends on shares held for ex-dates since
   the previous session (from the cache, or backtest.dividends_csv).
2. Fill orders waiting for this step (fill_price next_open or next_vwap).
3. Mark every option leg and share to market.
4. Check each position's exit rules. Close orders fill like any other order.
5. Run the strategy: on_session_open (first step), on_bar, on_session_close (last step).
6. Mark again. After the session's last step, settle legs expiring that day at
   the official close, then apply early assignment if it's on.
7. Record cash, equity, buying power and greeks.

A decision at a step sees only bars that had ended by the step's end. An order
fills at the decision step's bar close, or with next_open / next_vwap at the next
step's bar open or VWAP. Every leg needs a bar in the fill step, or the whole
order is rejected (unless execution.missing_bar is "model"). Rejections, exits,
settlements and model-priced fills are logged and kept in the result's events.
"""

from __future__ import annotations

import copy
import datetime as dt
import itertools
import logging
import math
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

from backtester.chain import Chain
from backtester.config import Config, ConfigError, validate_date_range
from backtester.data.cache import Cache
from backtester.data.market import MarketData
from backtester.dividends import Dividends
from backtester.engine.fills import FILL_FIELDS, ConfigSlippage, SlippageModel, option_fees, slipped, stock_fees
from backtester.engine.margin import MarginState, margin_state
from backtester.engine.orders import ExitRules, Fill, Leg, Order, OrderKind, OrderStatus
from backtester.engine.portfolio import GREEKS, HeldOption, Portfolio, Position
from backtester.engine.strategy import Strategy
from backtester.pricing import SECONDS_PER_YEAR
from backtester.sessions import NY, Session, Step, session_close, trading_days
from backtester.splits import Split, Splits
from backtester.symbols import occ_symbol, parse_occ
from backtester.vix import Vix

log = logging.getLogger(__name__)

DIVIDEND_HINT = "Run download over the backtest's dates to fetch them, or set backtest.dividends_csv."
SPLIT_HINT = "Run download over the backtest's dates to fetch them."


class SplitError(RuntimeError):
    """The backtest held options or shares across a stock split, which it can't adjust for."""


@dataclass
class _StepData:
    """Everything the engine may read at a step: bars that had ended by its end."""

    step: Step
    spot: float
    underlying_bar: pd.Series | None
    bars: pd.DataFrame
    rate: float
    div_yield: float

    @cached_property
    def current(self) -> pd.DataFrame:
        """Option bars of this step (contracts that traded in it), by symbol."""
        return self.bars[self.bars["end"] == self.step.end].set_index("symbol")

    def latest(self, symbols: list[str]) -> pd.DataFrame:
        """Each symbol's latest bar this session, by symbol."""
        rows = self.bars[self.bars["symbol"].isin(symbols)]
        return rows.drop_duplicates("symbol", keep="last").set_index("symbol")

    def latest_iv(self, symbol: str) -> float:
        rows = self.bars[(self.bars["symbol"] == symbol) & np.isfinite(self.bars["iv"])]
        return float(rows["iv"].iloc[-1]) if not rows.empty else math.nan


@dataclass
class _Quote:
    symbol: str
    quantity: int
    multiplier: float
    base: float
    slippage: float
    source: str
    volume: float | None = None
    iv: float = math.nan
    info: pd.Series | None = None


class Backtest:
    """Run `strategy` over the sessions from `start` to `end` on cached data."""

    def __init__(
        self,
        strategy: Strategy,
        config: Config,
        start: dt.date,
        end: dt.date,
        *,
        market: MarketData | None = None,
        slippage: SlippageModel | None = None,
        dividends: Dividends | None = None,
        splits: Splits | None = None,
        vix: Vix | None = None,
    ) -> None:
        self.strategy = strategy
        self.config = config
        self.underlying = strategy.underlying.upper()
        self.start, self.end = start, end
        self.market = market or MarketData(Cache(config.data.cache_dir), config)
        self.pricer = self.market.pricer
        self.execution = config.execution
        self.field = FILL_FIELDS[config.execution.fill_price]
        self.slippage = slippage or ConfigSlippage(config.execution.slippage)
        self.dividends = dividends if dividends is not None else self._load_dividends()
        self.splits = splits if splits is not None else Splits.from_cache(self.market.cache, self.underlying)
        #: VIX's daily closes, read from the cache the first time a strategy asks (ctx.vix).
        self.vix = vix
        self.portfolio = Portfolio(config.backtest.initial_cash)
        self.orders: list[Order] = []
        self.pending: list[Order] = []
        self.fills: list[Fill] = []
        self.events: list[dict[str, Any]] = []
        self._equity_rows: list[dict[str, Any]] = []
        self._mark_rows: list[dict[str, Any]] = []
        self._order_ids = itertools.count(1)
        self._next_position_id = 1
        self._data: _StepData | None = None
        self._last_spot = math.nan
        self._last_session: dt.date | None = None
        self._warned: set[str] = set()
        #: Terms of contracts a split renamed positions into (see _contract).
        self._split_contracts: dict[str, pd.Series] = {}
        # Buy-and-hold benchmark: the initial cash in shares at the first step's
        # price, marked like the strategy's shares, with dividends kept as cash.
        self._benchmark_shares = math.nan
        self._benchmark_cash = 0.0

    # Running

    def run(self) -> BacktestResult:
        start, end = validate_date_range(self.start, self.end)
        sessions = self.market.sessions(start, end)
        if not sessions:
            raise ConfigError(f"There are no NYSE sessions from {start} to {end}.")
        self.market.check_cached(self.underlying, sessions[0].day, sessions[-1].day)
        covered = self.dividends.covers(self.underlying, sessions[0].day) and self.dividends.covers(
            self.underlying, sessions[-1].day
        )
        if not self.splits.covers(self.underlying, sessions[0].day, sessions[-1].day):
            log.warning(
                "The %s split data (%s) doesn't cover %s to %s, so a split inside the backtest would go unnoticed "
                "and anything held across it would be marked and settled wrongly. %s",
                self.underlying, self.splits.describe_coverage(self.underlying), sessions[0].day, sessions[-1].day,
                SPLIT_HINT,
            )
        if self.config.settlement.early_assignment and not covered:
            log.warning(
                "settlement.early_assignment is on, but the %s dividend data (%s) doesn't cover the backtest, "
                "so it only applies inside it. %s",
                self.underlying, self.dividends.describe_coverage(self.underlying), DIVIDEND_HINT,
            )
        log.info(
            "Backtesting %s on %s from %s to %s (%d sessions).",
            self.strategy.name, self.underlying, sessions[0].day, sessions[-1].day, len(sessions),
        )
        for sess in sessions:
            self._start_session(sess)
            for step in self.market.steps(sess.day):
                self._run_step(step)
        for order in self.pending:
            self._reject(order, "the backtest ended before the order could fill")
        self.pending = []
        return self._result(sessions[0].day, sessions[-1].day)

    def vix_closes(self, day: dt.date, n: int = 1) -> pd.Series:
        """VIX's last `n` closes of sessions before `day`; see Vix.closes_before."""
        if self.vix is None:
            self.vix = Vix.from_cache(self.market.cache)
        return self.vix.closes_before(day, n)

    def _load_dividends(self) -> Dividends:
        if self.config.backtest.dividends_csv is not None:
            return Dividends.from_csv(self.config.backtest.dividends_csv)
        return Dividends.from_cache(self.market.cache, self.underlying)

    def _start_session(self, sess: Session) -> None:
        previous, self._last_session = self._last_session, sess.day
        if previous is None:
            return
        for split in self.splits.between(self.underlying, previous, sess.day):
            self._cross_split(split, previous, sess)
        # Shares held overnight get every dividend that went ex since the last
        # session, including on a day the market was closed.
        amount = self.dividends.between(self.underlying, previous, sess.day)
        if amount and math.isfinite(self._benchmark_shares):
            self._benchmark_cash += self._benchmark_shares * amount
        shares = self.portfolio.shares(self.underlying)
        if not shares:
            return
        if amount:
            paid = self.portfolio.credit_dividend(self.underlying, amount)
            when = self.market.steps(sess.day)[0].start
            self._event("dividend", when, detail=f"{amount:.4f} a share on {shares:+d} shares: {paid:+,.2f}")
        elif not self.dividends.covers(self.underlying, sess.day):
            self._warn_once(
                "dividends",
                "Holding %s shares on %s, outside the dividend data (%s), so dividends aren't counted there. %s",
                self.underlying, sess.day, self.dividends.describe_coverage(self.underlying), DIVIDEND_HINT,
            )

    def _cross_split(self, split: Split, previous: dt.date, sess: Session) -> None:
        """Carry the portfolio through `split` the way OCC adjusts listed options.

        After a whole-number forward split each contract becomes `ratio` contracts
        at strike / ratio under the renamed symbol, shares multiply by the ratio,
        and prices divide by it, so P&L carries through. Other splits leave
        adjusted contracts the cache doesn't have, so holding anything across one
        raises SplitError. Orders still waiting to fill are rejected either way.
        """
        positions = [p for p in self.portfolio.positions.values() if p.is_open]
        shares = self.portfolio.shares(self.underlying)
        if (positions or shares) and not split.converts:
            held = []
            if positions:
                tags = ", ".join(p.tag or f"position {p.id}" for p in positions)
                held.append(f"{len(positions)} option position{'' if len(positions) == 1 else 's'} ({tags})")
            if shares:
                held.append(f"{shares:+,d} shares")
            raise SplitError(
                f"{self.underlying} split {split.describe()} with ex-date {split.ex_date}, and the backtest held "
                f"{' and '.join(held)} at the {previous} close. Positions only carry through whole-number "
                f"forward splits (2-for-1, 10-for-1): after this one OCC adjusts open contracts to non-standard "
                f"deliverables, which the cache leaves out. Close everything by the {previous} close, or start "
                f"the backtest on or after {sess.day}."
            )
        reason = f"{self.underlying} split {split.describe()} (ex-date {split.ex_date}) before the order could fill"
        for order in self.pending:
            self._reject(order, reason)
        self.pending = []
        changes = [change for position in positions for change in self._convert_position(position, split)]
        if shares:
            holding = self.portfolio.stock[self.underlying]
            holding.shares = round(holding.shares * split.ratio)
            holding.average_cost /= split.ratio
            holding.mark /= split.ratio
            changes.append(f"{shares:+,d} shares -> {holding.shares:+,d}")
        if math.isfinite(self._benchmark_shares):
            self._benchmark_shares *= split.ratio
        if math.isfinite(self._last_spot):
            self._last_spot /= split.ratio
        when = self.market.steps(sess.day)[0].start
        detail = f"{split.describe()} split, ex-date {split.ex_date}: {'; '.join(changes) or 'nothing was held'}"
        self._event("split", when, detail=detail)
        log.info("%s %s: %s", _ny(when), self.underlying, detail)

    def _convert_position(self, position: Position, split: Split) -> list[str]:
        """Rename each leg to its post-split contract: quantity x ratio, strike and
        prices / ratio, same expiration. Dollar values and P&L don't change."""
        ratio, changes, legs = split.ratio, [], {}
        for leg in position.legs.values():
            strike = round(leg.strike / ratio, 3)
            symbol = occ_symbol(parse_occ(leg.symbol).root, leg.expiration, leg.type, strike)
            quantity = leg.quantity * round(ratio)
            if leg.quantity:
                changes.append(f"{leg.quantity:+d} {leg.symbol} -> {quantity:+d} {symbol}")
            legs[symbol] = replace(
                leg, symbol=symbol, strike=strike, quantity=quantity, entry_price=leg.entry_price / ratio,
                mark=leg.mark / ratio, last_close=leg.last_close / ratio,
                gamma=leg.gamma * ratio, theta=leg.theta / ratio, vega=leg.vega / ratio, rho=leg.rho / ratio,
            )
            # The renamed contract may be outside the cached strike band; orders on it still need its terms.
            self._split_contracts[symbol] = pd.Series(
                {"type": leg.type, "strike": strike, "expiration": leg.expiration, "multiplier": leg.multiplier}
            )
        position.legs = legs
        position.splits.append(f"{split.describe()} on {split.ex_date}")
        return changes

    def _contract(self, symbol: str) -> pd.Series:
        """A contract's terms from the cache, or from a split conversion when the
        renamed contract wasn't downloaded. KeyError if neither knows it."""
        try:
            return self.market.contract(self.underlying, symbol)
        except KeyError:
            if symbol in self._split_contracts:
                return self._split_contracts[symbol]
            raise

    def _run_step(self, step: Step) -> None:
        data = self._load(step)
        self._data = data
        if self.pending:
            waiting, self.pending = self.pending, []
            for order in waiting:
                self._execute(order, data)
        self._mark(data)
        self._check_exits(data)
        ctx = Context(self, data)
        if step.is_first:
            self.strategy.on_session_open(ctx)
        self.strategy.on_bar(ctx)
        if step.is_last:
            self.strategy.on_session_close(ctx)
        self._mark(data)
        if step.is_last:
            self._end_session(data)
        self._record(data)

    def _load(self, step: Step) -> _StepData:
        spot = self.market.underlying_price(self.underlying, step.end)
        if math.isfinite(spot):
            self._last_spot = spot
        else:
            spot = self._last_spot
            self._event("no_underlying", step.end, detail=f"no {self.underlying} bar yet; using the last price {spot}")
        return _StepData(
            step=step,
            spot=spot,
            underlying_bar=self.market.underlying_bar(self.underlying, step),
            bars=self.market.option_bars(self.underlying, step),
            rate=self.market.rates.rate(step.day),
            div_yield=self.config.pricing.dividend_yield(self.underlying),
        )

    # Orders

    def submit(
        self,
        legs: list[Leg] | tuple[Leg, ...],
        quantity: int = 1,
        kind: OrderKind = "open",
        *,
        position_id: int | None = None,
        tag: str = "",
        reason: str = "",
        exit_rules: ExitRules | None = None,
    ) -> Order:
        """Place an order at the current step. With fill_price "close" it fills (or
        is rejected) right away; otherwise it waits for the next step."""
        data = self._require_step()
        legs = tuple(legs)
        if kind == "open" and legs and all(leg.symbol.upper() == self.underlying for leg in legs):
            kind = "stock"
        order = Order(
            id=next(self._order_ids), legs=legs, quantity=quantity, kind=kind, submitted_at=data.step.end,
            position_id=position_id, tag=tag, reason=reason, exit_rules=exit_rules,
        )
        self.orders.append(order)
        problem = self._validate(order, data)
        if problem:
            self._reject(order, problem)
        elif self.execution.fill_price == "close":
            self._execute(order, data)
        elif data.step.is_last and not self.execution.overnight_fills:
            self._reject(
                order,
                f"fill_price {self.execution.fill_price} would fill in the next session "
                "(set execution.overnight_fills to allow it)",
            )
        else:
            self.pending.append(order)
        return order

    def close(self, position: Position | int, reason: str = "strategy") -> Order:
        position_id = position if isinstance(position, int) else position.id
        held = self.portfolio.positions.get(position_id)
        legs = tuple(Leg(leg.symbol, -leg.quantity) for leg in held.open_legs) if held else ()
        return self.submit(legs, 1, "close", position_id=position_id, reason=reason)

    def _validate(self, order: Order, data: _StepData) -> str:
        if not isinstance(order.quantity, int) or order.quantity <= 0:
            return f"quantity must be a positive integer, got {order.quantity!r}"
        if order.kind in ("close", "adjust"):
            if order.position_id not in self.portfolio.positions:
                return f"position {order.position_id} isn't open"
        if not order.legs:
            return "the order has no legs"
        symbols = [leg.symbol for leg in order.legs]
        if len(set(symbols)) != len(symbols):
            return "the order lists a symbol twice"
        for leg in order.legs:
            if leg.symbol.upper() == self.underlying:
                continue
            try:
                info = self._contract(leg.symbol)
            except KeyError as exc:
                return str(exc.args[0])
            if info["expiration"] < data.step.day:
                return f"{leg.symbol} expired on {info['expiration']}"
        return ""

    def _execute(self, order: Order, data: _StepData) -> None:
        """Fill every leg of `order` at this step, or reject it."""
        if order.kind == "close":
            held = self.portfolio.positions.get(order.position_id)
            if held is None:
                self._reject(order, f"position {order.position_id} was already closed")
                return
            # Settlement may have changed the legs since the order was placed.
            order.legs = tuple(Leg(leg.symbol, -leg.quantity) for leg in held.open_legs)
            order.quantity = 1

        quotes: list[_Quote] = []
        problems: list[str] = []
        for leg in order.scaled_legs:
            quote = self._quote(leg, data, order.position_id)
            if isinstance(quote, str):
                problems.append(quote)
            else:
                quotes.append(quote)
        if problems:
            self._reject(order, "; ".join(problems))
            return

        cap = self.execution.max_volume_fraction
        if cap is not None:
            allowed = order.quantity
            for leg, quote in zip(order.legs, quotes):
                if quote.volume is not None and leg.symbol.upper() != self.underlying:
                    allowed = min(allowed, int(cap * quote.volume // abs(leg.quantity)))
            if allowed < 1:
                self._reject(order, f"order size is above {cap:.0%} of a leg's bar volume")
                return
            if allowed < order.quantity:
                self._event(
                    "size_reduced", data.step.end, order_id=order.id,
                    detail=f"quantity {order.quantity} -> {allowed} ({cap:.0%} of bar volume)",
                )
                order.quantity = allowed
                quotes = [replace(q, quantity=leg.quantity * allowed) for leg, q in zip(order.legs, quotes)]

        position_id = order.position_id
        has_options = any(q.info is not None for q in quotes)
        if position_id is None and has_options:
            position_id = self._next_position_id
        fills = [self._fill(order, quote, position_id if quote.info is not None else None, data) for quote in quotes]

        if order.kind != "close":
            trial = copy.deepcopy(self.portfolio)
            self._apply(trial, order, fills, quotes, position_id, data)
            problem = self._margin_problem(trial, data)
            if problem:
                self._reject(order, problem)
                return

        position = self._apply(self.portfolio, order, fills, quotes, position_id, data)
        if position is not None and order.position_id is None:
            self._next_position_id += 1
            self._mark_position(position, data)
            position.entry_greeks = position.greeks
            position.entry_underlying = data.spot
        order.status = OrderStatus.FILLED
        order.filled_at = data.step.end
        order.position_id = position_id if has_options else order.position_id
        order.fills = fills
        self.fills.extend(fills)
        log.debug("Filled %s at %s.", order.describe(), _ny(data.step.end))
        if position is not None and not position.is_open:
            self.portfolio.close_position(position, data.step.end, order.reason or order.kind, data.spot)

    def _quote(self, leg: Leg, data: _StepData, position_id: int | None) -> _Quote | str:
        step = data.step
        if leg.symbol.upper() == self.underlying:
            bar = data.underlying_bar
            base = float(bar[self.field]) if bar is not None else math.nan
            if not math.isfinite(base):
                return f"{self.underlying} has no bar in the fill step {_window(step)}"
            slip = self.slippage.stock(base, leg.quantity)
            return _Quote(self.underlying, leg.quantity, 1.0, base, slip, self.field)

        info = self._contract(leg.symbol)
        if info["expiration"] < step.day:
            return f"{leg.symbol} expired on {info['expiration']}"
        multiplier = float(info["multiplier"])
        current = data.current
        if leg.symbol in current.index:
            row = current.loc[leg.symbol]
            if row["volume"] < self.execution.min_volume:
                return f"{leg.symbol} traded {int(row['volume'])} contracts in {_window(step)}, below min_volume"
            if row["trade_count"] < self.execution.min_trade_count:
                return f"{leg.symbol} had {int(row['trade_count'])} trades in {_window(step)}, below min_trade_count"
            base = float(row[self.field])
            if not math.isfinite(base):
                return f"{leg.symbol} has no {self.field} in {_window(step)}"
            slip = self.slippage.option(base, leg.quantity)
            return _Quote(leg.symbol, leg.quantity, multiplier, base, slip, self.field, float(row["volume"]),
                          float(row["iv"]), info)

        if self.execution.missing_bar != "model":
            return f"{leg.symbol} has no bar in the fill step {_window(step)}"
        held = self._held_leg(position_id, leg.symbol)
        iv = held.last_iv if held is not None and math.isfinite(held.last_iv) else data.latest_iv(leg.symbol)
        if not math.isfinite(iv):
            return f"{leg.symbol} has no bar in the fill step {_window(step)} and no IV to model-price it"
        bar = data.underlying_bar
        spot = float(bar[self.field]) if bar is not None else data.spot
        when = step.end if self.field == "close" else step.start
        tte = max((session_close(info["expiration"]) - when).total_seconds() / SECONDS_PER_YEAR, 0.0)
        base = float(self.pricer.price(spot, info["strike"], tte, data.rate, data.div_yield, iv, info["type"] == "call"))
        slip = self.slippage.option(base, leg.quantity) * self.execution.slippage.model_price_multiplier
        self._event(
            "model_fill", step.end, symbol=leg.symbol,
            detail=f"no bar in {_window(step)}; BSM at IV {iv:.1%} and {self.underlying} {spot:.2f}: {base:.2f}",
        )
        return _Quote(leg.symbol, leg.quantity, multiplier, base, slip, "model", None, iv, info)

    def _fill(self, order: Order, quote: _Quote, position_id: int | None, data: _StepData) -> Fill:
        price = slipped(quote.base, quote.quantity, quote.slippage)
        if quote.info is None:
            fees = stock_fees(self.execution, quote.quantity)
        else:
            fees = option_fees(self.execution, quote.quantity)
        return Fill(
            order_id=order.id, position_id=position_id, time=data.step.end, symbol=quote.symbol,
            quantity=quote.quantity, multiplier=quote.multiplier, price=price, base_price=quote.base,
            source=quote.source, slippage=abs(price - quote.base), fees=fees,
        )

    def _apply(
        self,
        portfolio: Portfolio,
        order: Order,
        fills: list[Fill],
        quotes: list[_Quote],
        position_id: int | None,
        data: _StepData,
    ) -> Position | None:
        position = None
        option_fills = [(f, q) for f, q in zip(fills, quotes) if q.info is not None]
        if option_fills:
            position = portfolio.positions.get(position_id)
            if position is None:
                position = Position(position_id, order.tag, data.step.end, order.exit_rules)
                position.entry_value = sum(f.price * f.quantity * f.multiplier for f, _ in option_fills)
                portfolio.positions[position_id] = position
            for fill, quote in option_fills:
                leg = position.legs.get(fill.symbol)
                if leg is None:
                    info = quote.info
                    leg = HeldOption(
                        symbol=fill.symbol, type=info["type"], strike=float(info["strike"]),
                        expiration=info["expiration"], multiplier=fill.multiplier,
                        mark=quote.base, mark_source="trade" if quote.source != "model" else "model",
                        last_close=quote.base if quote.source != "model" else math.nan, last_iv=quote.iv,
                    )
                portfolio.apply_option(position, leg, fill)
        for fill, quote in zip(fills, quotes):
            if quote.info is None:
                portfolio.apply_stock(fill)
                portfolio.stock[fill.symbol].mark = data.spot
        return position

    def _margin_problem(self, trial: Portfolio, data: _StepData) -> str:
        settings = self.config.margin
        before = margin_state(self.portfolio, self.underlying, data.spot, settings)
        after = margin_state(trial, self.underlying, data.spot, settings)
        if _uncovered(after) > _uncovered(before):
            ids = ", ".join(str(i) for i in after.undefined)
            return (
                f"undefined risk: short calls in position {ids} aren't covered by long calls in the "
                f"position or by {self.underlying} shares (set margin.naked_options to allow it)"
            )
        if after.buying_power < -1e-6 and after.buying_power < before.buying_power - 1e-9:
            needed = before.buying_power - after.buying_power
            return f"needs {needed:,.2f} of buying power; {before.buying_power:,.2f} available"
        return ""

    def _reject(self, order: Order, reason: str) -> None:
        order.status = OrderStatus.REJECTED
        order.message = reason
        when = self._data.step.end if self._data else order.submitted_at
        self._event("rejected", when, order_id=order.id, position_id=order.position_id, detail=reason)
        log.info("%s rejected %s: %s", _ny(when), order.describe(), reason)

    def _held_leg(self, position_id: int | None, symbol: str) -> HeldOption | None:
        position = self.portfolio.positions.get(position_id) if position_id is not None else None
        return position.legs.get(symbol) if position is not None else None

    # Marks and exits

    def _mark(self, data: _StepData) -> None:
        positions = list(self.portfolio.positions.values())
        symbols = [leg.symbol for p in positions for leg in p.open_legs]
        latest = data.latest(symbols) if symbols else None
        for position in positions:
            for leg in position.open_legs:
                row = latest.loc[leg.symbol] if latest is not None and leg.symbol in latest.index else None
                self._mark_leg(leg, row, data)
        for holding in self.portfolio.stock.values():
            holding.mark = data.spot

    def _mark_position(self, position: Position, data: _StepData) -> None:
        symbols = [leg.symbol for leg in position.open_legs]
        latest = data.latest(symbols)
        for leg in position.open_legs:
            self._mark_leg(leg, latest.loc[leg.symbol] if leg.symbol in latest.index else None, data)

    def _mark_leg(self, leg: HeldOption, row: pd.Series | None, data: _StepData) -> None:
        step, spot = data.step, data.spot
        traded, bar_iv = False, math.nan
        if row is not None:
            bar_iv = float(row["iv"])
            if math.isfinite(bar_iv):
                leg.last_iv = bar_iv
            leg.last_close = float(row["close"])
            traded = row["end"] == step.end
        tte = max((session_close(leg.expiration) - step.end).total_seconds() / SECONDS_PER_YEAR, 0.0)
        is_call = leg.is_call
        if traded:
            leg.mark, leg.mark_source = float(row["close"]), "trade"
        elif tte <= 0:
            leg.mark, leg.mark_source = leg.intrinsic(spot), "intrinsic"
        elif math.isfinite(leg.last_iv):
            leg.mark = float(self.pricer.price(spot, leg.strike, tte, data.rate, data.div_yield, leg.last_iv, is_call))
            leg.mark_source = "model"
        else:
            last = leg.last_close if math.isfinite(leg.last_close) else 0.0
            leg.mark, leg.mark_source = max(last, leg.intrinsic(spot)), "last_trade"
        iv = bar_iv if traded and math.isfinite(bar_iv) else leg.last_iv
        greeks = self.pricer.greeks(spot, leg.strike, tte, data.rate, data.div_yield, iv, is_call)
        if math.isfinite(float(greeks.delta)):
            for name in GREEKS:
                setattr(leg, name, float(getattr(greeks, name)))
        else:
            # At expiry or with no IV: delta of the payoff, other greeks zero.
            itm = leg.intrinsic(spot) > 0
            leg.delta = (1.0 if is_call else -1.0) if itm else 0.0
            leg.gamma = leg.theta = leg.vega = leg.rho = 0.0

    def _check_exits(self, data: _StepData) -> None:
        closing = {order.position_id for order in self.pending if order.kind == "close"}
        for position in list(self.portfolio.positions.values()):
            if position.exit_rules is None or position.id in closing:
                continue
            reason = exit_reason(position, data.step)
            if not reason:
                continue
            modeled = position.model_marked
            detail = f"{reason}: P&L {position.pnl:+,.2f} on entry {position.entry_value:+,.2f}"
            if modeled:
                detail += f"; marks of {', '.join(modeled)} are model prices"
            self._event("exit", data.step.end, position_id=position.id, detail=detail)
            log.info("%s position %d exit: %s", _ny(data.step.end), position.id, detail)
            self.close(position, reason)

    # End of session

    def _end_session(self, data: _StepData) -> None:
        day = data.step.day
        official = self.market.official_close(self.underlying, day)
        if not math.isfinite(official):
            official = data.spot
            self._event("no_official_close", data.step.end, detail=f"no daily bar; settling at the last price {official:.2f}")
            log.warning("%s has no daily bar on %s; settling at the last regular-hours price %.2f.",
                        self.underlying, day, official)
        self._settle_expiring(day, official, data)
        if self.config.settlement.early_assignment:
            self._early_assignment(day, official, data)
        self._mark(data)

    def _settle_expiring(self, day: dt.date, official: float, data: _StepData) -> None:
        cash_settled = self.underlying in {u.upper() for u in self.config.settlement.cash_settled}
        for position in list(self.portfolio.positions.values()):
            expiring = [leg for leg in position.open_legs if leg.expiration <= day]
            if not expiring:
                continue
            kinds = set()
            for leg in expiring:
                kinds.add(self._settle_leg(position, leg, official, data, cash_settled, early=False))
            if not position.is_open:
                reason = next((k for k in ("assignment", "exercise", "cash_settlement") if k in kinds), "expiration")
                self.portfolio.close_position(position, data.step.end, reason, official)

    def _early_assignment(self, day: dt.date, official: float, data: _StepData) -> None:
        upcoming = trading_days(day + dt.timedelta(days=1), day + dt.timedelta(days=10))
        if not upcoming:
            return
        if not self.dividends.covers(self.underlying, upcoming[0]):
            return
        dividend = self.dividends.between(self.underlying, day, upcoming[0])
        if dividend <= 0:
            return
        for position in list(self.portfolio.positions.values()):
            for leg in position.open_legs:
                if leg.quantity >= 0 or not leg.is_call or leg.intrinsic(official) <= 0:
                    continue
                time_value = leg.mark - leg.intrinsic(data.spot)
                if time_value < dividend:
                    self._settle_leg(position, leg, official, data, cash_settled=False, early=True)
            if not position.is_open:
                self.portfolio.close_position(position, data.step.end, "assignment", official)

    def _settle_leg(
        self, position: Position, leg: HeldOption, official: float, data: _StepData, cash_settled: bool, early: bool
    ) -> str:
        """Close `leg` at its intrinsic value against `official`, delivering shares
        if it's in the money and settles physically. Returns what happened."""
        when = data.step.end
        value = leg.intrinsic(official)
        quantity = leg.quantity
        fill = Fill(None, position.id, when, leg.symbol, -quantity, leg.multiplier, value, value, "settlement", 0.0, 0.0)
        self.portfolio.apply_option(position, leg, fill)
        self.fills.append(fill)
        if value <= 0:
            kind = "expired"
        elif cash_settled:
            kind = "cash_settlement"
        else:
            kind = "assignment" if quantity < 0 else "exercise"
            shares = int(round(quantity * leg.multiplier)) * (1 if leg.is_call else -1)
            stock = Fill(None, position.id, when, self.underlying, shares, 1.0, official, official, kind, 0.0, 0.0)
            self.portfolio.apply_stock(stock)
            self.portfolio.stock[self.underlying].mark = data.spot
            self.fills.append(stock)
        label = "early_assignment" if early else kind
        detail = f"{quantity:+d} at intrinsic {value:.2f} ({self.underlying} official close {official:.2f})"
        if kind in ("assignment", "exercise"):
            detail += f"; {shares:+d} shares at {official:.2f}"
        self._event(label, when, position_id=position.id, symbol=leg.symbol, detail=detail)
        log.info("%s %s %s: %s", _ny(when), label, leg.symbol, detail)
        return kind

    # Records

    def _record(self, data: _StepData) -> None:
        p = self.portfolio
        margin = self.margin(data)
        greeks = p.greeks
        model_marks = 0
        for position in p.positions.values():
            for leg in position.open_legs:
                model_marks += leg.mark_source != "trade"
                self._mark_rows.append({
                    "time": data.step.end, "position_id": position.id, "symbol": leg.symbol,
                    "quantity": leg.quantity, "mark": leg.mark, "source": leg.mark_source,
                    "iv": leg.last_iv, "underlying": data.spot, "delta": leg.delta,
                })
        if math.isnan(self._benchmark_shares) and math.isfinite(data.spot) and data.spot > 0:
            self._benchmark_shares = p.initial_cash / data.spot
        benchmark = self._benchmark_shares * data.spot + self._benchmark_cash
        self._equity_rows.append({
            "time": data.step.end, "session": data.step.day, "step": data.step.index,
            "underlying": data.spot, "cash": p.cash, "options_value": p.options_value,
            "stock_value": p.stock_value, "equity": p.equity, "reserved": margin.reserved,
            "buying_power": margin.buying_power, "realized": p.realized, "unrealized": p.unrealized,
            "fees": p.fees, "dividends": p.dividends, "positions": len(p.positions),
            "shares": p.shares(self.underlying), "model_marks": model_marks, **greeks,
            "benchmark": benchmark if math.isfinite(benchmark) else p.initial_cash,
        })

    def margin(self, data: _StepData | None = None) -> MarginState:
        data = data or self._require_step()
        return margin_state(self.portfolio, self.underlying, data.spot, self.config.margin)

    def _event(self, kind: str, when: pd.Timestamp, **fields: Any) -> None:
        self.events.append({"time": when, "kind": kind, **fields})

    def _warn_once(self, key: str, message: str, *args: Any) -> None:
        if key not in self._warned:
            self._warned.add(key)
            log.warning(message, *args)

    def _require_step(self) -> _StepData:
        if self._data is None:
            raise RuntimeError("Orders can only be placed while the backtest is running.")
        return self._data

    def _result(self, first: dt.date, last: dt.date) -> BacktestResult:
        return BacktestResult(
            strategy=self.strategy.name,
            underlying=self.underlying,
            start=first,
            end=last,
            config=self.config,
            equity=pd.DataFrame(self._equity_rows),
            trades=trades_frame(self.portfolio.closed, self.fills),
            open_positions=trades_frame(list(self.portfolio.positions.values()), self.fills),
            orders=orders_frame(self.orders),
            fills=pd.DataFrame([asdict(f) for f in self.fills], columns=list(Fill.__dataclass_fields__)),
            events=pd.DataFrame(self.events, columns=["time", "kind", "order_id", "position_id", "symbol", "detail"]),
            marks=pd.DataFrame(self._mark_rows),
            portfolio=self.portfolio,
        )


def _uncovered(state: MarginState) -> int:
    """Short-call shares with no cover in positions that aren't allowed to be naked."""
    return sum(state.positions[i].uncovered_shares for i in state.undefined)


def exit_reason(position: Position, step: Step) -> str:
    """Which exit rule, if any, triggers for `position` at `step`'s marks."""
    rules = position.exit_rules
    nearest = position.nearest_expiration
    if rules is None or nearest is None:
        return ""
    dte = (nearest - step.day).days
    base = abs(position.entry_value)
    pnl = position.pnl
    if rules.stop_loss is not None and base > 0 and pnl <= -rules.stop_loss * base:
        return "stop_loss"
    if rules.profit_target is not None and base > 0 and pnl >= rules.profit_target * base:
        return "profit_target"
    if rules.close_at_dte is not None and dte <= rules.close_at_dte:
        return "dte"
    if rules.close_at_time is not None and (rules.close_at_time_every_day or dte <= 0):
        if step.end.tz_convert(NY).time() >= rules.close_at_time:
            return "time"
    if rules.close_at_expiry and dte <= 0 and step.is_last:
        return "expiry"
    return ""


class Context:
    """What a strategy sees at the end of a step, and how it trades.

    Only bars that had ended by the step's end are visible. Orders placed here
    fill at this step's bar close (fill_price "close") or wait for the next step.
    """

    def __init__(self, engine: Backtest, data: _StepData) -> None:
        self._engine = engine
        self._data = data

    # Time

    @property
    def time(self) -> pd.Timestamp:
        """The step's end, in UTC."""
        return self._data.step.end

    @property
    def time_ny(self) -> pd.Timestamp:
        return self._data.step.end.tz_convert(NY)

    @property
    def clock(self) -> dt.time:
        """The step's end as a New York time of day: 10:30 for the first hourly step."""
        return self.time_ny.time()

    @property
    def session(self) -> dt.date:
        return self._data.step.day

    @property
    def step(self) -> Step:
        return self._data.step

    @property
    def step_index(self) -> int:
        return self._data.step.index

    @property
    def is_first_bar(self) -> bool:
        return self._data.step.is_first

    @property
    def is_last_bar(self) -> bool:
        return self._data.step.is_last

    # Market

    @property
    def underlying(self) -> str:
        return self._engine.underlying

    @property
    def underlying_price(self) -> float:
        return self._data.spot

    @cached_property
    def chain(self) -> Chain:
        """The option chain as of this step, with helpers for picking contracts;
        see MarketData.get_chain and backtester.chain.Chain."""
        return self._engine.market.get_chain(self.underlying, self.time)

    @property
    def vix(self) -> float:
        """VIX's close on the NYSE session before this one, from Cboe's daily file
        (download-vix). This session's close is set at 16:15, after every step,
        so it's never visible."""
        return float(self._engine.vix_closes(self.session, 1).iloc[-1])

    def vix_history(self, n: int) -> pd.Series:
        """VIX's last `n` daily closes before this session, oldest first, indexed by date."""
        return self._engine.vix_closes(self.session, n)

    # Portfolio

    @property
    def positions(self) -> list[Position]:
        return list(self._engine.portfolio.positions.values())

    def position(self, position_id: int) -> Position | None:
        return self._engine.portfolio.positions.get(position_id)

    @property
    def shares(self) -> int:
        return self._engine.portfolio.shares(self.underlying)

    @property
    def cash(self) -> float:
        return self._engine.portfolio.cash

    @property
    def equity(self) -> float:
        return self._engine.portfolio.equity

    @property
    def buying_power(self) -> float:
        return self._engine.margin(self._data).buying_power

    @property
    def greeks(self) -> dict[str, float]:
        """Portfolio greeks: delta and gamma in shares, theta in $ per day, vega and rho in $ per point."""
        return self._engine.portfolio.greeks

    @property
    def pending_orders(self) -> list[Order]:
        return list(self._engine.pending)

    # Orders

    def open(
        self, legs: list[Leg], quantity: int = 1, *, exit: ExitRules | None = None, tag: str = ""
    ) -> Order:
        """Open a new position from `legs` (ratios) times `quantity`. Legs in the
        underlying's ticker trade shares alongside, e.g. a buy-write."""
        return self._engine.submit(legs, quantity, "open", tag=tag, exit_rules=exit)

    def close(self, position: Position | int, reason: str = "strategy") -> Order:
        """Close every open leg of a position."""
        return self._engine.close(position, reason)

    def adjust(self, position: Position | int, legs: list[Leg], quantity: int = 1, *, tag: str = "") -> Order:
        """Add or remove legs of an existing position, e.g. to roll one leg."""
        position_id = position if isinstance(position, int) else position.id
        return self._engine.submit(legs, quantity, "adjust", position_id=position_id, tag=tag)

    def trade_stock(self, shares: int, *, tag: str = "") -> Order:
        """Buy (positive) or sell (negative) shares of the underlying."""
        return self._engine.submit([Leg(self.underlying, shares)], 1, "stock", tag=tag)


@dataclass
class BacktestResult:
    strategy: str
    underlying: str
    start: dt.date
    end: dt.date
    config: Config
    #: One row per step: cash, equity, buying power, P&L, fees, portfolio greeks and
    #: `benchmark`, buy-and-hold of the underlying with the initial cash.
    equity: pd.DataFrame
    #: One row per closed position.
    trades: pd.DataFrame
    #: Positions still open at the end, marked at the last step.
    open_positions: pd.DataFrame
    orders: pd.DataFrame
    fills: pd.DataFrame
    #: Rejections, exits, settlements, model-priced fills, dividends.
    events: pd.DataFrame
    #: Each open leg's mark at each step, with its source (trade, model, intrinsic, last_trade).
    marks: pd.DataFrame
    portfolio: Portfolio

    @property
    def final_equity(self) -> float:
        return float(self.equity["equity"].iloc[-1]) if not self.equity.empty else self.portfolio.initial_cash

    @property
    def pnl(self) -> float:
        return self.final_equity - self.portfolio.initial_cash


TRADE_COLUMNS = [
    "position_id", "tag", "opened_at", "closed_at", "legs", "exit_legs", "entry_value", "exit_value", "pnl",
    "fees", "slippage", "net_pnl", "exit_reason", "entry_underlying", "exit_underlying", "splits",
    *(f"entry_{g}" for g in GREEKS),
]


def trades_frame(positions: list[Position], fills: list[Fill]) -> pd.DataFrame:
    """One row per position.

    `legs` are the option fills of its opening order and `exit_legs` every later
    fill: closes, adjustments, settlement and the shares it delivered (after a
    split, in renamed contracts; `splits` lists the splits it went through). Values are
    net premium, sum of price x quantity x multiplier (negative for a credit);
    `exit_value` counts the later option fills. `slippage` is the dollars paid
    to slippage over all of the position's option fills.
    """
    opening: dict[int, int] = {}
    for fill in fills:
        if fill.position_id is not None and fill.order_id is not None:
            opening.setdefault(fill.position_id, fill.order_id)
    entry: dict[int, list[str]] = {}
    later: dict[int, list[str]] = {}
    exit_value: dict[int, float] = {}
    slippage: dict[int, float] = {}
    for fill in fills:
        pid = fill.position_id
        if pid is None:
            continue
        text = f"{fill.quantity:+d} {fill.symbol} @ {fill.price:.2f}"
        is_option = fill.multiplier != 1.0
        if fill.order_id is not None and fill.order_id == opening.get(pid):
            if is_option:
                entry.setdefault(pid, []).append(text)
        else:
            if fill.order_id is None:
                text += f" ({fill.source})"
            later.setdefault(pid, []).append(text)
            if is_option:
                exit_value[pid] = exit_value.get(pid, 0.0) + fill.price * fill.quantity * fill.multiplier
        if is_option:
            slippage[pid] = slippage.get(pid, 0.0) + fill.slippage * abs(fill.quantity) * fill.multiplier
    rows = []
    for p in positions:
        rows.append({
            "position_id": p.id, "tag": p.tag, "opened_at": p.opened_at, "closed_at": p.closed_at,
            "legs": "; ".join(entry.get(p.id, [])), "exit_legs": "; ".join(later.get(p.id, [])),
            "entry_value": p.entry_value, "exit_value": exit_value.get(p.id, 0.0), "pnl": p.pnl,
            "fees": p.fees, "slippage": slippage.get(p.id, 0.0), "net_pnl": p.net_pnl,
            "exit_reason": p.exit_reason, "entry_underlying": p.entry_underlying,
            "exit_underlying": p.exit_underlying, "splits": "; ".join(p.splits),
            **{f"entry_{g}": p.entry_greeks.get(g, math.nan) for g in GREEKS},
        })
    return pd.DataFrame(rows, columns=TRADE_COLUMNS)


def orders_frame(orders: list[Order]) -> pd.DataFrame:
    rows = [
        {
            "order_id": o.id, "submitted_at": o.submitted_at, "kind": o.kind, "tag": o.tag, "reason": o.reason,
            "legs": ", ".join(f"{leg.quantity:+d} {leg.symbol}" for leg in o.legs), "quantity": o.quantity,
            "position_id": o.position_id, "status": o.status.value, "filled_at": o.filled_at, "message": o.message,
        }
        for o in orders
    ]
    return pd.DataFrame(rows, columns=[
        "order_id", "submitted_at", "kind", "tag", "reason", "legs", "quantity", "position_id", "status",
        "filled_at", "message",
    ])


def _window(step: Step) -> str:
    return f"{step.start.tz_convert(NY):%Y-%m-%d %H:%M}-{step.end.tz_convert(NY):%H:%M} ET"


def _ny(ts: pd.Timestamp) -> str:
    return f"{ts.tz_convert(NY):%Y-%m-%d %H:%M}"
