"""Engine tests on the synthetic two-session cache in market_fixture.py.

Friday 2024-03-08 and Monday 2024-03-11. The underlying's k-th regular-hours
30-minute bar closes at 500 + k each day, so an hourly step's close is the
close of its second bar (10:30 step: 501). Option bars are BSM prices at 20%
vol, with volume 10 and 2 trades per 30-minute bar. The official close is the
last regular close plus 0.50 (512.50).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from market_fixture import (
    FIVE,
    OFFICIAL_CLOSE_OFFSET,
    build_market_cache,
    official_close,
    option_price,
    stock_close,
)

from backtester.config import Config
from backtester.data.cache import ExDateCoverage
from backtester.data.frames import dividends_to_frame
from backtester.data.market import MarketData
from backtester.dividends import Dividends
from backtester.engine import Backtest, BacktestResult, Context, ExitRules, SplitError, Strategy, buy, sell
from backtester.pricing import SECONDS_PER_YEAR, BlackScholesMerton
from backtester.sessions import NY, UTC, session_close
from backtester.splits import Split, Splits

FRI, MON = dt.date(2024, 3, 8), dt.date(2024, 3, 11)
C500_FRI = "SPY240308C00500000"
C505 = "SPY240311C00505000"
P500 = "SPY240311P00500000"
P520 = "SPY240311P00520000"
C510_APR = "SPY240419C00510000"
P490_APR = "SPY240419P00490000"  # trades only in Monday's 9:30 bar

SLIP, FEE, STOCK_SLIP = 0.05, 0.10, 0.01
BSM = BlackScholesMerton()


def ny(day: dt.date, hhmm: str) -> pd.Timestamp:
    return pd.Timestamp(f"{day} {hhmm}", tz=NY)


def utc(day: dt.date, hhmm: str) -> pd.Timestamp:
    return ny(day, hhmm).tz_convert(UTC)


def make_config(tmp_path, **sections: dict[str, Any]) -> Config:
    raw: dict[str, Any] = {
        "data": {"cache_dir": str(tmp_path / "cache")},
        "execution": {"slippage": {"model": "fixed", "fixed": SLIP}, "option_fees": FEE},
    }
    for name, values in sections.items():
        merged = dict(raw.get(name, {}))
        for key, value in values.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
        raw[name] = merged
    return Config.model_validate(raw)


def px(config: Config, symbol: str, day: dt.date, bar_start: str) -> float:
    """Close of the fixture's 30-minute option bar starting at `bar_start` (New York)."""
    return option_price(symbol, day, utc(day, bar_start), config)


def step_close(config: Config, symbol: str, day: dt.date, step_end: str) -> float:
    """Close of an hourly step ending at `step_end`: its last 30-minute bar's close."""
    end = ny(day, step_end)
    return px(config, symbol, day, f"{end - pd.Timedelta(minutes=30):%H:%M}")


class Script(Strategy):
    """Runs actions at given New York step ends ("YYYY-MM-DD HH:MM")."""

    def __init__(self, actions: dict[str, Callable[[Context], Any]]) -> None:
        self.actions = actions
        self.results: dict[str, Any] = {}

    def on_bar(self, ctx: Context) -> None:
        key = f"{ctx.time_ny:%Y-%m-%d %H:%M}"
        if key in self.actions:
            self.results[key] = self.actions[key](ctx)


def run(
    config: Config,
    strategy: Strategy,
    *,
    mutate=None,
    mutate_daily=None,
    dividends: Dividends | None = None,
    splits: Splits | None = None,
) -> BacktestResult:
    cache = build_market_cache(config.data.cache_dir, config, mutate=mutate, mutate_daily=mutate_daily)
    market = MarketData(cache, config)
    return Backtest(strategy, config, FRI, MON, market=market, dividends=dividends, splits=splits).run()


def at(day: dt.date, hhmm: str) -> str:
    return f"{day} {hhmm}"


# Fills


def test_close_fill_uses_the_step_close_with_slippage_and_fees(tmp_path):
    config = make_config(tmp_path)
    script = Script({at(FRI, "10:30"): lambda ctx: ctx.open([buy(C505), sell(P500)], 2, tag="rr")})
    result = run(config, script)
    order = script.results[at(FRI, "10:30")]
    assert order.filled and order.filled_at == utc(FRI, "10:30")
    call, put = px(config, C505, FRI, "10:00"), px(config, P500, FRI, "10:00")
    fills = {f.symbol: f for f in order.fills}
    assert fills[C505].base_price == pytest.approx(call) and fills[C505].price == pytest.approx(call + SLIP)
    assert fills[P500].price == pytest.approx(put - SLIP) and fills[P500].quantity == -2
    first = result.equity.iloc[0]
    expected_cash = 100_000 - (call + SLIP) * 200 + (put - SLIP) * 200 - 4 * FEE
    assert first["cash"] == pytest.approx(expected_cash)
    # Marked at the same closes, so equity is down by slippage and fees.
    assert first["equity"] == pytest.approx(100_000 - 4 * SLIP * 100 - 4 * FEE)
    assert result.equity["positions"].iloc[0] == 1


def test_an_order_with_a_leg_missing_its_bar_is_rejected_whole(tmp_path):
    config = make_config(tmp_path)
    script = Script({at(MON, "11:30"): lambda ctx: ctx.open([sell(P490_APR), buy(C510_APR)])})
    result = run(config, script)
    order = script.results[at(MON, "11:30")]
    assert order.rejected and "SPY240419P00490000 has no bar in the fill step" in order.message
    assert result.fills.empty and result.equity["cash"].eq(100_000).all()
    rejected = result.events[result.events["kind"] == "rejected"]
    assert len(rejected) == 1 and rejected.iloc[0]["order_id"] == order.id


def test_missing_bar_can_fill_at_the_model_price(tmp_path):
    config = make_config(tmp_path, execution={"missing_bar": "model"})
    script = Script({at(MON, "11:30"): lambda ctx: ctx.open([sell(P490_APR)])})
    result = run(config, script)
    order = script.results[at(MON, "11:30")]
    assert order.filled
    fill = order.fills[0]
    tte = (session_close(dt.date(2024, 4, 19)) - utc(MON, "11:30")).total_seconds() / SECONDS_PER_YEAR
    spot = stock_close(MON, utc(MON, "11:00"))
    expected = BSM.price(spot, 490.0, tte, 0.04, 0.012, 0.20, False)
    assert fill.source == "model" and fill.base_price == pytest.approx(float(expected))
    assert fill.slippage == pytest.approx(2 * SLIP)  # model_price_multiplier
    assert "model_fill" in set(result.events["kind"])


def test_next_open_fills_at_the_next_steps_open(tmp_path):
    config = make_config(tmp_path, execution={"fill_price": "next_open"})
    script = Script({
        at(FRI, "10:30"): lambda ctx: ctx.open([buy(C505)]),
        at(FRI, "16:00"): lambda ctx: ctx.open([buy(C510_APR)]),
    })
    result = run(config, script)
    early, late = script.results[at(FRI, "10:30")], script.results[at(FRI, "16:00")]
    assert early.filled and early.filled_at == utc(FRI, "11:30")
    # The 10:30-11:30 step opens with the 10:30 bar.
    assert early.fills[0].base_price == pytest.approx(px(config, C505, FRI, "10:30"))
    assert early.fills[0].price == pytest.approx(px(config, C505, FRI, "10:30") + SLIP)
    assert result.equity.iloc[0]["positions"] == 0 and result.equity.iloc[1]["positions"] == 1
    assert late.rejected and "next session" in late.message


def test_overnight_fills_carry_into_the_next_session(tmp_path):
    config = make_config(tmp_path, execution={"fill_price": "next_open", "overnight_fills": True})
    script = Script({at(FRI, "16:00"): lambda ctx: ctx.open([buy(C510_APR)])})
    run(config, script)
    order = script.results[at(FRI, "16:00")]
    assert order.filled and order.filled_at == utc(MON, "10:30")
    assert order.fills[0].base_price == pytest.approx(px(config, C510_APR, MON, "09:30"))


def run_5min(config: Config, strategy: Strategy) -> BacktestResult:
    cache = build_market_cache(config.data.cache_dir, config, five_minute=True)
    return Backtest(strategy, config, FRI, MON, market=MarketData(cache, config), splits=Splits()).run()


def test_five_minute_steps_fill_at_the_five_minute_bar(tmp_path):
    config = make_config(tmp_path, session={"step": "5Min"})
    script = Script({at(MON, "10:05"): lambda ctx: ctx.open([buy(C505)])})
    result = run_5min(config, script)
    order = script.results[at(MON, "10:05")]
    assert order.filled and order.filled_at == utc(MON, "10:05")
    base = option_price(C505, MON, utc(MON, "10:00"), config, FIVE)  # the 10:00-10:05 bar's close
    assert order.fills[0].base_price == pytest.approx(base) and order.fills[0].price == pytest.approx(base + SLIP)
    assert len(result.equity) == 2 * 78

    config = make_config(tmp_path / "next", session={"step": "5Min"}, execution={"fill_price": "next_open"})
    script = Script({at(MON, "10:05"): lambda ctx: ctx.open([buy(C505)])})
    run_5min(config, script)
    order = script.results[at(MON, "10:05")]
    assert order.filled and order.filled_at == utc(MON, "10:10")
    assert order.fills[0].base_price == pytest.approx(option_price(C505, MON, utc(MON, "10:05"), config, FIVE))


def test_next_vwap_fills_at_the_next_steps_vwap(tmp_path):
    config = make_config(tmp_path, execution={"fill_price": "next_vwap"})
    script = Script({at(FRI, "10:30"): lambda ctx: ctx.open([sell(C510_APR)], exit=None)})
    config_naked = make_config(tmp_path, execution={"fill_price": "next_vwap"}, margin={"naked_options": True})
    run(config_naked, script)
    order = script.results[at(FRI, "10:30")]
    # Both 30-minute bars of the 10:30-11:30 step have volume 10.
    vwap = (px(config, C510_APR, FRI, "10:30") + px(config, C510_APR, FRI, "11:00")) / 2
    assert order.fills[0].base_price == pytest.approx(vwap)
    assert order.fills[0].price == pytest.approx(vwap - SLIP)


def test_liquidity_guard(tmp_path):
    thin = make_config(tmp_path, execution={"min_volume": 25})
    script = Script({at(FRI, "10:30"): lambda ctx: ctx.open([buy(C505)])})
    run(thin, script)
    assert "below min_volume" in script.results[at(FRI, "10:30")].message

    capped = make_config(tmp_path / "b", execution={"max_volume_fraction": 0.5})
    script = Script({at(FRI, "10:30"): lambda ctx: ctx.open([buy(C505)], 15)})
    result = run(capped, script)
    order = script.results[at(FRI, "10:30")]
    # The step's volume is 20 (two bars of 10), so at most 10 contracts.
    assert order.filled and order.quantity == 10 and order.fills[0].quantity == 10
    assert "size_reduced" in set(result.events["kind"])


# Buying power


def test_cash_secured_put_needs_strike_times_100(tmp_path):
    config = make_config(tmp_path, backtest={"initial_cash": 40_000})
    script = Script({at(FRI, "10:30"): lambda ctx: ctx.open([sell(P500)])})
    run(config, script)
    order = script.results[at(FRI, "10:30")]
    assert order.rejected and "buying power" in order.message


def test_uncovered_calls_are_rejected_unless_naked_is_on(tmp_path):
    script = Script({at(FRI, "10:30"): lambda ctx: ctx.open([sell(C505)])})
    run(make_config(tmp_path), script)
    assert "undefined risk" in script.results[at(FRI, "10:30")].message

    script = Script({at(FRI, "10:30"): lambda ctx: ctx.open([sell(C505)])})
    config = make_config(tmp_path / "naked", margin={"naked_options": True})
    result = run(config, script)
    assert script.results[at(FRI, "10:30")].filled
    call = px(config, C505, FRI, "10:00")
    # CBOE: the value plus 20% of 501 less 4 out of the money.
    assert result.equity.iloc[0]["reserved"] == pytest.approx((call + 0.2 * 501 - 4) * 100)


def test_shares_cover_calls_and_cant_be_sold_out_from_under_them(tmp_path):
    def covered(ctx):
        return ctx.trade_stock(100), ctx.open([sell(C510_APR)])

    script = Script({at(FRI, "10:30"): covered, at(FRI, "11:30"): lambda ctx: ctx.trade_stock(-100)})
    result = run(make_config(tmp_path), script)
    stock, call = script.results[at(FRI, "10:30")]
    assert stock.filled and call.filled
    assert stock.fills[0].price == pytest.approx(501 + STOCK_SLIP)
    assert result.equity.iloc[0]["reserved"] == 0
    sale = script.results[at(FRI, "11:30")]
    assert sale.rejected and "undefined risk" in sale.message


def test_a_buy_write_fills_atomically(tmp_path):
    script = Script({at(FRI, "10:30"): lambda ctx: ctx.open([buy("SPY", 100), sell(C510_APR)], tag="bw")})
    result = run(make_config(tmp_path), script)
    order = script.results[at(FRI, "10:30")]
    assert order.filled and len(order.fills) == 2
    assert result.equity.iloc[0]["shares"] == 100 and result.equity.iloc[0]["reserved"] == 0


def test_a_vertical_reserves_its_width(tmp_path):
    script = Script({at(FRI, "10:30"): lambda ctx: ctx.open([sell(P520), buy(P500)])})
    result = run(make_config(tmp_path), script)
    first = result.equity.iloc[0]
    assert first["reserved"] == pytest.approx(2000)
    assert first["buying_power"] == pytest.approx(first["cash"] - 2000)


# Marks


def test_legs_without_a_bar_are_marked_with_the_model(tmp_path):
    config = make_config(tmp_path)
    script = Script({at(MON, "10:30"): lambda ctx: ctx.open([buy(P490_APR)])})
    result = run(config, script)
    marks = result.marks.set_index("time")
    # Its only bar is 9:30-10:00, in the first step.
    assert marks.loc[utc(MON, "10:30"), "source"] == "trade"
    row = marks.loc[utc(MON, "11:30")]
    tte = (session_close(dt.date(2024, 4, 19)) - utc(MON, "11:30")).total_seconds() / SECONDS_PER_YEAR
    expected = BSM.price(503.0, 490.0, tte, 0.04, 0.012, 0.20, False)
    assert row["source"] == "model" and row["mark"] == pytest.approx(float(expected))
    monday = result.equity[result.equity["session"] == MON]["model_marks"].tolist()
    assert monday == [0, 1, 1, 1, 1, 1, 1]


def test_marks_use_the_close_when_the_contract_traded(tmp_path):
    config = make_config(tmp_path)
    script = Script({at(FRI, "10:30"): lambda ctx: ctx.open([buy(C510_APR)])})
    result = run(config, script)
    marks = result.marks.set_index("time")
    assert marks.loc[utc(FRI, "12:30"), "source"] == "trade"
    assert marks.loc[utc(FRI, "12:30"), "mark"] == pytest.approx(step_close(config, C510_APR, FRI, "12:30"))
    # Delta in shares: the contract's delta times 100.
    eq = result.equity.set_index("time")
    assert eq.loc[utc(FRI, "12:30"), "delta"] == pytest.approx(100 * marks.loc[utc(FRI, "12:30"), "delta"])


# Exit rules


def _exit_step(config, symbol, entry_fill, test) -> str:
    for end in ["11:30", "12:30", "13:30", "14:30", "15:30", "16:00"]:
        if test(step_close(config, symbol, FRI, end), entry_fill):
            return end
    raise AssertionError("no exit")


def test_profit_target_and_stop_loss(tmp_path):
    config = make_config(tmp_path)
    script = Script({
        at(FRI, "10:30"): lambda ctx: (
            ctx.open([buy(C505)], exit=ExitRules(profit_target=0.5), tag="pt"),
            ctx.open([buy(P500)], exit=ExitRules(stop_loss=0.5), tag="sl"),
        ),
    })
    result = run(config, script)
    trades = result.trades.set_index("tag")
    call_in = px(config, C505, FRI, "10:00") + SLIP
    put_in = px(config, P500, FRI, "10:00") + SLIP
    pt_end = _exit_step(config, C505, call_in, lambda mark, e: (mark - e) >= 0.5 * e)
    sl_end = _exit_step(config, P500, put_in, lambda mark, e: (mark - e) <= -0.5 * e)
    assert (pt_end, sl_end) == ("12:30", "13:30")
    assert trades.loc["pt", "exit_reason"] == "profit_target" and trades.loc["pt", "closed_at"] == utc(FRI, pt_end)
    assert trades.loc["sl", "exit_reason"] == "stop_loss" and trades.loc["sl", "closed_at"] == utc(FRI, sl_end)
    call_out = step_close(config, C505, FRI, pt_end) - SLIP
    assert trades.loc["pt", "pnl"] == pytest.approx((call_out - call_in) * 100)
    assert trades.loc["pt", "net_pnl"] == pytest.approx((call_out - call_in) * 100 - 2 * FEE)


def test_time_dte_and_expiry_exits(tmp_path):
    config = make_config(tmp_path)
    script = Script({
        at(FRI, "10:30"): lambda ctx: ctx.open([buy(C510_APR)], exit=ExitRules(close_at_dte=39), tag="dte"),
        at(MON, "10:30"): lambda ctx: (
            ctx.open([buy(C505)], exit=ExitRules(close_at_time=dt.time(13, 0)), tag="time"),
            ctx.open([buy(P500)], exit=ExitRules(close_at_expiry=True), tag="expiry"),
            ctx.open([buy(C510_APR)], exit=ExitRules(close_at_time=dt.time(13, 0)), tag="not-expiring"),
        ),
    })
    result = run(config, script)
    trades = result.trades.set_index("tag")
    # Friday is 42 days out; Monday 39.
    assert trades.loc["dte", "closed_at"] == utc(MON, "10:30") and trades.loc["dte", "exit_reason"] == "dte"
    assert trades.loc["time", "closed_at"] == utc(MON, "13:30")
    assert trades.loc["expiry", "closed_at"] == utc(MON, "16:00") and trades.loc["expiry", "exit_reason"] == "expiry"
    # close_at_time only applies on the expiration day unless close_at_time_every_day.
    assert "not-expiring" in set(result.open_positions["tag"])


# Expiration


def test_settlement_at_the_official_close(tmp_path):
    config = make_config(tmp_path)
    script = Script({at(FRI, "10:30"): lambda ctx: ctx.open([buy(C505), sell(P520), buy(P500)])})
    result = run(config, script)
    official = official_close(MON)
    assert official == 512.0 + OFFICIAL_CLOSE_OFFSET
    events = result.events[result.events["kind"].isin(["exercise", "assignment", "expired"])].set_index("symbol")
    assert events.loc[C505, "kind"] == "exercise" and events.loc[P520, "kind"] == "assignment"
    assert events.loc[P500, "kind"] == "expired"
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "assignment" and trade["closed_at"] == utc(MON, "16:00")
    holding = result.portfolio.stock["SPY"]
    assert holding.shares == 200 and holding.average_cost == pytest.approx(official)
    settlement = result.fills[result.fills["source"] == "settlement"].set_index("symbol")
    assert settlement.loc[C505, "price"] == pytest.approx(official - 505)
    assert settlement.loc[P520, "price"] == pytest.approx(520 - official)
    assert settlement.loc[P500, "price"] == 0
    # Equity: cash plus 200 shares at the last regular-hours close.
    last = result.equity.iloc[-1]
    assert last["stock_value"] == pytest.approx(200 * 512.0) and last["positions"] == 0
    assert last["equity"] == pytest.approx(last["cash"] + 200 * 512.0)


def test_cash_settled_underlyings_pay_intrinsic(tmp_path):
    config = make_config(tmp_path, settlement={"cash_settled": ["SPY"]})
    script = Script({at(FRI, "10:30"): lambda ctx: ctx.open([buy(C505)])})
    result = run(config, script)
    assert result.portfolio.shares("SPY") == 0
    assert result.trades.iloc[0]["exit_reason"] == "cash_settlement"
    fill = result.fills[result.fills["source"] == "settlement"].iloc[0]
    assert fill["price"] == pytest.approx(official_close(MON) - 505)


def test_zero_dte_expires_in_its_own_session(tmp_path):
    config = make_config(tmp_path)
    script = Script({at(FRI, "10:30"): lambda ctx: ctx.open([buy(C500_FRI)])})
    result = run(config, script)
    trade = result.trades.iloc[0]
    assert trade["closed_at"] == utc(FRI, "16:00") and trade["exit_reason"] == "exercise"
    assert result.equity.set_index("time").loc[utc(FRI, "16:00"), "shares"] == 100


def test_orders_for_expired_contracts_are_rejected(tmp_path):
    script = Script({at(MON, "10:30"): lambda ctx: ctx.open([buy(C500_FRI)])})
    run(make_config(tmp_path), script)
    assert "expired on 2024-03-08" in script.results[at(MON, "10:30")].message


def test_dividends_and_early_assignment(tmp_path):
    def covered(ctx):
        ctx.trade_stock(200)
        ctx.open([sell(C505)], tag="near")

    friday_mark = step_close(make_config(tmp_path), C505, FRI, "16:00")
    time_value = friday_mark - (512.0 - 505)
    for dividend, assigned in [(time_value + 0.25, True), (time_value - 0.25, False)]:
        config = make_config(
            tmp_path / str(assigned), settlement={"early_assignment": True}, backtest={"initial_cash": 200_000}
        )
        dividends = Dividends({("SPY", MON): dividend}, source="test")
        result = run(config, Script({at(FRI, "10:30"): covered}), dividends=dividends)
        kinds = list(result.events["kind"])
        assert ("early_assignment" in kinds) is assigned
        paid = result.events[result.events["kind"] == "dividend"]
        shares_on_ex_date = 100 if assigned else 200
        assert len(paid) == 1 and result.portfolio.dividends == pytest.approx(dividend * shares_on_ex_date)


def run_with_cached_dividends(config: Config, strategy: Strategy, ex_dates: dict[str, float], covered_through: dt.date):
    cache = build_market_cache(config.data.cache_dir, config)
    records = [{"id": day, "symbol": "SPY", "ex_date": day, "rate": amount} for day, amount in ex_dates.items()]
    cache.write_dividends("SPY", dividends_to_frame(records), ExDateCoverage(dt.date(2024, 3, 1), covered_through))
    return Backtest(strategy, config, FRI, MON, market=MarketData(cache, config)).run()


def test_dividends_come_from_the_cache_unless_a_csv_is_set(tmp_path):
    hold = Script({at(FRI, "10:30"): lambda ctx: ctx.trade_stock(100)})
    result = run_with_cached_dividends(make_config(tmp_path), hold, {"2024-03-11": 1.5}, MON)
    assert result.portfolio.dividends == pytest.approx(150)
    paid = result.events[result.events["kind"] == "dividend"]
    assert list(paid["time"]) == [utc(MON, "09:30")]

    # A CSV replaces the cache. Its ex-date is a Saturday, so it's paid on Monday.
    csv = tmp_path / "dividends.csv"
    csv.write_text("underlying,ex_date,amount\nSPY,2024-03-09,0.75\n")
    config = make_config(tmp_path / "csv", backtest={"dividends_csv": str(csv)})
    hold = Script({at(FRI, "10:30"): lambda ctx: ctx.trade_stock(100)})
    result = run_with_cached_dividends(config, hold, {"2024-03-11": 1.5}, MON)
    assert result.portfolio.dividends == pytest.approx(75)


def test_holding_shares_outside_the_dividend_data_warns(tmp_path, caplog):
    hold = Script({at(FRI, "10:30"): lambda ctx: ctx.trade_stock(100)})
    with caplog.at_level("WARNING"):
        result = run_with_cached_dividends(make_config(tmp_path), hold, {}, FRI)
    assert result.portfolio.dividends == 0
    assert "outside the dividend data (ex-dates 2024-03-01 to 2024-03-08)" in caplog.text


# Splits

# The fixture's prices don't split (Monday's bars run 500 + k like Friday's); the
# guard only needs the split record.
TWO_FOR_ONE_MON = Splits([Split("SPY", MON, 1, 2)], source="test")


def test_holding_options_across_a_reverse_split_stops_the_backtest(tmp_path):
    reverse = Splits([Split("SPY", MON, 2, 1)], source="test")
    script = Script({at(FRI, "10:30"): lambda ctx: ctx.open([buy(C510_APR)], tag="April call")})
    with pytest.raises(SplitError) as error:
        run(make_config(tmp_path), script, splits=reverse)
    message = str(error.value)
    assert "SPY split 1-for-2 with ex-date 2024-03-11" in message
    assert "held 1 option position (April call) at the 2024-03-08 close" in message
    assert "Positions only carry through whole-number forward splits" in message
    assert "Close everything by the 2024-03-08 close, or start the backtest on or after 2024-03-11." in message


def test_holding_shares_across_an_uneven_split_stops_the_backtest(tmp_path):
    # A weekend ex-date counts toward Monday, like a dividend's.
    three_for_two = Splits([Split("SPY", dt.date(2024, 3, 9), 2, 3)], source="test")
    script = Script({at(FRI, "10:30"): lambda ctx: ctx.trade_stock(100)})
    with pytest.raises(SplitError, match=r"split 3-for-2 with ex-date 2024-03-09, and the backtest held \+100 shares"):
        run(make_config(tmp_path), script, splits=three_for_two)


def carry_through_split(ctx_day_actions=None) -> Script:
    """A call closed on Monday, an in-the-money put that settles at Monday's close, and shares."""
    def close_call(ctx):
        (call,) = [p for p in ctx.positions if p.tag == "call"]
        return ctx.close(call)

    return Script({
        at(FRI, "10:30"): lambda ctx: (ctx.open([buy(C510_APR)], tag="call"), ctx.open([buy(P520)], tag="put"),
                                        ctx.trade_stock(100)),
        at(MON, "11:30"): close_call,
    })


def test_a_forward_split_carries_options_and_shares_through(tmp_path):
    free = {"slippage": {"model": "fixed", "fixed": 0, "stock_fixed": 0}, "option_fees": 0}
    plain_config = make_config(tmp_path / "plain", execution=free)
    plain = run(plain_config, carry_through_split(), splits=Splits())
    config = make_config(tmp_path / "split", execution=free)
    cache = build_market_cache(config.data.cache_dir, config, split=2)
    two_for_one = Splits([Split("SPY", MON, 1, 2)], source="test")
    split = Backtest(carry_through_split(), config, FRI, MON, market=MarketData(cache, config), splits=two_for_one).run()

    # Every Monday price is half and every Monday holding twice as big, so nothing in dollars changes.
    assert split.equity["equity"].tolist() == pytest.approx(plain.equity["equity"].tolist())
    assert split.equity["benchmark"].tolist() == pytest.approx(plain.equity["benchmark"].tolist())
    assert split.equity["underlying"].iloc[-1] == pytest.approx(plain.equity["underlying"].iloc[-1] / 2)
    assert split.trades["net_pnl"].tolist() == pytest.approx(plain.trades["net_pnl"].tolist())

    (event,) = split.events.loc[split.events["kind"] == "split", "detail"]
    assert event == ("2-for-1 split, ex-date 2024-03-11: +1 SPY240419C00510000 -> +2 SPY240419C00255000; "
                     "+1 SPY240311P00520000 -> +2 SPY240311P00260000; +100 shares -> +200")
    trades = split.trades.set_index("tag")
    assert trades.loc["call", "legs"].startswith("+1 SPY240419C00510000 @ ")
    assert trades.loc["call", "exit_legs"].startswith("-2 SPY240419C00255000 @ ")
    assert trades.loc["call", "splits"] == "2-for-1 on 2024-03-11" and plain.trades["splits"].eq("").all()
    # The put settled in the money: two contracts at strike 260 against the halved official close.
    official = official_close(MON) / 2
    assert trades.loc["put", "exit_legs"].startswith(f"-2 SPY240311P00260000 @ {260 - official:.2f} (settlement)")
    assert split.portfolio.shares("SPY") == 0 and split.portfolio.positions == {}


def test_a_renamed_contract_missing_from_the_cache_still_marks_and_settles(tmp_path):
    # The unsplit fixture has no SPY240311P00260000, as when a renamed strike is outside the downloaded band.
    two_for_one = Splits([Split("SPY", MON, 1, 2)], source="test")
    def close_put(ctx):
        return ctx.close(ctx.positions[0])
    script = Script({at(FRI, "10:30"): lambda ctx: ctx.open([buy(P520)]), at(MON, "10:30"): close_put})
    result = run(make_config(tmp_path), script, splits=two_for_one)
    order = script.results[at(MON, "10:30")]
    assert order.rejected and order.message == "SPY240311P00260000 has no bar in the fill step 2024-03-11 09:30-10:30 ET"
    marks = result.marks[result.marks["symbol"] == "SPY240311P00260000"]
    assert set(marks["source"]) <= {"model", "intrinsic"} and len(marks) > 0
    (trade,) = result.trades.itertuples()
    assert trade.exit_reason == "expiration" and trade.exit_legs.startswith("-2 SPY240311P00260000 @ 0.00")


def test_a_split_with_nothing_held_rejects_overnight_orders_and_adjusts_buy_and_hold(tmp_path):
    config = make_config(tmp_path, execution={"fill_price": "next_open", "overnight_fills": True})
    script = Script({
        at(FRI, "10:30"): lambda ctx: ctx.open([buy(C505)]),
        at(FRI, "11:30"): lambda ctx: ctx.close(ctx.positions[0]),
        at(FRI, "16:00"): lambda ctx: ctx.open([buy(C510_APR)]),  # would fill Monday, after the split
    })
    result = run(config, script, splits=TWO_FOR_ONE_MON)
    overnight = script.results[at(FRI, "16:00")]
    assert overnight.rejected and overnight.message == "SPY split 2-for-1 (ex-date 2024-03-11) before the order could fill"
    assert result.portfolio.positions == {} and len(result.trades) == 1
    split = result.events[result.events["kind"] == "split"]
    assert list(split["time"]) == [utc(MON, "09:30")]
    # Buy-and-hold bought 100,000 / 501 shares at Friday's first step and holds twice as many from Monday.
    shares = 100_000 / 501
    bench = result.equity.set_index("time")["benchmark"]
    assert bench[utc(FRI, "16:00")] == pytest.approx(shares * stock_close(FRI, utc(FRI, "15:30")))
    assert bench[utc(MON, "10:30")] == pytest.approx(2 * shares * stock_close(MON, utc(MON, "10:00")))


def test_missing_split_data_warns_once(tmp_path, caplog):
    config = make_config(tmp_path)
    with caplog.at_level("WARNING"):
        run(config, Script({}))
    assert caplog.text.count("The SPY split data (none) doesn't cover 2024-03-08 to 2024-03-11") == 1

    caplog.clear()
    known = Splits(coverage={"SPY": (dt.date(2024, 3, 1), dt.date(2024, 3, 31))})
    with caplog.at_level("WARNING"):
        run(make_config(tmp_path / "known"), Script({}), splits=known)
    assert "split data" not in caplog.text


# Positions


def test_adjust_rolls_a_leg_within_the_position(tmp_path):
    config = make_config(tmp_path)

    def roll(ctx):
        return ctx.adjust(ctx.positions[0], [sell(P500), buy(P520)])

    script = Script({at(FRI, "10:30"): lambda ctx: ctx.open([buy(P500)], tag="roll"), at(FRI, "12:30"): roll})
    result = run(config, script)
    assert script.results[at(FRI, "12:30")].filled
    trade = result.trades.set_index("tag").loc["roll"]
    assert trade["position_id"] == 1 and trade["exit_reason"] == "exercise"
    p500 = (step_close(config, P500, FRI, "12:30") - SLIP) - (px(config, P500, FRI, "10:00") + SLIP)
    p520 = (520 - official_close(MON)) - (step_close(config, P520, FRI, "12:30") + SLIP)
    assert trade["pnl"] == pytest.approx((p500 + p520) * 100)
    assert trade["fees"] == pytest.approx(3 * FEE)
    # The long 520 put was exercised into short shares.
    assert result.portfolio.shares("SPY") == -100


def test_context_reports_the_step(tmp_path):
    seen = []

    class Probe(Strategy):
        def on_session_open(self, ctx):
            seen.append(("open", ctx.step_index))

        def on_bar(self, ctx):
            seen.append((ctx.step_index, ctx.is_first_bar, ctx.is_last_bar, ctx.underlying_price))

        def on_session_close(self, ctx):
            seen.append(("close", ctx.step_index, len(ctx.chain)))

    run(make_config(tmp_path), Probe())
    assert seen[0] == ("open", 0) and seen[1] == (0, True, False, 501.0)
    assert seen[7] == (6, False, True, 512.0) and seen[8][0] == "close"
    assert len(seen) == 2 * 9


# The look-ahead test


class Chooser(Strategy):
    """Decides from what it sees: buys the call nearest 0.40 delta when flat,
    with exit rules, and trades shares on the stock's last step move."""

    def __init__(self) -> None:
        self.decisions: list[tuple[pd.Timestamp, str]] = []

    def on_bar(self, ctx: Context) -> None:
        chain = ctx.chain
        priced = chain[chain["note"] == ""]
        calls = priced[priced["type"] == "call"]
        if not ctx.positions and not calls.empty:
            pick = calls.iloc[int(np.argmin((calls["delta"] - 0.40).abs().to_numpy()))]
            self.decisions.append((ctx.time, f"open {pick['symbol']} delta {pick['delta']:.6f}"))
            ctx.open([buy(pick["symbol"])], exit=ExitRules(profit_target=0.15, stop_loss=0.15), tag=pick["symbol"])
        if ctx.is_last_bar:
            shares = 100 if ctx.underlying_price > 505 else -ctx.shares
            if shares:
                self.decisions.append((ctx.time, f"stock {shares}"))
                ctx.trade_stock(shares)


CUTOFFS = [(FRI, "10:30"), (FRI, "13:30"), (FRI, "16:00"), (MON, "11:30"), (MON, "15:30")]


@pytest.mark.parametrize("fill_price", ["close", "next_open"])
@pytest.mark.parametrize("cutoff", CUTOFFS, ids=[f"{d}-{t}" for d, t in CUTOFFS])
def test_changing_later_bars_does_not_change_earlier_decisions(tmp_path, fill_price, cutoff):
    t = utc(*cutoff)

    def later(frame: pd.DataFrame) -> pd.Series:
        return frame["timestamp"] + pd.Timedelta(minutes=30) > t

    def rewrite(options: pd.DataFrame, stock: pd.DataFrame):
        options, stock = options.copy(), stock.copy()
        # Mild enough that later bars still have valid (but different) IVs, so a
        # leaked IV or price would change a mark.
        options.loc[later(options), ["open", "high", "low", "close", "vwap"]] *= 1.3
        options.loc[later(options), "volume"] *= 2
        stock.loc[later(stock), ["open", "high", "low", "close", "vwap"]] += 3
        # A new bar after every cutoff.
        extra = options.iloc[[0]].assign(symbol=C510_APR, timestamp=utc(MON, "15:30"), date=MON, close=0.01)
        return pd.concat([options, extra], ignore_index=True), stock

    def rewrite_daily(daily: pd.DataFrame) -> pd.DataFrame:
        daily = daily.copy()
        closes = pd.Series([session_close(d) for d in daily["date"]], index=daily.index)
        daily.loc[closes > t, "close"] += 3
        return daily

    def runs(path, **mutations):
        config = make_config(path, execution={"fill_price": fill_price})
        strategy = Chooser()
        return run(config, strategy, **mutations), strategy

    base, base_strategy = runs(tmp_path / "base")
    changed, changed_strategy = runs(tmp_path / "changed", mutate=rewrite, mutate_daily=rewrite_daily)

    assert [d for d in base_strategy.decisions if d[0] <= t] == [d for d in changed_strategy.decisions if d[0] <= t]
    assert base_strategy.decisions  # it did decide something

    def upto(frame: pd.DataFrame, column: str) -> pd.DataFrame:
        return frame[frame[column] <= t].reset_index(drop=True)

    pd.testing.assert_frame_equal(upto(base.orders, "submitted_at"), upto(changed.orders, "submitted_at"))
    pd.testing.assert_frame_equal(upto(base.fills, "time"), upto(changed.fills, "time"))
    pd.testing.assert_frame_equal(upto(base.equity, "time"), upto(changed.equity, "time"))
    pd.testing.assert_frame_equal(upto(base.events, "time"), upto(changed.events, "time"))
    pd.testing.assert_frame_equal(upto(base.marks, "time"), upto(changed.marks, "time"))
    # And the change does show up later, so the test can see a difference.
    assert not base.equity["equity"].equals(changed.equity["equity"])


# A full backtest with an exact result


class Integration(Strategy):
    """Friday 10:30: a two-lot risk reversal (long 505 call, short 500 put, both
    expiring Monday), 100 shares, and a covered Apr 510 call with a 25% stop."""

    def on_bar(self, ctx: Context) -> None:
        if ctx.time == utc(FRI, "10:30"):
            ctx.open([buy(C505), sell(P500)], 2, tag="risk reversal")
            ctx.trade_stock(100)
            ctx.open([sell(C510_APR)], exit=ExitRules(stop_loss=0.25), tag="covered call")


def test_full_backtest_exact_pnl(tmp_path):
    config = make_config(tmp_path, backtest={"initial_cash": 200_000})
    result = run(config, Integration())
    assert result.orders["status"].eq("filled").all(), result.orders

    # By hand. Friday 10:30 fills at the 10:00 bars' closes.
    call, put, cc = (px(config, s, FRI, "10:00") for s in (C505, P500, C510_APR))
    cash = 200_000.0
    cash += -(call + SLIP) * 200 + (put - SLIP) * 200 - 4 * FEE  # risk reversal
    cash += -(501 + STOCK_SLIP) * 100  # shares
    cc_in = cc - SLIP
    cash += cc_in * 100 - FEE  # covered call
    # The covered call's stop: first step whose close makes the loss at least 25% of the credit.
    stop_at = next(
        (day, end)
        for day, ends in [(FRI, ["11:30", "12:30", "13:30", "14:30", "15:30", "16:00"]), (MON, ["10:30"])]
        for end in ends
        if (cc_in - step_close(config, C510_APR, day, end)) * 100 <= -0.25 * cc_in * 100
    )
    assert stop_at == (FRI, "13:30")
    cc_out = step_close(config, C510_APR, *stop_at) + SLIP
    cash += -cc_out * 100 - FEE
    # Monday close: the 505 call is in the money at the official close and exercised
    # into 200 shares at 505 (closed at intrinsic, shares bought at the official close).
    official = official_close(MON)
    cash += (official - 505) * 200 - official * 200
    final = cash + 300 * 512.0  # shares marked at the last regular-hours close

    assert result.final_equity == pytest.approx(final, abs=1e-6)
    assert result.pnl == pytest.approx(final - 200_000, abs=1e-6)
    assert result.pnl == pytest.approx(2407.2941, abs=1e-3)

    trades = result.trades.set_index("tag")
    assert trades.loc["covered call", "exit_reason"] == "stop_loss"
    assert trades.loc["covered call", "pnl"] == pytest.approx((cc_in - cc_out) * 100)
    rr = trades.loc["risk reversal"]
    assert rr["exit_reason"] == "exercise"
    assert rr["pnl"] == pytest.approx((official - 505 - call - SLIP) * 200 + (put - SLIP) * 200)

    # The trade log's exit side: fills after the opening order, settlement included.
    cc_row = trades.loc["covered call"]
    assert cc_row["exit_legs"] == f"+1 {C510_APR} @ {cc_out:.2f}"
    assert cc_row["exit_value"] == pytest.approx(cc_out * 100) and cc_row["slippage"] == pytest.approx(2 * SLIP * 100)
    assert cc_row["exit_underlying"] == 507.0  # the close of Friday's 13:00 bar, the 8th of the day
    assert rr["exit_legs"] == (f"-2 {C505} @ {official - 505:.2f} (settlement); +200 SPY @ {official:.2f} (exercise); "
                               f"+2 {P500} @ 0.00 (settlement)")
    assert rr["exit_value"] == pytest.approx(-(official - 505) * 200)  # the put expired worthless
    assert rr["slippage"] == pytest.approx(4 * SLIP * 100) and rr["exit_underlying"] == official
    p = result.portfolio
    assert p.equity == pytest.approx(p.initial_cash + p.realized + p.unrealized - p.fees + p.dividends)
