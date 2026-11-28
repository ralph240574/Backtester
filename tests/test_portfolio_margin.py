from __future__ import annotations

import datetime as dt

import pytest

from backtester.config import MarginSettings, SlippageSettings
from backtester.engine.fills import ConfigSlippage, slipped
from backtester.engine.margin import expiry_loss, margin_state, naked_requirement
from backtester.engine.orders import ExitRules, Fill, Leg, buy, sell
from backtester.engine.portfolio import HeldOption, Portfolio, Position, _trade

NEAR, FAR = dt.date(2024, 4, 19), dt.date(2024, 5, 17)


def opt(kind: str, strike: float, quantity: int, expiration: dt.date = NEAR, mark: float = 1.0) -> HeldOption:
    return HeldOption(f"X{kind}{strike}{expiration}", kind, strike, expiration, 100.0, quantity, mark=mark)


# Holdings


def test_trade_adds_reduces_and_flips():
    assert _trade(0, 0.0, 2, 1.5) == (2, 1.5, 0.0)
    qty, avg, realized = _trade(2, 1.5, 2, 2.5)
    assert (qty, avg, realized) == (4, 2.0, 0.0)
    assert _trade(4, 2.0, -1, 3.0) == (3, 2.0, 1.0)          # sold one at a 1.00 gain
    assert _trade(3, 2.0, -5, 1.0) == (-2, 1.0, -3.0)        # closed three at a loss, now short two at 1.00
    assert _trade(-2, 1.0, 2, 0.25) == (0, 0.0, 1.5)         # bought back the shorts
    assert _trade(-1, 3.0, -1, 1.0) == (-2, 2.0, 0.0)


def test_equity_is_cash_plus_marks_and_pnl_adds_up():
    p = Portfolio(10_000)
    pos = Position(1, "t", None)
    t = None
    leg = opt("put", 100, 0)
    p.apply_option(pos, leg, Fill(1, 1, t, leg.symbol, -2, 100.0, 3.0, 3.05, "close", 0.05, 0.2))
    p.positions[1] = pos
    p.apply_stock(Fill(1, None, t, "X", 100, 1.0, 101.0, 101.0, "close", 0.0, 0.0))
    assert p.cash == pytest.approx(10_000 + 600 - 0.2 - 10_100)
    leg.mark = 2.0
    p.stock["X"].mark = 103.0
    assert p.equity == pytest.approx(p.cash - 400 + 10_300)
    assert p.unrealized == pytest.approx(200 + 200)
    assert p.equity == pytest.approx(p.initial_cash + p.realized + p.unrealized - p.fees)


# Margin


def test_vertical_reserves_its_width():
    assert expiry_loss([opt("put", 500, -1), opt("put", 495, 1)]) == (500.0, 0)
    assert expiry_loss([opt("call", 500, -1), opt("call", 510, 1)]) == (1000.0, 0)
    # A debit spread risks only the debit, which is already paid.
    assert expiry_loss([opt("put", 500, 1), opt("put", 495, -1)]) == (0.0, 0)


def test_short_put_is_cash_secured_and_short_call_needs_cover():
    assert expiry_loss([opt("put", 480, -2)]) == (96_000.0, 0)
    assert expiry_loss([opt("call", 520, -1)]) == (0.0, 100)


def test_iron_condor_reserves_the_wider_wing():
    condor = [opt("put", 490, -1), opt("put", 485, 1), opt("call", 510, -1), opt("call", 520, 1)]
    assert expiry_loss(condor) == (1000.0, 0)


def test_calendars_depend_on_which_leg_expires_first():
    calendar = [opt("call", 500, -1, NEAR), opt("call", 500, 1, FAR)]
    assert expiry_loss(calendar) == (0.0, 0)
    # The long expires first, so it can't cover the short.
    reverse = [opt("call", 500, 1, NEAR), opt("call", 500, -1, FAR)]
    assert expiry_loss(reverse) == (0.0, 100)
    diagonal = [opt("put", 500, -1, NEAR), opt("put", 490, 1, FAR)]
    assert expiry_loss(diagonal) == (1000.0, 0)


def _portfolio(*positions: list[HeldOption], shares: int = 0, cash: float = 100_000) -> Portfolio:
    p = Portfolio(cash)
    for i, legs in enumerate(positions, start=1):
        p.positions[i] = Position(i, "", None, legs={leg.symbol: leg for leg in legs})
    if shares:
        p.apply_stock(Fill(None, None, None, "X", shares, 1.0, 0.0, 0.0, "close", 0.0, 0.0))
    return p


def test_shares_cover_short_calls_in_position_order():
    settings = MarginSettings()
    covered = _portfolio([opt("call", 520, -1)], [opt("call", 530, -1)], shares=100)
    state = margin_state(covered, "X", 500.0, settings)
    assert state.positions[1].covered_shares == 100 and state.positions[1].amount == 0
    assert state.undefined == (2,)
    both = margin_state(_portfolio([opt("call", 520, -1)], [opt("call", 530, -1)], shares=200), "X", 500.0, settings)
    assert both.undefined == () and both.reserved == 0


def test_naked_options_reserve_the_cboe_requirement():
    settings = MarginSettings(naked_options=True)
    call = opt("call", 520, -1, mark=2.0)
    # 20% of 500 less 20 out of the money = 80, above the 10% floor of 50; plus the 2.00 value.
    assert naked_requirement([call], 500.0, settings) == pytest.approx((2.0 + 80) * 100)
    state = margin_state(_portfolio([call]), "X", 500.0, settings)
    assert state.undefined == () and state.reserved == pytest.approx(8200)
    # A cash-secured put costs less as a naked put; a spread keeps its width.
    put = opt("put", 480, -1, mark=1.0)
    assert margin_state(_portfolio([put]), "X", 500.0, settings).reserved == pytest.approx((1 + 80) * 100)
    spread = [opt("put", 480, -1), opt("put", 475, 1)]
    assert margin_state(_portfolio(spread), "X", 500.0, settings).reserved == pytest.approx(500)


def test_short_stock_reserves_its_value():
    state = margin_state(_portfolio(shares=-100, cash=60_000), "X", 500.0, MarginSettings())
    assert state.reserved == 50_000 and state.buying_power == pytest.approx(10_000)


# Slippage and orders


@pytest.mark.parametrize(
    "model, price, expected",
    [("fixed", 10.0, 0.03), ("percent", 10.0, 0.10), ("max", 1.0, 0.03), ("max", 10.0, 0.10), ("min", 10.0, 0.03)],
)
def test_slippage_models(model, price, expected):
    slip = ConfigSlippage(SlippageSettings(model=model, fixed=0.03, percent=0.01))
    assert slip.option(price, 1) == pytest.approx(expected)


def test_slippage_works_against_the_trade_and_floors_at_zero():
    assert slipped(1.00, 2, 0.05) == pytest.approx(1.05)
    assert slipped(1.00, -2, 0.05) == pytest.approx(0.95)
    assert slipped(0.02, -1, 0.05) == 0.0


def test_legs_and_exit_rules_validate():
    assert buy("A", 2) == Leg("A", 2) and sell("A", 2) == Leg("A", -2)
    with pytest.raises(ValueError):
        Leg("A", 0)
    with pytest.raises(ValueError):
        buy("A", -1)
    with pytest.raises(ValueError):
        ExitRules(profit_target=-0.5)
    assert ExitRules(close_at_time="15:30").close_at_time == dt.time(15, 30)
