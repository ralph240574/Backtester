from __future__ import annotations

import datetime as dt
import math

import pandas as pd
import pytest

from backtester.chain import Chain

TODAY = dt.date(2024, 3, 8)
STEP_START = pd.Timestamp("2024-03-08 15:30", tz="UTC")
EARLIER = STEP_START - pd.Timedelta(hours=1)
NEAR, MID, FAR = dt.date(2024, 3, 8), dt.date(2024, 4, 5), dt.date(2024, 4, 12)


def make_chain(rows: list[tuple]) -> Chain:
    """rows: (type, strike, expiration, delta, volume, traded_this_step)."""
    frame = pd.DataFrame(
        [
            {
                "symbol": f"{kind[0].upper()}{strike:g}-{expiration}", "type": kind, "strike": float(strike),
                "expiration": expiration, "dte": (expiration - TODAY).days, "delta": delta,
                "volume": volume, "trade_count": volume // 2, "bar_start": STEP_START if fresh else EARLIER,
            }
            for kind, strike, expiration, delta, volume, fresh in rows
        ]
    )
    chain = Chain(frame)
    chain.attrs.update(underlying_price=501.0, step_start=STEP_START)
    return chain


@pytest.fixture
def chain() -> Chain:
    return make_chain([
        ("put", 480, MID, -0.18, 10, True),
        ("put", 485, MID, -0.24, 4, True),
        ("put", 490, MID, -0.31, 20, False),
        ("put", 500, MID, math.nan, 20, True),
        ("call", 500, MID, 0.55, 20, True),
        ("call", 505, MID, 0.45, 20, True),
        ("call", 515, MID, 0.29, 1, True),
        ("put", 500, NEAR, -0.40, 50, True),
        ("call", 505, NEAR, 0.10, 50, True),
        ("put", 490, FAR, -0.30, 5, True),
    ])


def test_filters_keep_the_chain_and_its_attrs(chain):
    puts = chain.puts()
    assert isinstance(puts, Chain) and puts.attrs["step_start"] == STEP_START and puts.spot == 501.0
    assert set(puts["type"]) == {"put"} and set(chain.calls()["type"]) == {"call"}
    assert chain.expiring(NEAR).strikes == [500.0, 505.0]
    assert chain.expirations == [NEAR, MID, FAR]
    assert chain.dte_between(1, 30).expirations == [MID]
    assert chain.strikes_between(485, 500).puts().strikes == [485.0, 490.0, 500.0]
    assert len(chain.min_volume(20)) == 6 and len(chain.min_trades(10)) == 6
    assert len(chain.with_greeks()) == len(chain) - 1
    assert "P490.0-2024-04-05" not in set(chain.traded_this_step()["symbol"])
    with pytest.raises(ValueError):
        chain.of_type("straddle")


def test_nearest_dte_picks_one_expiration(chain):
    # NEAR is 0 days out, MID 28 and FAR 35.
    assert chain.nearest_dte(0).expirations == [NEAR]
    assert chain.nearest_dte(30).expirations == [MID]
    assert chain.nearest_dte(31, within=3).expirations == [MID]
    assert chain.nearest_dte(31, within=2).empty
    tie = make_chain([("put", 500, MID, -0.3, 1, True), ("put", 500, dt.date(2024, 4, 11), -0.3, 1, True)])
    assert tie.nearest_dte(31).expirations == [dt.date(2024, 4, 11)]  # 28 and 34 days out: the later one wins
    assert make_chain([]).nearest_dte(30).empty


def test_nearest_delta_compares_sizes_and_skips_missing_greeks(chain):
    mid = chain.expiring(MID)
    assert mid.nearest_delta(0.30, "put")["strike"] == 490
    assert mid.nearest_delta(-0.20)["strike"] == 480                  # negative: puts
    assert mid.nearest_delta(0.30)["strike"] == 515                   # positive: calls
    assert mid.puts().nearest_delta(0.50)["strike"] == 490            # one type: that type, whatever the sign
    assert mid.traded_this_step().puts().nearest_delta(0.30)["strike"] == 485
    assert mid.puts().strikes_between(low=495).nearest_delta(0.5) is None  # the 500 put has no greeks


def test_strike_pickers(chain):
    mid = chain.expiring(MID)
    with pytest.raises(ValueError):
        mid.nearest_strike(500)                                       # calls and puts: say which
    assert mid.nearest_strike(487.5, "put")["strike"] == 485          # ties go to the lower strike
    assert mid.atm("call")["strike"] == 500                           # spot 501
    assert mid.nearest_moneyness(1.03, "call")["strike"] == 515       # 516.03
    assert mid.at_strike(505, "call")["delta"] == 0.45
    assert mid.at_strike(506, "call") is None
    with pytest.raises(ValueError):
        chain.at_strike(490, "put")                                   # two expirations have a 490 put
    assert mid.atm_strike() == 500                                    # the only strike with both types
    assert mid.calls().atm_strike() is None
