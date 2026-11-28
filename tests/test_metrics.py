"""Metrics on hand-built equity curves and trades, with expected values worked
out here rather than taken from the code; and the engine's buy-and-hold curve."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest
from market_fixture import build_market_cache

from backtester.config import Config
from backtester.data.market import MarketData
from backtester.dividends import Dividends
from backtester.engine import Backtest, Strategy
from backtester.metrics import compute, monthly_returns, performance, pnl_by_entry_time, trade_stats, yearly_returns

SQRT_252 = math.sqrt(252)
D1, D2, D3 = dt.date(2024, 3, 4), dt.date(2024, 3, 5), dt.date(2024, 3, 6)


def curve(points: list[tuple[dt.date, str, float]]) -> pd.DataFrame:
    """An equity frame from (session, New York time, value)."""
    return pd.DataFrame({
        "time": [pd.Timestamp(f"{day} {hhmm}", tz="America/New_York").tz_convert("UTC") for day, hhmm, _ in points],
        "session": [day for day, _, _ in points],
        "equity": [value for _, _, value in points],
    })


def test_returns_and_risk_use_end_of_day_equity_and_drawdowns_use_every_step():
    # Closes of 102, 99.96 and 104.958 are daily returns of +2%, -2% and +5% from 100.
    # Tuesday dips to 95 at 15:00 and recovers by the close: an intraday drawdown.
    equity = curve([
        (D1, "15:00", 101.0), (D1, "16:00", 102.0),
        (D2, "15:00", 95.0), (D2, "16:00", 99.96),
        (D3, "15:00", 103.0), (D3, "16:00", 104.958),
    ])
    p = performance(equity, "equity", 100.0)
    returns = np.array([0.02, -0.02, 0.05])
    assert p.sessions == 3 and p.final == pytest.approx(104.958)
    assert p.total_return == pytest.approx(0.04958)
    assert p.cagr == pytest.approx(1.04958 ** (252 / 3) - 1)
    assert p.volatility == pytest.approx(returns.std(ddof=1) * SQRT_252)
    assert p.sharpe == pytest.approx(returns.mean() / returns.std(ddof=1) * SQRT_252)
    assert p.sortino == pytest.approx(returns.mean() / math.sqrt(0.02**2 / 3) * SQRT_252)
    assert (p.best_day, p.worst_day) == (pytest.approx(0.05), pytest.approx(-0.02))

    dd = p.max_drawdown
    assert dd.depth == pytest.approx(95 / 102 - 1)  # end-of-day equity only fell 2%
    assert dd.peak == equity["time"][1] and dd.trough == equity["time"][2] and dd.recovered == equity["time"][4]
    assert dd.days == pytest.approx(1 + 23 / 24) and dd.sessions == 3
    assert p.longest_drawdown_days == pytest.approx(1 + 23 / 24)
    assert p.calmar == pytest.approx(p.cagr / (1 - 95 / 102))


def test_a_drawdown_from_the_start_that_never_recovers():
    equity = curve([(D1, "15:00", 99.0), (D1, "16:00", 98.0), (D2, "15:00", 97.5), (D2, "16:00", 98.0)])
    dd = performance(equity, "equity", 100.0).max_drawdown
    assert dd.depth == pytest.approx(-0.025) and dd.peak is None and dd.recovered is None
    assert dd.trough == equity["time"][2]
    assert dd.days == pytest.approx(25 / 24) and dd.sessions == 2  # first step (15:00) to the last (16:00 a day later)


def test_a_flat_curve_has_no_risk_numbers():
    p = performance(curve([(D1, "16:00", 100.0), (D2, "16:00", 100.0)]), "equity", 100.0)
    assert p.total_return == 0 and p.volatility == 0 and p.max_drawdown.depth == 0
    assert math.isnan(p.sharpe) and math.isnan(p.sortino) and math.isnan(p.calmar)


def test_monthly_and_yearly_returns_chain_from_the_initial_cash():
    eod = pd.Series({dt.date(2024, 3, 28): 101.0, dt.date(2024, 4, 30): 99.99, dt.date(2024, 5, 31): 101.9898,
                     dt.date(2025, 1, 31): 104.029596})
    table = monthly_returns(eod, 100.0)
    assert list(table.index) == [2024, 2025] and list(table.columns) == list(range(1, 13))
    assert table.loc[2024, 3] == pytest.approx(0.01) and table.loc[2024, 4] == pytest.approx(-0.01)
    assert table.loc[2024, 5] == pytest.approx(0.02) and table.loc[2025, 1] == pytest.approx(0.02)
    assert np.isnan(table.loc[2024, 1]) and np.isnan(table.loc[2025, 2])
    years = yearly_returns(eod, 100.0)
    assert years[2024] == pytest.approx(0.019898) and years[2025] == pytest.approx(0.02)


def trades(rows: list[tuple[str, str | None, float]]) -> pd.DataFrame:
    """(opened, closed, net P&L) with New York times."""
    def ts(text):
        return pd.Timestamp(text, tz="America/New_York").tz_convert("UTC") if text else None
    return pd.DataFrame({
        "opened_at": [ts(o) for o, _, _ in rows], "closed_at": [ts(c) for _, c, _ in rows],
        "net_pnl": [p for _, _, p in rows], "fees": [0.5] * len(rows), "slippage": [3.0] * len(rows),
    })


def test_trade_stats_use_closed_trades_net_of_fees():
    t = trade_stats(trades([
        ("2024-03-04 10:30", "2024-03-04 14:30", 100.0),
        ("2024-03-05 10:30", "2024-03-06 10:30", -50.0),
        ("2024-03-06 11:30", "2024-03-06 15:30", 30.0),
        ("2024-03-07 11:30", "2024-03-08 15:30", -20.0),
    ]))
    assert (t.count, t.wins, t.losses, t.win_rate) == (4, 2, 2, 0.5)
    assert t.profit_factor == pytest.approx(130 / 70)
    assert (t.average, t.average_win, t.average_loss) == (15.0, 65.0, -35.0)
    assert (t.largest_win, t.largest_loss) == (100.0, -50.0)
    assert t.average_holding == pd.Timedelta(hours=(4 + 24 + 4 + 28) / 4)
    assert (t.net_pnl, t.fees, t.slippage) == (60.0, 2.0, 12.0)

    only_wins = trade_stats(trades([("2024-03-04 10:30", "2024-03-04 11:30", 5.0)]))
    assert only_wins.profit_factor == math.inf and math.isnan(only_wins.largest_loss)
    none = trade_stats(trades([("2024-03-04 10:30", None, 5.0)]))
    assert none.count == 0 and math.isnan(none.win_rate) and none.average_holding is None


def test_pnl_by_entry_time_groups_by_the_new_york_step():
    table = pnl_by_entry_time(trades([
        ("2024-03-08 10:30", "2024-03-08 12:30", 10.0),   # EST
        ("2024-03-11 10:30", "2024-03-11 12:30", -4.0),   # EDT: still 10:30 in New York
        ("2024-03-11 11:30", "2024-03-11 12:30", 7.0),
        ("2024-03-11 12:30", None, 99.0),                 # still open: left out
    ]))
    assert list(table.index) == ["10:30", "11:30"]
    assert table.loc["10:30"].tolist() == [2, 6.0, 3.0, 0.5]
    assert table.loc["11:30"].tolist() == [1, 7.0, 7.0, 1.0]


class Idle(Strategy):
    def on_bar(self, ctx) -> None:
        pass


def test_buy_and_hold_starts_at_the_first_step_and_collects_dividends(tmp_path):
    # Friday 10:30 closes at 501 and Monday at 512; a 1.50 dividend goes ex on Monday.
    config = Config.model_validate({"data": {"cache_dir": str(tmp_path / "cache")}})
    market = MarketData(build_market_cache(config.data.cache_dir, config), config)
    dividends = Dividends({("SPY", dt.date(2024, 3, 11)): 1.5})
    result = Backtest(Idle(), config, dt.date(2024, 3, 8), dt.date(2024, 3, 11), market=market,
                      dividends=dividends).run()
    shares = 100_000 / 501
    bench = result.equity["benchmark"]
    assert bench.iloc[0] == pytest.approx(100_000)
    assert bench.iloc[-1] == pytest.approx(shares * 512 + shares * 1.5)
    assert result.equity["equity"].eq(100_000).all()

    m = compute(result)
    assert m.benchmark.total_return == pytest.approx(shares * 513.5 / 100_000 - 1)
    assert m.strategy.total_return == 0 and m.time_in_market == 0 and m.trades.count == 0
    # Monday opens at 500 (the fixture restarts each day): below Friday's 16:00 high of 512.
    assert m.benchmark.max_drawdown.depth == pytest.approx((shares * 501 + shares * 1.5) / (shares * 512) - 1)
