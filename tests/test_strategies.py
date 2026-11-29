"""The example strategies and the `run` command, on the fixture's wide chain.

Friday 2024-03-08 and Monday 2024-03-11, the underlying climbing from 500 to
512 each day (501 at 10:30). See market_fixture.wide_contracts for the chain.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path

import pandas as pd
import pytest
import yaml
from fake_cboe import cboe_csv
from market_fixture import build_market_cache, wide_contracts
from typer.testing import CliRunner

from backtester.cli import app
from backtester.config import Config, ConfigError
from backtester.data.cache import Cache
from backtester.data.market import MarketData
from backtester.engine import Backtest, BacktestResult, Strategy
from backtester.run import load_strategy_class, parse_params
from backtester.sessions import NY
from backtester.vix import parse_cboe_csv

STRATEGIES = Path(__file__).resolve().parents[1] / "strategies"
FRI, MON = dt.date(2024, 3, 8), dt.date(2024, 3, 11)


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("wide") / "cache"
    cache = build_market_cache(root, Config.model_validate({"data": {"cache_dir": str(root)}}), contracts=wide_contracts())
    # VIX closed at 14 on Thursday and 30 on Friday, so a max_vix of 20 trades Friday and skips Monday.
    cache.write_index("VIX", parse_cboe_csv(cboe_csv({dt.date(2024, 3, 7): 14.0, FRI: 30.0, MON: 12.0})))
    return root


def backtest(cache_dir: Path, file: str, **params) -> BacktestResult:
    config = Config.model_validate({"data": {"cache_dir": str(cache_dir)}})
    cls = load_strategy_class(STRATEGIES / file)
    market = MarketData(Cache(cache_dir), config)
    return Backtest(cls(**params), config, FRI, MON, market=market).run()


def ny(ts) -> str:
    return f"{pd.Timestamp(ts).tz_convert(NY):%Y-%m-%d %H:%M}"


def opening_legs(result: BacktestResult, order_id: int) -> dict[str, int]:
    fills = result.fills[result.fills["order_id"] == order_id]
    return dict(zip(fills["symbol"], fills["quantity"]))


# Parameters and loading


def test_parameters_come_from_class_attributes():
    cls = load_strategy_class(STRATEGIES / "put_spread.py")
    assert cls.__name__ == "PutSpread"
    defaults = cls.parameters()
    assert defaults["underlying"] == "SPY" and defaults["dte"] == 45 and defaults["entry_time"] == dt.time(10, 30)
    assert "name" not in defaults and "on_bar" not in defaults
    strategy = cls(dte=30)
    assert strategy.dte == 30 and cls.dte == 45 and strategy.params["dte"] == 30
    with pytest.raises(TypeError, match="no parameter dtee"):
        cls(dtee=30)


def test_cli_parameters_take_the_default_type():
    cls = load_strategy_class(STRATEGIES / "put_spread.py")
    params = parse_params(cls, ["dte=30", "short_delta=0.25", "entry_time=11:30", "underlying=QQQ"])
    assert params == {"dte": 30, "short_delta": 0.25, "entry_time": dt.time(11, 30), "underlying": "QQQ"}
    with pytest.raises(ConfigError, match="takes a int"):
        parse_params(cls, ["dte=soon"])
    with pytest.raises(ConfigError, match="no parameter 'width'"):
        parse_params(cls, ["width=5"])
    with pytest.raises(ConfigError, match="NAME=VALUE"):
        parse_params(cls, ["dte"])


def test_a_file_with_several_strategies_needs_a_name(tmp_path):
    file = tmp_path / "two.py"
    file.write_text(
        "from backtester.engine import Strategy\n"
        "class A(Strategy):\n    pass\n"
        "class B(A):\n    flag = True\n"
    )
    with pytest.raises(ConfigError, match="A, B; pick one"):
        load_strategy_class(file)
    b = load_strategy_class(file, "B")
    assert issubclass(b, Strategy) and parse_params(b, ["flag=no"]) == {"flag": False}
    with pytest.raises(ConfigError, match="no Strategy subclass 'C'"):
        load_strategy_class(file, "C")
    empty = tmp_path / "empty.py"
    empty.write_text("x = 1\n")
    with pytest.raises(ConfigError, match="defines no subclass"):
        load_strategy_class(empty)


# The examples


def test_put_spread_sells_30_and_buys_20_delta_near_45_days(cache_dir):
    result = backtest(cache_dir, "put_spread.py")
    (opened,) = result.orders[result.orders["kind"] == "open"].itertuples()
    assert ny(opened.filled_at) == "2024-03-08 10:30"
    # 2024-04-19 is 42 days out (2024-04-26 is 49); the chain's deltas are -0.29 and -0.19.
    assert opening_legs(result, opened.order_id) == {"SPY240419P00485000": -1, "SPY240419P00475000": 1}
    assert result.trades.empty and len(result.open_positions) == 1  # 39 DTE on Monday, no target hit


def test_covered_call_rolls_at_its_dte(cache_dir):
    # Sell the call nearest 4 days out and roll it when it expires (0 DTE).
    result = backtest(cache_dir, "covered_call.py", dte=4, dte_within=2, close_at_dte=0)
    assert result.portfolio.shares("SPY") == 100
    (rolled,) = result.trades.itertuples()
    assert rolled.exit_reason == "dte" and ny(rolled.closed_at) == "2024-03-11 10:30"
    assert "SPY240311C" in rolled.legs
    (still_open,) = result.open_positions.itertuples()
    assert ny(still_open.opened_at) == "2024-03-11 10:30" and "SPY240315C" in still_open.legs


def test_straddle_buys_the_at_the_money_pair(cache_dir):
    result = backtest(cache_dir, "straddle.py")
    (opened,) = result.orders[result.orders["kind"] == "open"].itertuples()
    # Spot 501 at 10:30; 2024-04-05 is 28 days out; its strikes are $5 apart.
    assert opening_legs(result, opened.order_id) == {"SPY240405C00500000": 1, "SPY240405P00500000": 1}


def test_zero_dte_condor_trades_each_day_and_is_flat_by_the_close(cache_dir):
    result = backtest(cache_dir, "zero_dte_condor.py")
    trades = result.trades
    assert len(trades) == 2 and result.open_positions.empty
    assert list(trades["tag"]) == ["493/498P 504/509C", "493/498P 504/509C"]
    for trade in trades.itertuples():
        opened, closed = pd.Timestamp(trade.opened_at).tz_convert(NY), pd.Timestamp(trade.closed_at).tz_convert(NY)
        assert opened.strftime("%H:%M") == "10:30" and closed.date() == opened.date()
        assert closed.time() <= dt.time(15, 30) and trade.exit_reason in ("stop_loss", "time")
    # The underlying climbs through the short call each day, so both stop out.
    assert list(trades["exit_reason"]) == ["stop_loss", "stop_loss"]
    assert result.portfolio.shares("SPY") == 0


def test_zero_dte_condor_skips_days_after_a_high_vix_close(cache_dir, caplog):
    with caplog.at_level(logging.INFO):
        result = backtest(cache_dir, "zero_dte_condor.py", max_vix=20.0)
    opened = [pd.Timestamp(t).tz_convert(NY).date() for t in result.trades["opened_at"]]
    assert opened == [FRI]
    assert "2024-03-11: VIX closed at 30.00 the session before, above 20; skipping." in caplog.messages
    # Monday's own 12.00 (set at 16:15) isn't known on Monday, so it can't let the trade through.
    assert backtest(cache_dir, "zero_dte_condor.py", max_vix=35.0).trades.shape[0] == 2


def test_zero_dte_condor_at_five_minute_steps(tmp_path):
    root = tmp_path / "cache"
    build_market_cache(root, Config.model_validate({"data": {"cache_dir": str(root)}}), contracts=wide_contracts(),
                       five_minute=True)
    path = tmp_path / "c.yaml"
    path.write_text(f"data:\n  cache_dir: {root}\n")
    args = ["run", str(STRATEGIES / "zero_dte_condor.py"), "--start", "2024-03-08", "--end", "2024-03-11",
            "--step", "5Min", "-c", str(path), "--out", str(tmp_path / "results")]
    out = CliRunner().invoke(app, args)
    assert out.exit_code == 0, out.output
    assert "5Min steps" in out.output
    (folder,) = (tmp_path / "results").iterdir()
    info = json.loads((folder / "run.json").read_text())
    assert info["command"].endswith(f"--step 5Min -c {path}") and info["data"]["bars"] == "5Min"
    assert list(info["data"]["months_5Min"]) == ["2024-03"]
    trades = pd.read_csv(folder / "trades.csv")
    assert len(trades) == 2 and set(trades["exit_reason"]) == {"stop_loss"}
    # Opened at 10:30 and checked every 5 minutes, so the stops trigger between hourly steps (:30).
    opened = pd.to_datetime(trades["opened_at"], utc=True).dt.tz_convert(NY)
    closed = pd.to_datetime(trades["closed_at"], utc=True).dt.tz_convert(NY)
    assert list(opened.dt.strftime("%H:%M")) == ["10:30", "10:30"]
    assert list(closed.dt.strftime("%H:%M")) == ["11:40", "11:40"]


# The command


def test_run_command_prints_a_summary_and_saves_the_run(cache_dir, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(f"data:\n  cache_dir: {cache_dir}\nreport:\n  output_dir: {tmp_path / 'unused'}\n")
    runner = CliRunner()
    args = ["run", str(STRATEGIES / "zero_dte_condor.py"), "--start", "2024-03-08", "--end", "2024-03-11", "-c", str(config)]
    out = runner.invoke(app, [*args, "-p", "quantity=2", "--trades", "--out", str(tmp_path / "results")])
    assert out.exit_code == 0, out.output
    assert "ZeroDteIronCondor on SPY, 2024-03-08 to 2024-03-11 (2 sessions" in out.output
    assert "quantity=2" in out.output and "fills at the step's close" in out.output
    assert "Trades      2 closed" in out.output and "Exits       stop_loss 2" in out.output
    assert "Benchmark   buy-and-hold SPY" in out.output
    assert "493/498P 504/509C" in out.output  # the trade list

    (folder,) = (tmp_path / "results").iterdir()
    assert folder.name.startswith("ZeroDteIronCondor_2024-03-08_2024-03-11_")
    assert f"Report: {folder / 'report.html'}" in out.output
    expected = {"report.html", "trades.csv", "trades.parquet", "daily.csv", "equity.parquet", "marks.parquet",
                "fills.csv", "orders.csv", "events.csv", "metrics.json", "config.yaml", "run.json", "strategy.py"}
    assert {f.name for f in folder.iterdir()} == expected
    assert not (tmp_path / "unused").exists()

    # The trade log: New York times, legs in and out, slippage and greeks at entry.
    log = pd.read_csv(folder / "trades.csv")
    assert list(log["status"]) == ["closed", "closed"] and list(log["opened_at"])[0] == "2024-03-08 10:30:00-05:00"
    assert log.loc[0, "legs"].startswith("-2 SPY240308P00498000 @ ")
    assert log.loc[0, "exit_legs"].count("SPY240308") == 4
    assert (log["slippage"] > 0).all() and log["fees"].tolist() == pytest.approx([0.8, 0.8])  # 16 contracts
    assert {"entry_delta", "entry_vega", "entry_underlying", "exit_underlying", "holding_days"} <= set(log.columns)

    # Enough to reproduce it: the config, the command, the strategy and the data it read.
    saved = Config.model_validate(yaml.safe_load((folder / "config.yaml").read_text()))
    assert saved.data.cache_dir == cache_dir
    info = json.loads((folder / "run.json").read_text())
    assert info["command"] == (f"python -m backtester run {STRATEGIES / 'zero_dte_condor.py'} --start 2024-03-08 "
                               f"--end 2024-03-11 -p quantity=2 -c {config}")
    assert info["strategy"]["parameters"]["quantity"] == 2 and info["strategy"]["parameters"]["entry_time"] == "10:30"
    assert info["period"]["sessions"] == 2 and list(info["data"]["months"]) == ["2024-03"]
    assert {k: info["data"]["vix"][k] for k in ("first", "last", "rows")} == {"first": "2024-03-07", "last": "2024-03-11",
                                                                             "rows": 3}
    assert (folder / "strategy.py").read_text() == (STRATEGIES / "zero_dte_condor.py").read_text()
    metrics = json.loads((folder / "metrics.json").read_text())
    assert metrics["trades"]["count"] == 2 and metrics["trades"]["largest_win"] is None

    page = (folder / "report.html").read_text()
    assert "<title>ZeroDteIronCondor on SPY, 2024-03-08 to 2024-03-11</title>" in page
    for chart in ("equity", "drawdown", "monthly", "delta", "vega", "pnl"):
        assert f'id="{chart}"' in page
    assert "Every trade opened at the step ending 10:30" in page  # one entry time: no chart
    assert "1Hour steps, fills at the step&#x27;s close" in page
    assert "<script src" not in page and "<link" not in page  # plotly.js is inline: it opens offline

    bad = runner.invoke(app, [*args, "-p", "width=5"])
    assert bad.exit_code == 1 and "no parameter 'width'" in bad.output
    nosave = runner.invoke(app, [*args, "--no-save", "--out", str(tmp_path / "skipped")])
    assert nosave.exit_code == 0 and "Report:" not in nosave.output and not (tmp_path / "skipped").exists()
