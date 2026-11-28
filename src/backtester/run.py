"""Loading a strategy from a Python file and summing up its backtest: the `run` command."""

from __future__ import annotations

import ast
import datetime as dt
import importlib.util
import math
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from backtester.config import ConfigError
from backtester.engine import BacktestResult, Strategy
from backtester.metrics import Drawdown, Metrics, compute
from backtester.report import describe_execution
from backtester.sessions import NY

_TRUE = {"true", "yes", "on", "1"}
_FALSE = {"false", "no", "off", "0"}


def load_strategy_class(path: Path, name: str | None = None) -> type[Strategy]:
    """Import `path` and return the Strategy subclass defined in it: the only
    one, or the one called `name`."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Strategy file not found: {path}")
    module_name = "backtester_strategy_" + re.sub(r"\W", "_", path.stem)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ConfigError(f"Can't import {path} as Python.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    found = {
        obj.__name__: obj
        for obj in vars(module).values()
        if isinstance(obj, type) and issubclass(obj, Strategy) and obj.__module__ == module_name
    }
    if name is not None:
        if name not in found:
            raise ConfigError(f"{path} has no Strategy subclass {name!r}; it has {', '.join(found) or 'none'}.")
        return found[name]
    if len(found) != 1:
        if not found:
            raise ConfigError(f"{path} defines no subclass of backtester.engine.Strategy.")
        raise ConfigError(f"{path} defines {', '.join(found)}; pick one with --strategy.")
    return next(iter(found.values()))


def parse_params(cls: type[Strategy], pairs: list[str]) -> dict[str, Any]:
    """Turn NAME=VALUE strings into parameter overrides, converted to the type
    of each parameter's default."""
    known = cls.parameters()
    params: dict[str, Any] = {}
    for pair in pairs:
        name, sep, text = pair.partition("=")
        name = name.strip()
        if not sep or not name:
            raise ConfigError(f"Parameters look like NAME=VALUE, got {pair!r}.")
        if name not in known:
            raise ConfigError(f"{cls.__name__} has no parameter {name!r}; its parameters are {', '.join(known)}.")
        params[name] = _coerce(name, text.strip(), known[name])
    return params


def _coerce(name: str, text: str, default: Any) -> Any:
    try:
        if isinstance(default, bool):
            if text.lower() in _TRUE | _FALSE:
                return text.lower() in _TRUE
            raise ValueError
        if isinstance(default, int):
            return int(text)
        if isinstance(default, float):
            return float(text)
        if isinstance(default, dt.time):
            return dt.time.fromisoformat(text)
        if isinstance(default, dt.date):
            return dt.date.fromisoformat(text)
        if isinstance(default, str):
            return text
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return text
    except ValueError:
        raise ConfigError(f"Parameter {name} takes a {type(default).__name__} like {default!r}, got {text!r}.") from None


def format_run(result: BacktestResult, strategy: Strategy, seconds: float, metrics: Metrics | None = None) -> str:
    metrics = metrics or compute(result)
    p = result.portfolio
    m, b, t = metrics.strategy, metrics.benchmark, metrics.trades
    params = ", ".join(f"{k}={_show(v)}" for k, v in strategy.params.items())
    pnl = result.pnl
    lines = [
        f"{strategy.name} on {result.underlying}, {result.start} to {result.end} ({m.sessions} sessions, {seconds:.0f}s)",
        f"  Parameters  {params}",
        f"  Execution   {describe_execution(result.config)}",
        "",
        f"  Equity      {p.initial_cash:,.2f} -> {result.final_equity:,.2f}",
        f"  P&L         {pnl:+,.2f} ({pnl / p.initial_cash:+.2%}): realized {p.realized:+,.2f}, "
        f"unrealized {p.unrealized:+,.2f}, fees {-p.fees:+,.2f}, dividends {p.dividends:+,.2f}",
        f"  Returns     CAGR {_pct(m.cagr)}, volatility {_pct(m.volatility, False)}, Sharpe {_num(m.sharpe)}, "
        f"Sortino {_num(m.sortino)}, Calmar {_num(m.calmar)}",
        f"  Drawdown    {_drawdown(m.max_drawdown)}; longest under water {_days(m.longest_drawdown_days)}",
        f"  Benchmark   buy-and-hold {result.underlying} {_pct(b.total_return)} (CAGR {_pct(b.cagr)}), "
        f"Sharpe {_num(b.sharpe)}, max drawdown {_pct(b.max_drawdown.depth)}",
    ]
    if t.count == 0:
        lines.append("  Trades      none closed")
    else:
        lines.append(
            f"  Trades      {t.count} closed, {t.wins} won ({t.win_rate:.0%}); average {t.average:+,.2f} "
            f"(wins {_signed(t.average_win)}, losses {_signed(t.average_loss)}); profit factor {_num(t.profit_factor)}; "
            f"held {_days(t.average_holding.total_seconds() / 86400)} on average"
        )
        closed = result.trades[result.trades["closed_at"].notna()]
        lines.append(f"  Exits       {_counts(closed['exit_reason'])}")
    if not result.open_positions.empty:
        lines.append(f"  Open        {len(result.open_positions)} position(s) at the end, marked at the last step")
    if not result.orders.empty:
        lines.append(f"  Orders      {_counts(result.orders['status'])}")
    settled = result.events[result.events["kind"].isin(["exercise", "assignment", "early_assignment", "expired",
                                                         "cash_settlement"])]
    if not settled.empty:
        lines.append(f"  Expiration  {_counts(settled['kind'])} (legs)")
    if not result.marks.empty:
        model = (result.marks["source"] == "model").mean()
        lines.append(f"  Marks       {model:.1%} of leg marks were model prices (the leg didn't trade that step)")
    return "\n".join(lines)


def format_trades(result: BacktestResult) -> str:
    if result.trades.empty:
        return "No trades."
    t = result.trades
    table = pd.DataFrame({
        "opened": t["opened_at"].map(_ny),
        "closed": t["closed_at"].map(_ny),
        "tag": t["tag"],
        "entry": t["entry_value"].map(lambda v: f"{v:+,.2f}"),
        "net P&L": t["net_pnl"].map(lambda v: f"{v:+,.2f}"),
        "exit": t["exit_reason"].fillna("open"),
    })
    return table.to_string(index=False)


def _ny(ts: Any) -> str:
    return "" if ts is None or pd.isna(ts) else f"{pd.Timestamp(ts).tz_convert(NY):%Y-%m-%d %H:%M}"


def _show(value: Any) -> str:
    if isinstance(value, dt.time):
        return f"{value:%H:%M}"
    return f"{value:g}" if isinstance(value, float) else str(value)


def _pct(x: float, signed: bool = True) -> str:
    if not math.isfinite(x):
        return "n/a"
    return f"{x:+.2%}" if signed else f"{x:.2%}"


def _num(x: float) -> str:
    if math.isinf(x):
        return "inf"
    return f"{x:.2f}" if math.isfinite(x) else "n/a"


def _signed(x: float) -> str:
    return f"{x:+,.2f}" if math.isfinite(x) else "n/a"


def _days(days: float) -> str:
    if not math.isfinite(days) or days <= 0:
        return "none"
    return f"{days:,.1f} days" if days >= 2 else f"{days * 24:,.1f} hours"


def _drawdown(dd: Drawdown) -> str:
    if dd.depth >= 0 or dd.trough is None:
        return "none"
    start = _ny(dd.peak)[:10] if dd.peak is not None else "the start"
    end = f"recovered {_ny(dd.recovered)[:10]}" if dd.recovered is not None else "not recovered"
    return f"max {dd.depth:.2%} from {start}, low {_ny(dd.trough)[:10]}, {end} ({_days(dd.days)})"


def _counts(values: pd.Series) -> str:
    return ", ".join(f"{name} {count}" for name, count in values.value_counts().items())
