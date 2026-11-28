"""Performance and trade metrics for a backtest result.

- Returns, volatility, Sharpe and Sortino come from end-of-day equity (the
  last step of each session), annualized with 252 sessions a year. The first
  day's return is measured from the initial cash.
- Sharpe and Sortino use a risk-free rate of 0. The engine pays no interest on
  cash, so idle cash earns 0 here too, and the excess return over holding cash
  is the return itself.
- CAGR counts years as sessions / 252.
- Drawdowns are measured on the per-step curve, so intraday drawdowns show up.
  The running peak starts at the initial cash.
- Trade metrics use closed positions' P&L net of fees. Shares (a covered
  call's stock) aren't positions, so they're in the returns but not the trades.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from backtester.engine import BacktestResult
from backtester.sessions import NY

TRADING_DAYS = 252


@dataclass(frozen=True)
class Drawdown:
    """The deepest fall from a running peak. `recovered` is None if the curve
    never got back to the peak; `days` then runs to the end of the backtest."""

    depth: float
    peak: pd.Timestamp | None = None
    trough: pd.Timestamp | None = None
    recovered: pd.Timestamp | None = None
    days: float = 0.0
    sessions: int = 0


@dataclass(frozen=True)
class Performance:
    initial: float
    final: float
    sessions: int
    total_return: float
    cagr: float
    volatility: float
    sharpe: float
    sortino: float
    max_drawdown: Drawdown
    #: The longest time under a previous peak, in calendar days.
    longest_drawdown_days: float
    calmar: float
    best_day: float
    worst_day: float


@dataclass(frozen=True)
class TradeStats:
    count: int
    wins: int
    losses: int
    win_rate: float
    #: Gross wins over gross losses (net of fees); inf with no losing trade.
    profit_factor: float
    average: float
    average_win: float
    average_loss: float
    largest_win: float
    largest_loss: float
    average_holding: pd.Timedelta | None
    net_pnl: float
    fees: float
    slippage: float
    open_positions: int


@dataclass(frozen=True)
class Metrics:
    strategy: Performance
    benchmark: Performance
    trades: TradeStats
    #: Share of steps that ended holding an option position or shares.
    time_in_market: float

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


def compute(result: BacktestResult) -> Metrics:
    equity = result.equity
    initial = result.portfolio.initial_cash
    if equity.empty:
        empty = performance(pd.DataFrame(columns=["time", "session", "equity"]), "equity", initial)
        return Metrics(empty, empty, trade_stats(result.trades, result.open_positions), 0.0)
    held = (equity["positions"] > 0) | (equity["shares"] != 0)
    return Metrics(
        strategy=performance(equity, "equity", initial),
        benchmark=performance(equity, "benchmark", initial),
        trades=trade_stats(result.trades, result.open_positions),
        time_in_market=float(held.mean()),
    )


# Curves


def end_of_day(equity: pd.DataFrame, column: str = "equity") -> pd.Series:
    """The value at each session's last step, indexed by session date."""
    if equity.empty:
        return pd.Series(dtype=float)
    return equity.groupby("session", sort=True)[column].last().astype(float)


def daily_returns(eod: pd.Series, initial: float) -> pd.Series:
    """Session-over-session returns; the first is measured from `initial`."""
    previous = eod.shift(1)
    if not eod.empty:
        previous.iloc[0] = initial
    return eod / previous - 1


def drawdowns(values: pd.Series, initial: float) -> pd.Series:
    """Fraction below the running peak (0 at a new high, negative below it)."""
    peak = np.maximum(values.cummax().to_numpy(dtype=float), initial)
    return pd.Series(values.to_numpy(dtype=float) / peak - 1, index=values.index)


def monthly_returns(eod: pd.Series, initial: float) -> pd.DataFrame:
    """Returns by calendar month: years as rows, months 1-12 as columns. The
    first month is measured from `initial`, each later one from the month before."""
    if eod.empty:
        return pd.DataFrame(columns=range(1, 13), dtype=float)
    index = pd.DatetimeIndex(pd.to_datetime(list(eod.index)))
    month_end = pd.Series(eod.to_numpy(), index=index).groupby([index.year, index.month]).last()
    returns = daily_returns(month_end, initial)
    table = returns.unstack()
    table.index.name, table.columns.name = "year", "month"
    return table.reindex(columns=range(1, 13))


def yearly_returns(eod: pd.Series, initial: float) -> pd.Series:
    if eod.empty:
        return pd.Series(dtype=float)
    years = [d.year for d in eod.index]
    year_end = pd.Series(eod.to_numpy(), index=years).groupby(level=0).last()
    return daily_returns(year_end, initial)


# Performance


def performance(equity: pd.DataFrame, column: str, initial: float) -> Performance:
    """Return and risk metrics of one curve in `equity` (one row per step, with
    `time`, `session` and `column`)."""
    eod = end_of_day(equity, column)
    sessions = len(eod)
    if sessions == 0:
        nan = math.nan
        return Performance(initial, initial, 0, 0.0, nan, nan, nan, nan, Drawdown(0.0), 0.0, nan, nan, nan)
    final = float(eod.iloc[-1])
    returns = daily_returns(eod, initial)
    total = final / initial - 1
    years = sessions / TRADING_DAYS
    cagr = (final / initial) ** (1 / years) - 1 if final > 0 else -1.0
    std = float(returns.std(ddof=1)) if sessions > 1 else math.nan
    mean = float(returns.mean())
    volatility = std * math.sqrt(TRADING_DAYS)
    sharpe = mean / std * math.sqrt(TRADING_DAYS) if std > 0 else math.nan
    downside = math.sqrt(float((np.minimum(returns.to_numpy(), 0.0) ** 2).mean()))
    sortino = mean / downside * math.sqrt(TRADING_DAYS) if downside > 0 and sessions > 1 else math.nan
    deepest, longest = _drawdown_stats(equity, column, initial)
    calmar = cagr / -deepest.depth if deepest.depth < 0 else math.nan
    return Performance(
        initial=initial, final=final, sessions=sessions, total_return=total, cagr=cagr, volatility=volatility,
        sharpe=sharpe, sortino=sortino, max_drawdown=deepest, longest_drawdown_days=longest, calmar=calmar,
        best_day=float(returns.max()), worst_day=float(returns.min()),
    )


def _drawdown_stats(equity: pd.DataFrame, column: str, initial: float) -> tuple[Drawdown, float]:
    """The deepest drawdown on the per-step curve, and the longest time under water."""
    values = equity[column].astype(float).reset_index(drop=True)
    times = pd.DatetimeIndex(equity["time"])
    sessions = equity["session"].to_numpy()
    dd = drawdowns(values, initial).to_numpy()
    if len(dd) == 0 or dd.min() >= -1e-12:
        return Drawdown(0.0), 0.0
    level = np.maximum(values.cummax().to_numpy(), initial)
    end_time = times[-1]

    def episode(trough: int) -> tuple[int | None, int | None]:
        """Index of the peak before `trough` (None: the initial cash) and of the recovery after it."""
        peak_value = level[trough]
        before = np.flatnonzero(values.to_numpy()[: trough + 1] >= peak_value - 1e-9)
        peak = int(before[-1]) if len(before) else None
        after = np.flatnonzero(values.to_numpy()[trough:] >= peak_value - 1e-9)
        return peak, (trough + int(after[0]) if len(after) else None)

    trough = int(np.argmin(dd))
    peak, recovery = episode(trough)
    start_time = times[peak] if peak is not None else times[0]
    stop_time = times[recovery] if recovery is not None else end_time
    first = peak if peak is not None else 0
    last = recovery if recovery is not None else len(values) - 1
    deepest = Drawdown(
        depth=float(dd[trough]),
        peak=times[peak] if peak is not None else None,
        trough=times[trough],
        recovered=times[recovery] if recovery is not None else None,
        days=(stop_time - start_time).total_seconds() / 86400,
        sessions=len(set(sessions[first : last + 1])),
    )

    # Longest stretch under water: from the last step at a peak to the first step back at it.
    under = dd < -1e-12
    longest = 0.0
    i = 0
    while i < len(under):
        if not under[i]:
            i += 1
            continue
        j = i
        while j < len(under) and under[j]:
            j += 1
        begin = times[i - 1] if i > 0 else times[0]
        finish = times[j] if j < len(under) else end_time
        longest = max(longest, (finish - begin).total_seconds() / 86400)
        i = j
    return deepest, longest


# Trades


def trade_stats(trades: pd.DataFrame, open_positions: pd.DataFrame | None = None) -> TradeStats:
    closed = trades[trades["closed_at"].notna()] if not trades.empty else trades
    open_count = 0 if open_positions is None else len(open_positions)
    if closed.empty:
        nan = math.nan
        return TradeStats(0, 0, 0, nan, nan, nan, nan, nan, nan, nan, None, 0.0, 0.0, 0.0, open_count)
    net = closed["net_pnl"].astype(float)
    wins, losses = net[net > 0], net[net <= 0]
    gross_loss = -float(losses.sum())
    if gross_loss > 0:
        profit_factor = float(wins.sum()) / gross_loss
    else:
        profit_factor = math.inf if len(wins) else math.nan
    held = pd.to_datetime(closed["closed_at"], utc=True) - pd.to_datetime(closed["opened_at"], utc=True)
    return TradeStats(
        count=len(closed),
        wins=len(wins),
        losses=len(losses),
        win_rate=len(wins) / len(closed),
        profit_factor=profit_factor,
        average=float(net.mean()),
        average_win=float(wins.mean()) if len(wins) else math.nan,
        average_loss=float(losses.mean()) if len(losses) else math.nan,
        largest_win=float(wins.max()) if len(wins) else math.nan,
        largest_loss=float(losses.min()) if len(losses) else math.nan,
        average_holding=held.mean(),
        net_pnl=float(net.sum()),
        fees=float(closed["fees"].sum()),
        slippage=float(closed["slippage"].sum()) if "slippage" in closed else math.nan,
        open_positions=open_count,
    )


def entry_time_label(ts: Any) -> str:
    """A trade's entry as the New York step end it was decided at: "10:30"."""
    return f"{pd.Timestamp(ts).tz_convert(NY):%H:%M}"


def pnl_by_entry_time(trades: pd.DataFrame) -> pd.DataFrame:
    """Closed trades grouped by the New York time of the step they opened at."""
    columns = ["trades", "net_pnl", "average", "win_rate"]
    closed = trades[trades["closed_at"].notna()] if not trades.empty else trades
    if closed.empty:
        return pd.DataFrame(columns=columns, dtype=float)
    keyed = closed.assign(entry=closed["opened_at"].map(entry_time_label), won=closed["net_pnl"] > 0)
    grouped = keyed.groupby("entry", sort=True)
    table = pd.DataFrame({
        "trades": grouped.size(),
        "net_pnl": grouped["net_pnl"].sum(),
        "average": grouped["net_pnl"].mean(),
        "win_rate": grouped["won"].mean(),
    })
    table.index.name = "entry"
    return table


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, pd.Timedelta):
        return value.total_seconds() / 86400
    if isinstance(value, float) and not math.isfinite(value):
        return None if math.isnan(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    return value
