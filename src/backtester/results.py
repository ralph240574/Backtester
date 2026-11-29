"""Saving a run: one folder per backtest with the report, the trade log and
everything needed to reproduce it.

    results/PutSpread_2024-03-01_2026-11-25_20261127-153012/
        report.html     the self-contained HTML report
        trades.csv      the trade log (also trades.parquet), New York times
        daily.csv       end-of-day equity, buy-and-hold, returns and drawdown
        equity.parquet  every step: cash, equity, greeks, buy-and-hold
        fills.csv, orders.csv, events.csv, marks.parquet
        metrics.json    the report's metrics
        config.yaml     the full config the run used
        run.json        strategy, parameters, command, versions and the cached data it read
        strategy.py     a copy of the strategy file
"""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from backtester.config import Config
from backtester.data.cache import Cache
from backtester.dividends import Dividends
from backtester.splits import Splits
from backtester.engine import BacktestResult, Strategy
from backtester.metrics import Metrics, daily_returns, drawdowns, end_of_day
from backtester.report import render_report
from backtester.sessions import NY, bars_for_step

TIME_COLUMNS = ("opened_at", "closed_at", "time", "submitted_at", "filled_at")
PACKAGES = ("backtester", "pandas", "numpy", "pyarrow", "scipy", "plotly", "exchange-calendars", "pydantic")


def save_run(
    result: BacktestResult,
    strategy: Strategy,
    metrics: Metrics,
    root: Path,
    *,
    strategy_file: Path | None = None,
    requested: tuple[dt.date, dt.date] | None = None,
    seconds: float = 0.0,
    command: str | None = None,
) -> Path:
    """Write the run's folder under `root` and return its path."""
    started = dt.datetime.now(NY)
    folder = Path(root) / f"{result.strategy}_{result.start}_{result.end}_{started:%Y%m%d-%H%M%S}"
    suffix = 1
    while folder.exists():
        suffix += 1
        folder = folder.with_name(f"{folder.name.rsplit('~', 1)[0]}~{suffix}")
    folder.mkdir(parents=True)

    log = trade_log(result)
    log.to_csv(folder / "trades.csv", index=False)
    log.to_parquet(folder / "trades.parquet", index=False)
    daily_frame(result).to_csv(folder / "daily.csv", index=False)
    result.equity.to_parquet(folder / "equity.parquet", index=False)
    if not result.marks.empty:
        result.marks.to_parquet(folder / "marks.parquet", index=False)
    for name in ("fills", "orders", "events"):
        _to_ny(getattr(result, name)).to_csv(folder / f"{name}.csv", index=False)
    (folder / "metrics.json").write_text(json.dumps(metrics.to_dict(), indent=2) + "\n")
    (folder / "config.yaml").write_text(
        yaml.safe_dump(result.config.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
    )

    info = run_info(result, strategy, strategy_file=strategy_file, requested=requested, seconds=seconds,
                    command=command, started=started)
    if strategy_file is not None and Path(strategy_file).is_file():
        shutil.copyfile(strategy_file, folder / "strategy.py")
    (folder / "run.json").write_text(json.dumps(info, indent=2, default=str) + "\n")
    (folder / "report.html").write_text(render_report(result, metrics, info), encoding="utf-8")
    return folder


def trade_log(result: BacktestResult) -> pd.DataFrame:
    """Closed trades and the positions still open at the end, one row each, in New York time."""
    parts = []
    for status, frame in (("closed", result.trades), ("open", result.open_positions)):
        if not frame.empty:
            parts.append(frame.assign(status=status))
    if not parts:
        return pd.DataFrame(columns=["status", *result.trades.columns, "holding_days"])
    log = pd.concat(parts, ignore_index=True)
    opened = pd.to_datetime(log["opened_at"], utc=True)
    closed = pd.to_datetime(log["closed_at"], utc=True)
    log["holding_days"] = (closed - opened).dt.total_seconds() / 86400
    columns = ["position_id", "status", "tag", "opened_at", "closed_at", "holding_days"]
    log = log[columns + [c for c in log.columns if c not in columns]]
    return _to_ny(log)


def daily_frame(result: BacktestResult) -> pd.DataFrame:
    """End-of-day equity and buy-and-hold, with daily returns and the drawdown at the close."""
    equity = result.equity
    if equity.empty:
        return pd.DataFrame(columns=["session", "equity", "benchmark", "return", "benchmark_return", "drawdown"])
    initial = result.portfolio.initial_cash
    eod, bench = end_of_day(equity), end_of_day(equity, "benchmark")
    last = equity.groupby("session", sort=True).last()
    return pd.DataFrame({
        "session": eod.index,
        "equity": eod.round(2).to_numpy(),
        "benchmark": bench.round(2).to_numpy(),
        "return": daily_returns(eod, initial).to_numpy(),
        "benchmark_return": daily_returns(bench, initial).to_numpy(),
        "drawdown": drawdowns(eod, initial).to_numpy(),
        "cash": last["cash"].round(2).to_numpy(),
        "realized": last["realized"].round(2).to_numpy(),
        "unrealized": last["unrealized"].round(2).to_numpy(),
        "fees": last["fees"].round(2).to_numpy(),
        "dividends": last["dividends"].round(2).to_numpy(),
        "positions": last["positions"].to_numpy(),
        "shares": last["shares"].to_numpy(),
        "delta": last["delta"].round(3).to_numpy(),
        "vega": last["vega"].round(3).to_numpy(),
    })


def run_info(
    result: BacktestResult,
    strategy: Strategy,
    *,
    strategy_file: Path | None = None,
    requested: tuple[dt.date, dt.date] | None = None,
    seconds: float = 0.0,
    command: str | None = None,
    started: dt.datetime | None = None,
) -> dict[str, Any]:
    """What run.json records: enough to run the same backtest again and check the data matches."""
    started = started or dt.datetime.now(NY)
    file_info: dict[str, Any] = {}
    if strategy_file is not None and Path(strategy_file).is_file():
        path = Path(strategy_file)
        file_info = {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    sessions = int(result.equity["session"].nunique()) if not result.equity.empty else 0
    return {
        "strategy": {
            "class": type(strategy).__name__,
            **file_info,
            "parameters": {k: _plain(v) for k, v in strategy.params.items()},
        },
        "period": {
            "requested_start": str(requested[0]) if requested else str(result.start),
            "requested_end": str(requested[1]) if requested else str(result.end),
            "first_session": str(result.start),
            "last_session": str(result.end),
            "sessions": sessions,
        },
        "command": command if command is not None else " ".join(["python -m backtester", *sys.argv[1:]]),
        "started_at": started.isoformat(timespec="seconds"),
        "seconds": round(seconds, 1),
        "versions": {"python": platform.python_version(), **_versions()},
        "data": data_summary(result.config, result.underlying, result.start, result.end),
    }


def data_summary(config: Config, underlying: str, first: dt.date, last: dt.date) -> dict[str, Any]:
    """The cached months (and the intraday bar size), contracts, dividends and splits
    a run over `first`..`last` read."""
    cache = Cache(config.data.cache_dir)
    manifest = cache.load_manifest(underlying)
    lo, hi = f"{first:%Y-%m}", f"{last:%Y-%m}"
    months = {
        month: {
            "covered_from": str(entry.covered_from),
            "covered_through": str(entry.covered_through),
            "fingerprint": entry.fingerprint,
            "completed_at": entry.completed_at,
        }
        for month, entry in sorted(manifest.items())
        if lo <= month <= hi
    }
    summary: dict[str, Any] = {
        "cache_dir": str(Path(config.data.cache_dir).resolve()),
        "underlying": underlying,
        "months": months,
        "fingerprints": sorted({m["fingerprint"] for m in months.values()}),
    }
    contracts = cache.contracts_file(underlying)
    if contracts.exists():
        modified = dt.datetime.fromtimestamp(contracts.stat().st_mtime, dt.timezone.utc)
        summary["contracts"] = {"rows": pq.ParquetFile(contracts).metadata.num_rows,
                                "modified": modified.isoformat(timespec="seconds")}
    bars = bars_for_step(config.session.step)
    summary["bars"] = bars
    if bars != "30Min":
        summary[f"months_{bars}"] = {
            month: {"covered_from": str(e.covered_from), "covered_through": str(e.covered_through),
                    "fingerprint": e.fingerprint, "completed_at": e.completed_at}
            for month, e in sorted(cache.load_manifest(underlying, bars).items())
            if lo <= month <= hi
        }
    summary["dividends"] = _dividend_summary(config, cache, underlying, first, last)
    summary["splits"] = _split_summary(cache, underlying, first, last)
    vix = cache.index_file("VIX")
    if vix.exists():  # recorded whether or not the strategy read it (ctx.vix)
        modified = dt.datetime.fromtimestamp(vix.stat().st_mtime, dt.timezone.utc)
        dates = pq.read_table(vix, columns=["date"]).column("date")
        summary["vix"] = {
            "file": str(vix.resolve()),
            "first": str(pc.min(dates).as_py()),
            "last": str(pc.max(dates).as_py()),
            "rows": len(dates),
            "modified": modified.isoformat(timespec="seconds"),
        }
    return summary


def _split_summary(cache: Cache, underlying: str, first: dt.date, last: dt.date) -> dict[str, Any]:
    splits = Splits.from_cache(cache, underlying)
    inside = splits.between(underlying, first, last)
    coverage = splits.describe_coverage(underlying)
    found = ", ".join(f"{s.describe()} on {s.ex_date}" for s in inside)
    return {
        "coverage": coverage,
        "in_backtest": [{"ex_date": s.ex_date.isoformat(), "old_rate": s.old_rate, "new_rate": s.new_rate}
                        for s in inside],
        "description": (f"{found}; anything held across it was converted (see the split events)" if found
                        else "none in the backtest") + f" (from cache; {coverage})",
    }


def _dividend_summary(config: Config, cache: Cache, underlying: str, first: dt.date, last: dt.date) -> dict[str, Any]:
    if config.backtest.dividends_csv is not None:
        dividends = Dividends.from_csv(config.backtest.dividends_csv)
        source = str(config.backtest.dividends_csv)
    else:
        dividends = Dividends.from_cache(cache, underlying)
        source = "cache"
    before = first - dt.timedelta(days=1)
    amount = dividends.between(underlying, before, last)
    count = len(dividends.ex_dates(underlying, before, last))
    coverage = dividends.describe_coverage(underlying)
    return {
        "source": source,
        "coverage": coverage,
        "in_backtest": count,
        "per_share": round(amount, 6),
        "description": f"{count} cash dividend(s), {amount:.4f} a share, with ex-dates in the backtest "
                       f"(from {source}; {coverage})",
    }


def _versions() -> dict[str, str]:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _plain(value: Any) -> Any:
    if isinstance(value, dt.time):
        return value.isoformat(timespec="minutes" if not value.second and not value.microsecond else "auto")
    if isinstance(value, dt.date):
        return value.isoformat()
    return value


def _to_ny(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in TIME_COLUMNS:
        if column in out.columns:
            out[column] = pd.to_datetime(out[column], utc=True).dt.tz_convert(NY)
    return out
