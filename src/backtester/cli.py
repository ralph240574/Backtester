"""Command line: `python -m backtester download ...`, `download-vix`, `summary`, `chain` and `run`."""

from __future__ import annotations

import datetime as dt
import enum
import logging
import shlex
import time
from pathlib import Path
from typing import Annotated, Optional

import typer

from backtester.config import ConfigError, load_config, load_credentials, validate_date_range
from backtester.data.cache import Cache
from backtester.data.client import AlpacaClient, AlpacaError
from backtester.data.download import Downloader
from backtester.data.market import NOTES, DataNotCachedError, MarketData
from backtester.data.summary import estimate_full_range, format_report, format_summary, summarize
from backtester.engine import Backtest, SplitError
from backtester.metrics import compute
from backtester.results import save_run
from backtester.run import format_run, format_trades, load_strategy_class, parse_params
from backtester.sessions import NY
from backtester.vix import Vix, VixDownloadError, fetch_vix

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Backtest options strategies on Alpaca data.")

ConfigOption = Annotated[
    Optional[Path],
    typer.Option("--config", "-c", help="YAML config. Defaults to config/default.yaml if it exists."),
]
UnderlyingOption = Annotated[str, typer.Option("--underlying", "-u", help="Underlying symbol.")]


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format="%(message)s", force=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def _fail(exc: Exception) -> None:
    typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1)


class BarsChoice(str, enum.Enum):
    m30 = "30Min"
    m5 = "5Min"


class StepChoice(str, enum.Enum):
    m5 = "5Min"
    m10 = "10Min"
    m15 = "15Min"
    m30 = "30Min"
    h1 = "1Hour"


StepOption = Annotated[
    Optional[StepChoice],
    typer.Option(help="Decision step, overriding session.step. 5Min, 10Min and 15Min need 5-minute bars "
                      "(download --bars 5Min)."),
]


def _with_step(cfg, step: StepChoice | None):
    """The config with session.step replaced by `step`, if given."""
    if step is None:
        return cfg
    return cfg.model_copy(update={"session": cfg.session.model_copy(update={"step": step.value})})


@app.command()
def download(
    start: Annotated[dt.datetime, typer.Option(formats=["%Y-%m-%d"], help="First day, YYYY-MM-DD.")],
    end: Annotated[dt.datetime, typer.Option(formats=["%Y-%m-%d"], help="Last day, YYYY-MM-DD.")],
    underlying: UnderlyingOption = "SPY",
    config: ConfigOption = None,
    force: Annotated[bool, typer.Option(help="Download months again even if cached.")] = False,
    bars: Annotated[
        BarsChoice,
        typer.Option(help="Intraday bars: 30Min (always downloaded), or 5Min to add 5-minute bars too."),
    ] = BarsChoice.m30,
    verbose: Annotated[bool, typer.Option(help="Debug logging.")] = False,
) -> None:
    """Download contracts and daily + 30-minute bars (and 5-minute bars with --bars 5Min) into the local cache."""
    _setup_logging(verbose)
    try:
        cfg = load_config(config)
        first, last = validate_date_range(start.date(), end.date())
        credentials = load_credentials()
        cache = Cache(cfg.data.cache_dir)
        with AlpacaClient(credentials, cfg.alpaca) as client:
            report = Downloader(client, cache, cfg).download(underlying, first, last, force=force, bars=bars.value)
    except (ConfigError, AlpacaError) as exc:
        _fail(exc)
    except KeyboardInterrupt:
        typer.echo("\nStopped. Months that finished are cached; run the same command to resume.")
        raise typer.Exit(code=130)

    typer.echo("")
    typer.echo(format_report(report))
    typer.echo("")
    cache_summary = summarize(cache, underlying)
    typer.echo(format_summary(cache_summary, estimate_full_range(cache_summary)))


@app.command("download-vix")
def download_vix(
    config: ConfigOption = None,
    verbose: Annotated[bool, typer.Option(help="Debug logging.")] = False,
) -> None:
    """Download VIX's daily open, high, low and close from Cboe (free, 1990 on) into the cache.

    Alpaca has no index levels. Strategies read the closes as ctx.vix; run it
    again to bring the file up to date (it replaces the whole file).
    """
    _setup_logging(verbose)
    try:
        cfg = load_config(config)
        cache = Cache(cfg.data.cache_dir)
        before = cache.index_values("VIX")
        frame = fetch_vix()
        cache.write_index("VIX", frame)
    except (ConfigError, VixDownloadError, ValueError) as exc:
        _fail(exc)
    typer.echo(format_vix_download(frame, before, cache.index_file("VIX")))


def format_vix_download(frame, before, path: Path) -> str:
    last = frame.iloc[-1]
    lines = [f"VIX: {len(frame):,} daily values from {frame['date'].iloc[0]} to {last['date']} "
             f"(last close {last['close']:.2f}), from Cboe, saved to {path}."]
    if before is not None and not before.empty:
        added = int((frame["date"] > before["date"].max()).sum())
        lines.append(f"The cached file went through {before['date'].max()}; {added:,} new day(s).")
    skipped = Vix(frame).skipped_days
    if skipped:
        days = "day" if len(skipped) == 1 else "days"
        lines.append(f"Backtests skip {len(skipped)} {days} NYSE was closed (Cboe's holiday sessions, most recently "
                     f"{skipped[-1]}).")
    return "\n".join(lines)


@app.command()
def summary(underlying: UnderlyingOption = "SPY", config: ConfigOption = None) -> None:
    """Show what's cached and estimate the cost of the full date range."""
    try:
        cfg = load_config(config)
    except ConfigError as exc:
        _fail(exc)
    cache_summary = summarize(Cache(cfg.data.cache_dir), underlying)
    typer.echo(format_summary(cache_summary, estimate_full_range(cache_summary)))


@app.command()
def chain(
    at: Annotated[str, typer.Option("--at", help='New York time, "YYYY-MM-DD HH:MM" (a bare date means 16:00).')],
    underlying: UnderlyingOption = "SPY",
    dte: Annotated[int, typer.Option(help="Show the expiration nearest this many days out.")] = 30,
    expiration: Annotated[
        Optional[dt.datetime], typer.Option(formats=["%Y-%m-%d"], help="Show this expiration instead.")
    ] = None,
    strikes: Annotated[int, typer.Option(help="Strikes to show on each side of the money.")] = 8,
    step: StepOption = None,
    config: ConfigOption = None,
    verbose: Annotated[bool, typer.Option(help="Debug logging.")] = False,
) -> None:
    """Print the option chain as of a time, from the cache (no network)."""
    _setup_logging(verbose)
    try:
        cfg = _with_step(load_config(config), step)
        when = _parse_ny_time(at)
        market = MarketData(Cache(cfg.data.cache_dir), cfg)
        frame = market.get_chain(underlying, when)
        steps = market.steps(frame.attrs["session"])
    except (ConfigError, DataNotCachedError, ValueError) as exc:
        _fail(exc)
    typer.echo(format_chain(frame, len(steps), dte=dte, expiration=expiration.date() if expiration else None, strikes=strikes))


@app.command()
def run(
    strategy_file: Annotated[Path, typer.Argument(help="Python file with a Strategy subclass, e.g. strategies/put_spread.py.")],
    start: Annotated[dt.datetime, typer.Option(formats=["%Y-%m-%d"], help="First day, YYYY-MM-DD.")],
    end: Annotated[dt.datetime, typer.Option(formats=["%Y-%m-%d"], help="Last day, YYYY-MM-DD.")],
    strategy: Annotated[
        Optional[str], typer.Option("--strategy", "-s", help="Class to run, if the file defines several.")
    ] = None,
    param: Annotated[
        Optional[list[str]],
        typer.Option("--param", "-p", help="Override a strategy parameter: NAME=VALUE. Repeatable."),
    ] = None,
    step: StepOption = None,
    config: ConfigOption = None,
    trades: Annotated[bool, typer.Option(help="List every trade.")] = False,
    verbose: Annotated[bool, typer.Option(help="Log each rejection, exit, settlement and skipped entry.")] = False,
    out: Annotated[
        Optional[Path], typer.Option(help="Folder for the run's results (default: report.output_dir, results/).")
    ] = None,
    save: Annotated[bool, typer.Option(help="Write the report, trade log and run files.")] = True,
) -> None:
    """Backtest a strategy on cached data (no network) and write its report."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(message)s", force=True)
    try:
        cfg = _with_step(load_config(config), step)
        cls = load_strategy_class(strategy_file, strategy)
        instance = cls(**parse_params(cls, param or []))
        typer.echo(f"Running {instance.name} on {instance.underlying.upper()} from {start:%Y-%m-%d} to {end:%Y-%m-%d}...")
        started = time.monotonic()
        result = Backtest(instance, cfg, start.date(), end.date()).run()
    except (ConfigError, DataNotCachedError, SplitError) as exc:
        _fail(exc)
    seconds = time.monotonic() - started
    metrics = compute(result)
    typer.echo("")
    typer.echo(format_run(result, instance, seconds, metrics))
    if trades:
        typer.echo("")
        typer.echo(format_trades(result))
    if save:
        folder = save_run(
            result, instance, metrics, out or cfg.report.output_dir, strategy_file=strategy_file,
            requested=(start.date(), end.date()), seconds=seconds,
            command=_run_command(strategy_file, start, end, strategy, param or [], config, step),
        )
        typer.echo("")
        typer.echo(f"Report: {folder / 'report.html'}")
        typer.echo(f"Trade log and run files: {folder}")


def _run_command(
    strategy_file: Path,
    start: dt.datetime,
    end: dt.datetime,
    name: str | None,
    params: list[str],
    config: Path | None,
    step: StepChoice | None = None,
) -> str:
    """The `run` command that repeats this backtest (without output options)."""
    parts = ["python -m backtester run", shlex.quote(str(strategy_file)), f"--start {start:%Y-%m-%d}", f"--end {end:%Y-%m-%d}"]
    if name:
        parts.append(f"-s {shlex.quote(name)}")
    parts += [f"-p {shlex.quote(p)}" for p in params]
    if step is not None:
        parts.append(f"--step {step.value}")
    if config is not None:
        parts.append(f"-c {shlex.quote(str(config))}")
    return " ".join(parts)


def _parse_ny_time(text: str) -> dt.datetime:
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d"):
        try:
            parsed = dt.datetime.strptime(text.strip(), fmt)
        except ValueError:
            continue
        if fmt == "%Y-%m-%d":
            parsed = parsed.replace(hour=16)
        return parsed.replace(tzinfo=NY)
    raise ValueError(f'Can\'t read time {text!r}; use "YYYY-MM-DD HH:MM" in New York time.')


def format_chain(
    frame, step_count: int, *, dte: int = 30, expiration: dt.date | None = None, strikes: int = 8
) -> str:
    """Calls and puts side by side for one expiration, around the money."""
    attrs = frame.attrs
    as_of = attrs["as_of"].tz_convert(NY)
    spot = attrs["underlying_price"]
    lines = [
        f"{attrs['underlying']} chain as of {as_of:%Y-%m-%d %H:%M} ET "
        f"(end of step {attrs['step'] + 1} of {step_count}), underlying {spot:.2f}",
        f"Rate {attrs['rate']:.2%}, dividend yield {attrs['dividend_yield']:.2%}; "
        f"{len(frame):,} contracts have traded so far this session.",
    ]
    if frame.empty:
        lines.append("No option bars yet.")
        return "\n".join(lines)
    expirations = sorted(frame["expiration"].unique())
    if expiration is None:
        target = attrs["session"] + dt.timedelta(days=dte)
        expiration = min(expirations, key=lambda e: (abs((e - target).days), e))
    elif expiration not in expirations:
        lines.append(f"No bars for expiration {expiration} yet. Expirations with bars: {', '.join(map(str, expirations[:12]))}...")
        return "\n".join(lines)
    rows = frame[frame["expiration"] == expiration]
    all_strikes = sorted(rows["strike"].unique())
    if spot == spot:  # not NaN
        center = min(range(len(all_strikes)), key=lambda i: abs(all_strikes[i] - spot))
        all_strikes = all_strikes[max(0, center - strikes) : center + strikes + 1]
    calls = rows[rows["type"] == "call"].set_index("strike")
    puts = rows[rows["type"] == "put"].set_index("strike")
    days = (expiration - attrs["session"]).days
    bar_words = {"30Min": "30-minute", "5Min": "5-minute"}.get(attrs.get("bars", "30Min"), "intraday")
    lines += ["", f"Expiration {expiration} ({days} DTE). 'last' is when the last {bar_words} bar with trades ended.", ""]
    side = f"{'close':>8}{'volume':>8}{'last':>7}{'iv':>8}{'delta':>8}"
    lines.append(f"{'calls':^39}{'':12}{'puts':^39}")
    lines.append(f"{side}  {'strike':^8}  {side}")
    for strike in all_strikes:
        lines.append(f"{_chain_cells(calls, strike)}  {strike:^8g}  {_chain_cells(puts, strike)}")
    shown = set(rows["note"][rows["strike"].isin(all_strikes)]) - {""}
    if shown:
        lines.append("")
        lines += [f"  {_SHORT_NOTES[n]:<8} {NOTES[n]}" for n in sorted(shown)]
    return "\n".join(lines)


_SHORT_NOTES = {
    "stale": "stale",
    "expiring": "expiry",
    "below_intrinsic": "<intrin",
    "no_underlying": "no spot",
    "no_solution": "no IV",
}


def _chain_cells(side, strike: float) -> str:
    if strike not in side.index:
        return " " * 39
    row = side.loc[strike]
    last = row["last_bar_end"].tz_convert(NY).strftime("%H:%M")
    if row["iv"] == row["iv"]:
        iv, delta = f"{row['iv']:.1%}", f"{row['delta']:+.3f}"
    else:
        iv, delta = _SHORT_NOTES.get(row["note"], "-"), ""
    return f"{row['close']:>8.2f}{int(row['volume']):>8,}{last:>7}{iv:>8}{delta:>8}"
