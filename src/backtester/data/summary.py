"""What's in the cache, and how long the full date range would take to download."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.parquet as pq

from backtester.config import EARLIEST_OPTIONS_DATE, latest_complete_day
from backtester.data.cache import DATASETS, Cache, ExDateCoverage, MonthEntry
from backtester.data.download import DownloadReport
from backtester.sessions import trading_days


@dataclass
class DatasetSummary:
    name: str
    months: list[str]
    rows: int
    bytes: int


@dataclass
class CacheSummary:
    underlying: str
    folder: Path
    datasets: list[DatasetSummary]
    contracts: int
    contracts_expired: int
    months: dict[str, MonthEntry]
    dividends: int = 0
    dividend_total: float = 0.0
    dividend_coverage: ExDateCoverage | None = None
    #: "10-for-1 on 2024-06-10" for each cached split.
    splits: list[str] = field(default_factory=list)
    split_coverage: ExDateCoverage | None = None
    #: Months that also have 5-minute bars, for the 30-minute download they were built on.
    months_5min: dict[str, MonthEntry] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not self.months and all(d.rows == 0 for d in self.datasets)


@dataclass
class Estimate:
    start: dt.date
    end: dt.date
    trading_days: int
    sample_trading_days: int
    requests: int
    seconds: float
    bytes: int


def summarize(cache: Cache, underlying: str) -> CacheSummary:
    underlying = underlying.upper()
    datasets = []
    for name in DATASETS:
        months = cache.months(underlying, name)
        files = [cache.month_file(underlying, name, m) for m in months]
        datasets.append(
            DatasetSummary(
                name=name,
                months=months,
                rows=sum(pq.ParquetFile(path).metadata.num_rows for path in files),
                bytes=sum(path.stat().st_size for path in files),
            )
        )
    contracts = cache.contracts(underlying)
    dividends = cache.dividends(underlying)
    splits = cache.splits(underlying)
    months = cache.load_manifest(underlying)
    return CacheSummary(
        underlying=underlying,
        folder=cache.underlying_dir(underlying),
        datasets=datasets,
        contracts=len(contracts),
        contracts_expired=int((contracts["status"] == "inactive").sum()),
        months=months,
        dividends=len(dividends),
        dividend_total=float(dividends["amount"].sum()),
        dividend_coverage=cache.dividend_coverage(underlying),
        splits=[f"{r.new_rate:g}-for-{r.old_rate:g} on {r.ex_date}" for r in splits.itertuples()],
        split_coverage=cache.split_coverage(underlying),
        months_5min={
            month: entry for month, entry in cache.load_manifest(underlying, "5Min").items()
            if month in months and months[month].fingerprint == entry.fingerprint
        },
    )


def estimate_full_range(
    summary: CacheSummary,
    *,
    start: dt.date = EARLIEST_OPTIONS_DATE,
    end: dt.date | None = None,
) -> Estimate | None:
    """Scale the cached months' cost per trading day up to start..end.
    Returns None when nothing has been downloaded yet."""
    end = end or latest_complete_day()
    sample_days = sum(int(e.stats.get("trading_days", 0)) for e in summary.months.values())
    if sample_days == 0:
        return None
    total_days = len(trading_days(start, end))
    scale = total_days / sample_days

    def total(key: str) -> float:
        return sum(float(e.stats.get(key, 0)) for e in summary.months.values()) * scale

    return Estimate(
        start=start,
        end=end,
        trading_days=total_days,
        sample_trading_days=sample_days,
        requests=round(total("requests")),
        seconds=total("seconds"),
        bytes=round(total("bytes")),
    )


def format_report(report: DownloadReport) -> str:
    lines = [f"Download for {report.underlying}"]
    for result in report.months:
        span = result.span
        if result.skipped:
            lines.append(f"  {span.month}  already cached")
        else:
            stats = result.stats
            lines.append(
                f"  {span.month}  {span.start} to {span.end}: {int(stats['requests']):,} requests "
                f"in {human_duration(stats['seconds'])}, "
                f"{int(stats['bars_option_30Min']):,} 30-minute option bars"
            )
        if result.fine_skipped:
            lines.append(f"  {span.month}  5-minute bars already cached")
        elif result.fine_skipped is False:
            stats = result.fine_stats
            lines.append(
                f"  {span.month}  5-minute bars: {int(stats['requests']):,} requests "
                f"in {human_duration(stats['seconds'])}, {int(stats['bars_option_5Min']):,} 5-minute option bars"
            )
    return "\n".join(lines)


def format_summary(summary: CacheSummary, estimate: Estimate | None) -> str:
    if summary.is_empty:
        return f"No data cached for {summary.underlying} in {summary.folder}."
    lines = [f"Cache for {summary.underlying} in {summary.folder}", ""]
    lines.append(f"  {'Dataset':<20}{'Months':>8}{'Rows':>14}{'Size':>12}")
    for d in summary.datasets:
        if d.months or not d.name.endswith("_5Min"):
            lines.append(f"  {d.name:<20}{len(d.months):>8}{d.rows:>14,}{human_bytes(d.bytes):>12}")
    active = summary.contracts - summary.contracts_expired
    lines.append("")
    lines.append(f"  Contracts: {summary.contracts:,} ({active:,} active, {summary.contracts_expired:,} expired)")
    coverage = summary.dividend_coverage
    if coverage is None:
        lines.append("  Dividends: not downloaded")
    else:
        lines.append(
            f"  Dividends: {summary.dividends} cash dividend{'' if summary.dividends == 1 else 's'} "
            f"({summary.dividend_total:.4f} a share) "
            f"with ex-dates from {coverage.covered_from} to {coverage.covered_through}"
        )
    coverage = summary.split_coverage
    if coverage is None:
        lines.append("  Splits: not downloaded")
    else:
        found = ", ".join(summary.splits) if summary.splits else "none"
        lines.append(f"  Splits: {found}, with ex-dates from {coverage.covered_from} to {coverage.covered_through}")

    if summary.months:
        lines.append("")
        fine = summary.months_5min
        header = f"  {'Month':<9}{'Covered':<26}{'Requests':>10}{'Time':>10}{'30-min bars':>14}"
        lines.append(header + (f"{'5-min bars':>14}" if fine else ""))
        for month, entry in sorted(summary.months.items()):
            stats = entry.stats
            covered = f"{entry.covered_from} to {entry.covered_through}"
            row = (
                f"  {month:<9}{covered:<26}{int(stats.get('requests', 0)):>10,}"
                f"{human_duration(stats.get('seconds', 0)):>10}{int(stats.get('bars_option_30Min', 0)):>14,}"
            )
            if fine:
                five = fine.get(month)
                row += f"{int(five.stats.get('bars_option_5Min', 0)):>14,}" if five else f"{'-':>14}"
            lines.append(row)
        if fine:
            lines.append(f"  5-minute bars: {len(fine)} of {len(summary.months)} months "
                         "(download --bars 5Min adds them; '-' has none)")

    if estimate is not None and estimate.sample_trading_days >= estimate.trading_days:
        lines.append("")
        lines.append(
            f"  The full range, {estimate.start} to {estimate.end} "
            f"({estimate.trading_days:,} trading days), is cached."
        )
    elif estimate is not None:
        lines.append("")
        lines.append(
            f"  Estimate for the full range, {estimate.start} to {estimate.end} "
            f"({estimate.trading_days:,} trading days), scaled from {estimate.sample_trading_days} cached days:"
        )
        lines.append(f"    Requests  ~{estimate.requests:,}")
        lines.append(f"    Time      ~{human_duration(estimate.seconds)} at the pace measured so far")
        lines.append(f"    Disk      ~{human_bytes(estimate.bytes)}")
        lines.append("  This is a straight-line scale-up; busier periods will cost more.")
    return "\n".join(lines)


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def human_duration(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m {int(seconds % 60):02d}s"
    return f"{seconds / 3600:.1f} h"
