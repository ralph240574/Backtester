"""Local Parquet cache for downloaded Alpaca data.

Layout, one folder per underlying:

    <cache_dir>/SPY/
        contracts.parquet              every contract seen, active and expired
        dividends.parquet              cash dividends by ex-date
        splits.parquet                 forward and reverse stock splits by ex-date
        manifest.json                  which months are complete, and with which settings,
                                       which months also have 5-minute bars, and which
                                       ex-dates the dividends and splits cover
        stock_bars_1Day/2024-03.parquet
        stock_bars_30Min/2024-03.parquet
        option_bars_1Day/2024-03.parquet
        option_bars_30Min/2024-03.parquet
        stock_bars_5Min/2024-03.parquet    only for months downloaded with --bars 5Min
        option_bars_5Min/2024-03.parquet

    <cache_dir>/indexes/VIX.parquet    VIX's daily values from Cboe (download-vix)

Bar files are partitioned by underlying and month. Every downloaded month has the
daily and 30-minute files ("months" in the manifest); 5-minute bars are an add-on
for the same contract-days ("months_5Min"), each entry recording the fingerprint
of the 30-minute month it was built on. Expiration, strike and type
live in contracts.parquet and join on `symbol`: SPY lists expirations every
weekday, so a file per expiration would mean thousands of tiny files.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from backtester.data.frames import (
    BAR_SCHEMA,
    CONTRACT_SCHEMA,
    DIVIDEND_SCHEMA,
    INDEX_SCHEMA,
    SPLIT_SCHEMA,
    empty_frame,
)

CACHE_SCHEMA_VERSION = 1

DATASETS: dict[str, pa.Schema] = {
    "stock_bars_1Day": BAR_SCHEMA,
    "stock_bars_30Min": BAR_SCHEMA,
    "option_bars_1Day": BAR_SCHEMA,
    "option_bars_30Min": BAR_SCHEMA,
    "stock_bars_5Min": BAR_SCHEMA,
    "option_bars_5Min": BAR_SCHEMA,
}


def manifest_section(bars: str) -> str:
    """The manifest section listing months downloaded with `bars` intraday bars."""
    return "months" if bars == "30Min" else f"months_{bars}"


@dataclass
class MonthEntry:
    """A month that finished downloading: its date coverage, the settings
    fingerprint it was downloaded with, and what it cost."""

    fingerprint: str
    covered_from: dt.date
    covered_through: dt.date
    completed_at: str
    stats: dict[str, float] = field(default_factory=dict)

    def covers(self, fingerprint: str, start: dt.date, end: dt.date) -> bool:
        return self.fingerprint == fingerprint and self.covered_from <= start and self.covered_through >= end

    def to_json(self) -> dict[str, Any]:
        return {
            "fingerprint": self.fingerprint,
            "covered_from": self.covered_from.isoformat(),
            "covered_through": self.covered_through.isoformat(),
            "completed_at": self.completed_at,
            "stats": self.stats,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> MonthEntry:
        return cls(
            fingerprint=data["fingerprint"],
            covered_from=dt.date.fromisoformat(data["covered_from"]),
            covered_through=dt.date.fromisoformat(data["covered_through"]),
            completed_at=data.get("completed_at", ""),
            stats=dict(data.get("stats", {})),
        )


@dataclass(frozen=True)
class ExDateCoverage:
    """The ex-dates cached dividends or splits are complete for, and when they were fetched."""

    covered_from: dt.date
    covered_through: dt.date
    fetched_at: str = ""

    def covers(self, start: dt.date, end: dt.date) -> bool:
        return self.covered_from <= start and self.covered_through >= end

    def to_json(self) -> dict[str, Any]:
        return {
            "covered_from": self.covered_from.isoformat(),
            "covered_through": self.covered_through.isoformat(),
            "fetched_at": self.fetched_at,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> ExDateCoverage:
        return cls(
            covered_from=dt.date.fromisoformat(data["covered_from"]),
            covered_through=dt.date.fromisoformat(data["covered_through"]),
            fetched_at=data.get("fetched_at", ""),
        )


class Cache:
    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    def underlying_dir(self, underlying: str) -> Path:
        return self.root / underlying.upper()

    # Bars

    def month_file(self, underlying: str, dataset: str, month: str) -> Path:
        _check_dataset(dataset)
        return self.underlying_dir(underlying) / dataset / f"{month}.parquet"

    def months(self, underlying: str, dataset: str) -> list[str]:
        _check_dataset(dataset)
        folder = self.underlying_dir(underlying) / dataset
        return sorted(path.stem for path in folder.glob("*.parquet"))

    def write_month(self, underlying: str, dataset: str, month: str, frame: pd.DataFrame) -> int:
        """Replace one month of a dataset. Returns the file size in bytes."""
        table = pa.Table.from_pandas(frame, schema=DATASETS[dataset], preserve_index=False)
        path = self.month_file(underlying, dataset, month)
        _write_table_atomic(table, path)
        return path.stat().st_size

    def read(
        self,
        underlying: str,
        dataset: str,
        start: dt.date | None = None,
        end: dt.date | None = None,
    ) -> pd.DataFrame:
        """Read cached bars, optionally limited to New York dates from start to end."""
        months = self.months(underlying, dataset)
        if start is not None:
            months = [m for m in months if m >= f"{start:%Y-%m}"]
        if end is not None:
            months = [m for m in months if m <= f"{end:%Y-%m}"]
        frames = [pq.read_table(self.month_file(underlying, dataset, m)).to_pandas() for m in months]
        frames = [frame for frame in frames if not frame.empty]
        if not frames:
            return empty_frame(DATASETS[dataset])
        df = pd.concat(frames, ignore_index=True)
        if start is not None:
            df = df[df["date"] >= start]
        if end is not None:
            df = df[df["date"] <= end]
        return df.reset_index(drop=True)

    # Contracts

    def contracts_file(self, underlying: str) -> Path:
        return self.underlying_dir(underlying) / "contracts.parquet"

    def contracts(self, underlying: str) -> pd.DataFrame:
        path = self.contracts_file(underlying)
        if not path.exists():
            return empty_frame(CONTRACT_SCHEMA)
        return pq.read_table(path).to_pandas()

    def upsert_contracts(self, underlying: str, frame: pd.DataFrame) -> int:
        """Merge contracts into the cache, newest record winning. Returns the total count."""
        existing = self.contracts(underlying)
        parts = [part for part in (existing, frame) if not part.empty]
        merged = pd.concat(parts, ignore_index=True) if parts else empty_frame(CONTRACT_SCHEMA)
        merged = merged.drop_duplicates("symbol", keep="last")
        merged = merged.sort_values(["expiration", "type", "strike"], kind="stable").reset_index(drop=True)
        table = pa.Table.from_pandas(merged, schema=CONTRACT_SCHEMA, preserve_index=False)
        _write_table_atomic(table, self.contracts_file(underlying))
        return len(merged)

    # Dividends

    def dividends_file(self, underlying: str) -> Path:
        return self.underlying_dir(underlying) / "dividends.parquet"

    def dividends(self, underlying: str) -> pd.DataFrame:
        path = self.dividends_file(underlying)
        if not path.exists():
            return empty_frame(DIVIDEND_SCHEMA)
        return pq.read_table(path).to_pandas()

    def dividend_coverage(self, underlying: str) -> ExDateCoverage | None:
        section = self._manifest_payload(underlying).get("dividends")
        return ExDateCoverage.from_json(section) if section else None

    def write_dividends(self, underlying: str, frame: pd.DataFrame, coverage: ExDateCoverage) -> None:
        """Replace the cached dividends with `frame`, complete for the ex-dates in `coverage`."""
        table = pa.Table.from_pandas(frame, schema=DIVIDEND_SCHEMA, preserve_index=False)
        _write_table_atomic(table, self.dividends_file(underlying))
        payload = self._manifest_payload(underlying)
        payload["dividends"] = coverage.to_json()
        self._write_manifest_payload(underlying, payload)

    # Splits

    def splits_file(self, underlying: str) -> Path:
        return self.underlying_dir(underlying) / "splits.parquet"

    def splits(self, underlying: str) -> pd.DataFrame:
        path = self.splits_file(underlying)
        if not path.exists():
            return empty_frame(SPLIT_SCHEMA)
        return pq.read_table(path).to_pandas()

    def split_coverage(self, underlying: str) -> ExDateCoverage | None:
        section = self._manifest_payload(underlying).get("splits")
        return ExDateCoverage.from_json(section) if section else None

    def write_splits(self, underlying: str, frame: pd.DataFrame, coverage: ExDateCoverage) -> None:
        """Replace the cached splits with `frame`, complete for the ex-dates in `coverage`."""
        table = pa.Table.from_pandas(frame, schema=SPLIT_SCHEMA, preserve_index=False)
        _write_table_atomic(table, self.splits_file(underlying))
        payload = self._manifest_payload(underlying)
        payload["splits"] = coverage.to_json()
        self._write_manifest_payload(underlying, payload)

    # Indexes (not from Alpaca)

    def index_file(self, name: str) -> Path:
        """Where an index's daily values live: indexes/VIX.parquet, beside the
        underlyings' folders (no ticker is called INDEXES)."""
        return self.root / "indexes" / f"{name.upper()}.parquet"

    def index_values(self, name: str) -> pd.DataFrame | None:
        """The cached daily values of index `name`, or None if it was never downloaded."""
        path = self.index_file(name)
        if not path.exists():
            return None
        return pq.read_table(path).to_pandas()

    def write_index(self, name: str, frame: pd.DataFrame) -> None:
        """Replace the cached daily values of index `name` with `frame`."""
        table = pa.Table.from_pandas(frame, schema=INDEX_SCHEMA, preserve_index=False)
        _write_table_atomic(table, self.index_file(name))

    # Manifest

    def manifest_file(self, underlying: str) -> Path:
        return self.underlying_dir(underlying) / "manifest.json"

    def load_manifest(self, underlying: str, bars: str = "30Min") -> dict[str, MonthEntry]:
        """Months downloaded with 30-minute bars (the base download), or, with
        bars="5Min", the months that also have 5-minute bars."""
        months = self._manifest_payload(underlying).get(manifest_section(bars), {})
        return {month: MonthEntry.from_json(entry) for month, entry in months.items()}

    def save_manifest(self, underlying: str, entries: dict[str, MonthEntry], bars: str = "30Min") -> None:
        payload = self._manifest_payload(underlying)
        payload[manifest_section(bars)] = {month: entries[month].to_json() for month in sorted(entries)}
        self._write_manifest_payload(underlying, payload)

    def _manifest_payload(self, underlying: str) -> dict[str, Any]:
        """The manifest's JSON, or {} when there's none or it's from another schema version."""
        path = self.manifest_file(underlying)
        if not path.exists():
            return {}
        data = json.loads(path.read_text())
        return data if data.get("schema_version") == CACHE_SCHEMA_VERSION else {}

    def _write_manifest_payload(self, underlying: str, payload: dict[str, Any]) -> None:
        path = self.manifest_file(underlying)
        path.parent.mkdir(parents=True, exist_ok=True)
        ordered = {"schema_version": CACHE_SCHEMA_VERSION, "months": payload.get("months", {})}
        ordered.update({key: value for key, value in payload.items() if key not in ordered})
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(ordered, indent=2) + "\n")
        os.replace(tmp, path)


def _check_dataset(dataset: str) -> None:
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}; expected one of {sorted(DATASETS)}")


def _write_table_atomic(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)
