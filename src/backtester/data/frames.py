"""Arrow schemas for cached data, and conversions from Alpaca's JSON."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd
import pyarrow as pa

from backtester.sessions import NY

#: One row per bar. `timestamp` is the bar's start in UTC (Alpaca's convention);
#: `date` is the New York calendar date the bar belongs to.
BAR_SCHEMA = pa.schema(
    [
        pa.field("symbol", pa.string()),
        pa.field("timestamp", pa.timestamp("ns", tz="UTC")),
        pa.field("date", pa.date32()),
        pa.field("open", pa.float64()),
        pa.field("high", pa.float64()),
        pa.field("low", pa.float64()),
        pa.field("close", pa.float64()),
        pa.field("volume", pa.int64()),
        pa.field("trade_count", pa.int64()),
        pa.field("vwap", pa.float64()),
    ]
)

#: One row per option contract. `standard` is False for adjusted contracts
#: (a different root, or a deliverable other than 100 shares).
CONTRACT_SCHEMA = pa.schema(
    [
        pa.field("symbol", pa.string()),
        pa.field("underlying_symbol", pa.string()),
        pa.field("root_symbol", pa.string()),
        pa.field("type", pa.string()),
        pa.field("style", pa.string()),
        pa.field("strike", pa.float64()),
        pa.field("expiration", pa.date32()),
        pa.field("multiplier", pa.float64()),
        pa.field("size", pa.float64()),
        pa.field("status", pa.string()),
        pa.field("standard", pa.bool_()),
    ]
)

#: One row per cash dividend, per share. Alpaca calls the amount `rate`.
DIVIDEND_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string()),
        pa.field("symbol", pa.string()),
        pa.field("ex_date", pa.date32()),
        pa.field("record_date", pa.date32()),
        pa.field("payable_date", pa.date32()),
        pa.field("amount", pa.float64()),
        pa.field("special", pa.bool_()),
    ]
)

#: Stock splits by ex-date. A 10-for-1 forward split has old_rate 1 and new_rate 10,
#: a 1-for-50 reverse split old_rate 50 and new_rate 1. `kind` is "forward" or "reverse".
SPLIT_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string()),
        pa.field("symbol", pa.string()),
        pa.field("kind", pa.string()),
        pa.field("ex_date", pa.date32()),
        pa.field("old_rate", pa.float64()),
        pa.field("new_rate", pa.float64()),
    ]
)

#: An index's daily values (VIX from Cboe), one row per date it was published.
INDEX_SCHEMA = pa.schema(
    [
        pa.field("date", pa.date32()),
        pa.field("open", pa.float64()),
        pa.field("high", pa.float64()),
        pa.field("low", pa.float64()),
        pa.field("close", pa.float64()),
    ]
)

_BAR_KEYS = {
    "t": "timestamp",
    "o": "open",
    "h": "high",
    "l": "low",
    "c": "close",
    "v": "volume",
    "n": "trade_count",
    "vw": "vwap",
}


def empty_frame(schema: pa.Schema) -> pd.DataFrame:
    return schema.empty_table().to_pandas()


def bars_to_frame(bars_by_symbol: Mapping[str, Iterable[Mapping[str, Any]]]) -> pd.DataFrame:
    """Turn Alpaca's {symbol: [bar, ...]} into a DataFrame matching BAR_SCHEMA."""
    records = [{"symbol": symbol, **bar} for symbol, bars in bars_by_symbol.items() for bar in bars]
    if not records:
        return empty_frame(BAR_SCHEMA)
    df = pd.DataFrame.from_records(records).rename(columns=_BAR_KEYS)
    for column in _BAR_KEYS.values():
        if column not in df:
            df[column] = float("nan")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="ISO8601")
    df["date"] = df["timestamp"].dt.tz_convert(NY).dt.date
    for column in ("open", "high", "low", "close", "vwap"):
        df[column] = pd.to_numeric(df[column]).astype("float64")
    for column in ("volume", "trade_count"):
        df[column] = pd.to_numeric(df[column]).fillna(0).astype("int64")
    df = df[BAR_SCHEMA.names].sort_values(["symbol", "timestamp"], kind="stable")
    return df.reset_index(drop=True)


def contracts_to_frame(records: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Turn Alpaca option contract records into a DataFrame matching CONTRACT_SCHEMA."""
    rows = []
    for record in records:
        underlying = record["underlying_symbol"]
        root = record.get("root_symbol") or underlying
        size = float(record.get("size") or 100)
        # Alpaca reports multiplier "0" for contracts that expired before 2024-04-29.
        # Treat zero or missing as unknown and use the deliverable size instead,
        # which is the multiplier for equity options.
        multiplier = float(record.get("multiplier") or 0) or size
        rows.append(
            {
                "symbol": record["symbol"],
                "underlying_symbol": underlying,
                "root_symbol": root,
                "type": record["type"],
                "style": record.get("style") or "",
                "strike": float(record["strike_price"]),
                "expiration": dt.date.fromisoformat(record["expiration_date"]),
                "multiplier": multiplier,
                "size": size,
                "status": record.get("status") or "",
                "standard": root == underlying and multiplier == 100 and size == 100,
            }
        )
    if not rows:
        return empty_frame(CONTRACT_SCHEMA)
    df = pd.DataFrame(rows, columns=CONTRACT_SCHEMA.names)
    df = df.drop_duplicates("symbol", keep="last").sort_values(["expiration", "type", "strike"], kind="stable")
    return df.reset_index(drop=True)


def dividends_to_frame(records: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Turn Alpaca cash-dividend records into a DataFrame matching DIVIDEND_SCHEMA."""
    rows = [
        {
            "id": record["id"],
            "symbol": record["symbol"],
            "ex_date": _date(record.get("ex_date")),
            "record_date": _date(record.get("record_date")),
            "payable_date": _date(record.get("payable_date")),
            "amount": float(record["rate"]),
            "special": bool(record.get("special", False)),
        }
        for record in records
        if record.get("ex_date")
    ]
    if not rows:
        return empty_frame(DIVIDEND_SCHEMA)
    df = pd.DataFrame(rows, columns=DIVIDEND_SCHEMA.names).drop_duplicates("id", keep="last")
    return df.sort_values(["ex_date", "symbol"], kind="stable").reset_index(drop=True)


def splits_to_frame(forward: Iterable[Mapping[str, Any]], reverse: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Turn Alpaca forward_splits and reverse_splits records into a DataFrame matching SPLIT_SCHEMA."""
    rows = [
        {
            "id": record["id"],
            "symbol": record["symbol"],
            "kind": kind,
            "ex_date": _date(record.get("ex_date")),
            "old_rate": float(record["old_rate"]),
            "new_rate": float(record["new_rate"]),
        }
        for kind, records in (("forward", forward), ("reverse", reverse))
        for record in records
        if record.get("ex_date")
    ]
    if not rows:
        return empty_frame(SPLIT_SCHEMA)
    df = pd.DataFrame(rows, columns=SPLIT_SCHEMA.names).drop_duplicates("id", keep="last")
    return df.sort_values(["ex_date", "symbol"], kind="stable").reset_index(drop=True)


def _date(value: str | None) -> dt.date | None:
    return dt.date.fromisoformat(value) if value else None
