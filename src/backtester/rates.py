"""Risk-free rates: a constant from config, optionally overridden by a CSV of daily rates."""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import pandas as pd

from backtester.config import ConfigError, PricingSettings

log = logging.getLogger(__name__)


class RateCurve:
    """Annual risk-free rate (decimal) by date. With a series, each day uses the
    latest rate on or before it; days before the series start fall back to the
    constant, with a warning."""

    def __init__(self, default: float, series: pd.Series | None = None, source: str = "config") -> None:
        self.default = float(default)
        self.source = source
        self._series = series.sort_index() if series is not None and not series.empty else None
        self._warned = False

    @classmethod
    def from_settings(cls, settings: PricingSettings) -> RateCurve:
        if settings.rates_csv is None:
            return cls(settings.risk_free_rate)
        return cls(settings.risk_free_rate, read_rates_csv(settings.rates_csv), source=str(settings.rates_csv))

    def rate(self, day: dt.date) -> float:
        if self._series is None:
            return self.default
        ts = pd.Timestamp(day)
        i = int(self._series.index.searchsorted(ts, side="right")) - 1
        if i < 0:
            if not self._warned:
                log.warning(
                    "Rates in %s start on %s; using the constant %.4f for earlier days such as %s.",
                    self.source, self._series.index[0].date(), self.default, day,
                )
                self._warned = True
            return self.default
        return float(self._series.iloc[i])


def read_rates_csv(path: Path) -> pd.Series:
    """Read a CSV with `date` and `rate` columns (rate as a decimal, e.g. 0.0525)."""
    if not path.exists():
        raise ConfigError(f"Rates file not found: {path}")
    df = pd.read_csv(path)
    missing = {"date", "rate"} - set(df.columns)
    if missing:
        raise ConfigError(f"{path} needs columns 'date' and 'rate'; missing {sorted(missing)}.")
    rates = pd.to_numeric(df["rate"], errors="coerce")
    dates = pd.to_datetime(df["date"], errors="coerce")
    series = pd.Series(rates.to_numpy(), index=pd.DatetimeIndex(dates)).dropna()
    series = series[series.index.notna()]
    if series.empty:
        raise ConfigError(f"{path} has no usable rates.")
    if series.abs().max() > 1:
        raise ConfigError(
            f"{path} has rates above 1 (max {series.max():g}). Rates must be decimals, "
            "e.g. 0.0525 for 5.25%; divide percent values by 100."
        )
    return series[~series.index.duplicated(keep="last")]
