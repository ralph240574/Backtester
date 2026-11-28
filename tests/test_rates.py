from __future__ import annotations

import datetime as dt
import logging

import pytest

from backtester.config import ConfigError, PricingSettings
from backtester.rates import RateCurve


def test_constant_rate():
    assert RateCurve.from_settings(PricingSettings(risk_free_rate=0.031)).rate(dt.date(2025, 1, 2)) == 0.031


def test_csv_rates_use_latest_on_or_before(tmp_path, caplog):
    path = tmp_path / "rates.csv"
    # FRED-style file: missing values written as ".".
    path.write_text("date,rate\n2024-03-01,0.0525\n2024-03-04,.\n2024-03-05,0.0520\n")
    curve = RateCurve.from_settings(PricingSettings(risk_free_rate=0.04, rates_csv=path))
    assert curve.rate(dt.date(2024, 3, 1)) == 0.0525
    assert curve.rate(dt.date(2024, 3, 4)) == 0.0525
    assert curve.rate(dt.date(2024, 3, 8)) == 0.0520
    with caplog.at_level(logging.WARNING):
        assert curve.rate(dt.date(2024, 2, 1)) == 0.04
    assert "start on 2024-03-01" in caplog.text


def test_csv_in_percent_is_rejected(tmp_path):
    path = tmp_path / "rates.csv"
    path.write_text("date,rate\n2024-03-01,5.25\n")
    with pytest.raises(ConfigError, match="decimals"):
        RateCurve.from_settings(PricingSettings(rates_csv=path))


def test_csv_needs_columns(tmp_path):
    path = tmp_path / "rates.csv"
    path.write_text("DATE,DTB3\n2024-03-01,5.25\n")
    with pytest.raises(ConfigError, match="'date' and 'rate'"):
        RateCurve.from_settings(PricingSettings(rates_csv=path))
