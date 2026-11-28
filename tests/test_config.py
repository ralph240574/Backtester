from __future__ import annotations

import datetime as dt

import pytest

from backtester.config import (
    ConfigError,
    load_config,
    load_credentials,
    validate_date_range,
)

TODAY = dt.date(2026, 11, 26)


def test_rejects_start_before_february_2024():
    with pytest.raises(ConfigError, match="February 2024"):
        validate_date_range(dt.date(2024, 1, 31), dt.date(2024, 3, 1), today=TODAY)


def test_rejects_end_before_start():
    with pytest.raises(ConfigError, match="before start"):
        validate_date_range(dt.date(2024, 3, 2), dt.date(2024, 3, 1), today=TODAY)


def test_clamps_end_to_yesterday():
    assert validate_date_range(dt.date(2026, 11, 1), dt.date(2026, 12, 31), today=TODAY) == (
        dt.date(2026, 11, 1),
        dt.date(2026, 11, 25),
    )


def test_rejects_start_with_no_complete_data():
    with pytest.raises(ConfigError, match="no complete data"):
        validate_date_range(TODAY, TODAY, today=TODAY)


def test_loads_yaml_and_rejects_unknown_keys(tmp_path):
    good = tmp_path / "good.yaml"
    good.write_text("universe:\n  dte_max: 45\n  strike_band: 0.1\n")
    cfg = load_config(good)
    assert cfg.universe.dte_max == 45 and cfg.universe.strike_band == 0.1
    assert cfg.alpaca.stock_feed == "sip"

    bad = tmp_path / "bad.yaml"
    bad.write_text("universe:\n  dte_maxx: 45\n")
    with pytest.raises(ConfigError, match="dte_maxx"):
        load_config(bad)


def test_rejects_dte_min_above_dte_max(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("universe:\n  dte_min: 10\n  dte_max: 5\n")
    with pytest.raises(ConfigError, match="dte_min"):
        load_config(path)


def test_default_config_file_matches_defaults():
    from pathlib import Path

    from backtester.config import Config

    shipped = load_config(Path(__file__).parent.parent / "config" / "default.yaml")
    assert shipped == Config()


def test_missing_credentials_name_the_variables(monkeypatch, tmp_path):
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    with pytest.raises(ConfigError, match="APCA_API_KEY_ID, APCA_API_SECRET_KEY"):
        load_credentials(tmp_path / "missing.env")


def test_credentials_from_env_file_stay_secret(monkeypatch, tmp_path):
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("APCA_API_KEY_ID=abc123\nAPCA_API_SECRET_KEY=shh-very-secret\n")
    creds = load_credentials(env_file)
    assert creds.secret_key.get_secret_value() == "shh-very-secret"
    assert "shh-very-secret" not in repr(creds) and "shh-very-secret" not in str(creds)
