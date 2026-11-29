"""Settings from YAML, Alpaca credentials from the environment, and date-range checks."""

from __future__ import annotations

import datetime as dt
import logging
import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, model_validator

from backtester.sessions import NY

log = logging.getLogger(__name__)

#: Alpaca's historical options data starts in February 2024.
EARLIEST_OPTIONS_DATE = dt.date(2024, 2, 1)
DEFAULT_CONFIG_PATH = Path("config/default.yaml")
DEFAULT_ENV_FILE = Path(".env")


class ConfigError(ValueError):
    """A setting, date range or credential is missing or invalid."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AlpacaSettings(_Section):
    trading_base_url: str = "https://paper-api.alpaca.markets"
    data_base_url: str = "https://data.alpaca.markets"
    stock_feed: Literal["sip", "iex"] = "sip"
    requests_per_minute: float = Field(190, gt=0)
    max_retries: int = Field(5, ge=0)
    timeout_seconds: float = Field(30, gt=0)


class DataSettings(_Section):
    cache_dir: Path = Path("data/cache")


class UniverseSettings(_Section):
    dte_min: int = Field(0, ge=0)
    dte_max: int = Field(90, ge=0)
    strike_band: float = Field(0.15, gt=0, lt=1)
    include_expired: bool = True
    standard_only: bool = True

    @model_validator(mode="after")
    def _check_dte(self) -> UniverseSettings:
        if self.dte_min > self.dte_max:
            raise ValueError(f"dte_min ({self.dte_min}) is greater than dte_max ({self.dte_max})")
        return self


class SessionSettings(_Section):
    #: 30Min and 1Hour steps use the cache's 30-minute bars; 5Min, 10Min and 15Min its 5-minute bars.
    step: Literal["5Min", "10Min", "15Min", "30Min", "1Hour"] = "1Hour"


class PricingSettings(_Section):
    model: Literal["bsm"] = "bsm"
    risk_free_rate: float = 0.04
    rates_csv: Path | None = None
    dividend_yields: dict[str, float] = Field(default_factory=lambda: {"SPY": 0.012})
    default_dividend_yield: float = 0.0
    min_time_to_expiry_minutes: float = Field(15, ge=0)
    max_trade_age_minutes: float = Field(30, ge=0)
    iv_min: float = Field(0.001, gt=0)
    iv_max: float = Field(5.0, gt=0)

    @model_validator(mode="after")
    def _check_iv_bounds(self) -> PricingSettings:
        if self.iv_min >= self.iv_max:
            raise ValueError(f"iv_min ({self.iv_min}) must be below iv_max ({self.iv_max})")
        return self

    def dividend_yield(self, underlying: str) -> float:
        return self.dividend_yields.get(underlying.upper(), self.default_dividend_yield)


class BacktestSettings(_Section):
    initial_cash: float = Field(100_000, gt=0)
    #: CSV of cash dividends with columns underlying, ex_date, amount (per share).
    #: It replaces the dividends download fetched into the cache.
    dividends_csv: Path | None = None


class SlippageSettings(_Section):
    """Slippage per share, always against the trade. Option slippage is `fixed`
    (quoted price units, so 0.03 is $3 a contract), `percent` of the price, or
    the larger (`max`) or smaller (`min`) of the two."""

    model: Literal["fixed", "percent", "max", "min"] = "max"
    fixed: float = Field(0.03, ge=0)
    percent: float = Field(0.01, ge=0)
    stock_fixed: float = Field(0.01, ge=0)
    #: Model-priced fills (execution.missing_bar: model) pay this multiple of the slippage.
    model_price_multiplier: float = Field(2.0, ge=1)


class ExecutionSettings(_Section):
    fill_price: Literal["close", "next_open", "next_vwap"] = "close"
    #: Let next_open / next_vwap orders from a session's last step fill in the next session.
    overnight_fills: bool = False
    #: A contract with no bar in the fill step: reject the order, or fill at the model price.
    missing_bar: Literal["reject", "model"] = "reject"
    min_volume: int = Field(1, ge=0)
    min_trade_count: int = Field(1, ge=0)
    #: Cap an order's size at this fraction of each leg's bar volume (None: no cap).
    max_volume_fraction: float | None = Field(None, gt=0, le=1)
    slippage: SlippageSettings = Field(default_factory=SlippageSettings)
    option_commission: float = Field(0.0, ge=0)
    option_fees: float = Field(0.05, ge=0)
    stock_commission: float = Field(0.0, ge=0)


class MarginSettings(_Section):
    #: Allow short options with undefined risk (uncovered calls), reserving the
    #: CBOE naked requirement instead of rejecting them.
    naked_options: bool = False
    naked_pct: float = Field(0.20, gt=0, le=1)
    naked_min_pct: float = Field(0.10, gt=0, le=1)


class SettlementSettings(_Section):
    #: Underlyings whose options settle in cash instead of shares.
    cash_settled: list[str] = Field(default_factory=lambda: ["SPX", "XSP", "NDX", "RUT", "VIX"])
    #: Assign short in-the-money calls at the close before an ex-dividend date when
    #: their time value is below the dividend (needs dividend data).
    early_assignment: bool = False


class ReportSettings(_Section):
    #: Each `run` writes a folder here with the HTML report, trade log, config and data summary.
    output_dir: Path = Path("results")


class Config(_Section):
    alpaca: AlpacaSettings = Field(default_factory=AlpacaSettings)
    data: DataSettings = Field(default_factory=DataSettings)
    universe: UniverseSettings = Field(default_factory=UniverseSettings)
    session: SessionSettings = Field(default_factory=SessionSettings)
    pricing: PricingSettings = Field(default_factory=PricingSettings)
    backtest: BacktestSettings = Field(default_factory=BacktestSettings)
    execution: ExecutionSettings = Field(default_factory=ExecutionSettings)
    margin: MarginSettings = Field(default_factory=MarginSettings)
    settlement: SettlementSettings = Field(default_factory=SettlementSettings)
    report: ReportSettings = Field(default_factory=ReportSettings)


def load_config(path: Path | None = None) -> Config:
    """Load a YAML config. With no path, use config/default.yaml if it exists, else defaults."""
    if path is None:
        if not DEFAULT_CONFIG_PATH.exists():
            return Config()
        path = DEFAULT_CONFIG_PATH
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    try:
        return Config.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid config in {path}:\n{exc}") from exc


class Credentials(BaseModel):
    """Alpaca API keys. SecretStr keeps them out of reprs and logs."""

    key_id: SecretStr
    secret_key: SecretStr


def load_credentials(env_file: Path | None = DEFAULT_ENV_FILE) -> Credentials:
    """Read APCA_API_KEY_ID / APCA_API_SECRET_KEY from the environment or a .env file."""
    if env_file is not None and env_file.exists():
        load_dotenv(env_file, override=False)
    key_id = os.environ.get("APCA_API_KEY_ID", "").strip()
    secret_key = os.environ.get("APCA_API_SECRET_KEY", "").strip()
    missing = [
        name
        for name, value in (("APCA_API_KEY_ID", key_id), ("APCA_API_SECRET_KEY", secret_key))
        if not value
    ]
    if missing:
        raise ConfigError(
            f"Missing Alpaca credentials: {', '.join(missing)}. Set them in your shell "
            "or in a .env file in the project folder (copy .env.example)."
        )
    return Credentials(key_id=SecretStr(key_id), secret_key=SecretStr(secret_key))


def latest_complete_day(today: dt.date | None = None) -> dt.date:
    """The most recent day whose data is complete: yesterday in New York."""
    today = today or dt.datetime.now(NY).date()
    return today - dt.timedelta(days=1)


def validate_date_range(
    start: dt.date, end: dt.date, *, today: dt.date | None = None
) -> tuple[dt.date, dt.date]:
    """Reject ranges Alpaca can't serve and clamp the end to the latest complete day."""
    if start < EARLIEST_OPTIONS_DATE:
        raise ConfigError(
            f"Alpaca's historical options data starts in February 2024, so a backtest "
            f"can't start on {start}. Use {EARLIEST_OPTIONS_DATE} or later."
        )
    if end < start:
        raise ConfigError(f"End date {end} is before start date {start}.")
    latest = latest_complete_day(today)
    if start > latest:
        raise ConfigError(f"Start date {start} has no complete data yet. The latest complete day is {latest}.")
    if end > latest:
        log.warning("End date %s is not complete yet; using %s instead.", end, latest)
        end = latest
    return start, end
