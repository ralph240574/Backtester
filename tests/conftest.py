from __future__ import annotations

import pytest
from fake_alpaca import FakeAlpaca
from pydantic import SecretStr

from backtester.config import AlpacaSettings, Config, Credentials, DataSettings
from backtester.data.cache import Cache
from backtester.data.client import AlpacaClient

TEST_KEY_ID = "test-key-id"
TEST_SECRET = "test-secret-value"


@pytest.fixture
def fake() -> FakeAlpaca:
    return FakeAlpaca()


@pytest.fixture
def config(tmp_path) -> Config:
    return Config(
        alpaca=AlpacaSettings(requests_per_minute=10_000_000, max_retries=3),
        data=DataSettings(cache_dir=tmp_path / "cache"),
    )


@pytest.fixture
def credentials() -> Credentials:
    return Credentials(key_id=SecretStr(TEST_KEY_ID), secret_key=SecretStr(TEST_SECRET))


@pytest.fixture
def sleeps() -> list[float]:
    return []


@pytest.fixture
def make_client(fake, credentials, config, sleeps):
    """Build a client wired to the fake. Sleeps are recorded, never taken."""

    def _make(settings: AlpacaSettings | None = None, target: FakeAlpaca | None = None) -> AlpacaClient:
        return AlpacaClient(
            credentials,
            settings or config.alpaca,
            transport=(target or fake).transport,
            sleep=sleeps.append,
            wall_clock=lambda: 995.0,
        )

    return _make


@pytest.fixture
def cache(config) -> Cache:
    return Cache(config.data.cache_dir)
