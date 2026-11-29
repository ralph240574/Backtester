"""VIX: parsing and downloading Cboe's file, which closes a session can see, and ctx.vix."""

from __future__ import annotations

import datetime as dt
import logging

import httpx
import pytest
from fake_cboe import REDIRECTED_URL, FakeCboe, cboe_csv
from market_fixture import build_market_cache
from typer.testing import CliRunner

from backtester.cli import app
from backtester.config import Config
from backtester.data.cache import Cache
from backtester.data.market import DataNotCachedError, MarketData
from backtester.engine import Backtest, Context, Strategy
from backtester.vix import Vix, VixDownloadError, fetch_vix, parse_cboe_csv

# Thanksgiving 2024: NYSE is closed on Thursday 11-28, but Cboe's file has a row for it.
TUE, WED, THANKSGIVING, FRI = (dt.date(2024, 11, d) for d in (26, 27, 28, 29))
MON = dt.date(2024, 12, 2)
HOLIDAY_WEEK = {TUE: 14.0, WED: 15.0, THANKSGIVING: 99.0, FRI: 16.0}


# Parsing and downloading


def test_parse_reads_cboe_layout_sorted_by_date():
    text = "DATE,OPEN,HIGH,LOW,CLOSE\n01/03/2024,13.2,14.2,13.1,14.04\n01/02/2024,13.21,14.23,13.1,13.2\n"
    frame = parse_cboe_csv(text)
    assert list(frame.columns) == ["date", "open", "high", "low", "close"]
    assert list(frame["date"]) == [dt.date(2024, 1, 2), dt.date(2024, 1, 3)]
    assert list(frame["close"]) == [13.2, 14.04]


@pytest.mark.parametrize(
    "text, message",
    [
        ("DATE,OPEN,HIGH,LOW\n01/02/2024,1,2,0.5\n", "has no CLOSE column"),
        ("DATE,OPEN,HIGH,LOW,CLOSE\n", "has no rows"),
        ("DATE,OPEN,HIGH,LOW,CLOSE\n01/02/2024,1,2,0.5,1\n2024-01-03,1,2,0.5,1\n", "line 3 has an unreadable"),
        ("DATE,OPEN,HIGH,LOW,CLOSE\n01/02/2024,1,2,0.5,0\n", "line 2 has an unreadable"),
        ("DATE,OPEN,HIGH,LOW,CLOSE\n01/02/2024,1,2,0.5,1\n01/02/2024,1,2,0.5,1\n", "2024-01-02 more than once"),
    ],
)
def test_parse_rejects_unreadable_files(text, message):
    with pytest.raises(ValueError, match=message):
        parse_cboe_csv(text)


def test_fetch_follows_cboes_redirect():
    cboe = FakeCboe(cboe_csv(HOLIDAY_WEEK))
    frame = fetch_vix(transport=cboe.transport)
    assert list(frame["close"]) == [14.0, 15.0, 99.0, 16.0]
    assert str(cboe.requests[-1].url) == REDIRECTED_URL
    assert cboe.requests[0].headers["User-Agent"] == "backtester"


def test_fetch_reports_http_and_network_errors():
    with pytest.raises(VixDownloadError, match="HTTP 403"):
        fetch_vix(transport=FakeCboe("", status=403).transport)

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    with pytest.raises(VixDownloadError, match="ConnectError"):
        fetch_vix(transport=httpx.MockTransport(refuse))


def test_download_vix_command_saves_the_file_and_says_what_changed(tmp_path, monkeypatch):
    config = tmp_path / "c.yaml"
    config.write_text(f"data:\n  cache_dir: {tmp_path / 'cache'}\n")
    files = iter([cboe_csv({TUE: 14.0, WED: 15.0}), cboe_csv(HOLIDAY_WEEK)])
    monkeypatch.setattr("backtester.cli.fetch_vix", lambda: parse_cboe_csv(next(files)))
    runner = CliRunner()

    out = runner.invoke(app, ["download-vix", "-c", str(config)])
    assert out.exit_code == 0, out.output
    assert "VIX: 2 daily values from 2024-11-26 to 2024-11-27 (last close 15.00)" in out.output

    out = runner.invoke(app, ["download-vix", "-c", str(config)])
    assert out.exit_code == 0, out.output
    assert "The cached file went through 2024-11-27; 2 new day(s)." in out.output
    assert "Backtests skip 1 day NYSE was closed (Cboe's holiday sessions, most recently 2024-11-28)." in out.output
    cached = Cache(tmp_path / "cache").index_values("VIX")
    assert list(cached["date"]) == list(HOLIDAY_WEEK)  # the file keeps the holiday row


# Which closes a session sees


def test_a_session_sees_the_previous_sessions_close_not_a_holiday_row():
    vix = Vix(parse_cboe_csv(cboe_csv(HOLIDAY_WEEK)))
    assert vix.skipped_days == [THANKSGIVING]
    # Friday after Thanksgiving: Wednesday's close, not the holiday's 99 or Friday's own.
    assert vix.closes_before(FRI).to_dict() == {WED: 15.0}
    assert vix.closes_before(FRI, 2).to_dict() == {TUE: 14.0, WED: 15.0}
    assert vix.closes_before(MON).to_dict() == {FRI: 16.0}
    # Any time of day: the date is all that matters.
    assert vix.closes_before(WED).to_dict() == {TUE: 14.0}


def test_stale_or_short_data_raises_with_the_command():
    vix = Vix(parse_cboe_csv(cboe_csv(HOLIDAY_WEEK)), source="VIX.parquet")
    with pytest.raises(DataNotCachedError, match=r"ends on 2024-11-29, but 2024-12-03 needs the close of 2024-12-02\. "
                                                 r"Run `python -m backtester download-vix` to update it"):
        vix.closes_before(dt.date(2024, 12, 3))
    with pytest.raises(DataNotCachedError, match="starts on 2024-11-26, so 2024-11-29 doesn't have 3 close"):
        vix.closes_before(FRI, 3)


def test_a_missing_session_warns_once_and_uses_the_older_close(caplog):
    vix = Vix(parse_cboe_csv(cboe_csv({TUE: 14.0, FRI: 16.0})))
    with caplog.at_level(logging.WARNING, logger="backtester.vix"):
        assert vix.closes_before(FRI).to_dict() == {TUE: 14.0}
        assert vix.closes_before(FRI).to_dict() == {TUE: 14.0}
    assert [r.getMessage() for r in caplog.records] == [
        "The VIX data has no close for 2024-11-27; using 2024-11-26's (14.00) on 2024-11-29."
    ]


def test_nothing_cached_names_the_command(tmp_path):
    with pytest.raises(DataNotCachedError, match="No VIX data is cached .* download-vix"):
        Vix.from_cache(Cache(tmp_path))


# ctx.vix in a backtest


class RecordVix(Strategy):
    underlying = "SPY"

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.seen: dict[str, tuple[float, list[float]]] = {}

    def on_bar(self, ctx: Context) -> None:
        self.seen[f"{ctx.time_ny:%a %H:%M}"] = (ctx.vix, list(ctx.vix_history(2)))


def test_ctx_vix_is_the_previous_sessions_close_at_every_step(tmp_path):
    root = tmp_path / "cache"
    config = Config.model_validate({"data": {"cache_dir": str(root)}})
    cache = build_market_cache(root, config)
    fri, mon = dt.date(2024, 3, 8), dt.date(2024, 3, 11)
    # Saturday's row stands in for a holiday row; Monday's close (16:15) must never show on Monday.
    closes = {dt.date(2024, 3, 6): 13.0, dt.date(2024, 3, 7): 14.0, fri: 15.0, dt.date(2024, 3, 9): 999.0, mon: 16.0}
    cache.write_index("VIX", parse_cboe_csv(cboe_csv(closes)))
    strategy = RecordVix()
    Backtest(strategy, config, fri, mon, market=MarketData(cache, config)).run()
    assert len(strategy.seen) == 14
    for when, (vix, history) in strategy.seen.items():
        if when.startswith("Fri"):
            assert (vix, history) == (14.0, [13.0, 14.0]), when
        else:
            assert (vix, history) == (15.0, [14.0, 15.0]), when


def test_ctx_vix_without_the_file_stops_the_backtest(tmp_path):
    root = tmp_path / "cache"
    config = Config.model_validate({"data": {"cache_dir": str(root)}})
    cache = build_market_cache(root, config)
    with pytest.raises(DataNotCachedError, match="download-vix"):
        Backtest(RecordVix(), config, dt.date(2024, 3, 8), dt.date(2024, 3, 8), market=MarketData(cache, config)).run()

