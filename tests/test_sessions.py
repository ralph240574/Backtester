from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from backtester.sessions import (
    NY,
    UTC,
    aggregate_steps,
    bars_for_step,
    is_session,
    regular_hours,
    session,
    session_close,
    session_steps,
    step_at_or_before,
)


def ny(day: str, time: str) -> pd.Timestamp:
    return pd.Timestamp(f"{day} {time}", tz=NY).tz_convert(UTC)


def ny_times(steps) -> list[tuple[str, str]]:
    return [(s.start.tz_convert(NY).strftime("%H:%M"), s.end.tz_convert(NY).strftime("%H:%M")) for s in steps]


def bars(day: str, times: list[str], symbol: str = "X", **values) -> pd.DataFrame:
    rows = []
    for i, time in enumerate(times):
        price = values.get("close", [100.0 + i] * len(times))[i]
        rows.append({
            "symbol": symbol, "timestamp": ny(day, time), "date": dt.date.fromisoformat(day),
            "open": price - 0.5, "high": price + 1, "low": price - 1, "close": price,
            "volume": values.get("volume", [10] * len(times))[i], "trade_count": 2,
            "vwap": values.get("vwap", [price] * len(times))[i],
        })
    return pd.DataFrame(rows)


def test_regular_day_steps():
    sess = session(dt.date(2024, 3, 13))
    assert not sess.early_close
    hourly = session_steps(sess, "1Hour")
    assert ny_times(hourly) == [
        ("09:30", "10:30"), ("10:30", "11:30"), ("11:30", "12:30"), ("12:30", "13:30"),
        ("13:30", "14:30"), ("14:30", "15:30"), ("15:30", "16:00"),
    ]
    assert hourly[0].is_first and hourly[-1].is_last and hourly[-1].count == 7
    half = session_steps(sess, "30Min")
    assert len(half) == 13 and ny_times(half)[-1] == ("15:30", "16:00")


def test_early_close_steps():
    sess = session(dt.date(2024, 11, 29))
    assert sess.early_close
    assert ny_times(session_steps(sess, "1Hour")) == [
        ("09:30", "10:30"), ("10:30", "11:30"), ("11:30", "12:30"), ("12:30", "13:00"),
    ]
    assert len(session_steps(sess, "30Min")) == 7
    assert session_close(dt.date(2024, 11, 29)) == ny("2024-11-29", "13:00")


@pytest.mark.parametrize(
    "before, after, utc_before, utc_after",
    [
        ("2024-03-08", "2024-03-11", "14:30", "13:30"),  # clocks spring forward on Sunday 2024-03-10
        ("2024-11-01", "2024-11-04", "13:30", "14:30"),  # and fall back on Sunday 2024-11-03
    ],
)
def test_steps_follow_dst(before, after, utc_before, utc_after):
    first_before = session_steps(session(dt.date.fromisoformat(before)), "1Hour")[0]
    first_after = session_steps(session(dt.date.fromisoformat(after)), "1Hour")[0]
    assert first_before.start.strftime("%H:%M") == utc_before
    assert first_after.start.strftime("%H:%M") == utc_after
    assert first_before.start.tz_convert(NY).strftime("%H:%M") == "09:30"
    assert first_after.start.tz_convert(NY).strftime("%H:%M") == "09:30"


def test_closed_days():
    assert not is_session(dt.date(2024, 3, 9))
    with pytest.raises(ValueError, match="not an NYSE trading day"):
        session(dt.date(2024, 12, 25))
    # Not a trading day: expiry falls back to 16:00 New York time.
    assert session_close(dt.date(2024, 3, 9)) == ny("2024-03-09", "16:00")


@pytest.mark.parametrize("day", ["2024-03-08", "2024-03-11", "2024-11-01", "2024-11-04"])
def test_regular_hours_drops_extended_bars(day):
    times = ["04:00", "07:30", "09:00", "09:30", "10:00", "15:30", "16:00", "16:30", "19:30"]
    kept = regular_hours(bars(day, times))
    assert [t.tz_convert(NY).strftime("%H:%M") for t in kept["timestamp"]] == ["09:30", "10:00", "15:30"]


def test_regular_hours_drops_bars_after_an_early_close():
    kept = regular_hours(bars("2024-11-29", ["09:30", "12:30", "13:00", "13:30"]))
    assert [t.tz_convert(NY).strftime("%H:%M") for t in kept["timestamp"]] == ["09:30", "12:30"]


def test_regular_hours_rejects_bars_off_the_half_hour():
    with pytest.raises(ValueError, match="30-minute boundary"):
        regular_hours(bars("2024-03-13", ["09:45"]))


def test_aggregate_into_hourly_steps():
    day = "2024-03-13"
    raw = bars(
        day, ["09:30", "10:00", "11:00", "15:30"],
        close=[101.0, 102.0, 103.0, 104.0], volume=[10, 30, 5, 7], vwap=[100.0, 104.0, 103.0, 104.0],
    )
    steps = aggregate_steps(regular_hours(raw), "1Hour")
    assert list(steps["step"]) == [0, 1, 6]
    first = steps.iloc[0]
    assert (first["open"], first["high"], first["low"], first["close"]) == (100.5, 103.0, 100.0, 102.0)
    assert first["volume"] == 40 and first["trade_count"] == 4
    assert first["vwap"] == pytest.approx((100 * 10 + 104 * 30) / 40)
    assert first["start"] == ny(day, "09:30") and first["end"] == ny(day, "10:30")
    assert first["last_bar_end"] == ny(day, "10:30")
    # Step 1 (10:30-11:30) only traded in its second half; 10:30 has no bar.
    second = steps.iloc[1]
    assert second["open"] == 102.5 and second["close"] == 103.0
    assert second["last_bar_end"] == ny(day, "11:30")
    last = steps.iloc[2]
    assert last["start"] == ny(day, "15:30") and last["end"] == ny(day, "16:00")


def test_aggregate_last_bar_end_marks_the_last_trade():
    steps = aggregate_steps(regular_hours(bars("2024-03-13", ["10:30"])), "1Hour")
    assert steps.iloc[0]["end"] == ny("2024-03-13", "11:30")
    assert steps.iloc[0]["last_bar_end"] == ny("2024-03-13", "11:00")


def test_aggregate_30min_steps_keep_every_bar():
    raw = bars("2024-03-13", ["09:30", "10:00", "10:30"])
    steps = aggregate_steps(regular_hours(raw), "30Min")
    assert list(steps["step"]) == [0, 1, 2]
    assert list(steps["close"]) == list(raw["close"])


def test_aggregate_early_close_last_step_ends_at_one():
    steps = aggregate_steps(regular_hours(bars("2024-11-29", ["12:30"])), "1Hour")
    assert steps.iloc[0]["step"] == 3 and steps.iloc[0]["end"] == ny("2024-11-29", "13:00")


def test_aggregate_needs_regular_hours():
    with pytest.raises(ValueError, match="regular_hours"):
        aggregate_steps(bars("2024-03-13", ["09:00"]), "1Hour")


def test_aggregate_empty():
    out = aggregate_steps(regular_hours(bars("2024-03-13", ["08:00"])), "1Hour")
    assert out.empty and "last_bar_end" in out.columns


def test_step_at_or_before():
    # Mid-step snaps back to the step that last ended.
    step = step_at_or_before(ny("2024-03-11", "11:45"), "1Hour")
    assert step.day == dt.date(2024, 3, 11) and step.index == 1 and step.end == ny("2024-03-11", "11:30")
    # Exactly at a step end counts as that step.
    assert step_at_or_before(ny("2024-03-11", "10:30"), "1Hour").index == 0
    # Before the first step ends: the previous session's last step.
    previous = step_at_or_before(ny("2024-03-11", "10:29"), "1Hour")
    assert previous.day == dt.date(2024, 3, 8) and previous.is_last and previous.end == ny("2024-03-08", "16:00")
    # A weekend maps to Friday's close.
    assert step_at_or_before(ny("2024-03-09", "12:00"), "1Hour").end == ny("2024-03-08", "16:00")
    # 30-minute steps.
    assert step_at_or_before(ny("2024-03-11", "10:00"), "30Min").end == ny("2024-03-11", "10:00")


def test_step_at_or_before_rejects_naive_times():
    with pytest.raises(ValueError, match="no timezone"):
        step_at_or_before(dt.datetime(2024, 3, 11, 10, 30), "1Hour")


# 5-minute bars


def test_steps_shorter_than_30_minutes_use_5_minute_bars():
    assert [bars_for_step(s) for s in ("5Min", "10Min", "15Min", "30Min", "1Hour")] == [
        "5Min", "5Min", "5Min", "30Min", "30Min",
    ]
    regular, early = session(dt.date(2024, 3, 13)), session(dt.date(2024, 11, 29))
    assert len(session_steps(regular, "5Min")) == 78 and len(session_steps(regular, "15Min")) == 26
    # The early close cuts the day at 13:00: 42 five-minute steps, the last one 12:55-13:00.
    steps = session_steps(early, "5Min")
    assert len(steps) == 42 and ny_times(steps[-1:]) == [("12:55", "13:00")]


def test_aggregate_5_minute_bars_into_15_minute_steps():
    day = "2024-03-13"
    raw = bars(day, ["09:30", "09:35", "09:40", "09:45", "15:55"], close=[101.0, 102.0, 103.0, 104.0, 105.0])
    steps = aggregate_steps(regular_hours(raw, "5Min"), "15Min", "5Min")
    assert list(steps["step"]) == [0, 1, 25]
    first = steps.iloc[0]
    assert first["close"] == 103.0 and first["end"] == ny(day, "09:45")
    assert first["last_bar_end"] == ny(day, "09:45")
    second = steps.iloc[1]
    assert second["close"] == 104.0 and second["last_bar_end"] == ny(day, "09:50")  # its only bar is 9:45-9:50
    assert steps.iloc[2]["end"] == ny(day, "16:00")
    # 5-minute steps keep every bar; 30-minute steps can be built from them too.
    assert list(aggregate_steps(regular_hours(raw, "5Min"), "5Min", "5Min")["close"]) == list(raw["close"])
    assert list(aggregate_steps(regular_hours(raw, "5Min"), "30Min", "5Min")["close"]) == [104.0, 105.0]


def test_5_minute_bars_are_checked_and_cut_at_the_close():
    with pytest.raises(ValueError, match="5-minute boundary"):
        regular_hours(bars("2024-03-13", ["09:32"]), "5Min")
    kept = regular_hours(bars("2024-11-29", ["12:50", "12:55", "13:00"]), "5Min")  # early close at 13:00
    assert list(kept["timestamp"]) == [ny("2024-11-29", "12:50"), ny("2024-11-29", "12:55")]
    with pytest.raises(ValueError, match="5Min steps can't be built from 30Min bars"):
        aggregate_steps(regular_hours(bars("2024-03-13", ["09:30"])), "5Min")
