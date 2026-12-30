"""Tests for features/loader.py: which bars count as the trading day.

New York changes its clocks in March and November and UTC does not. A window fixed in UTC is therefore right for
only part of the year, so these tests cover winter, summer and the days around each change.
"""

import pandas as pd
import pytest

from features.config import BARS_PER_SESSION, DEFAULT_CONFIG, merge_config, validate_config
from features.loader import filter_regular_session
from research import baseline_barrier_logit, eda_barrier_base_rate, pnl_barrier_strategy, pnl_double_barrier


def extended_hours_day(date: str) -> pd.DataFrame:
    """5-minute bars from 4:00 to 20:00 New York time, stamped in UTC like the raw files."""
    new_york = pd.date_range(f"{date} 04:00", f"{date} 19:55", freq="5min", tz="America/New_York")
    return pd.DataFrame({"timestamp": new_york.tz_convert("UTC"), "close": 100.0})


@pytest.mark.parametrize("date", [
    "2024-01-16",  # winter
    "2024-07-16",  # summer
    "2024-03-08", "2024-03-11",  # last trading day before and first after the March change
    "2024-11-01", "2024-11-04",  # last trading day before and first after the November change
])
def test_session_is_0930_to_1600_new_york_all_year(date):
    kept = filter_regular_session(extended_hours_day(date))["timestamp"].dt.tz_convert("America/New_York")
    assert len(kept) == BARS_PER_SESSION
    assert kept.iloc[0].strftime("%Y-%m-%d %H:%M") == f"{date} 09:30"
    assert kept.iloc[-1].strftime("%Y-%m-%d %H:%M") == f"{date} 15:55"


def test_timestamps_stay_in_utc():
    """Only the filter thinks in New York time. The data keeps the timestamps it came with."""
    day = extended_hours_day("2024-07-16")
    kept = filter_regular_session(day)
    assert str(kept["timestamp"].dt.tz) == "UTC"
    assert kept["timestamp"].iloc[0] == pd.Timestamp("2024-07-16 13:30", tz="UTC")


def test_timestamps_without_a_timezone_are_read_as_utc():
    day = extended_hours_day("2024-07-16")
    unmarked = day.assign(timestamp=day["timestamp"].dt.tz_localize(None))
    assert list(filter_regular_session(unmarked).index) == list(filter_regular_session(day).index)
    assert filter_regular_session(unmarked)["timestamp"].iloc[0] == pd.Timestamp("2024-07-16 13:30")


def test_custom_hours_are_new_york_time():
    kept = filter_regular_session(extended_hours_day("2024-07-16"), "10:00", "15:00")
    hours = kept["timestamp"].dt.tz_convert("America/New_York").dt.strftime("%H:%M")
    assert (hours.iloc[0], hours.iloc[-1]) == ("10:00", "14:55")


def test_old_utc_hours_are_rejected():
    """The settings used to be UTC. Someone passing the old pair should get an error, not a wrong session."""
    validate_config(DEFAULT_CONFIG)
    with pytest.raises(ValueError, match="New York"):
        validate_config(merge_config({"session_start": "14:30", "session_end": "21:00"}))


def test_session_must_fit_in_one_utc_day():
    """Files and daily features change day at midnight UTC, which is 19:00 in New York in winter."""
    validate_config(merge_config({"session_start": "04:00", "session_end": "19:00"}))
    with pytest.raises(ValueError, match="19:00"):
        validate_config(merge_config({"session_start": "09:30", "session_end": "20:00"}))


@pytest.mark.parametrize("script, load", [
    (eda_barrier_base_rate, lambda: eda_barrier_base_rate.load_ticker("AAA")),
    (baseline_barrier_logit, lambda: baseline_barrier_logit.build_labels("AAA")),
    (pnl_barrier_strategy, lambda: pnl_barrier_strategy.build_labels_and_exits("AAA", 0.01)),
    (pnl_double_barrier, lambda: pnl_double_barrier.build_targets("AAA", 0.01)),
], ids=lambda value: getattr(value, "__name__", ""))
def test_barrier_scripts_use_the_same_session(script, load, tmp_path, monkeypatch):
    """They read the raw files themselves, and each used to carry its own copy of the UTC hours."""
    monkeypatch.setattr(script, "RAW_DIR", tmp_path)
    (tmp_path / "AAA").mkdir()
    extended_hours_day("2024-07-16").assign(high=100.0, low=100.0).to_parquet(tmp_path / "AAA" / "2024-07-16.parquet")
    clock = load().index.tz_convert("America/New_York").strftime("%H:%M")
    assert clock[0] == "09:30"
    assert clock[-1] <= "15:55"
