"""Tests for the session-hours check in scripts/validate_data.py."""

import numpy as np
import pandas as pd
import pytest

from features.loader import filter_regular_session
from scripts import validate_data


@pytest.fixture
def add_month(tmp_path, monkeypatch):
    """Returns a function that writes a month of raw files whose volume peaks at the real open and close."""
    monkeypatch.setattr(validate_data, "PRICES_DIR", str(tmp_path))

    def add(month, n_days=21, shift_hours=0):
        folder = tmp_path / "AAA"
        folder.mkdir(exist_ok=True)
        for day in pd.bdate_range(f"{month}-01", periods=n_days).strftime("%Y-%m-%d"):
            bars = pd.date_range(f"{day} 04:00", f"{day} 19:55", freq="5min", tz="America/New_York")
            since_open = (bars - pd.Timestamp(f"{day} 09:30", tz="America/New_York")).total_seconds() / 300
            in_session = (since_open >= 0) & (since_open < 78)
            volume = np.where(in_session, 1000 + 200 * np.abs(since_open - 38.5), 50)
            stamps = bars.tz_convert("UTC") + pd.Timedelta(hours=shift_hours)
            pd.DataFrame({"timestamp": stamps, "volume": volume}).to_parquet(folder / f"{day}.parquet", index=False)

    return add


def fixed_utc_session(df, *args):
    """How the session used to be cut: right in winter, an hour late in summer."""
    clock = df["timestamp"].dt.time
    return df[(clock >= pd.Timestamp("14:30").time()) & (clock < pd.Timestamp("21:00").time())]


def test_passes_in_winter_and_summer(add_month, capsys):
    add_month("2024-01")
    add_month("2024-07")
    assert validate_data.validate_session_hours() == 0
    assert "2 months checked, 0 failed" in capsys.readouterr().out


def test_catches_a_session_that_ignores_daylight_saving(add_month, monkeypatch, capsys):
    monkeypatch.setattr(validate_data, "filter_regular_session", fixed_utc_session)
    add_month("2024-01")
    assert validate_data.validate_session_hours() == 0
    add_month("2024-07")
    assert validate_data.validate_session_hours() == 1
    assert "FAIL: 2024-07" in capsys.readouterr().out


@pytest.mark.parametrize("shift_hours", [-5, -1, 1, 5])
def test_catches_timestamps_in_the_wrong_timezone(add_month, shift_hours):
    add_month("2024-01", shift_hours=shift_hours)
    assert validate_data.validate_session_hours() > 0


def test_does_not_judge_a_month_on_a_few_days(add_month, capsys):
    add_month("2024-01", n_days=9, shift_hours=1)
    assert validate_data.validate_session_hours() == 0
    assert "0 months checked" in capsys.readouterr().out


def test_unreadable_and_missing_data_are_left_to_the_other_checks(add_month, tmp_path, capsys):
    assert validate_data.validate_session_hours() == 0
    assert "SKIP" in capsys.readouterr().out
    add_month("2024-01")
    (tmp_path / "AAA" / "2024-02-01.parquet").write_text("not a parquet file")
    pd.DataFrame({"close": [1.0]}).to_parquet(tmp_path / "AAA" / "2024-02-02.parquet")
    (tmp_path / "notes.txt").write_text("a stray file")
    assert validate_data.validate_session_hours() == 0
    assert "1 months checked, 0 failed" in capsys.readouterr().out
