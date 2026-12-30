"""Tests for features/targets.py — forward-looking target variables.

These functions intentionally use future data. Tests verify:
- Correct shift direction and magnitude
- Column naming
- NaN at the end of every day (no target may run into the next morning)
- They MUST use future data (lookahead is the whole point)
"""

import numpy as np
import pandas as pd
import pytest

from features.targets import forward_return, forward_direction


def price_bars(*days):
    """Price bars for one or more trading days, from a list of closes per day."""
    frames = []
    for i, closes in enumerate(days):
        start = pd.Timestamp("2025-03-10 13:30", tz="UTC") + pd.Timedelta(days=i)
        frames.append(pd.DataFrame({
            "timestamp": pd.date_range(start, periods=len(closes), freq="5min"),
            "close": np.asarray(closes, dtype=float),
        }))
    return pd.concat(frames, ignore_index=True)


class TestForwardReturn:
    def test_known_return(self):
        df = price_bars([100.0, 110.0, 121.0, 133.1])
        result = forward_return(df, bars=1)
        assert result.iloc[0] == pytest.approx(0.1)
        assert result.iloc[1] == pytest.approx(0.1)

    def test_last_bar_is_nan(self):
        df = price_bars([100.0, 110.0, 121.0])
        result = forward_return(df, bars=1)
        assert pd.isna(result.iloc[-1])

    def test_last_n_bars_are_nan(self):
        df = price_bars([100.0, 110.0, 121.0, 133.1, 146.41])
        result = forward_return(df, bars=3)
        assert pd.notna(result.iloc[0])
        assert pd.notna(result.iloc[1])
        assert pd.isna(result.iloc[2])
        assert pd.isna(result.iloc[3])
        assert pd.isna(result.iloc[4])

    def test_column_name(self):
        df = price_bars([100.0, 110.0])
        result = forward_return(df, bars=6)
        assert result.name == "target_fwd_ret_6"

    def test_negative_return(self):
        df = price_bars([110.0, 100.0])
        result = forward_return(df, bars=1)
        assert result.iloc[0] < 0

    def test_uses_future_data(self):
        """Verify the target genuinely looks ahead (this is intentional)."""
        df = price_bars([100.0, 200.0, 300.0])
        result = forward_return(df, bars=1)
        # Bar 0 should know about bar 1's price
        assert result.iloc[0] == pytest.approx(1.0)


class TestForwardDirection:
    def test_up_returns_1(self):
        df = price_bars([100.0, 110.0])
        result = forward_direction(df, bars=1)
        assert result.iloc[0] == 1

    def test_down_returns_0(self):
        df = price_bars([110.0, 100.0])
        result = forward_direction(df, bars=1)
        assert result.iloc[0] == 0

    def test_flat_returns_0(self):
        df = price_bars([100.0, 100.0])
        result = forward_direction(df, bars=1)
        assert result.iloc[0] == 0

    def test_unknown_is_nan_not_down(self):
        """With no future bar the direction is unknown. It must not be recorded as 0, which means down."""
        df = price_bars([100.0, 110.0, 120.0])
        result = forward_direction(df, bars=1)
        assert list(result.iloc[:2]) == [1, 1]
        assert pd.isna(result.iloc[-1])

    def test_column_name(self):
        df = price_bars([100.0, 110.0])
        result = forward_direction(df, bars=6)
        assert result.name == "target_fwd_dir_6"

    def test_binary_output(self):
        np.random.seed(42)
        df = price_bars(np.random.randn(100).cumsum() + 100)
        result = forward_direction(df, bars=1)
        valid = result.dropna()
        assert set(valid.unique()).issubset({0, 1})


class TestTargetsStopAtTheClose:
    """A day trade is closed by the end of the day, so no target may include the overnight move."""

    def test_overnight_gap_never_reaches_a_target(self):
        """Day 1 is flat at 100 and day 2 opens at 110. No day-1 target may show that 10% jump."""
        df = price_bars([100.0] * 10, [110.0] * 10)
        result = forward_return(df, bars=3)
        assert list(result.iloc[:7]) == [0.0] * 7
        assert result.iloc[7:10].isna().all()
        assert forward_direction(df, bars=3).iloc[7:10].isna().all()

    def test_each_day_loses_its_last_n_bars(self):
        df = price_bars(range(100, 110), range(200, 206))
        result = forward_return(df, bars=2)
        assert list(result.isna()) == [False] * 8 + [True] * 2 + [False] * 4 + [True] * 2

    def test_day_shorter_than_the_horizon_has_no_targets(self):
        df = price_bars([100.0, 101.0], range(200, 210))
        assert forward_return(df, bars=6).iloc[:2].isna().all()
