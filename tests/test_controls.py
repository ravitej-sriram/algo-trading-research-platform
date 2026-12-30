"""Tests for research/controls.py, and through it a small end-to-end check of both model stages."""

import numpy as np
import pandas as pd
import pytest

from research import controls

TARGET = "target_fwd_ret_6"


def by_day(df, values):
    return [tuple(day) for _, day in values.fillna(-9).groupby(df["timestamp"].dt.date)]


class TestShuffle:
    def test_whole_days_are_moved_unchanged(self, feature_matrix_for_modeling):
        df = feature_matrix_for_modeling
        before, after = by_day(df, df[TARGET]), by_day(df, controls.shuffle_days(df, TARGET))
        assert sorted(before) == sorted(after)
        assert sum(a == b for a, b in zip(before, after)) < 10  # out of 200

    def test_tickers_move_together_and_keep_their_own_returns(self, feature_matrix_for_modeling):
        df = feature_matrix_for_modeling
        other = df.assign(ticker="OTHER", **{TARGET: df[TARGET] * 2})
        both = pd.concat([df, other]).sort_values(["timestamp", "ticker"]).reset_index(drop=True)
        shuffled = controls.shuffle_days(both, TARGET)
        first, second = (shuffled[both["ticker"] == t].to_numpy() for t in ("TEST", "OTHER"))
        np.testing.assert_allclose(second, 2 * first)

    def test_time_of_day_is_kept_when_the_clocks_change(self):
        """9:30 in New York is a different UTC hour in January and July. Its targets must stay at 9:30."""
        days = pd.DatetimeIndex([*pd.bdate_range("2024-01-02", periods=10), *pd.bdate_range("2024-07-08", periods=10)])
        stamps = [pd.Timestamp(f"{d.date()} {t}", tz="America/New_York") for d in days for t in ("09:30", "09:35")]
        df = pd.DataFrame({"timestamp": pd.DatetimeIndex(stamps).tz_convert("UTC"), "ticker": "AAA",
                           TARGET: [1.0, 2.0] * 20})
        assert list(controls.shuffle_days(df, TARGET)) == [1.0, 2.0] * 20


class TestControls:
    def test_pipeline_finds_the_planted_signal_and_nothing_else(self, feature_matrix_for_modeling, capsys):
        problems = controls.run_controls(feature_matrix_for_modeling, TARGET, "feat_volume", ic=0.1, runs=3)
        assert problems == []
        assert "PASS" in capsys.readouterr().out

    def test_planted_strength(self, feature_matrix_for_modeling):
        df = feature_matrix_for_modeling
        planted = controls.plant_signal(controls.shuffle_days(df, TARGET), df["feat_volume"], ic=0.1)
        assert planted.corr(df["feat_volume"]) == pytest.approx(0.1, abs=0.03)

    @pytest.mark.parametrize("ics_shuffled, ics_planted, problem", [
        ([0.05, 0.04, 0.06], [0.12, 0.10, 0.11], "shuffled"),  # skill where there can't be any
        ([0.00, 0.01, 0.00], [0.01, 0.00, 0.02], "planted"),   # blind to a signal that is there
        ([0.08, 0.00, 0.00], [0.01, 0.10, 0.12], None),        # one lucky and one unlucky run mean nothing
    ])
    def test_judges_the_average(self, feature_matrix_for_modeling, monkeypatch, ics_shuffled, ics_planted, problem):
        answers = iter([(5, ic) for pair in zip(ics_shuffled, ics_planted) for ic in pair])
        monkeypatch.setattr(controls, "run_pipeline", lambda *args: next(answers))
        problems = controls.run_controls(feature_matrix_for_modeling, TARGET, "feat_volume", ic=0.1, runs=3)
        assert len(problems) == (problem is not None)
        assert problem is None or problem in problems[0]
