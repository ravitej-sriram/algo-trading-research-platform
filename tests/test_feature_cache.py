"""Tests for reusing saved features: only when they are the ones that were asked for.

Saved feature files look the same whatever settings made them. An experiment that removed an indicator used to leave
its files behind, and the next experiment on the default settings picked them up without a word.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

from features import loader, pipeline
from features.loader import load_feature_matrix, stale_features
from features.pipeline import build_features
from research import loop
from scripts import run_stage2 as stage2_script

DAYS = ["2025-03-10", "2025-03-11", "2025-03-12", "2025-03-13", "2025-03-14"]
FIRST, LAST = DAYS[0], DAYS[-1]
NO_STOCHASTIC = {"indicators": {"stochastic": []}}


@pytest.fixture
def add_prices(tmp_path, monkeypatch, single_day_df):
    """Point the feature code at an empty data folder. Returns a function that adds raw prices to it."""
    folders = {name: str(tmp_path / name) for name in ("PRICES_DIR", "FEATURES_DIR", "TARGETS_DIR")}
    for name, folder in folders.items():
        monkeypatch.setattr(loader, name, folder)
        if name != "PRICES_DIR":
            monkeypatch.setattr(pipeline, name, folder)

    def add(ticker, days):
        os.makedirs(os.path.join(folders["PRICES_DIR"], ticker), exist_ok=True)
        for i, day in enumerate(days):
            bars = single_day_df.copy()
            opening = pd.Timestamp(f"{day} 09:30", tz="America/New_York").tz_convert("UTC")
            bars["timestamp"] = [opening + pd.Timedelta(minutes=5 * j) for j in range(len(bars))]
            bars[["open", "high", "low", "close", "vwap"]] += i
            bars.to_parquet(os.path.join(folders["PRICES_DIR"], ticker, f"{day}.parquet"), index=False)

    return add


def has_stochastic(df):
    return any(c.startswith("stoch") for c in df.columns)


def dates(df):
    return sorted({str(d) for d in df["timestamp"].dt.date})


class TestReuse:
    def test_matching_features_are_reused(self, add_prices):
        add_prices("AAA", DAYS)
        built = build_features(["AAA"], FIRST, LAST)
        assert stale_features(["AAA"], FIRST, LAST) == {}
        loaded = load_feature_matrix(["AAA"], FIRST, LAST, target="fwd_ret_6")
        shared = [c for c in built.columns if c in loaded.columns]
        assert "target_fwd_ret_6" in shared and has_stochastic(loaded)
        pd.testing.assert_frame_equal(built[shared], loaded[shared], check_dtype=False)

    def test_part_of_the_range_can_be_loaded(self, add_prices):
        add_prices("AAA", DAYS)
        build_features(["AAA"], FIRST, LAST)
        assert dates(load_feature_matrix(["AAA"], DAYS[1], DAYS[2])) == DAYS[1:3]

    def test_everything_saved_can_be_loaded_without_dates(self, add_prices):
        add_prices("AAA", DAYS)
        build_features(["AAA"], DAYS[1], DAYS[3])
        assert dates(load_feature_matrix(["AAA"])) == DAYS[2:4]  # DAYS[1] is used up by indicator warmup

    def test_settings_given_as_ranges_or_arrays_still_match(self, add_prices):
        add_prices("AAA", DAYS)
        build_features(["AAA"], FIRST, LAST, config={"indicators": {"rsi": {"windows": np.array([5, 6, 7])}}})
        assert stale_features(["AAA"], FIRST, LAST, {"indicators": {"rsi": {"windows": range(5, 8)}}}) == {}


class TestRefusal:
    def test_other_settings(self, add_prices):
        add_prices("AAA", DAYS)
        build_features(["AAA"], FIRST, LAST, config=NO_STOCHASTIC)
        assert "stochastic" in stale_features(["AAA"], FIRST, LAST)["AAA"]
        with pytest.raises(ValueError, match="stochastic"):
            load_feature_matrix(["AAA"], FIRST, LAST)
        assert not has_stochastic(load_feature_matrix(["AAA"], FIRST, LAST, config=NO_STOCHASTIC))

    def test_changed_feature_code(self, add_prices, monkeypatch):
        add_prices("AAA", DAYS)
        build_features(["AAA"], FIRST, LAST)
        monkeypatch.setattr(loader, "CODE_VERSION", "something else")
        with pytest.raises(ValueError, match="code"):
            load_feature_matrix(["AAA"], FIRST, LAST)

    def test_dates_that_were_not_built(self, add_prices):
        add_prices("AAA", DAYS)
        build_features(["AAA"], FIRST, DAYS[2])
        with pytest.raises(ValueError, match="2 of 5"):
            load_feature_matrix(["AAA"], FIRST, LAST)

    @pytest.mark.parametrize("dates_given", [{"start": FIRST}, {"end": LAST}])
    def test_only_one_of_the_two_dates(self, add_prices, dates_given):
        """Forgetting one must not quietly load every day there is."""
        add_prices("AAA", DAYS)
        build_features(["AAA"], FIRST, LAST)
        with pytest.raises(ValueError, match="both a start and an end"):
            load_feature_matrix(["AAA"], **dates_given)

    def test_prices_added_after_the_build(self, add_prices):
        add_prices("AAA", [d for d in DAYS if d != DAYS[2]])
        build_features(["AAA"], FIRST, LAST)
        add_prices("AAA", [DAYS[2]])
        assert "1 of 5" in stale_features(["AAA"], FIRST, LAST)["AAA"]

    def test_ticker_that_was_not_built(self, add_prices):
        """An experiment on two tickers used to run on one if only one had been built."""
        add_prices("AAA", DAYS)
        add_prices("BBB", DAYS)
        build_features(["AAA"], FIRST, LAST)
        assert list(stale_features(["AAA", "BBB"], FIRST, LAST)) == ["BBB"]

    def test_files_from_before_there_were_records(self, add_prices):
        add_prices("AAA", DAYS)
        build_features(["AAA"], FIRST, LAST)
        os.remove(loader.build_record_path("AAA"))
        with pytest.raises(ValueError, match="no record"):
            load_feature_matrix(["AAA"], FIRST, LAST)
        with pytest.raises(ValueError, match="no record"):
            load_feature_matrix(["AAA"])

    def test_interrupted_build(self, add_prices, monkeypatch):
        """Half new files, half old ones: nothing on disk can be trusted."""
        add_prices("AAA", DAYS)
        build_features(["AAA"], FIRST, LAST)

        def crash(*args):
            raise KeyboardInterrupt

        monkeypatch.setattr(pipeline, "_save_targets", crash)
        with pytest.raises(KeyboardInterrupt):
            build_features(["AAA"], FIRST, LAST, config=NO_STOCHASTIC)
        assert "AAA" in stale_features(["AAA"], FIRST, LAST)
        assert "AAA" in stale_features(["AAA"], FIRST, LAST, NO_STOCHASTIC)


class TestRebuild:
    @pytest.mark.parametrize("second_config", [None, NO_STOCHASTIC])
    def test_builds_are_not_stitched_together(self, add_prices, second_config):
        """Each build loses its first day to warmup, so two halves would be missing a day in the middle."""
        add_prices("AAA", DAYS)
        build_features(["AAA"], FIRST, DAYS[2])
        build_features(["AAA"], DAYS[3], LAST, config=second_config)
        assert "3 of 5" in stale_features(["AAA"], FIRST, LAST, second_config)["AAA"]
        assert dates(load_feature_matrix(["AAA"], config=second_config)) == [LAST]

    def test_a_day_left_without_rows_does_not_keep_its_old_file(self, add_prices):
        """The first day has no overnight gap to measure, so it only has rows when that feature is switched off."""
        add_prices("AAA", DAYS)
        build_features(["AAA"], FIRST, LAST, config={"indicators": {"gap": False}})
        assert dates(load_feature_matrix(["AAA"], config={"indicators": {"gap": False}})) == DAYS
        build_features(["AAA"], FIRST, LAST)
        loaded = load_feature_matrix(["AAA"], FIRST, LAST, target="fwd_ret_6")
        assert dates(loaded) == DAYS[1:]
        assert loaded["gap"].notna().all()

    def test_ticker_without_prices_is_skipped(self, add_prices):
        add_prices("AAA", DAYS)
        with pytest.warns(UserWarning, match="No data"):
            build_features(["AAA", "NONE"], FIRST, LAST)
        assert stale_features(["AAA", "NONE"], FIRST, LAST) == {}
        with pytest.warns(UserWarning, match="left out: NONE"):
            loaded = load_feature_matrix(["AAA", "NONE"], FIRST, LAST)
        assert set(loaded["ticker"]) == {"AAA"}

    def test_prices_outside_trading_hours_only(self, add_prices, tmp_path):
        """Nothing to build from, but it was looked at, so it must not be asked for again."""
        add_prices("AAA", [FIRST])
        path = tmp_path / "PRICES_DIR" / "AAA" / f"{FIRST}.parquet"
        bars = pd.read_parquet(path)
        bars["timestamp"] += pd.Timedelta(hours=7)
        bars.to_parquet(path, index=False)
        with pytest.warns(UserWarning, match="No data"):
            build_features(["AAA"], FIRST, FIRST)
        assert stale_features(["AAA"], FIRST, FIRST) == {}

    def test_not_saving_leaves_everything_alone(self, add_prices):
        add_prices("AAA", DAYS)
        build_features(["AAA"], FIRST, LAST)
        with open(loader.build_record_path("AAA")) as f:
            before = json.load(f)
        build_features(["AAA"], FIRST, LAST, config=NO_STOCHASTIC, save=False)
        with open(loader.build_record_path("AAA")) as f:
            assert json.load(f) == before


class TestResearchLoop:
    """The sequence that went wrong: remove an indicator, then run something on the default settings."""

    def test_default_experiment_after_an_ablation_gets_default_features(self, add_prices, capsys):
        add_prices("AAA", DAYS)
        ablated = loop.load_experiment_features(["AAA"], FIRST, LAST, NO_STOCHASTIC, "fwd_ret_6")
        assert not has_stochastic(ablated)
        default = loop.load_experiment_features(["AAA"], FIRST, LAST, {}, "fwd_ret_6")
        assert has_stochastic(default)
        assert "different settings (stochastic): AAA" in capsys.readouterr().out

    def test_only_what_is_out_of_date_is_rebuilt(self, add_prices, monkeypatch):
        add_prices("AAA", DAYS)
        add_prices("BBB", DAYS)
        built = []
        monkeypatch.setattr(loop, "build_features", lambda t, *a, **k: built.append(t) or build_features(t, *a, **k))
        loop.load_experiment_features(["AAA"], FIRST, LAST, {}, "fwd_ret_6")
        loop.load_experiment_features(["AAA", "BBB"], FIRST, LAST, {}, "fwd_ret_12")
        loop.load_experiment_features(["AAA", "BBB"], FIRST, LAST, {}, "fwd_ret_3")
        assert built == [["AAA"], ["BBB"]]
        loop.load_experiment_features(["AAA", "BBB"], FIRST, LAST, {}, "fwd_ret_6", force_rebuild=True)
        assert built[2:] == [["AAA", "BBB"]]


class TestStage2Script:
    """scripts/run_stage2.py without --build, so on saved features."""

    @pytest.fixture
    def run_script(self, monkeypatch):
        """Returns a function that runs the script and gives back the data that reaches the model."""
        seen = []
        monkeypatch.setattr(stage2_script, "run_stage2", lambda df, **kwargs: seen.append(df))

        def run(*arguments):
            command = ["run_stage2.py", "--tickers", "AAA", "--start", FIRST, "--end", LAST, *arguments]
            monkeypatch.setattr(sys, "argv", command)
            stage2_script.main()
            return seen[0]

        return run

    def test_saved_features_come_with_the_target(self, add_prices, run_script):
        """It used to load the features alone and then stop because the target was missing."""
        add_prices("AAA", DAYS)
        build_features(["AAA"], FIRST, LAST)
        df = run_script("--features", "rsi_14", "--target", "fwd_ret_12")
        assert df["target_fwd_ret_12"].notna().any()

    def test_features_that_do_not_fit_stop_it(self, add_prices, run_script, capsys):
        add_prices("AAA", DAYS)
        build_features(["AAA"], FIRST, LAST, config=NO_STOCHASTIC)
        with pytest.raises(SystemExit):
            run_script("--features", "rsi_14")
        assert "different settings (stochastic): AAA" in capsys.readouterr().out

    def test_nothing_selected_in_stage_1(self, run_script, tmp_path, capsys):
        (tmp_path / "stage1.json").write_text('{"selected_features": []}')
        with pytest.raises(SystemExit):
            run_script("--stage1-results", str(tmp_path / "stage1.json"))
        assert "selected no features" in capsys.readouterr().out
