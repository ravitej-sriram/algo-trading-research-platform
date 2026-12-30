#!/usr/bin/env python3
"""
Control runs: put data with a known answer through the pipeline and see if it gets the answer right.

  Shuffled  Whole days of targets are swapped around, so no feature can predict them. The pipeline should find
            nothing. If it finds something, results leak between training and testing, and no experiment can be trusted.
  Planted   The same shuffled targets plus a signal tied to one feature. The pipeline should find it. If it can't,
            "no signal found" in a real experiment means nothing.

A single run proves little: an experiment is tested on 100 days, and luck alone moves its IC by as much as 0.04 with
three stocks and 0.03 with ten. So each control runs on several shuffles and is judged by the average.

Run it after changing anything in models/ or in how the loop evaluates experiments. It does not catch features that
peek at future prices, because shuffling breaks that link too. tests/test_bias.py covers those.

Usage
-----
    python research/controls.py --tickers AAPL MSFT GOOGL --start 2023-01-03 --end 2024-12-31
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from features.config import SESSION_TZ
from models.stage1_lasso import run_stage1
from models.stage2_xgboost import run_stage2
from research.skeptic import independent_bets_per_day

TEST_DAYS = 100  # both stages test on 5 folds of 20 days by default


def shuffle_days(df: pd.DataFrame, target_col: str, seed: int = 0) -> pd.Series:
    """Give every day the targets of another day, keeping ticker and time of day.

    Moving whole days keeps what makes returns look like returns: overlapping windows, busy and quiet days, and stocks
    moving together. Shuffling single rows would destroy that and make the test too easy.
    """
    clock = df["timestamp"].dt.tz_convert(SESSION_TZ)
    slot = df["ticker"].astype(str) + clock.dt.strftime(" %H:%M")
    table = pd.DataFrame({"day": clock.dt.date, "slot": slot, "target": df[target_col]})
    table = table.pivot(index="day", columns="slot", values="target")
    swapped = table.sample(frac=1, random_state=seed).to_numpy()
    rows, columns = table.index.get_indexer(clock.dt.date), table.columns.get_indexer(slot)
    return pd.Series(swapped[rows, columns], index=df.index)


def plant_signal(target: pd.Series, feature: pd.Series, ic: float) -> pd.Series:
    """Add a signal so that the feature has roughly this correlation with the target."""
    z = feature.rank(pct=True) - 0.5
    return target + ic * target.std() * z / z.std()


def run_pipeline(df: pd.DataFrame, target_col: str) -> tuple[int, float]:
    """Both stages with their default settings. Returns the number of features picked and the mean test IC."""
    s1 = run_stage1(df, target_col=target_col, save=False)
    if s1.n_features_selected == 0:
        return 0, 0.0
    s2 = run_stage2(df, s1.selected_features, target_col=target_col, compute_interactions=False, save=False)
    return s1.n_features_selected, s2.mean_ic


def run_controls(df: pd.DataFrame, target_col: str, feature: str, ic: float, runs: int) -> list[str]:
    """Run both controls on several shuffles and print the outcome. Returns what went wrong, empty if nothing did."""
    shuffled, planted = [], []
    for seed in range(runs):
        target = shuffle_days(df, target_col, seed)
        shuffled.append(run_pipeline(df.assign(**{target_col: target}), target_col))
        planted.append(run_pipeline(df.assign(**{target_col: plant_signal(target, df[feature], ic)}), target_col))
    ic_shuffled = sum(run_ic for _, run_ic in shuffled) / runs
    ic_planted = sum(run_ic for _, run_ic in planted) / runs

    # When there is nothing to find, luck takes the average IC beyond this about once in 40 tries
    bets = independent_bets_per_day(target_col, df["ticker"].nunique()) * TEST_DAYS * runs
    luck = 2 / math.sqrt(bets)

    problems = []
    if ic_shuffled > luck:
        problems.append(f"found an IC of {ic_shuffled:.3f} in shuffled targets, where there is nothing to find")
    if ic_planted < luck:
        problems.append(f"a planted signal of {ic} came back as {ic_planted:.3f}, no more than luck can give")

    print(f"\n{'=' * 70}\n  CONTROL RUNS (average of {runs}, luck reaches an IC of {luck:.3f})\n{'=' * 70}")
    for name, average, results in (
        ("Shuffled targets", ic_shuffled, shuffled),
        (f"Signal of {ic} planted", ic_planted, planted),
    ):
        print(f"  {name:<23}: IC {average:+.3f}, features picked {', '.join(str(n) for n, _ in results)}")
    for problem in problems:
        print(f"  FAIL: {problem}")
    if not problems:
        print("  PASS: nothing found when there is nothing to find, and a planted signal is found")
    return problems


def main() -> None:
    from research.loop import load_experiment_features

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tickers", nargs="+", required=True, help="Ticker symbols")
    parser.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    parser.add_argument("--target", default="fwd_ret_6", help="Target variable (default: fwd_ret_6)")
    parser.add_argument("--ic", type=float, default=0.05, help="Strength of the planted signal (default: 0.05)")
    parser.add_argument("--feature", default="rsi_14", help="Feature the signal is tied to (default: rsi_14)")
    parser.add_argument("--runs", type=int, default=5, help="Number of shuffles to average over (default: 5)")
    args = parser.parse_args()

    df = load_experiment_features(args.tickers, args.start, args.end, {}, args.target)
    if run_controls(df, f"target_{args.target}", args.feature, args.ic, args.runs):
        sys.exit(1)


if __name__ == "__main__":
    main()
