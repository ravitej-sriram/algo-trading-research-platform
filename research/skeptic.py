"""
Skeptic agent: checks experiment results for red flags.

Flags are strings describing a concern. An empty list means the experiment
looks clean. Flags don't disqualify an experiment — they're signals to
investigate before trusting or scaling the result.

Thresholds are calibrated for intraday S&P 500 strategies:
  - R² looks tiny even when a result is impossibly good, so it is judged by the Sharpe ratio it would mean if it were
    real (see implied_sharpe). For 30-minute forecasts on 10 stocks, an R² of 0.0009 already means a Sharpe of 3.
  - Overfitting gap should be < 0.01 for shallow trees (depth=2).
  - Instability: std_r2 > 3× mean_r2 means results are noisy across folds.
  - 0 features selected = the regulariser found nothing; don't proceed to Stage 2.
  - Too many features (>60/~194) suggests insufficient regularisation.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from features.config import BARS_PER_SESSION

if TYPE_CHECKING:
    from models.stage1_lasso import Stage1Results
    from models.stage2_xgboost import Stage2Results


TRADING_DAYS_PER_YEAR = 252
STOCK_CORRELATION = 0.25  # typical correlation between the returns of two large US stocks
MAX_PLAUSIBLE_SHARPE = 3.0


def independent_bets_per_day(target_col: str, n_tickers: int) -> float:
    """How many separate bets a day of forecasts amounts to. Far fewer than the number of rows.

    A bet lasts as long as the forecast horizon, so a day holds 78 / horizon of them per stock, and stocks that move
    together count for less than one bet each.

    Args:
        target_col: The target. Its last part is the horizon in bars, e.g. 'target_fwd_ret_6'.
        n_tickers: Number of stocks forecast at the same time.
    """
    horizon = int(target_col.rsplit("_", 1)[1])
    independent_stocks = n_tickers / (1 + (n_tickers - 1) * STOCK_CORRELATION)
    return independent_stocks * BARS_PER_SESSION / horizon


def implied_sharpe(r2: float, target_col: str, n_tickers: int) -> float:
    """The yearly Sharpe ratio, before costs, that an out-of-sample R² would earn if every forecast were traded.

    It is about √R² (how closely forecasts track outcomes) times √(independent bets a year).
    """
    bets_per_year = independent_bets_per_day(target_col, n_tickers) * TRADING_DAYS_PER_YEAR
    return math.sqrt(max(r2, 0.0) * bets_per_year)


def check(s1: "Stage1Results", s2: "Stage2Results") -> list[str]:
    """Return a list of flag strings. Empty = clean."""
    r2 = s2.mean_test_r2
    sharpe = implied_sharpe(r2, s2.target_col, max(len(s2.per_ticker_r2), 1))
    train_r2 = s2.mean_train_r2
    std_r2 = s2.std_test_r2
    gap = train_r2 - r2
    n_sel = s1.n_features_selected

    checks = [
        (sharpe > MAX_PLAUSIBLE_SHARPE,
         f"HIGH_R2: test_r2={r2:.4f} would mean a Sharpe ratio of about {sharpe:.0f} before costs, and very few funds "
         f"sustain {MAX_PLAUSIBLE_SHARPE:.0f} — check for features or targets that see the future"),
        (r2 < -0.005,
         f"NEGATIVE_R2: test_r2={r2:.4f} — model underperforms a constant predictor"),
        (gap > 0.01,
         f"OVERFIT: train_r2={train_r2:.4f} vs test_r2={r2:.4f}, "
         f"gap={gap:.4f} — consider shallower trees or stronger regularisation"),
        (std_r2 > 0 and abs(r2) > 0 and std_r2 > 3 * abs(r2),
         f"UNSTABLE: std_r2={std_r2:.4f} >> |mean_r2|={abs(r2):.4f} — "
         "results vary too much across folds to trust the mean"),
        (n_sel == 0,
         "NO_FEATURES: Stage 1 selected 0 features — "
         "regularisation is too aggressive or signal is absent"),
        (n_sel > 60,
         f"MANY_FEATURES: {n_sel}/{s1.n_features_in} features selected — "
         "regularisation may be too weak, risk of overfitting in Stage 2"),
        (s1.mean_test_r2 < -0.01,
         f"S1_POOR: Stage 1 walk-forward R²={s1.mean_test_r2:.4f} — "
         "linear model finds no signal; Stage 2 results unreliable"),
    ]
    return [msg for cond, msg in checks if cond]
