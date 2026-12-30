"""
Target variable computations. These use FUTURE data (shift(-N)) and must be
clearly separated from features to prevent lookahead bias.

All target columns are prefixed with 'target_' so modeling code can easily
identify and exclude them from the feature matrix.

Targets never cross a night. The last N bars of each day are NaN, because their
window would end after the close and the number would mostly be the overnight gap,
which a trade closed by the end of the day never earns.
"""

import pandas as pd


def forward_return(df: pd.DataFrame, bars: int = 1) -> pd.Series:
    """Percentage return over the next N bars of the same day. NaN when the day ends first.

    Args:
        df: One ticker's bars in time order, with 'timestamp' and 'close' columns.
        bars: How many bars ahead to look.
    """
    day = df["timestamp"].dt.date
    future_close = df["close"].groupby(day).shift(-bars)
    return (future_close / df["close"] - 1).rename(f"target_fwd_ret_{bars}")


def forward_direction(df: pd.DataFrame, bars: int = 1) -> pd.Series:
    """1 if price is higher N bars later the same day, 0 if not, NaN when the day ends first."""
    ret = forward_return(df, bars)
    return (ret > 0).astype(float).where(ret.notna()).rename(f"target_fwd_dir_{bars}")
