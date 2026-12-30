"""
Load raw prices and saved features. Read-only access to data/raw/.

Saved features carry a record of what they were built from: the settings, the feature code and the trading days.
load_feature_matrix() refuses them when the record doesn't match the request.
"""

import hashlib
import json
import os
import warnings

import pandas as pd

from features.config import DEFAULT_CONFIG, SESSION_TZ, merge_config

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRICES_DIR = os.path.join(BASE_DIR, "data", "raw", "prices", "intraday")
FEATURES_DIR = os.path.join(BASE_DIR, "data", "processed", "features")
TARGETS_DIR = os.path.join(BASE_DIR, "data", "processed", "targets")

# The files in this package that decide what a feature or target value is
_FEATURE_CODE = ("config.py", "indicators.py", "loader.py", "pipeline.py", "targets.py")


def _code_version() -> str:
    """Short fingerprint of the feature code. Changes whenever any of those files does."""
    digest = hashlib.sha256()
    for name in _FEATURE_CODE:
        with open(os.path.join(BASE_DIR, "features", name), "rb") as f:
            digest.update(f.read())
    return digest.hexdigest()[:12]


# Taken once at import, so a long run reports the code it is really running even if a file is edited meanwhile
CODE_VERSION = _code_version()


def raw_days(ticker: str, start: str, end: str) -> list[str]:
    """The weekdays from start to end that have a raw price file for this ticker."""
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(start=start, end=end)]
    return [d for d in days if os.path.exists(os.path.join(PRICES_DIR, ticker, f"{d}.parquet"))]


def load_ticker_day(ticker: str, date: str) -> pd.DataFrame | None:
    """Load a single parquet file for one ticker/date. Returns None if missing."""
    path = os.path.join(PRICES_DIR, ticker, f"{date}.parquet")
    if not os.path.exists(path):
        return None
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def filter_regular_session(
    df: pd.DataFrame,
    session_start: str = DEFAULT_CONFIG["session_start"],
    session_end: str = DEFAULT_CONFIG["session_end"],
) -> pd.DataFrame:
    """Keep the bars that start within the trading session. Hours are New York time.

    This is the only definition of the trading day in the project. Use it instead of writing the hours out again.
    """
    time_col = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(SESSION_TZ).dt.time
    start = pd.Timestamp(f"2000-01-01 {session_start}").time()
    end = pd.Timestamp(f"2000-01-01 {session_end}").time()
    return df[(time_col >= start) & (time_col < end)].reset_index(drop=True)


def load_ticker_range(
    ticker: str,
    start: str,
    end: str,
    session_start: str = DEFAULT_CONFIG["session_start"],
    session_end: str = DEFAULT_CONFIG["session_end"],
) -> pd.DataFrame:
    """Load and concatenate multiple days for a ticker, filtered to session hours."""
    frames = []
    for day in raw_days(ticker, start, end):
        df = filter_regular_session(load_ticker_day(ticker, day), session_start, session_end)
        if not df.empty:
            frames.append(df)

    if not frames:
        warnings.warn(f"No data found for {ticker} between {start} and {end}")
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True).sort_values("timestamp").reset_index(drop=True)


def build_record_path(ticker: str) -> str:
    """Where the record of a ticker's saved features is kept (written by build_features)."""
    return os.path.join(FEATURES_DIR, ticker, "_build.json")


def read_build_record(ticker: str) -> dict | None:
    """What a ticker's saved features were built from: 'code', 'config' and 'days'. None if there is no record."""
    path = build_record_path(ticker)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def plain_config(config: dict) -> dict:
    """A config the way JSON stores it, so that a saved one and a fresh one can be compared."""
    return json.loads(json.dumps(config, default=lambda v: v.tolist() if hasattr(v, "tolist") else list(v)))


def _differing_settings(a: dict, b: dict) -> list[str]:
    """Names of the settings that differ between two merged configs."""
    a, b = ({**c, **c["indicators"], "indicators": None} for c in (a, b))
    return sorted(key for key in a.keys() | b.keys() if a.get(key) != b.get(key))


def stale_features(
    tickers: list[str],
    start: str | None = None,
    end: str | None = None,
    config: dict | None = None,
) -> dict[str, str]:
    """Which tickers' saved features can't be used for this request, and why. Empty if all of them can.

    Args:
        tickers: Ticker symbols.
        start: First date needed. Leave start and end out to ask about whatever has been saved.
        end: Last date needed.
        config: The settings the features should have, as given to build_features(). None = the defaults.
    """
    if (start is None) != (end is None):
        raise ValueError(f"Give both a start and an end date, or neither. Got start={start}, end={end}.")

    wanted = plain_config(merge_config(config))
    stale = {}
    for ticker in tickers:
        needed = raw_days(ticker, start, end) if start is not None else []
        record = read_build_record(ticker)
        if record is None:
            folder = os.path.join(FEATURES_DIR, ticker)
            if os.path.isdir(folder) and any(f.endswith(".parquet") for f in os.listdir(folder)):
                stale[ticker] = "no record of how the saved features were built"
            elif needed or start is None:
                stale[ticker] = "not built yet"
            continue  # otherwise there are no prices to build from either

        missing = sorted(set(needed) - set(record["days"]))
        if record["code"] != CODE_VERSION:
            stale[ticker] = "the feature code has changed since they were built"
        elif record["config"] != wanted:
            stale[ticker] = f"built with different settings ({', '.join(_differing_settings(record['config'], wanted))})"
        elif missing:
            stale[ticker] = f"{len(missing)} of {len(needed)} trading days not built ({missing[0]} to {missing[-1]})"
    return stale


def describe_stale(stale: dict[str, str]) -> str:
    """The result of stale_features() as text, one line per reason."""
    by_reason: dict[str, list[str]] = {}
    for ticker, reason in stale.items():
        by_reason.setdefault(reason, []).append(ticker)
    return "\n".join(
        f"  {reason}: {', '.join(names[:10])}{f' and {len(names) - 10} more' if len(names) > 10 else ''}"
        for reason, names in by_reason.items()
    )


def load_feature_matrix(
    tickers: list[str],
    start: str | None = None,
    end: str | None = None,
    target: str | None = None,
    config: dict | None = None,
) -> pd.DataFrame:
    """Load pre-computed features from data/processed/features/.

    Args:
        tickers: Ticker symbols to load.
        start: Start date (YYYY-MM-DD). Leave start and end out to load everything that has been built.
        end: End date (YYYY-MM-DD).
        target: Optional target spec (e.g. 'fwd_ret_6'). Loaded from
                data/processed/targets/ and merged in. If None, no target
                column is added.
        config: The settings the features should have been built with, as given
                to build_features(). None = the defaults.

    Returns:
        DataFrame with feature columns and (if requested) one target column.

    Raises:
        ValueError: The saved features were built with other settings or older code, or don't cover the dates.
    """
    stale = stale_features(tickers, start, end, config)
    if stale:
        raise ValueError(
            f"The saved features don't match this request.\n{describe_stale(stale)}\n"
            "Rebuild them with build_features() or scripts/build_features.py, "
            "or pass the settings they were built with as config."
        )

    asked_for = None
    if start is not None:
        asked_for = {d.strftime("%Y-%m-%d") for d in pd.bdate_range(start=start, end=end)}
    feat_frames = []
    tgt_frames = []
    absent = []

    for ticker in tickers:
        n_before = len(feat_frames)
        record = read_build_record(ticker) or {"days": []}
        for date_str in record["days"]:
            if asked_for is not None and date_str not in asked_for:
                continue

            feat_path = os.path.join(FEATURES_DIR, ticker, f"{date_str}.parquet")
            if os.path.exists(feat_path):
                feat_frames.append(pd.read_parquet(feat_path))

            if target is not None:
                tgt_path = os.path.join(TARGETS_DIR, ticker, f"{date_str}.parquet")
                if os.path.exists(tgt_path):
                    tgt_frames.append(pd.read_parquet(tgt_path))

        if len(feat_frames) == n_before:
            absent.append(ticker)

    if not feat_frames:
        warnings.warn(f"No feature data found for {len(tickers)} tickers between {start} and {end}")
        return pd.DataFrame()
    if absent:
        warnings.warn(describe_stale(dict.fromkeys(absent, "no data for this period, left out")).strip())

    df = pd.concat(feat_frames, ignore_index=True).sort_values(
        ["timestamp", "ticker"]
    ).reset_index(drop=True)

    if target is not None:
        target_col = f"target_{target}"
        if tgt_frames:
            tgt_df = pd.concat(tgt_frames, ignore_index=True)
            tgt_df["timestamp"] = pd.to_datetime(tgt_df["timestamp"], utc=True)
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            tgt_col_df = tgt_df[["timestamp", "ticker", target_col]].drop_duplicates(
                subset=["timestamp", "ticker"]
            )
            df = df.merge(tgt_col_df, on=["timestamp", "ticker"], how="left")
        else:
            warnings.warn(
                f"No pre-computed targets found for '{target}'. "
                "Rebuild features with build_features() to generate targets."
            )

    return df
