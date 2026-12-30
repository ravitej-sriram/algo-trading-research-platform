"""
Feature generation pipeline. Orchestrates loading, indicator computation, and saving.

Reads from data/raw/ (never writes). Writes features to data/processed/features/.
"""

import json
import os
import warnings

import pandas as pd

from features.config import merge_config, session_minutes, validate_config
from features.loader import (
    FEATURES_DIR, TARGETS_DIR, build_record_path, load_ticker_range, plain_config, raw_days,
)
from features import indicators as ind
from features import loader
from features import targets as tgt

# All target specs computed and saved on every build — never rebuild just to
# change the prediction horizon.
ALL_TARGETS = ["fwd_ret_3", "fwd_ret_6", "fwd_ret_12", "fwd_ret_24", "fwd_dir_6", "fwd_dir_12"]


_MA_DEV_FUNCS = {"sma": ind.compute_ma_deviation_sma, "ema": ind.compute_ma_deviation_ema}

# Simple windowed indicators: (config_key, col_prefix, func, input_col)
# input_col is a column name passed as the first argument; None means pass the full df.
_WINDOWED_SCALAR = [
    ("sma",                "sma",         ind.compute_sma,                "close"),
    ("ema",                "ema",         ind.compute_ema,                "close"),
    ("rsi",                "rsi",         ind.compute_rsi,                "close"),
    ("volume_ratio",       "vol_ratio",   ind.compute_volume_ratio,       "volume"),
    ("volume_momentum",    "vol_mom",     ind.compute_volume_momentum,    "volume"),
    ("returns",            "ret",         ind.compute_returns,            "close"),
    ("rolling_volatility", "rvol",        ind.compute_rolling_volatility, "close"),
    ("rolling_skew",       "rskew",       ind.compute_rolling_skew,       "close"),
    ("rolling_kurtosis",   "rkurt",       ind.compute_rolling_kurtosis,   "close"),
    ("price_acceleration", "price_accel", ind.compute_price_acceleration, "close"),
]


def _compute_indicators(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Compute all configured indicators and join them to the input DataFrame."""
    result = df.copy()
    cfg = config["indicators"]

    # Simple windowed indicators (close or volume input, single output column)
    for key, prefix, func, col in _WINDOWED_SCALAR:
        for w in cfg.get(key, {}).get("windows", []):
            result[f"{prefix}_{w}"] = func(df[col], w)

    # MA deviation (two types × N windows)
    ma_dev = cfg.get("ma_deviation", {})
    for w in ma_dev.get("windows", []):
        for t in ma_dev.get("types", []):
            result[f"ma_dev_{t}_{w}"] = _MA_DEV_FUNCS[t](df["close"], w)

    # MA crossovers
    for entry in cfg.get("ma_crossover", []):
        f, s = entry["fast"], entry["slow"]
        result[f"ma_cross_{f}_{s}"] = ind.compute_ma_crossover(df["close"], f, s)

    # Stochastic (multi-column output)
    for entry in cfg.get("stochastic", []):
        result = pd.concat([result, ind.compute_stochastic(
            df["high"], df["low"], df["close"], entry["k_window"], entry["d_window"],
        )], axis=1)

    # Williams %R
    for w in cfg.get("williams_r", {}).get("windows", []):
        result[f"williams_r_{w}"] = ind.compute_williams_r(df["high"], df["low"], df["close"], w)

    # MACD (multi-column output)
    for entry in cfg.get("macd", []):
        result = pd.concat([result, ind.compute_macd(
            df["close"], entry["fast"], entry["slow"], entry["signal"],
        )], axis=1)

    # Bollinger Bands (multi-column output)
    for entry in cfg.get("bollinger", []):
        result = pd.concat([result, ind.compute_bollinger(
            df["close"], entry["window"], entry["num_std"],
        )], axis=1)

    # ATR / ATR ratio (HLC inputs)
    for w in cfg.get("atr", {}).get("windows", []):
        result[f"atr_{w}"] = ind.compute_atr(df["high"], df["low"], df["close"], w)
    for w in cfg.get("atr_ratio", {}).get("windows", []):
        result[f"atr_ratio_{w}"] = ind.compute_atr_ratio(df["high"], df["low"], df["close"], w)

    # VWAP deviation
    if cfg.get("vwap_deviation"):
        result["vwap_dev"] = ind.compute_vwap_deviation(df)

    # Bar metrics, channel, OBV slope
    if cfg.get("bar_metrics"):
        result = pd.concat([result, ind.compute_bar_metrics(df)], axis=1)
    for w in cfg.get("channel", {}).get("windows", []):
        result = pd.concat([result, ind.compute_channel(df["high"], df["low"], df["close"], w)], axis=1)
    for w in cfg.get("obv_slope", {}).get("windows", []):
        result[f"obv_slope_{w}"] = ind.compute_obv_slope(df, w)

    # Gap, consecutive bars
    if cfg.get("gap"):
        result["gap"] = ind.compute_gap(df)
    if cfg.get("consecutive_bars"):
        result = pd.concat([result, ind.compute_consecutive_bars(df["close"])], axis=1)

    # Opening range, intraday momentum, time features, cumulative return
    for entry in cfg.get("opening_range", []):
        result = pd.concat([result, ind.compute_opening_range(df, entry["minutes"])], axis=1)
    for n in cfg.get("intraday_momentum", {}).get("first_hour_bars", []):
        result[f"intraday_mom_{n}"] = ind.compute_intraday_momentum(df, n)
    if cfg.get("time_features"):
        result = pd.concat([result, ind.compute_time_features(df, session_minutes(config))], axis=1)
    if cfg.get("cumulative_return"):
        result["cum_ret"] = ind.compute_cumulative_return(df)

    return result


def _compute_target(df: pd.DataFrame, target: str) -> pd.Series:
    """Parse target spec ('fwd_ret_N' or 'fwd_dir_N') and compute it."""
    parts = target.split("_")
    if len(parts) == 3 and parts[0] == "fwd":
        bars = int(parts[2])
        if parts[1] == "ret":
            return tgt.forward_return(df, bars)
        if parts[1] == "dir":
            return tgt.forward_direction(df, bars)
    raise ValueError(f"Unknown target '{target}'. Use 'fwd_ret_N' or 'fwd_dir_N'.")


def _save_features(df: pd.DataFrame, ticker: str) -> int:
    """Save feature-only DataFrame (no target_* columns) per date. Returns file count."""
    df = df.copy()
    target_cols = [c for c in df.columns if c.startswith("target_")]
    df = df.drop(columns=target_cols)
    df["_date"] = df["timestamp"].dt.date
    count = 0
    for date, group in df.groupby("_date"):
        date_str = str(date)
        ticker_dir = os.path.join(FEATURES_DIR, ticker)
        os.makedirs(ticker_dir, exist_ok=True)
        path = os.path.join(ticker_dir, f"{date_str}.parquet")
        group.drop(columns=["_date"]).to_parquet(path, index=False)
        count += 1
    return count


def _save_targets(df: pd.DataFrame, ticker: str) -> int:
    """Save target columns separately to data/processed/targets/. Returns file count."""
    target_cols = [c for c in df.columns if c.startswith("target_")]
    if not target_cols:
        return 0
    df = df[["timestamp", "ticker"] + target_cols].copy()
    df["_date"] = df["timestamp"].dt.date
    count = 0
    for date, group in df.groupby("_date"):
        date_str = str(date)
        ticker_dir = os.path.join(TARGETS_DIR, ticker)
        os.makedirs(ticker_dir, exist_ok=True)
        path = os.path.join(ticker_dir, f"{date_str}.parquet")
        group.drop(columns=["_date"]).to_parquet(path, index=False)
        count += 1
    return count


def _save_build(df: pd.DataFrame, ticker: str, days: list[str], config: dict) -> int:
    """Replace a ticker's saved features and targets for these days. Returns the number of feature files.

    Also records what they were built from, so load_feature_matrix() can tell whether they fit a request. The record
    is removed first and written last: if a build is interrupted there is none, and nothing half-finished gets used.

    The record covers this build only, not days saved by earlier ones. Every build loses its first day to indicator
    warmup, so a range pieced together from several builds would have a hole at each seam.
    """
    record_path = build_record_path(ticker)

    # A day can end up with no rows (warmup), so clear its old files rather than count on overwriting them
    old_paths = [record_path]
    old_paths += [os.path.join(d, ticker, f"{day}.parquet") for d in (FEATURES_DIR, TARGETS_DIR) for day in days]
    for path in old_paths:
        if os.path.exists(path):
            os.remove(path)

    n_files = 0
    if not df.empty:
        n_files = _save_features(df, ticker)
        _save_targets(df, ticker)

    os.makedirs(os.path.dirname(record_path), exist_ok=True)
    with open(f"{record_path}.tmp", "w") as f:
        json.dump({"code": loader.CODE_VERSION, "config": plain_config(config), "days": days}, f)
    os.replace(f"{record_path}.tmp", record_path)
    return n_files


def build_features(
    tickers: list[str],
    start: str,
    end: str,
    config: dict | None = None,
    target: str | None = None,
    save: bool = True,
) -> pd.DataFrame:
    """Build feature matrix for a list of tickers over a date range.

    Args:
        tickers: List of ticker symbols. Caller is responsible for using
                 point-in-time S&P 500 membership to avoid survivorship bias.
        start: Start date (YYYY-MM-DD).
        end: End date (YYYY-MM-DD).
        config: Override default indicator config (merged with defaults).
        target: Optional target variable spec (e.g. 'fwd_ret_1', 'fwd_dir_6').
        save: If True, write per-ticker-per-date parquets to data/processed/features/.

    Returns:
        Combined DataFrame with all features (and optional target column).
    """
    cfg = merge_config(config)
    validate_config(cfg)

    all_frames = []

    for i, ticker in enumerate(tickers):
        print(f"  [{i + 1}/{len(tickers)}] Computing features for {ticker}...")

        days = raw_days(ticker, start, end)
        raw = load_ticker_range(
            ticker, start, end,
            session_start=cfg["session_start"],
            session_end=cfg["session_end"],
        )

        if raw.empty:
            warnings.warn(f"No data for {ticker}, skipping")
            if save and days:
                _save_build(raw, ticker, days, cfg)
            continue

        featured = _compute_indicators(raw, cfg)
        featured["ticker"] = ticker

        # Always compute all standard targets — stored separately so changing
        # prediction horizon never requires rebuilding feature parquets.
        for t in ALL_TARGETS:
            try:
                featured[f"target_{t}"] = _compute_target(featured, t)
            except ValueError:
                pass

        # Drop NaN rows from indicator warmup (don't fill — that's making up data)
        feature_cols = [c for c in featured.columns if c not in
                        ["timestamp", "ticker", "open", "high", "low", "close",
                         "volume", "vwap", "trade_count"]
                        and not c.startswith("target_")]
        pre_drop = len(featured)
        featured = featured.dropna(subset=feature_cols)
        dropped = pre_drop - len(featured)
        if dropped > 0:
            print(f"    Dropped {dropped} warmup rows ({dropped}/{pre_drop})")

        if save:
            n_files = _save_build(featured, ticker, days, cfg)
            print(f"    Saved {n_files} daily feature files")

        all_frames.append(featured)

    if not all_frames:
        warnings.warn("No features generated for any ticker")
        return pd.DataFrame()

    result = pd.concat(all_frames, ignore_index=True)
    result = result.sort_values(["timestamp", "ticker"]).reset_index(drop=True)

    print(f"\nFeature matrix: {len(result)} rows × {len(result.columns)} columns")
    print(f"Tickers: {result['ticker'].nunique()}, "
          f"Date range: {result['timestamp'].dt.date.min()} to {result['timestamp'].dt.date.max()}")

    return result
