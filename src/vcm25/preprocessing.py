"""OHLCV preprocessing, return matrix construction, and dependence matrices for VCM25."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from vcm25.contracts import validate_return_matrix


def clean_ohlcv_data(
    raw_df: pd.DataFrame,
    excluded_tickers: Iterable[str] | None = None,
    drop_incomplete_days: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean raw OHLCV data following the VCM25 KDD preprocessing specification.

    Steps:
        1. Exclude tickers with systematic missing history (e.g., ``SSB``).
        2. Remove exact and ``(time, symbol)`` duplicate records.
        3. Remove rows violating OHLC integrity (``low > min(open, close)`` or
           ``high < max(open, close)`` or non-positive prices).
        4. Drop rows with missing price values.
        5. Optionally drop trading days that do not cover all active tickers.

    Args:
        raw_df: Raw OHLCV DataFrame with ``time, open, high, low, close, volume, symbol``.
        excluded_tickers: Tickers to exclude from the universe.
        drop_incomplete_days: Whether to keep only dates with full ticker coverage.

    Returns:
        Tuple of ``(clean_df, summary_stats)``.
    """
    df = raw_df.copy()
    df["time"] = pd.to_datetime(df["time"])
    stats: dict[str, int] = {"raw_rows": len(df)}

    if excluded_tickers:
        excluded_set = set(excluded_tickers)
        df = df[~df["symbol"].isin(excluded_set)]

    before_dup = len(df)
    df = df.drop_duplicates().drop_duplicates(subset=["time", "symbol"], keep="last")
    stats["duplicates_removed"] = before_dup - len(df)

    valid_ohlc = (
        (df["open"] > 0)
        & (df["high"] > 0)
        & (df["low"] > 0)
        & (df["close"] > 0)
        & (df["low"] <= df[["open", "close"]].min(axis=1))
        & (df["high"] >= df[["open", "close"]].max(axis=1))
        & (df["high"] >= df["low"])
    )
    stats["invalid_ohlc_removed"] = int((~valid_ohlc).sum())
    df = df[valid_ohlc]

    before_na = len(df)
    df = df.dropna(subset=["open", "high", "low", "close"])
    stats["missing_removed"] = before_na - len(df)

    n_tickers = df["symbol"].nunique()
    if drop_incomplete_days and n_tickers > 0:
        counts = df.groupby("time")["symbol"].nunique()
        complete_dates = counts[counts == n_tickers].index
        stats["incomplete_days_removed"] = int((counts < n_tickers).sum())
        df = df[df["time"].isin(complete_dates)]
    else:
        stats["incomplete_days_removed"] = 0

    df = df.sort_values(["time", "symbol"]).reset_index(drop=True)
    stats["final_rows"] = len(df)
    stats["final_tickers"] = int(df["symbol"].nunique())
    stats["trading_days"] = int(df["time"].nunique())
    return df, stats


def build_price_matrix(clean_df: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """Pivot clean OHLCV data into a wide price matrix (date x symbol).

    Args:
        clean_df: Clean OHLCV DataFrame.
        price_col: Price column to pivot (default ``'close'``).

    Returns:
        Wide price DataFrame indexed by ``time`` sorted ascending.
    """
    prices = clean_df.pivot(index="time", columns="symbol", values=price_col).sort_index()
    prices = prices.ffill().bfill()
    prices.index.name = "date"
    return prices


def compute_log_returns(price_matrix: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns ``ln(P_t / P_{t-1})`` from a wide price matrix.

    Args:
        price_matrix: Wide DataFrame of asset prices (date x symbol).

    Returns:
        Validated wide DataFrame of daily log returns.
    """
    returns = np.log(price_matrix / price_matrix.shift(1)).dropna(how="any")
    return validate_return_matrix(returns)


def compute_dependence_matrices(
    returns: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute covariance, Pearson correlation, and correlation distance matrices.

    Distance follows Mantegna's metric: ``d_ij = sqrt(2 * (1 - rho_ij))``.

    Args:
        returns: Daily log return matrix (date x symbol).

    Returns:
        Tuple of ``(cov_matrix, corr_matrix, distance_matrix)``.
    """
    validate_return_matrix(returns)
    cov_matrix = returns.cov()
    corr_matrix = returns.corr()
    clipped_corr = corr_matrix.clip(-1.0, 1.0)
    dist_values = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - clipped_corr.to_numpy(dtype=float))))
    np.fill_diagonal(dist_values, 0.0)
    distance_matrix = pd.DataFrame(
        dist_values,
        index=corr_matrix.index,
        columns=corr_matrix.columns,
    )
    return cov_matrix, corr_matrix, distance_matrix

