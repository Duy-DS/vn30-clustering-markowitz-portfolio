"""Data contracts and schema validation utilities for VCM25."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def validate_return_matrix(
    returns: pd.DataFrame,
    expected_tickers: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Validate that a return matrix is non-empty, numeric, and free of NaNs.

    Args:
        returns: Wide DataFrame indexed by date with ticker symbols as columns.
        expected_tickers: Optional collection of required ticker symbols.

    Returns:
        Validated return matrix DataFrame.

    Raises:
        ValueError: If the matrix is empty, contains NaN/inf, or misses expected tickers.
    """
    if returns.empty:
        raise ValueError("Return matrix must not be empty.")
    if returns.isna().any().any():
        raise ValueError("Return matrix contains NaN values.")
    if not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("Return matrix contains non-finite (inf/-inf) values.")

    if expected_tickers is not None:
        missing = sorted(set(expected_tickers) - set(returns.columns))
        if missing:
            raise ValueError(f"Return matrix missing expected tickers: {missing}")

    return returns


def validate_square_matrix(
    matrix: pd.DataFrame,
    name: str = "matrix",
    require_symmetric: bool = True,
) -> pd.DataFrame:
    """Validate a square ticker-by-ticker matrix (covariance, correlation, or distance).

    Args:
        matrix: Square DataFrame with matching index and columns.
        name: Descriptive name for error messages.
        require_symmetric: Whether to verify symmetry within numerical tolerance.

    Returns:
        Validated square DataFrame.

    Raises:
        ValueError: If the matrix is not square, has NaNs, or fails symmetry check.
    """
    if matrix.empty:
        raise ValueError(f"{name} must not be empty.")
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be square, got shape {matrix.shape}.")
    if list(matrix.index) != list(matrix.columns):
        raise ValueError(f"{name} index and columns must match in order.")
    if matrix.isna().any().any():
        raise ValueError(f"{name} contains NaN values.")

    if require_symmetric:
        arr = matrix.to_numpy(dtype=float)
        if not np.allclose(arr, arr.T, atol=1e-8):
            raise ValueError(f"{name} is not symmetric within tolerance 1e-8.")

    return matrix


def validate_feature_table(
    features: pd.DataFrame,
    required_columns: Iterable[str],
    min_rows: int = 2,
) -> pd.DataFrame:
    """Validate a clustering feature table against required columns.

    Args:
        features: Feature DataFrame indexed by ticker symbol.
        required_columns: Column names required for the scenario.
        min_rows: Minimum number of rows required.

    Returns:
        Validated feature DataFrame.

    Raises:
        ValueError: If required columns are missing, rows are insufficient, or NaNs exist.
    """
    missing = [col for col in required_columns if col not in features.columns]
    if missing:
        raise ValueError(f"Feature table missing required columns: {missing}")
    if len(features) < min_rows:
        raise ValueError(f"Feature table requires at least {min_rows} rows, got {len(features)}.")
    if features[list(required_columns)].isna().any().any():
        raise ValueError("Feature table contains NaN values in required columns.")

    return features


def validate_weights(
    weights: np.ndarray | pd.Series,
    atol: float = 1e-5,
) -> np.ndarray:
    """Validate portfolio weights satisfy long-only and full-investment constraints.

    Args:
        weights: 1D array or Series of portfolio weights.
        atol: Numerical tolerance for sum-to-one and non-negativity checks.

    Returns:
        Validated 1D numpy array of weights.

    Raises:
        ValueError: If weights contain NaN, negative values, or do not sum to 1.
    """
    arr = np.asarray(weights, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("Portfolio weights must not be empty.")
    if not np.isfinite(arr).all():
        raise ValueError("Portfolio weights contain NaN or infinite values.")
    if (arr < -atol).any():
        raise ValueError(f"Portfolio weights violate long-only constraint (min={arr.min():.6f}).")
    if not np.isclose(arr.sum(), 1.0, atol=atol):
        raise ValueError(f"Portfolio weights must sum to 1.0, got {arr.sum():.6f}.")
    return np.clip(arr, 0.0, None)

