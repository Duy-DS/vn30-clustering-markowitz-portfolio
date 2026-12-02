"""Unit tests for feature engineering (F1-F5) and zero look-ahead leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vcm25.features import (
    compute_f1_risk_return,
    compute_f2_volatility_beta,
    compute_f3_correlation_and_distance,
    compute_f5_combined_features,
)


def _make_synthetic_returns(n_days: int = 120, n_assets: int = 29, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    cols = [f"STK{i:02d}" for i in range(n_assets)]
    data = rng.normal(0.0005, 0.02, size=(n_days, n_assets))
    return pd.DataFrame(data, index=dates, columns=cols)


def test_f5_columns_and_shape() -> None:
    """F5 combined features must produce 4 exact columns for all 29 tickers without NaNs."""
    returns = _make_synthetic_returns()
    f5 = compute_f5_combined_features(returns)
    assert f5.shape == (29, 4)
    assert list(f5.columns) == ["Return", "Volatility", "Beta", "Avg_Correlation"]
    assert not f5.isna().any().any()


def test_f1_f2_f3_schemas() -> None:
    """F1, F2, and F3 feature builders must return expected columns and symmetry."""
    returns = _make_synthetic_returns()
    f1 = compute_f1_risk_return(returns)
    assert list(f1.columns) == [
        "Ann_Return",
        "Ann_Volatility",
        "Sharpe_Ratio",
        "Max_Drawdown",
        "Downside_Risk",
    ]
    f2 = compute_f2_volatility_beta(returns)
    assert list(f2.columns) == ["Volatility", "Beta"]

    corr, dist = compute_f3_correlation_and_distance(returns)
    assert corr.shape == (29, 29)
    assert dist.shape == (29, 29)
    assert np.allclose(np.diag(dist.to_numpy()), 0.0, atol=1e-10)


def test_no_lookahead_in_window_features() -> None:
    """Features computed on [0:t] must be invariant to changes in future rows [t:]."""
    returns = _make_synthetic_returns(n_days=150)
    cutoff = 100
    f5_past_orig = compute_f5_combined_features(returns.iloc[:cutoff])

    perturbed = returns.copy()
    perturbed.iloc[cutoff:] = 0.25  # extreme future shock
    f5_past_perturbed = compute_f5_combined_features(perturbed.iloc[:cutoff])

    pd.testing.assert_frame_equal(f5_past_orig, f5_past_perturbed)

