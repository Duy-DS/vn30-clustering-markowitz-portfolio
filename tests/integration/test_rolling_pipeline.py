"""Integration tests for the closed-loop 500d/20d rolling out-of-sample backtest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from vcm25.backtesting import run_rolling_backtest
from vcm25.data_loader import load_return_matrix


def test_rolling_pipeline_500d_20d_on_vn30_returns() -> None:
    """Rolling backtest (500d/20d) on 29 VN30 tickers must complete cleanly without NaNs."""
    root = Path(__file__).resolve().parents[2]
    returns = load_return_matrix(root / "data" / "processed" / "return_matrix_clean.csv")
    assert returns.shape[1] == 29

    oos_df, summary_df, rebal_df = run_rolling_backtest(
        returns,
        window_size=500,
        holding_period=20,
        trading_days=252,
    )

    assert not oos_df.empty
    assert not oos_df.isna().any().any()
    assert list(oos_df.columns) == ["GMV Defensive", "Max Sharpe Aggressive", "Equal-Weight (1/N)"]
    assert set(summary_df.index) == {"GMV Defensive", "Max Sharpe Aggressive", "Equal-Weight (1/N)"}
    assert len(rebal_df) >= 40


def test_rolling_backtest_has_zero_lookahead_bias() -> None:
    """Perturbing returns after a cutoff date must not alter OOS returns before that date."""
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2020-01-02", periods=600)
    cols = [f"A{i}" for i in range(6)]
    returns = pd.DataFrame(rng.normal(0.0004, 0.015, size=(600, 6)), index=dates, columns=cols)

    oos_orig, _, _ = run_rolling_backtest(returns, window_size=500, holding_period=20)

    perturbed = returns.copy()
    cutoff_date = dates[540]
    perturbed.loc[cutoff_date:] = -0.10  # severe future shock after day 540
    oos_pert, _, _ = run_rolling_backtest(perturbed, window_size=500, holding_period=20)

    pd.testing.assert_frame_equal(
        oos_orig.loc[oos_orig.index < cutoff_date],
        oos_pert.loc[oos_pert.index < cutoff_date],
    )

