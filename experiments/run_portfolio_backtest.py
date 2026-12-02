"""Run static Markowitz and rolling out-of-sample backtest (500d/20d) for VCM25."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from vcm25.backtesting import compute_portfolio_metrics, run_rolling_backtest, run_static_backtest
from vcm25.data_loader import load_benchmark_indices, load_return_matrix, load_yaml_config
from vcm25.optimization import (
    equal_weight_portfolio,
    solve_gmv_portfolio,
    solve_max_sharpe_portfolio,
)
from vcm25.visualizer import plot_equity_curves


def main() -> None:
    """Execute static & rolling out-of-sample Markowitz backtests and export results."""
    root = Path(__file__).resolve().parents[1]
    data_cfg = load_yaml_config(root / "configs" / "data_config.yaml")
    bt_cfg = load_yaml_config(root / "configs" / "backtest_config.yaml")

    returns = load_return_matrix(root / data_cfg["paths"]["return_matrix"])
    trading_days = int(bt_cfg["optimization"].get("trading_days_per_year", 252))
    window_size = int(bt_cfg["rolling_backtest"].get("estimation_window_days", 500))
    holding_period = int(bt_cfg["rolling_backtest"].get("rebalance_frequency_days", 20))
    target_annual = float(
        bt_cfg["optimization"]["strategies"]["max_sharpe_aggressive"].get(
            "target_return_annual", 0.14
        )
    )

    mu = returns.mean().to_numpy(dtype=float)
    sigma = returns.cov().to_numpy(dtype=float)
    w_gmv = solve_gmv_portfolio(sigma)
    w_sharpe = solve_max_sharpe_portfolio(mu, sigma)
    w_eq = equal_weight_portfolio(returns.shape[1])

    weights_df = pd.DataFrame(
        {
            "symbol": returns.columns,
            "gmv_defensive": w_gmv,
            "max_sharpe_aggressive": w_sharpe,
            "equal_weight": w_eq,
        }
    )

    _, static_summary = run_static_backtest(
        returns,
        {
            "GMV Defensive": w_gmv,
            "Max Sharpe Aggressive": w_sharpe,
            "Equal-Weight (1/N)": w_eq,
        },
        trading_days=trading_days,
    )

    oos_returns, rolling_summary, rebalance_log = run_rolling_backtest(
        returns,
        window_size=window_size,
        holding_period=holding_period,
        trading_days=trading_days,
        target_annual_return=target_annual,
        use_max_sharpe_for_aggressive=True,
    )

    idx_prices = load_benchmark_indices(root / data_cfg["paths"]["raw_index_data"])
    idx_log_ret = np.log(idx_prices / idx_prices.shift(1)).reindex(oos_returns.index).dropna(how="all")
    for bench_col in ["VNINDEX", "VN30"]:
        if bench_col in idx_log_ret.columns:
            oos_returns[bench_col] = idx_log_ret[bench_col].fillna(0.0)
            m = compute_portfolio_metrics(oos_returns[bench_col], trading_days=trading_days)
            rolling_summary.loc[bench_col] = m

    out_tables = root / "outputs" / "tables"
    out_figures = root / "outputs" / "figures"
    out_tables.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    weights_df.to_csv(out_tables / "markowitz_static_weights.csv", index=False)
    static_summary.to_csv(out_tables / "static_backtest_metrics.csv")
    rolling_summary.to_csv(out_tables / "rolling_backtest_metrics.csv")
    rebalance_log.to_csv(out_tables / "rolling_rebalance_log.csv", index=False)

    plot_equity_curves(
        oos_returns,
        out_figures / "rolling_backtest_equity_curves.png",
        title=f"Rolling Out-of-Sample Equity Curves ({window_size}d / {holding_period}d)",
    )

    print("[VCM25] Rolling backtest complete. Metrics summary:")
    print(rolling_summary.round(4).to_string())


if __name__ == "__main__":
    main()

