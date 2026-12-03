"""Static in-sample and rolling out-of-sample backtesting engine for VCM25."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vcm25.contracts import validate_return_matrix, validate_weights
from vcm25.optimization import (
    equal_weight_portfolio,
    solve_gmv_portfolio,
    solve_max_sharpe_portfolio,
    solve_target_return_portfolio,
)


def compute_portfolio_metrics(
    daily_log_returns: pd.Series,
    trading_days: int = 252,
    risk_free_annual: float = 0.0,
) -> dict[str, float]:
    """Compute annualized return, volatility, Sharpe ratio, max drawdown, and downside risk.

    Args:
        daily_log_returns: Series of portfolio daily log returns.
        trading_days: Trading days per year (default 252).
        risk_free_annual: Annualized risk-free rate (default 0.0).

    Returns:
        Dictionary of performance metrics.
    """
    r = daily_log_returns.dropna()
    if r.empty:
        return {
            "annual_return": 0.0,
            "annual_volatility": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "downside_risk": 0.0,
            "cumulative_return": 0.0,
        }

    ann_ret = float(r.mean() * trading_days)
    ann_vol = float(r.std() * np.sqrt(trading_days))
    sharpe = (ann_ret - risk_free_annual) / ann_vol if ann_vol > 0 else 0.0

    nav = np.exp(r.cumsum())
    running_max = nav.cummax()
    drawdown = (nav - running_max) / running_max
    max_dd = float(drawdown.min())

    neg_r = r[r < 0]
    downside = float(neg_r.std() * np.sqrt(trading_days)) if len(neg_r) > 1 else 0.0
    cum_ret = float(nav.iloc[-1] - 1.0)

    return {
        "annual_return": ann_ret,
        "annual_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "downside_risk": downside,
        "cumulative_return": cum_ret,
    }


def run_static_backtest(
    returns: pd.DataFrame,
    weights_map: dict[str, np.ndarray],
    trading_days: int = 252,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run an in-sample static backtest for one or more fixed weight vectors.

    Args:
        returns: Daily log-return matrix (date x symbol).
        weights_map: Mapping ``{strategy_name: weights_array}``.
        trading_days: Trading days per year.

    Returns:
        Tuple of ``(daily_returns_df, metrics_summary_df)``.
    """
    validate_return_matrix(returns)
    daily_dict: dict[str, pd.Series] = {}
    summary_rows = []

    for name, w in weights_map.items():
        w_valid = validate_weights(w)
        if len(w_valid) != returns.shape[1]:
            raise ValueError(f"Weight length {len(w_valid)} != n_assets {returns.shape[1]}.")
        port_ret = pd.Series(
            returns.to_numpy(dtype=float) @ w_valid,
            index=returns.index,
            name=name,
        )
        daily_dict[name] = port_ret
        metrics = compute_portfolio_metrics(port_ret, trading_days=trading_days)
        metrics["strategy"] = name
        summary_rows.append(metrics)

    daily_df = pd.DataFrame(daily_dict, index=returns.index)
    summary_df = pd.DataFrame(summary_rows).set_index("strategy")
    return daily_df, summary_df


def run_rolling_backtest(
    returns: pd.DataFrame,
    window_size: int = 500,
    holding_period: int = 20,
    trading_days: int = 252,
    target_annual_return: float = 0.14,
    use_max_sharpe_for_aggressive: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run a strict no-look-ahead-bias walk-forward rolling out-of-sample backtest.

    At each rebalance index ``t``:
        - Training window is strictly ``returns.iloc[t - window_size : t]``.
        - Out-of-sample holding window is ``returns.iloc[t : t + holding_period]``.

    Strategies evaluated:
        - ``GMV Defensive``
        - ``Max Sharpe Aggressive`` (or Target Return if ``use_max_sharpe_for_aggressive=False``)
        - ``Equal-Weight (1/N)``

    Args:
        returns: Daily log-return matrix (date x symbol).
        window_size: Estimation window in trading days (default 500).
        holding_period: Rebalance frequency / holding period in trading days (default 20).
        trading_days: Trading days per year (default 252).
        target_annual_return: Target annualized return when using target-return mode.
        use_max_sharpe_for_aggressive: If True, solve Max Sharpe; else Target Return.

    Returns:
        Tuple of ``(oos_returns_df, metrics_summary_df, rebalance_log_df)``.
    """
    validate_return_matrix(returns)
    if len(returns) <= window_size + holding_period:
        raise ValueError(
            f"Not enough rows ({len(returns)}) for window_size={window_size} "
            f"and holding_period={holding_period}."
        )

    n_assets = returns.shape[1]
    w_eq = equal_weight_portfolio(n_assets)
    target_daily = target_annual_return / trading_days

    oos_dates: list[pd.Timestamp] = []
    ret_gmv: list[float] = []
    ret_agg: list[float] = []
    ret_eq: list[float] = []
    rebalance_logs: list[dict[str, object]] = []

    for t in range(window_size, len(returns) - holding_period + 1, holding_period):
        train_slice = returns.iloc[t - window_size : t]
        test_slice = returns.iloc[t : t + holding_period]

        mu_t = train_slice.mean().to_numpy(dtype=float)
        sigma_t = train_slice.cov().to_numpy(dtype=float)

        w_gmv = solve_gmv_portfolio(sigma_t)
        if use_max_sharpe_for_aggressive:
            w_agg = solve_max_sharpe_portfolio(mu_t, sigma_t)
        else:
            w_agg = solve_target_return_portfolio(mu_t, sigma_t, target_daily_return=target_daily)

        test_arr = test_slice.to_numpy(dtype=float)
        oos_dates.extend(test_slice.index.tolist())
        ret_gmv.extend((test_arr @ w_gmv).tolist())
        ret_agg.extend((test_arr @ w_agg).tolist())
        ret_eq.extend((test_arr @ w_eq).tolist())

        rebalance_logs.append(
            {
                "rebalance_date": test_slice.index[0],
                "train_start": train_slice.index[0],
                "train_end": train_slice.index[-1],
                "n_active_gmv": int((w_gmv > 1e-4).sum()),
                "n_active_agg": int((w_agg > 1e-4).sum()),
            }
        )

    oos_df = pd.DataFrame(
        {
            "GMV Defensive": ret_gmv,
            "Max Sharpe Aggressive": ret_agg,
            "Equal-Weight (1/N)": ret_eq,
        },
        index=pd.DatetimeIndex(oos_dates, name="date"),
    )

    summary_rows = []
    for col in oos_df.columns:
        m = compute_portfolio_metrics(oos_df[col], trading_days=trading_days)
        m["strategy"] = col
        summary_rows.append(m)
    summary_df = pd.DataFrame(summary_rows).set_index("strategy")
    rebalance_df = pd.DataFrame(rebalance_logs)
    return oos_df, summary_df, rebalance_df

