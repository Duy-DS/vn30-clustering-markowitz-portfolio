"""Feature engineering for clustering scenarios F1-F5 in VCM25."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vcm25.contracts import validate_return_matrix
from vcm25.preprocessing import compute_dependence_matrices


def _max_drawdown_from_log_returns(log_returns: pd.Series) -> float:
    """Compute maximum drawdown from a daily log-return series."""
    nav = np.exp(log_returns.cumsum())
    running_max = nav.cummax()
    drawdown = (nav - running_max) / running_max
    return float(drawdown.min())


def compute_f1_risk_return(
    returns: pd.DataFrame,
    trading_days: int = 252,
) -> pd.DataFrame:
    """Compute F1 (Risk-Return Profile) features for each ticker.

    Columns: ``Ann_Return``, ``Ann_Volatility``, ``Sharpe_Ratio``,
    ``Max_Drawdown``, ``Downside_Risk``.

    Args:
        returns: Daily log-return matrix (date x symbol).
        trading_days: Number of trading days per year (default 252).

    Returns:
        DataFrame indexed by ticker symbol with F1 features.
    """
    validate_return_matrix(returns)
    rows = []
    for sym in returns.columns:
        r = returns[sym]
        ann_ret = float(r.mean() * trading_days)
        ann_vol = float(r.std() * np.sqrt(trading_days))
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
        mdd = _max_drawdown_from_log_returns(r)
        neg_r = r[r < 0]
        downside = float(neg_r.std() * np.sqrt(trading_days)) if len(neg_r) > 1 else 0.0
        rows.append(
            {
                "symbol": sym,
                "Ann_Return": ann_ret,
                "Ann_Volatility": ann_vol,
                "Sharpe_Ratio": sharpe,
                "Max_Drawdown": mdd,
                "Downside_Risk": downside,
            }
        )
    return pd.DataFrame(rows).set_index("symbol")


def compute_f2_volatility_beta(
    returns: pd.DataFrame,
    market_returns: pd.Series | None = None,
    trading_days: int = 252,
) -> pd.DataFrame:
    """Compute F2 (Systematic Risk Focus) features: ``Volatility`` and ``Beta``.

    Args:
        returns: Daily log-return matrix (date x symbol).
        market_returns: Optional market benchmark return series. If None, uses
            the equal-weighted cross-sectional mean of ``returns``.
        trading_days: Number of trading days per year (default 252).

    Returns:
        DataFrame indexed by ticker symbol with columns ``Volatility`` and ``Beta``.
    """
    validate_return_matrix(returns)
    mkt = returns.mean(axis=1) if market_returns is None else market_returns.reindex(returns.index)
    mkt_var = float(mkt.var())

    rows = []
    for sym in returns.columns:
        r = returns[sym]
        vol = float(r.std() * np.sqrt(trading_days))
        beta = float(r.cov(mkt) / mkt_var) if mkt_var > 0 else 0.0
        rows.append({"symbol": sym, "Volatility": vol, "Beta": beta})
    return pd.DataFrame(rows).set_index("symbol")


def compute_f3_correlation_and_distance(
    returns: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute F3 (Correlation Structure) matrices for K-Means and Hierarchical clustering.

    Args:
        returns: Daily log-return matrix (date x symbol).

    Returns:
        Tuple of ``(corr_matrix, distance_matrix)``.
    """
    _, corr_matrix, distance_matrix = compute_dependence_matrices(returns)
    return corr_matrix, distance_matrix


def compute_f4_technical_features(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Compute F4 (Technical Behavior) features: ``Trend_Bias``, ``RSI``, ``BB_Width``, ``Norm_ATR``.

    Args:
        clean_df: Clean OHLCV DataFrame containing ``time, high, low, close, symbol``.

    Returns:
        DataFrame indexed by ticker symbol with mean F4 technical indicators.
    """
    rows = []
    for sym, grp in clean_df.sort_values("time").groupby("symbol"):
        close = grp["close"].astype(float)
        high = grp["high"].astype(float)
        low = grp["low"].astype(float)

        ma50 = close.rolling(window=50).mean()
        trend_bias = ((close - ma50) / (ma50 + 1e-9)).mean()

        delta = close.diff()
        gain = delta.where(delta > 0, 0.0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-9)
        rsi = (100.0 - (100.0 / (1.0 + rs))).mean()

        ma20 = close.rolling(window=20).mean()
        std20 = close.rolling(window=20).std()
        bb_width = ((4.0 * std20) / (ma20 + 1e-9)).mean()

        tr = pd.concat(
            [
                high - low,
                (high - close.shift(1)).abs(),
                (low - close.shift(1)).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr = tr.rolling(window=14).mean()
        norm_atr = (atr / (close + 1e-9)).mean()

        rows.append(
            {
                "symbol": sym,
                "Trend_Bias": float(trend_bias),
                "RSI": float(rsi),
                "BB_Width": float(bb_width),
                "Norm_ATR": float(norm_atr),
            }
        )
    return pd.DataFrame(rows).set_index("symbol")


def compute_f5_combined_features(
    returns: pd.DataFrame,
    market_returns: pd.Series | None = None,
    trading_days: int = 252,
) -> pd.DataFrame:
    """Compute F5 (Hybrid Approach) 4D features: ``Return, Volatility, Beta, Avg_Correlation``.

    Args:
        returns: Daily log-return matrix (date x symbol).
        market_returns: Optional market benchmark series. If None, uses universe mean.
        trading_days: Number of trading days per year (default 252).

    Returns:
        DataFrame indexed by ticker symbol with F5 columns.
    """
    validate_return_matrix(returns)
    mkt = returns.mean(axis=1) if market_returns is None else market_returns.reindex(returns.index)
    mkt_var = float(mkt.var())
    corr_matrix = returns.corr()

    rows = []
    for sym in returns.columns:
        r = returns[sym]
        ann_ret = float(r.mean() * trading_days)
        ann_vol = float(r.std() * np.sqrt(trading_days))
        beta = float(r.cov(mkt) / mkt_var) if mkt_var > 0 else 0.0
        avg_corr = float(corr_matrix[sym].drop(sym).mean())
        rows.append(
            {
                "symbol": sym,
                "Return": ann_ret,
                "Volatility": ann_vol,
                "Beta": beta,
                "Avg_Correlation": avg_corr,
            }
        )
    return pd.DataFrame(rows).set_index("symbol")

