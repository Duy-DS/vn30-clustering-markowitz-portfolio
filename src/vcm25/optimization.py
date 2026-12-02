"""Markowitz Mean-Variance portfolio optimization solvers for VCM25."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from vcm25.contracts import validate_weights


def _ensure_psd(cov_matrix: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Ensure covariance matrix is symmetric positive semi-definite."""
    sym = 0.5 * (cov_matrix + cov_matrix.T)
    eigvals = np.linalg.eigvalsh(sym)
    if eigvals.min() < eps:
        sym = sym + (eps - eigvals.min()) * np.eye(sym.shape[0])
    return sym


def equal_weight_portfolio(n_assets: int) -> np.ndarray:
    """Return equal-weight (1/N) benchmark portfolio weights.

    Args:
        n_assets: Number of assets in the universe.

    Returns:
        1D numpy array of weights summing to 1.0.
    """
    if n_assets <= 0:
        raise ValueError("n_assets must be positive.")
    return np.full(n_assets, 1.0 / n_assets, dtype=float)


def _build_slsqp_constraints(
    cluster_ids: np.ndarray | None = None,
    cluster_caps: dict[int, float] | None = None,
) -> list[dict[str, object]]:
    """Build SLSQP equality/inequality constraints for full investment and cluster caps."""
    constraints: list[dict[str, object]] = [
        {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
    ]
    if cluster_ids is not None and cluster_caps:
        c_arr = np.asarray(cluster_ids)
        for cid, cap in cluster_caps.items():
            mask = c_arr == cid
            if mask.any():
                constraints.append(
                    {
                        "type": "ineq",
                        "fun": lambda w, m=mask, c=float(cap): float(c - np.sum(w[m])),
                    }
                )
    return constraints


def solve_gmv_portfolio(
    cov_matrix: np.ndarray | pd.DataFrame,
    cluster_ids: np.ndarray | None = None,
    cluster_caps: dict[int, float] | None = None,
) -> np.ndarray:
    """Solve Global Minimum Variance (GMV) Defensive Markowitz portfolio.

    Minimizes ``w^T Sigma w`` subject to ``sum(w) = 1``, ``w >= 0``,
    and optional per-cluster upper bounds.

    Args:
        cov_matrix: Asset covariance matrix (N x N).
        cluster_ids: Optional array of cluster labels aligned with assets.
        cluster_caps: Optional mapping ``{cluster_id: max_weight}``.

    Returns:
        Validated optimal weight array of shape ``(N,)``.
    """
    Sigma = _ensure_psd(np.asarray(cov_matrix, dtype=float))
    n = Sigma.shape[0]
    w0 = equal_weight_portfolio(n)
    bounds = [(0.0, 1.0)] * n
    constraints = _build_slsqp_constraints(cluster_ids, cluster_caps)

    res = minimize(
        lambda w: float(w @ Sigma @ w),
        w0,
        jac=lambda w: 2.0 * (Sigma @ w),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )

    if not res.success or res.x is None:
        return w0
    return validate_weights(res.x)


def solve_target_return_portfolio(
    mu: np.ndarray | pd.Series,
    cov_matrix: np.ndarray | pd.DataFrame,
    target_daily_return: float,
    cluster_ids: np.ndarray | None = None,
    cluster_caps: dict[int, float] | None = None,
) -> np.ndarray:
    """Solve Target-Return Aggressive Markowitz portfolio, falling back to GMV if infeasible.

    Minimizes ``w^T Sigma w`` subject to ``w^T mu >= target_daily_return``,
    ``sum(w) = 1``, ``w >= 0``, and optional cluster caps.

    Args:
        mu: Expected daily return vector of shape ``(N,)``.
        cov_matrix: Asset covariance matrix (N x N).
        target_daily_return: Minimum required daily expected return.
        cluster_ids: Optional array of cluster labels aligned with assets.
        cluster_caps: Optional mapping ``{cluster_id: max_weight}``.

    Returns:
        Validated optimal weight array of shape ``(N,)``.
    """
    mu_arr = np.asarray(mu, dtype=float).ravel()
    Sigma = _ensure_psd(np.asarray(cov_matrix, dtype=float))
    n = len(mu_arr)
    w0 = equal_weight_portfolio(n)
    bounds = [(0.0, 1.0)] * n
    constraints = _build_slsqp_constraints(cluster_ids, cluster_caps)
    constraints.append(
        {"type": "ineq", "fun": lambda w: float(mu_arr @ w - float(target_daily_return))}
    )

    res = minimize(
        lambda w: float(w @ Sigma @ w),
        w0,
        jac=lambda w: 2.0 * (Sigma @ w),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )

    if not res.success or res.x is None:
        return solve_gmv_portfolio(Sigma, cluster_ids=cluster_ids, cluster_caps=cluster_caps)
    return validate_weights(res.x)


def solve_max_sharpe_portfolio(
    mu: np.ndarray | pd.Series,
    cov_matrix: np.ndarray | pd.DataFrame,
    risk_free_daily: float = 0.0,
    cluster_ids: np.ndarray | None = None,
    cluster_caps: dict[int, float] | None = None,
) -> np.ndarray:
    """Solve Maximum Sharpe Ratio portfolio subject to long-only and full-investment constraints.

    Args:
        mu: Expected daily return vector of shape ``(N,)``.
        cov_matrix: Asset covariance matrix (N x N).
        risk_free_daily: Daily risk-free rate (default 0.0).
        cluster_ids: Optional array of cluster labels aligned with assets.
        cluster_caps: Optional mapping ``{cluster_id: max_weight}``.

    Returns:
        Validated optimal weight array of shape ``(N,)``.
    """
    mu_excess = np.asarray(mu, dtype=float).ravel() - float(risk_free_daily)
    Sigma = _ensure_psd(np.asarray(cov_matrix, dtype=float))
    n = len(mu_excess)

    if (mu_excess <= 0).all():
        return solve_gmv_portfolio(Sigma, cluster_ids=cluster_ids, cluster_caps=cluster_caps)

    w0 = equal_weight_portfolio(n)
    bounds = [(0.0, 1.0)] * n
    constraints = _build_slsqp_constraints(cluster_ids, cluster_caps)

    def neg_sharpe(w: np.ndarray) -> float:
        vol = float(np.sqrt(max(float(w @ Sigma @ w), 1e-12)))
        return -float(mu_excess @ w) / vol

    res = minimize(
        neg_sharpe,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )

    if not res.success or res.x is None:
        return solve_gmv_portfolio(Sigma, cluster_ids=cluster_ids, cluster_caps=cluster_caps)
    return validate_weights(res.x)
