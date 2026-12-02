"""Markowitz Mean-Variance portfolio optimization solvers using CVXPY for VCM25."""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd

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


def _build_base_constraints(
    w: cp.Variable,
    cluster_ids: np.ndarray | None = None,
    cluster_caps: dict[int, float] | None = None,
) -> list[cp.Constraint]:
    """Build standard long-only, full-investment, and optional cluster cap constraints."""
    constraints: list[cp.Constraint] = [cp.sum(w) == 1.0, w >= 0.0]
    if cluster_ids is not None and cluster_caps:
        for cid, cap in cluster_caps.items():
            mask = np.asarray(cluster_ids) == cid
            if mask.any():
                constraints.append(cp.sum(w[mask]) <= float(cap))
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
    w = cp.Variable(n)
    objective = cp.Minimize(cp.quad_form(w, Sigma))
    constraints = _build_base_constraints(w, cluster_ids, cluster_caps)

    prob = cp.Problem(objective, constraints)
    try:
        prob.solve(solver=cp.SCS, verbose=False)
    except cp.SolverError:
        prob.solve(verbose=False)

    if w.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
        return equal_weight_portfolio(n)
    return validate_weights(w.value)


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

    w = cp.Variable(n)
    objective = cp.Minimize(cp.quad_form(w, Sigma))
    constraints = _build_base_constraints(w, cluster_ids, cluster_caps)
    constraints.append(mu_arr @ w >= float(target_daily_return))

    prob = cp.Problem(objective, constraints)
    try:
        prob.solve(solver=cp.SCS, verbose=False)
    except cp.SolverError:
        prob.solve(verbose=False)

    if w.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
        return solve_gmv_portfolio(Sigma, cluster_ids=cluster_ids, cluster_caps=cluster_caps)
    return validate_weights(w.value)


def solve_max_sharpe_portfolio(
    mu: np.ndarray | pd.Series,
    cov_matrix: np.ndarray | pd.DataFrame,
    risk_free_daily: float = 0.0,
    cluster_ids: np.ndarray | None = None,
    cluster_caps: dict[int, float] | None = None,
) -> np.ndarray:
    """Solve Maximum Sharpe Ratio portfolio via Charnes-Cooper convex transformation.

    Args:
        mu: Expected daily return vector of shape ``(N,)``.
        cov_matrix: Asset covariance matrix (N x N).
        risk_free_daily: Daily risk-free rate (default 0.0).
        cluster_ids: Optional array of cluster labels aligned with assets.
        cluster_caps: Optional mapping ``{cluster_id: max_weight}``.

    Returns:
        Validated optimal weight array of shape ``(N,)``.
    """
    mu_arr = np.asarray(mu, dtype=float).ravel() - float(risk_free_daily)
    Sigma = _ensure_psd(np.asarray(cov_matrix, dtype=float))
    n = len(mu_arr)

    if (mu_arr <= 0).all():
        return solve_gmv_portfolio(Sigma, cluster_ids=cluster_ids, cluster_caps=cluster_caps)

    y = cp.Variable(n)
    kappa = cp.Variable(nonneg=True)
    constraints: list[cp.Constraint] = [
        mu_arr @ y == 1.0,
        cp.sum(y) == kappa,
        y >= 0.0,
        kappa >= 1e-8,
    ]
    if cluster_ids is not None and cluster_caps:
        for cid, cap in cluster_caps.items():
            mask = np.asarray(cluster_ids) == cid
            if mask.any():
                constraints.append(cp.sum(y[mask]) <= float(cap) * kappa)

    prob = cp.Problem(cp.Minimize(cp.quad_form(y, Sigma)), constraints)
    try:
        prob.solve(solver=cp.SCS, verbose=False)
    except cp.SolverError:
        prob.solve(verbose=False)

    if (
        y.value is None
        or kappa.value is None
        or kappa.value <= 1e-8
        or prob.status not in ("optimal", "optimal_inaccurate")
    ):
        return solve_gmv_portfolio(Sigma, cluster_ids=cluster_ids, cluster_caps=cluster_caps)

    weights = np.asarray(y.value, dtype=float) / float(kappa.value)
    return validate_weights(weights)
