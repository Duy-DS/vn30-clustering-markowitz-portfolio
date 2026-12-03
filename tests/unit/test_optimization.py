"""Unit tests for Markowitz Mean-Variance optimization constraints."""

from __future__ import annotations

import numpy as np

from vcm25.optimization import (
    equal_weight_portfolio,
    solve_gmv_portfolio,
    solve_max_sharpe_portfolio,
    solve_target_return_portfolio,
)


def _sample_mu_sigma(n_assets: int = 10, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0006, 0.018, size=(300, n_assets))
    return rets.mean(axis=0), np.cov(rets, rowvar=False)


def test_markowitz_long_only_and_full_investment() -> None:
    """All Markowitz solvers must satisfy sum(w) == 1 and w >= 0."""
    mu, sigma = _sample_mu_sigma(n_assets=12)

    w_eq = equal_weight_portfolio(12)
    w_gmv = solve_gmv_portfolio(sigma)
    w_sharpe = solve_max_sharpe_portfolio(mu, sigma)
    w_target = solve_target_return_portfolio(mu, sigma, target_daily_return=0.0005)

    for w in (w_eq, w_gmv, w_sharpe, w_target):
        assert w.shape == (12,)
        assert np.isclose(w.sum(), 1.0, atol=1e-5)
        assert (w >= -1e-6).all()


def test_gmv_has_lowest_or_equal_variance_vs_equal_weight() -> None:
    """GMV portfolio variance must not exceed Equal-Weight portfolio variance."""
    _, sigma = _sample_mu_sigma(n_assets=15)
    w_gmv = solve_gmv_portfolio(sigma)
    w_eq = equal_weight_portfolio(15)

    var_gmv = float(w_gmv.T @ sigma @ w_gmv)
    var_eq = float(w_eq.T @ sigma @ w_eq)
    assert var_gmv <= var_eq + 1e-8


def test_cluster_caps_respected() -> None:
    """Optional per-cluster weight caps must be honored by GMV solver."""
    _, sigma = _sample_mu_sigma(n_assets=8)
    cluster_ids = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    caps = {0: 0.30, 1: 0.30, 2: 0.30, 3: 0.30}

    w = solve_gmv_portfolio(sigma, cluster_ids=cluster_ids, cluster_caps=caps)
    for cid, cap in caps.items():
        assert w[cluster_ids == cid].sum() <= cap + 1e-4

