"""VCM25: VN30 Portfolio Optimization via Behavioral Clustering & Markowitz Mean-Variance."""

from vcm25.backtesting import compute_portfolio_metrics, run_rolling_backtest, run_static_backtest
from vcm25.clustering import (
    evaluate_kmeans_k_range,
    fit_hierarchical_clusters,
    fit_kmeans_clusters,
    project_pca,
    scale_features,
)
from vcm25.data_loader import (
    load_benchmark_indices,
    load_feature_table,
    load_raw_ohlcv,
    load_return_matrix,
    load_yaml_config,
)
from vcm25.features import (
    compute_f1_risk_return,
    compute_f2_volatility_beta,
    compute_f3_correlation_and_distance,
    compute_f4_technical_features,
    compute_f5_combined_features,
)
from vcm25.optimization import (
    equal_weight_portfolio,
    solve_gmv_portfolio,
    solve_max_sharpe_portfolio,
    solve_target_return_portfolio,
)
from vcm25.preprocessing import (
    build_price_matrix,
    clean_ohlcv_data,
    compute_dependence_matrices,
    compute_log_returns,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "load_yaml_config",
    "load_raw_ohlcv",
    "load_benchmark_indices",
    "load_return_matrix",
    "load_feature_table",
    "clean_ohlcv_data",
    "build_price_matrix",
    "compute_log_returns",
    "compute_dependence_matrices",
    "compute_f1_risk_return",
    "compute_f2_volatility_beta",
    "compute_f3_correlation_and_distance",
    "compute_f4_technical_features",
    "compute_f5_combined_features",
    "scale_features",
    "evaluate_kmeans_k_range",
    "fit_kmeans_clusters",
    "fit_hierarchical_clusters",
    "project_pca",
    "equal_weight_portfolio",
    "solve_gmv_portfolio",
    "solve_target_return_portfolio",
    "solve_max_sharpe_portfolio",
    "compute_portfolio_metrics",
    "run_static_backtest",
    "run_rolling_backtest",
]
