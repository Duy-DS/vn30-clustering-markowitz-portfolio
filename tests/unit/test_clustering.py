"""Unit tests for K-Means, Hierarchical (Ward), and PCA clustering."""

from __future__ import annotations

from pathlib import Path

from vcm25.clustering import (
    evaluate_kmeans_k_range,
    fit_hierarchical_clusters,
    fit_kmeans_clusters,
    project_pca,
)
from vcm25.data_loader import load_feature_table


def test_f5_clustering_4_clusters_on_29_tickers() -> None:
    """F5 dataset must cluster 29 VN30 tickers into k=4 valid clusters."""
    root = Path(__file__).resolve().parents[2]
    f5_path = root / "data" / "features" / "F5_Combined_Features.csv"
    f5_df = load_feature_table(f5_path, id_column="Symbol")[
        ["Return", "Volatility", "Beta", "Avg_Correlation"]
    ]
    assert len(f5_df) == 29

    labels_km, sil, _ = fit_kmeans_clusters(f5_df, n_clusters=4, random_state=42)
    assert len(labels_km) == 29
    assert set(labels_km.unique()) == {0, 1, 2, 3}
    assert -1.0 <= sil <= 1.0
    assert sil > 0.2

    labels_hc, linkage_mat = fit_hierarchical_clusters(f5_df, n_clusters=4, method="ward")
    assert len(labels_hc) == 29
    assert set(labels_hc.unique()) == {0, 1, 2, 3}
    assert linkage_mat.shape == (28, 4)


def test_kmeans_k_sweep_and_pca() -> None:
    """K-Means k sweep and 2D PCA projection must return expected dimensions."""
    root = Path(__file__).resolve().parents[2]
    f5_df = load_feature_table(
        root / "data" / "features" / "F5_Combined_Features.csv", id_column="Symbol"
    )[["Return", "Volatility", "Beta", "Avg_Correlation"]]

    eval_df = evaluate_kmeans_k_range(f5_df, k_range=range(2, 7), random_state=42)
    assert list(eval_df["k"]) == [2, 3, 4, 5, 6]
    assert eval_df["inertia"].is_monotonic_decreasing

    pca_df, var_ratio = project_pca(f5_df, n_components=2, random_state=42)
    assert pca_df.shape == (29, 2)
    assert len(var_ratio) == 2
    assert 0.0 < var_ratio.sum() <= 1.0 + 1e-9

