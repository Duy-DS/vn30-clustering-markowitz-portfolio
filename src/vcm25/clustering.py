"""Unsupervised clustering (K-Means, Hierarchical Ward), PCA, and evaluation for VCM25."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def scale_features(features: pd.DataFrame) -> pd.DataFrame:
    """Standardize feature columns to zero mean and unit variance using Z-score scaling.

    Args:
        features: Numeric feature DataFrame indexed by ticker symbol.

    Returns:
        Z-score standardized DataFrame preserving index and column names.
    """
    scaler = StandardScaler()
    scaled_arr = scaler.fit_transform(features.to_numpy(dtype=float))
    return pd.DataFrame(scaled_arr, index=features.index, columns=features.columns)


def evaluate_kmeans_k_range(
    features: pd.DataFrame,
    k_range: Iterable[int] = range(2, 10),
    random_state: int = 42,
    n_init: int = 10,
    scale: bool = True,
) -> pd.DataFrame:
    """Evaluate K-Means clustering across a range of cluster counts ``k``.

    Args:
        features: Feature DataFrame indexed by ticker symbol.
        k_range: Iterable of cluster counts ``k`` to evaluate.
        random_state: Random seed for reproducibility.
        n_init: Number of K-Means initializations.
        scale: Whether to apply Z-score standardization before clustering.

    Returns:
        DataFrame with columns ``['k', 'inertia', 'silhouette_score']``.
    """
    X = scale_features(features) if scale else features
    X_arr = X.to_numpy(dtype=float)

    records = []
    for k in k_range:
        if k < 2 or k >= len(X_arr):
            continue
        model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
        labels = model.fit_predict(X_arr)
        sil = float(silhouette_score(X_arr, labels))
        records.append({"k": int(k), "inertia": float(model.inertia_), "silhouette_score": sil})
    return pd.DataFrame(records)


def fit_kmeans_clusters(
    features: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
    n_init: int = 10,
    scale: bool = True,
) -> tuple[pd.Series, float, KMeans]:
    """Fit K-Means clustering and return cluster labels, Silhouette score, and model.

    Args:
        features: Feature DataFrame indexed by ticker symbol.
        n_clusters: Number of clusters ``k`` (default 4).
        random_state: Random seed for reproducibility.
        n_init: Number of K-Means initializations.
        scale: Whether to apply Z-score standardization before clustering.

    Returns:
        Tuple of ``(labels_series, silhouette, fitted_kmeans_model)``.
    """
    X = scale_features(features) if scale else features
    X_arr = X.to_numpy(dtype=float)

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init)
    labels = model.fit_predict(X_arr)
    sil = float(silhouette_score(X_arr, labels))
    labels_series = pd.Series(labels, index=features.index, name="cluster")
    return labels_series, sil, model


def fit_hierarchical_clusters(
    features_or_distance: pd.DataFrame,
    n_clusters: int = 4,
    method: str = "ward",
    is_distance_matrix: bool = False,
    scale: bool = True,
) -> tuple[pd.Series, np.ndarray]:
    """Fit Agglomerative Hierarchical Clustering and return cluster labels and linkage matrix.

    Args:
        features_or_distance: Feature table or precomputed square distance matrix.
        n_clusters: Target number of flat clusters.
        method: Linkage method (default ``'ward'``).
        is_distance_matrix: Set True when passing a square symmetric distance matrix.
        scale: Whether to Z-score standardize feature inputs (ignored for distance matrices).

    Returns:
        Tuple of ``(labels_series, linkage_matrix)``.
    """
    if is_distance_matrix:
        dist_arr = features_or_distance.to_numpy(dtype=float).copy()
        np.fill_diagonal(dist_arr, 0.0)
        condensed = squareform(dist_arr, checks=False)
        Z = linkage(condensed, method=method)
    else:
        X = scale_features(features_or_distance) if scale else features_or_distance
        Z = linkage(X.to_numpy(dtype=float), method=method, metric="euclidean")

    raw_labels = fcluster(Z, t=n_clusters, criterion="maxclust") - 1
    labels_series = pd.Series(raw_labels, index=features_or_distance.index, name="cluster")
    return labels_series, Z


def project_pca(
    features: pd.DataFrame,
    n_components: int = 2,
    random_state: int = 42,
    scale: bool = True,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Project standardized features onto principal components for visualization.

    Args:
        features: Feature DataFrame indexed by ticker symbol.
        n_components: Number of PCA components (2 or 3).
        random_state: Random seed for PCA solver.
        scale: Whether to Z-score standardize features before PCA.

    Returns:
        Tuple of ``(pca_df, explained_variance_ratio)``.
    """
    X = scale_features(features) if scale else features
    pca = PCA(n_components=n_components, random_state=random_state)
    coords = pca.fit_transform(X.to_numpy(dtype=float))
    cols = [f"PC{i + 1}" for i in range(n_components)]
    pca_df = pd.DataFrame(coords, index=features.index, columns=cols)
    return pca_df, pca.explained_variance_ratio_

