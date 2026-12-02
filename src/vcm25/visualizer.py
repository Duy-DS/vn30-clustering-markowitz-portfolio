"""300 DPI publication-grade visualization utilities for VCM25."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram


def plot_elbow_and_silhouette(
    eval_df: pd.DataFrame,
    output_path: str | Path,
    title: str = "Cluster Count Selection (Elbow & Silhouette)",
    dpi: int = 300,
) -> Path:
    """Plot Inertia (Elbow) and Silhouette Score side by side and save at 300 DPI.

    Args:
        eval_df: DataFrame with columns ``['k', 'inertia', 'silhouette_score']``.
        output_path: Destination PNG path.
        title: Figure super-title.
        dpi: Image resolution (default 300).

    Returns:
        Saved file Path.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(eval_df["k"], eval_df["inertia"], marker="o", linewidth=2, color="steelblue")
    axes[0].set_title("Elbow Method (Inertia)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        eval_df["k"], eval_df["silhouette_score"], marker="s", linewidth=2, color="darkorange"
    )
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_pca_clusters_2d(
    pca_df: pd.DataFrame,
    labels: pd.Series,
    output_path: str | Path,
    title: str = "2D PCA Cluster Projection (F5, k=4)",
    dpi: int = 300,
) -> Path:
    """Plot 2D PCA scatter of clustered tickers and save at 300 DPI.

    Args:
        pca_df: DataFrame with columns ``['PC1', 'PC2']`` indexed by ticker.
        labels: Series of cluster assignments indexed by ticker.
        output_path: Destination PNG path.
        title: Plot title.
        dpi: Image resolution.

    Returns:
        Saved file Path.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 6.5))
    unique_clusters = sorted(labels.unique())
    cmap = plt.get_cmap("tab10")

    for idx, cid in enumerate(unique_clusters):
        mask = labels == cid
        pts = pca_df.loc[mask]
        ax.scatter(
            pts["PC1"],
            pts["PC2"],
            s=110,
            color=cmap(idx % 10),
            label=f"Cluster {cid}",
            edgecolors="black",
            linewidths=0.6,
        )
        for ticker, row in pts.iterrows():
            ax.annotate(str(ticker), (row["PC1"], row["PC2"]), fontsize=8, xytext=(4, 4), textcoords="offset points")

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(title, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_dendrogram(
    linkage_matrix: np.ndarray,
    labels: list[str],
    output_path: str | Path,
    title: str = "Hierarchical Clustering Dendrogram (Ward Linkage)",
    dpi: int = 300,
) -> Path:
    """Plot hierarchical clustering dendrogram and save at 300 DPI.

    Args:
        linkage_matrix: Scipy linkage matrix.
        labels: Ticker labels aligned with original observations.
        output_path: Destination PNG path.
        title: Plot title.
        dpi: Image resolution.

    Returns:
        Saved file Path.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 5.5))
    dendrogram(linkage_matrix, labels=labels, ax=ax, leaf_rotation=45, leaf_font_size=9)
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("Ward Distance")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_equity_curves(
    daily_log_returns_df: pd.DataFrame,
    output_path: str | Path,
    title: str = "Rolling Out-of-Sample Equity Curves (500d / 20d)",
    dpi: int = 300,
) -> Path:
    """Plot cumulative NAV equity curves from daily log returns and save at 300 DPI.

    Args:
        daily_log_returns_df: DataFrame of strategy daily log returns.
        output_path: Destination PNG path.
        title: Plot title.
        dpi: Image resolution.

    Returns:
        Saved file Path.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    nav_df = np.exp(daily_log_returns_df.cumsum())
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for col in nav_df.columns:
        ax.plot(nav_df.index, nav_df[col], linewidth=2, label=col)

    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative NAV (Start = 1.0)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out

