"""Run clustering benchmark across scenarios F1-F5 and export F5 k=4 results."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from vcm25.clustering import (
    evaluate_kmeans_k_range,
    fit_hierarchical_clusters,
    fit_kmeans_clusters,
    project_pca,
)
from vcm25.data_loader import load_feature_table, load_yaml_config
from vcm25.visualizer import plot_dendrogram, plot_elbow_and_silhouette, plot_pca_clusters_2d


def main() -> None:
    """Benchmark F1-F5 clustering scenarios and save tables/figures to outputs/."""
    root = Path(__file__).resolve().parents[1]
    cfg = load_yaml_config(root / "configs" / "clustering_scenarios.yaml")

    k_range = cfg["algorithms"]["kmeans"]["n_clusters_range"]
    random_state = int(cfg.get("random_state", 42))
    n_init = int(cfg["algorithms"]["kmeans"].get("n_init", 10))
    optimal_k = int(cfg.get("optimal_k", 4))

    benchmark_rows = []
    for key, spec in cfg["scenarios"].items():
        if key == "F3":
            df = load_feature_table(root / spec["kmeans_file"], id_column=spec["id_column"])
            eval_df = evaluate_kmeans_k_range(
                df, k_range=k_range, random_state=random_state, n_init=n_init, scale=False
            )
        else:
            df = load_feature_table(root / spec["file"], id_column=spec["id_column"])
            df = df[spec["features"]]
            eval_df = evaluate_kmeans_k_range(
                df, k_range=k_range, random_state=random_state, n_init=n_init, scale=True
            )

        best_row = eval_df.loc[eval_df["silhouette_score"].idxmax()]
        k4_row = eval_df.loc[eval_df["k"] == optimal_k].iloc[0]
        benchmark_rows.append(
            {
                "scenario": key,
                "name": spec["name"],
                "n_tickers": len(df),
                "best_k": int(best_row["k"]),
                "best_silhouette": float(best_row["silhouette_score"]),
                "k4_silhouette": float(k4_row["silhouette_score"]),
                "k4_inertia": float(k4_row["inertia"]),
            }
        )

    out_tables = root / "outputs" / "tables"
    out_figures = root / "outputs" / "figures"
    out_tables.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    bench_df = pd.DataFrame(benchmark_rows)
    bench_df.to_csv(out_tables / "clustering_benchmark_f1_f5.csv", index=False)

    f5_spec = cfg["scenarios"]["F5"]
    f5_df = load_feature_table(root / f5_spec["file"], id_column=f5_spec["id_column"])
    f5_features = f5_df[f5_spec["features"]]

    f5_eval = evaluate_kmeans_k_range(
        f5_features, k_range=k_range, random_state=random_state, n_init=n_init, scale=True
    )
    km_labels, km_sil, _ = fit_kmeans_clusters(
        f5_features, n_clusters=optimal_k, random_state=random_state, n_init=n_init, scale=True
    )
    hc_labels, linkage_mat = fit_hierarchical_clusters(
        f5_features, n_clusters=optimal_k, method=cfg["algorithms"]["hierarchical"]["linkage_method"]
    )
    pca_2d, _ = project_pca(f5_features, n_components=2, random_state=random_state)

    f5_out = f5_features.copy()
    f5_out["kmeans_cluster"] = km_labels
    f5_out["hierarchical_cluster"] = hc_labels
    f5_out.to_csv(out_tables / "f5_clusters_k4.csv")

    plot_elbow_and_silhouette(
        f5_eval,
        out_figures / "f5_elbow_silhouette_generated.png",
        title="F5 Hybrid Approach — Elbow & Silhouette",
    )
    plot_pca_clusters_2d(
        pca_2d,
        km_labels,
        out_figures / "f5_2d_pca_generated.png",
        title=f"F5 Hybrid Approach (k={optimal_k}, Silhouette={km_sil:.3f})",
    )
    plot_dendrogram(
        linkage_mat,
        labels=f5_features.index.tolist(),
        output_path=out_figures / "f5_ward_dendrogram_generated.png",
    )

    print(f"[VCM25] Clustering benchmark complete. F5 (k={optimal_k}) Silhouette = {km_sil:.4f}")


if __name__ == "__main__":
    main()

