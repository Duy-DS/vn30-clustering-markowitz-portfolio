"""Run the VCM25 KDD data preprocessing and feature generation pipeline."""

from __future__ import annotations

from pathlib import Path

from vcm25.data_loader import load_raw_ohlcv, load_yaml_config
from vcm25.features import (
    compute_f1_risk_return,
    compute_f2_volatility_beta,
    compute_f3_correlation_and_distance,
    compute_f4_technical_features,
    compute_f5_combined_features,
)
from vcm25.preprocessing import (
    build_price_matrix,
    clean_ohlcv_data,
    compute_dependence_matrices,
    compute_log_returns,
)


def main() -> None:
    """Execute end-to-end preprocessing from raw OHLCV to processed matrices and F1-F5."""
    root = Path(__file__).resolve().parents[1]
    cfg = load_yaml_config(root / "configs" / "data_config.yaml")

    raw_df = load_raw_ohlcv(root / cfg["paths"]["raw_stock_data"])
    excluded = cfg["universe"].get("excluded_tickers", [])
    clean_df, stats = clean_ohlcv_data(
        raw_df,
        excluded_tickers=excluded,
        drop_incomplete_days=cfg["preprocessing"].get("drop_incomplete_days", True),
    )

    prices = build_price_matrix(clean_df)
    returns = compute_log_returns(prices)
    cov_mat, corr_mat, dist_mat = compute_dependence_matrices(returns)

    out_processed = root / "data" / "processed"
    out_processed.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(root / cfg["paths"]["processed_ohlcv"], index=False)
    returns.to_csv(root / cfg["paths"]["return_matrix"])
    cov_mat.to_csv(root / cfg["paths"]["cov_matrix"])
    corr_mat.to_csv(root / cfg["paths"]["corr_matrix"])
    dist_mat.to_csv(root / cfg["paths"]["distance_matrix"])

    trading_days = int(cfg["preprocessing"].get("trading_days_per_year", 252))
    out_features = root / "data" / "features"
    out_features.mkdir(parents=True, exist_ok=True)

    compute_f1_risk_return(returns, trading_days).reset_index().to_csv(
        out_features / "F1_RiskReturn_Features.csv", index=False
    )
    compute_f2_volatility_beta(returns, trading_days=trading_days).reset_index().rename(
        columns={"symbol": "Symbol"}
    ).to_csv(out_features / "F2_Volatility_Beta_Features.csv", index=False)
    f3_corr, f3_dist = compute_f3_correlation_and_distance(returns)
    f3_corr.to_csv(out_features / "F3_KMean_Features.csv")
    f3_dist.to_csv(out_features / "F3_Distance_Matrix_Features.csv")
    compute_f4_technical_features(clean_df).reset_index().rename(
        columns={"symbol": "Symbol"}
    ).to_csv(out_features / "F4_Technical_Features.csv", index=False)
    compute_f5_combined_features(returns, trading_days=trading_days).reset_index().rename(
        columns={"symbol": "Symbol"}
    ).to_csv(out_features / "F5_Combined_Features.csv", index=False)

    print(
        f"[VCM25] Data pipeline complete: {stats['final_tickers']} tickers, "
        f"{stats['trading_days']} trading days, {len(returns)} return rows."
    )


if __name__ == "__main__":
    main()

