"""Configuration and dataset loading utilities for VCM25."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML file.

    Returns:
        Parsed configuration dictionary.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def load_raw_ohlcv(csv_path: str | Path) -> pd.DataFrame:
    """Load raw OHLCV stock data from CSV.

    Args:
        csv_path: Path to raw OHLCV CSV (`time, open, high, low, close, volume, symbol`).

    Returns:
        DataFrame with parsed `time` datetime column sorted by `(symbol, time)`.
    """
    df = pd.read_csv(csv_path)
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"])
    elif "date" in df.columns:
        df["time"] = pd.to_datetime(df["date"])
    return df.sort_values(["symbol", "time"]).reset_index(drop=True)


def load_benchmark_indices(csv_path: str | Path) -> pd.DataFrame:
    """Load benchmark index OHLCV data (e.g., VNINDEX, VN30) and return wide close prices.

    Args:
        csv_path: Path to `VNIndex_VN30Index_data.csv`.

    Returns:
        Wide DataFrame indexed by `time` with index symbols as columns (`close` prices).
    """
    df = pd.read_csv(csv_path)
    df["time"] = pd.to_datetime(df["time"])
    wide = df.pivot(index="time", columns="symbol", values="close").sort_index()
    return wide


def load_return_matrix(csv_path: str | Path) -> pd.DataFrame:
    """Load a precomputed wide return matrix from CSV.

    Args:
        csv_path: Path to `return_matrix_clean.csv`.

    Returns:
        Wide DataFrame indexed by `DatetimeIndex` with ticker columns.
    """
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    df.index.name = "date"
    return df.sort_index()


def load_feature_table(
    csv_path: str | Path,
    id_column: str = "Symbol",
) -> pd.DataFrame:
    """Load a feature matrix CSV indexed by ticker symbol.

    Args:
        csv_path: Path to the feature CSV file.
        id_column: Column name containing ticker symbols (`Symbol` or `symbol`).

    Returns:
        DataFrame indexed by ticker symbol.
    """
    df = pd.read_csv(csv_path)
    if id_column in df.columns:
        df = df.set_index(id_column)
    elif "symbol" in df.columns:
        df = df.set_index("symbol")
    elif "Symbol" in df.columns:
        df = df.set_index("Symbol")
    else:
        df = df.set_index(df.columns[0])
    df.index.name = "symbol"
    return df


def fetch_vnstock_ohlcv(
    symbols: list[str],
    start_date: str,
    end_date: str,
    source: str = "VCI",
) -> pd.DataFrame:
    """Fetch historical daily OHLCV data via `vnstock` for a list of symbols.

    Args:
        symbols: List of ticker symbols (e.g., VN30 constituents).
        start_date: Start date in `YYYY-MM-DD` format.
        end_date: End date in `YYYY-MM-DD` format.
        source: Data provider supported by `vnstock` (default `'VCI'`).

    Returns:
        Concatenated raw OHLCV DataFrame with columns
        `['time', 'open', 'high', 'low', 'close', 'volume', 'symbol']`.
    """
    from vnstock import Vnstock  # lazy import to avoid network/init overhead when offline

    frames: list[pd.DataFrame] = []
    for sym in symbols:
        stock = Vnstock().stock(symbol=sym, source=source)
        hist = stock.quote.history(start=start_date, end=end_date, interval="1D")
        if hist is not None and not hist.empty:
            hist = hist.copy()
            hist["symbol"] = sym
            frames.append(hist)

    if not frames:
        raise RuntimeError("No data returned from vnstock for the requested symbols.")

    combined = pd.concat(frames, ignore_index=True)
    combined["time"] = pd.to_datetime(combined["time"])
    return combined.sort_values(["symbol", "time"]).reset_index(drop=True)

