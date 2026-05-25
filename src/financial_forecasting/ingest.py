from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config
from .util import ensure_dirs, read_csv, write_csv


def _snake_case(value: str) -> str:
    return re.sub(r"_+", "_", value.replace(" ", "_").replace("-", "_")).strip("_").lower()


def sample_source_data(days: int = 620, seed: int = 31) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days, freq="D")
    drift = 0.00035
    volatility = 0.017
    returns = rng.normal(drift, volatility, days)
    close = 100 * np.cumprod(1 + returns)
    open_price = close * (1 + rng.normal(0, 0.004, days))
    high = np.maximum(open_price, close) * (1 + rng.uniform(0.001, 0.018, days))
    low = np.minimum(open_price, close) * (1 - rng.uniform(0.001, 0.018, days))
    volume = rng.integers(850_000, 3_500_000, days)
    return pd.DataFrame(
        {
            "date": dates,
            "open": open_price.round(2),
            "high": high.round(2),
            "low": low.round(2),
            "close": close.round(2),
            "volume": volume,
            "symbol": "SAMPLE",
        }
    )


def _normalize_prices(frame: pd.DataFrame) -> pd.DataFrame:
    prices = frame.copy()
    prices.columns = [_snake_case(column) for column in prices.columns]
    if "name" in prices.columns and "symbol" not in prices.columns:
        prices["symbol"] = prices["name"]
    if "date" not in prices.columns:
        prices.insert(0, "date", pd.date_range(end=pd.Timestamp.today().normalize(), periods=len(prices), freq="D"))
    for column in ["open", "high", "low", "close", "volume"]:
        if column not in prices.columns:
            prices[column] = prices["close"] if "close" in prices.columns else 0
        prices[column] = pd.to_numeric(prices[column], errors="coerce")
    if "symbol" not in prices.columns:
        prices["symbol"] = "AAPL"
    prices["symbol"] = prices["symbol"].fillna("AAPL").astype(str).str.upper()
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
    prices = prices.dropna(subset=["date", "close"]).sort_values(["symbol", "date"]).reset_index(drop=True)
    return prices[["date", "open", "high", "low", "close", "volume", "symbol"]]


def ingest(source_path: str | None = None) -> pd.DataFrame:
    ensure_dirs(config.DATA_DIRECTORIES)
    if source_path is not None:
        raw = read_csv(config.PROJECT_ROOT / pd.io.common.stringify_path(source_path))
    elif config.PRICES_RAW_PATH.exists():
        raw = read_csv(config.PRICES_RAW_PATH)
    elif config.RAW_SOURCE_PATH.exists():
        existing = read_csv(config.RAW_SOURCE_PATH)
        raw = existing if {"date", "close"}.issubset(existing.columns) else sample_source_data()
    else:
        raw = sample_source_data()
    cleaned = _normalize_prices(raw)
    write_csv(cleaned, config.CLEANED_DATA_PATH)
    if not config.RAW_SOURCE_PATH.exists() or {"date", "close"}.difference(set(read_csv(config.RAW_SOURCE_PATH).columns)):
        write_csv(cleaned, config.RAW_SOURCE_PATH)
    return cleaned


if __name__ == "__main__":
    ingest()
