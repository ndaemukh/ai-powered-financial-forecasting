from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .ingest import ingest
from .util import coerce_numeric, read_csv, write_csv


def engineer_features_from_cleaned(cleaned: pd.DataFrame, include_target: bool = True) -> pd.DataFrame:
    source = cleaned.copy()
    source["date"] = pd.to_datetime(source["date"], errors="coerce")
    if "symbol" not in source.columns:
        source["symbol"] = "AAPL"
    groups = []
    for symbol, asset in source.sort_values(["symbol", "date"]).groupby("symbol", sort=True):
        features = asset.copy().reset_index(drop=True)
        features["return_1d"] = features["close"].pct_change()
        features["range_pct"] = (features["high"] - features["low"]) / features["close"].replace(0, pd.NA)
        features["volume_change_1"] = features["volume"].pct_change()
        for lag in [1, 2, 3, 5, 10, 20]:
            features[f"lag_close_{lag}"] = features["close"].shift(lag)
            features[f"lag_return_{lag}"] = features["return_1d"].shift(lag)
        for window in [5, 10, 20, 60]:
            features[f"rolling_mean_{window}"] = features["close"].rolling(window).mean()
            features[f"rolling_min_{window}"] = features["close"].rolling(window).min()
            features[f"rolling_max_{window}"] = features["close"].rolling(window).max()
            features[f"rolling_volatility_{window}"] = features["return_1d"].rolling(window).std()
            features[f"range_mean_{window}"] = features["range_pct"].rolling(window).mean()
            features[f"volume_mean_{window}"] = features["volume"].rolling(window).mean()
        for window in [3, 5, 10, 20]:
            features[f"momentum_{window}"] = features["close"] / features["close"].shift(window) - 1
        for window in [5, 20, 60]:
            features[f"close_to_mean_{window}"] = features["close"] / features[f"rolling_mean_{window}"] - 1
        gains = features["close"].diff().clip(lower=0)
        losses = -features["close"].diff().clip(upper=0)
        avg_gain = gains.rolling(14).mean()
        avg_loss = losses.rolling(14).mean().replace(0, pd.NA)
        rs = avg_gain / avg_loss
        features["rsi_14"] = 100 - (100 / (1 + rs))
        features["rolling_volatility_ratio_5_20"] = features["rolling_volatility_5"] / features["rolling_volatility_20"].replace(0, pd.NA)
        features["price_position_20"] = (features["close"] - features["rolling_min_20"]) / (
            features["rolling_max_20"] - features["rolling_min_20"]
        ).replace(0, pd.NA)
        features["volume_change_5"] = features["volume"].pct_change(5)
        features["volume_change_20"] = features["volume"].pct_change(20)
        features["volume_zscore_20"] = (features["volume"] - features["volume_mean_20"]) / features["volume"].rolling(20).std().replace(0, pd.NA)
        direction = features["close"].diff().fillna(0).map(lambda value: 1 if value > 0 else -1 if value < 0 else 0)
        features["on_balance_volume"] = (direction * features["volume"]).cumsum()
        features["obv_change_5"] = features["on_balance_volume"].diff(5)
        features["day_of_week"] = features["date"].dt.dayofweek
        features["month"] = features["date"].dt.month
        features["week_of_year"] = features["date"].dt.isocalendar().week.astype(int)
        features["is_month_end"] = features["date"].dt.is_month_end.astype(int)
        features["is_month_start"] = features["date"].dt.is_month_start.astype(int)
        features["asset_row_count"] = len(features)
        features["symbol"] = str(symbol)
        if include_target:
            features[config.TARGET_COLUMN] = features["close"].shift(-1)
            features["next_return"] = features[config.TARGET_COLUMN] / features["close"] - 1
            features["next_log_return"] = (features[config.TARGET_COLUMN] / features["close"]).map(
                lambda value: np.nan if pd.isna(value) or value <= 0 else float(np.log(value))
            )
        groups.append(features.dropna().reset_index(drop=True))

    features = pd.concat(groups, ignore_index=True) if groups else source.copy()
    features = coerce_numeric(features, exclude=[config.TARGET_COLUMN, *config.ID_COLUMNS])
    features = features.drop(columns=[column for column in config.BANNED_LEAKAGE_COLUMNS if column in features], errors="ignore")
    if "row_id" not in features.columns:
        features.insert(0, "row_id", range(1, len(features) + 1))
    return features


def build_features() -> pd.DataFrame:
    cleaned = read_csv(config.CLEANED_DATA_PATH) if config.CLEANED_DATA_PATH.exists() else ingest()
    features = engineer_features_from_cleaned(cleaned, include_target=True)
    write_csv(features, config.FEATURES_PATH)
    return features


if __name__ == "__main__":
    build_features()
