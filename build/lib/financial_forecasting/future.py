from __future__ import annotations

from . import config
from .features import build_features
from .modeling import train_model
from .util import read_csv, write_csv


def score_upcoming(limit: int = 5):
    if not config.FORECAST_PATH.exists():
        train_model()
    features = read_csv(config.FEATURES_PATH) if config.FEATURES_PATH.exists() else build_features()
    write_csv(features.tail(limit), config.UPCOMING_FEATURES_PATH)
    upcoming = read_csv(config.FORECAST_PATH).head(limit)
    write_csv(upcoming, config.UPCOMING_PREDICTIONS_PATH)
    return upcoming


if __name__ == "__main__":
    score_upcoming()
