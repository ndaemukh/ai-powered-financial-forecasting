from __future__ import annotations

from .jobs import refresh_pipeline
from .readers import read_predictions


def main() -> None:
    predictions = read_predictions()
    if predictions.empty:
        result = refresh_pipeline()
        print(f"AI-Powered Financial Forecasting pipeline refreshed: {result}")
    else:
        print(f"AI-Powered Financial Forecasting predictions available: {len(predictions)} rows")


if __name__ == "__main__":
    main()
