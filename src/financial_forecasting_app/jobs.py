from __future__ import annotations

from financial_forecasting.backtest import run_backtest
from financial_forecasting.features import build_features
from financial_forecasting.future import score_upcoming
from financial_forecasting.ingest import ingest
from financial_forecasting.modeling import train_model


def refresh_pipeline() -> dict:
    ingest()
    build_features()
    report = train_model()
    backtest = run_backtest()
    upcoming = score_upcoming()
    return {"report": report, "backtest": backtest, "upcoming_rows": len(upcoming)}
