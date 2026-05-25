from __future__ import annotations

from pathlib import Path

PROJECT_NAME = "AI-Powered Financial Forecasting"
PACKAGE_NAME = "financial_forecasting"
PROBLEM_TYPE = "regression"
TARGET_COLUMN = "next_close"
ID_COLUMNS: list[str] = ["date"]
BANNED_LEAKAGE_COLUMNS: list[str] = ["prediction", "predicted_value", "actual_value", "forecast"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
WAREHOUSE_DIR = DATA_DIR / "warehouse"
TABLES_DIR = WAREHOUSE_DIR / "tables"
MODELS_DIR = DATA_DIR / "models"
ARTIFACTS_DIR = MODELS_DIR / "artifacts"
EXPERIMENTS_DIR = MODELS_DIR / "experiments"
BACKTESTS_DIR = DATA_DIR / "backtests"
BET_LEDGERS_DIR = BACKTESTS_DIR / "bet_ledgers"
BANKROLL_CURVES_DIR = BACKTESTS_DIR / "bankroll_curves"
BACKTEST_REPORTS_DIR = BACKTESTS_DIR / "reports"
RESEARCH_DIR = DATA_DIR / "research"
LOGS_DIR = DATA_DIR / "logs"
SAMPLES_DIR = DATA_DIR / "samples"

RAW_SOURCE_PATH = RAW_DIR / "source_data.csv"
PRICES_RAW_PATH = RAW_DIR / "prices.csv"
CLEANED_DATA_PATH = TABLES_DIR / "cleaned_data.csv"
FEATURES_PATH = TABLES_DIR / "features.csv"
PREDICTIONS_PATH = TABLES_DIR / "predictions.csv"
UPCOMING_FEATURES_PATH = TABLES_DIR / "upcoming_features.csv"
UPCOMING_PREDICTIONS_PATH = TABLES_DIR / "upcoming_predictions.csv"
RUNS_PATH = MODELS_DIR / "runs.jsonl"
EXPERIMENT_REGISTRY_PATH = MODELS_DIR / "experiment_registry.jsonl"
MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "model.joblib"
MODEL_REPORT_PATH = EXPERIMENTS_DIR / "model_report.json"
MODEL_COMPARISON_PATH = EXPERIMENTS_DIR / "model_comparison.csv"
EVALUATION_REPORT_PATH = EXPERIMENTS_DIR / "evaluation_report.json"
FEATURE_IMPORTANCE_PATH = EXPERIMENTS_DIR / "feature_importance.csv"
FORECAST_PATH = EXPERIMENTS_DIR / "forecast.csv"
WALK_FORWARD_METRICS_PATH = EXPERIMENTS_DIR / "walk_forward_metrics.csv"
ASSET_LEADERBOARD_PATH = EXPERIMENTS_DIR / "asset_leaderboard.csv"
HORIZON_SUMMARY_PATH = EXPERIMENTS_DIR / "horizon_summary.csv"
RESIDUAL_DIAGNOSTICS_PATH = EXPERIMENTS_DIR / "residual_diagnostics.csv"
RISK_METRICS_PATH = EXPERIMENTS_DIR / "risk_metrics.json"
TREND_RISK_SCORE_PATH = EXPERIMENTS_DIR / "trend_risk_score.json"
ASSET_SCENARIOS_PATH = EXPERIMENTS_DIR / "asset_scenarios.csv"
DECISION_MEMOS_PATH = EXPERIMENTS_DIR / "decision_memos.json"
FEATURE_GROUP_SUMMARY_PATH = EXPERIMENTS_DIR / "feature_group_summary.csv"
SECTOR_SUMMARY_PATH = EXPERIMENTS_DIR / "sector_summary.csv"
REGIME_SUMMARY_PATH = EXPERIMENTS_DIR / "regime_summary.csv"
HORIZON_WINNERS_PATH = EXPERIMENTS_DIR / "horizon_winners.csv"
BASKET_SUMMARY_PATH = EXPERIMENTS_DIR / "basket_summary.json"
BACKTEST_LEDGER_PATH = BET_LEDGERS_DIR / "ledger.csv"
BANKROLL_CURVE_PATH = BANKROLL_CURVES_DIR / "bankroll_curve.csv"
BACKTEST_REPORT_PATH = BACKTEST_REPORTS_DIR / "summary.json"

PUBLISHED_HORIZONS = [7, 14, 30]
CURATED_BASKET_SYMBOLS = ["AAPL", "AMZN", "MSFT", "JNJ", "JPM", "XOM", "PG", "UNH", "CAT", "HD", "NVDA", "DIS"]
SYMBOL_SECTOR_MAP = {
    "AAPL": "Technology",
    "AMZN": "Consumer Discretionary",
    "MSFT": "Technology",
    "JNJ": "Healthcare",
    "JPM": "Financials",
    "XOM": "Energy",
    "PG": "Consumer Staples",
    "UNH": "Healthcare",
    "CAT": "Industrials",
    "HD": "Consumer Discretionary",
    "NVDA": "Technology",
    "DIS": "Communication Services",
}

DATA_DIRECTORIES = [
    RAW_DIR,
    TABLES_DIR,
    ARTIFACTS_DIR,
    EXPERIMENTS_DIR,
    BET_LEDGERS_DIR,
    BANKROLL_CURVES_DIR,
    BACKTEST_REPORTS_DIR,
    RESEARCH_DIR,
    LOGS_DIR,
    SAMPLES_DIR,
]

BACKTEST_SETTINGS = {
    "starting_bankroll": 1000.0,
    "unit_size": 10.0,
    "decision_threshold": 0.5,
}
