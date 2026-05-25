from financial_forecasting import config
from financial_forecasting.features import build_features
from financial_forecasting.ingest import ingest
from financial_forecasting.modeling import train_model
from financial_forecasting.util import read_csv
import json


def test_pipeline_writes_forecasting_artifacts():
    ingest()
    features = build_features()
    report = train_model()

    assert not features.empty
    assert report["best_model"]
    for path in [
        config.PREDICTIONS_PATH,
        config.MODEL_ARTIFACT_PATH,
        config.MODEL_COMPARISON_PATH,
        config.EVALUATION_REPORT_PATH,
        config.FEATURE_IMPORTANCE_PATH,
        config.FORECAST_PATH,
        config.WALK_FORWARD_METRICS_PATH,
        config.ASSET_LEADERBOARD_PATH,
        config.HORIZON_SUMMARY_PATH,
        config.RESIDUAL_DIAGNOSTICS_PATH,
        config.RISK_METRICS_PATH,
        config.TREND_RISK_SCORE_PATH,
        config.ASSET_SCENARIOS_PATH,
        config.DECISION_MEMOS_PATH,
        config.FEATURE_GROUP_SUMMARY_PATH,
        config.SECTOR_SUMMARY_PATH,
        config.REGIME_SUMMARY_PATH,
        config.HORIZON_WINNERS_PATH,
        config.BASKET_SUMMARY_PATH,
    ]:
        assert path.exists()

    assert report["validation_strategy"] == "expanding_walk_forward"
    forecast = read_csv(config.FORECAST_PATH)
    walk_forward = read_csv(config.WALK_FORWARD_METRICS_PATH)
    asset_leaderboard = read_csv(config.ASSET_LEADERBOARD_PATH)
    assert int(forecast["horizon_day"].max()) == 30
    assert "symbol" in forecast.columns
    assert walk_forward["fold"].nunique() >= 1
    assert not asset_leaderboard.empty
    assert "skill_vs_naive" in asset_leaderboard.columns
    assert "target_family" in asset_leaderboard.columns
    assert "best_model_target_family" in report
    asset_scenarios = read_csv(config.ASSET_SCENARIOS_PATH)
    assert "stance" in asset_scenarios.columns
    assert "scenario_score" in asset_scenarios.columns
    sector_summary = read_csv(config.SECTOR_SUMMARY_PATH)
    assert "sector" in sector_summary.columns
    horizon_winners = read_csv(config.HORIZON_WINNERS_PATH)
    assert "horizon_day" in horizon_winners.columns
    basket_summary = json.loads(config.BASKET_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert "learned_edge_count" in basket_summary
    assert "promotion_threshold_count" in basket_summary
