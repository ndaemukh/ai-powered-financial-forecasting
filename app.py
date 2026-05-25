from __future__ import annotations

from pathlib import Path
import json
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_ROOT.parent.parent
SRC = PROJECT_ROOT / "src"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from common.html_ui import (  # noqa: E402
    article_card,
    bar_summary,
    bullet_list,
    hero,
    key_value_list,
    message,
    metric_grid,
    panel,
    preview_table,
    raw_html,
    section,
    select_input,
    serve_app,
    sparkline_svg,
    submit_button,
    tab_links,
    timeline_svg,
)
from financial_forecasting import config  # noqa: E402
from financial_forecasting.modeling import train_model  # noqa: E402


def ensure_outputs() -> None:
    if not config.FORECAST_PATH.exists() or not config.RISK_METRICS_PATH.exists():
        train_model()


ensure_outputs()


def render_request(context) -> str:
    cleaned = pd.read_csv(config.CLEANED_DATA_PATH, parse_dates=["date"]) if config.CLEANED_DATA_PATH.exists() else pd.DataFrame()
    forecast = pd.read_csv(config.FORECAST_PATH, parse_dates=["date"]) if config.FORECAST_PATH.exists() else pd.DataFrame()
    comparison = pd.read_csv(config.MODEL_COMPARISON_PATH) if config.MODEL_COMPARISON_PATH.exists() else pd.DataFrame()
    walk_forward = pd.read_csv(config.WALK_FORWARD_METRICS_PATH) if config.WALK_FORWARD_METRICS_PATH.exists() else pd.DataFrame()
    asset_leaderboard = pd.read_csv(config.ASSET_LEADERBOARD_PATH) if config.ASSET_LEADERBOARD_PATH.exists() else pd.DataFrame()
    horizon_summary = pd.read_csv(config.HORIZON_SUMMARY_PATH) if config.HORIZON_SUMMARY_PATH.exists() else pd.DataFrame()
    residual_diagnostics = pd.read_csv(config.RESIDUAL_DIAGNOSTICS_PATH) if config.RESIDUAL_DIAGNOSTICS_PATH.exists() else pd.DataFrame()
    scenario_frame = pd.read_csv(config.ASSET_SCENARIOS_PATH) if config.ASSET_SCENARIOS_PATH.exists() else pd.DataFrame()
    feature_groups = pd.read_csv(config.FEATURE_GROUP_SUMMARY_PATH) if config.FEATURE_GROUP_SUMMARY_PATH.exists() else pd.DataFrame()
    sector_summary = pd.read_csv(config.SECTOR_SUMMARY_PATH) if config.SECTOR_SUMMARY_PATH.exists() else pd.DataFrame()
    regime_summary = pd.read_csv(config.REGIME_SUMMARY_PATH) if config.REGIME_SUMMARY_PATH.exists() else pd.DataFrame()
    horizon_winners = pd.read_csv(config.HORIZON_WINNERS_PATH) if config.HORIZON_WINNERS_PATH.exists() else pd.DataFrame()
    decision_memos = json.loads(config.DECISION_MEMOS_PATH.read_text(encoding="utf-8")) if config.DECISION_MEMOS_PATH.exists() else {"assets": {}, "portfolio_summary": ""}
    basket_summary = json.loads(config.BASKET_SUMMARY_PATH.read_text(encoding="utf-8")) if config.BASKET_SUMMARY_PATH.exists() else {}
    report = json.loads(config.EVALUATION_REPORT_PATH.read_text(encoding="utf-8")) if config.EVALUATION_REPORT_PATH.exists() else {}
    risk = json.loads(config.RISK_METRICS_PATH.read_text(encoding="utf-8")) if config.RISK_METRICS_PATH.exists() else {}
    trend = json.loads(config.TREND_RISK_SCORE_PATH.read_text(encoding="utf-8")) if config.TREND_RISK_SCORE_PATH.exists() else {}

    assets = sorted(cleaned["symbol"].astype(str).unique().tolist()) if not cleaned.empty and "symbol" in cleaned.columns else [str(report.get("published_asset", "AAPL"))]
    default_asset = str(report.get("published_asset", assets[0] if assets else "AAPL"))
    selected_asset = context.value("asset", default_asset if default_asset in assets else assets[0])
    horizon = int(float(context.value("horizon", "14") or 14))
    current_view = context.value("view", "overview")

    selected_cleaned = cleaned.loc[cleaned["symbol"] == selected_asset].copy() if "symbol" in cleaned.columns else cleaned.copy()
    selected_forecast_all = forecast.loc[forecast["symbol"] == selected_asset].copy() if "symbol" in forecast.columns else forecast.copy()
    selected_comparison = comparison.loc[comparison["symbol"] == selected_asset].copy() if "symbol" in comparison.columns else comparison.copy()
    selected_walk_forward = walk_forward.loc[walk_forward["symbol"] == selected_asset].copy() if "symbol" in walk_forward.columns else walk_forward.copy()
    selected_scenarios = scenario_frame.loc[scenario_frame["symbol"] == selected_asset].copy() if "symbol" in scenario_frame.columns else scenario_frame.copy()
    selected_scenario = selected_scenarios.loc[selected_scenarios["horizon_day"] == horizon].iloc[0] if not selected_scenarios.empty and horizon in set(selected_scenarios["horizon_day"]) else None
    selected_feature_groups = feature_groups.loc[feature_groups["symbol"] == selected_asset].copy() if "symbol" in feature_groups.columns else feature_groups.copy()
    selected_risk = risk.get("assets", {}).get(selected_asset, risk if isinstance(risk, dict) else {})
    selected_trend = trend.get("assets", {}).get(selected_asset, trend if isinstance(trend, dict) else {})
    selected_memo = decision_memos.get("assets", {}).get(selected_asset, "No memo available.")
    selected_horizon_rows = selected_scenarios.sort_values("horizon_day").copy() if not selected_scenarios.empty else pd.DataFrame()
    asset_row = asset_leaderboard.loc[asset_leaderboard["symbol"] == selected_asset].iloc[0] if not asset_leaderboard.empty and selected_asset in set(asset_leaderboard["symbol"]) else None
    prediction_errors = pd.read_csv(config.PREDICTIONS_PATH) if config.PREDICTIONS_PATH.exists() else pd.DataFrame()
    if not prediction_errors.empty and "symbol" in prediction_errors.columns:
        prediction_errors = prediction_errors[prediction_errors["symbol"] == selected_asset]

    form_html = raw_html(
        f"""
        <form method="get">
          {select_input("asset", "Asset", assets, selected_asset)}
          {select_input("horizon", "Forecast horizon", ["7", "14", "30"], str(horizon))}
          <div class="button-row">{submit_button("Refresh scenario")}</div>
        </form>
        """
    )
    studio_body = message("info", decision_memos.get("portfolio_summary", ""))
    if report.get("ceiling_reached"):
        studio_body += message("warning", str(report.get("ceiling_note", "The naive baseline remains the honest default story.")))
    if selected_scenario is not None:
        studio_body += key_value_list(
            [
                ("Stance", selected_scenario["stance"]),
                ("Expected move", f"{float(selected_scenario['expected_move']):+.2%}"),
                ("Lower bound", f"{float(selected_scenario['lower_bound']):.2f}"),
                ("Upper bound", f"{float(selected_scenario['upper_bound']):.2f}"),
                ("Decision memo", selected_memo),
            ]
        )
    selected_forecast = selected_forecast_all[selected_forecast_all["horizon_day"] <= horizon].copy() if not selected_forecast_all.empty else pd.DataFrame()
    if not selected_forecast.empty:
        studio_body += preview_table(selected_forecast[["date", "forecast", "lower_bound", "upper_bound", "horizon_day"]], 10)

    summary_cards = metric_grid(
        [
            ("Default story", "Scenario studio", "Evidence-locked"),
            ("Best model", str(asset_row["best_model"] if asset_row is not None else report.get("best_model", "n/a")).replace("_", " "), "Published winner"),
            ("Skill vs naive", f"{float(asset_row['skill_vs_naive'] if asset_row is not None else 0):+.3f}", "Positive is better"),
            ("Risk score", f"{selected_trend.get('risk_score', 0):.2f}", "Trend/risk adapter"),
            ("Studio stance", str(selected_scenario["stance"] if selected_scenario is not None else "Monitor"), "Published horizon"),
            ("Gate cleared", f"{int(basket_summary.get('learned_edge_count', 0))}/{int(basket_summary.get('asset_count', len(assets)))}", "Learned-edge threshold"),
        ]
    )

    market_story = ""
    if not selected_cleaned.empty and "close" in selected_cleaned.columns:
        market_story += raw_html('<div class="viz-grid">')
        market_story += sparkline_svg(selected_cleaned["close"].tail(45).tolist(), caption=f"{selected_asset} closing prices")
        if not selected_forecast.empty:
            forecast_points = [(str(row.date)[:10], float(row.forecast)) for row in selected_forecast.itertuples()]
            market_story += timeline_svg(forecast_points, title=f"{selected_asset} forecast path")
        market_story += raw_html("</div>")
    if not selected_feature_groups.empty:
        market_story += bar_summary(
            [
                (str(row.feature_group).replace("_", " "), float(row.importance), "Importance")
                for row in selected_feature_groups.sort_values("importance", ascending=False).head(6).itertuples()
            ],
            title="Feature-group contribution",
            max_value=max(float(selected_feature_groups["importance"].max()), 0.01),
        )
    if not selected_horizon_rows.empty:
        market_story += bar_summary(
            [
                (f"{int(row.horizon_day)} day", float(row.scenario_score), str(row.stance))
                for row in selected_horizon_rows.itertuples()
            ],
            title="Horizon tradeoff summary",
            max_value=max(float(selected_horizon_rows["scenario_score"].abs().max()), 0.01),
        )

    tabs = tab_links(
        current_view,
        [
            ("overview", "Overview", f"/?view=overview&asset={selected_asset}&horizon={horizon}"),
            ("evidence", "Evidence", f"/?view=evidence&asset={selected_asset}&horizon={horizon}"),
            ("diagnostics", "Diagnostics", f"/?view=diagnostics&asset={selected_asset}&horizon={horizon}"),
            ("data", "Data", f"/?view=data&asset={selected_asset}&horizon={horizon}"),
        ],
    )
    stance_body = article_card(
        "Risk and stance snapshot",
        key_value_list(
            [
                ("Published asset", selected_asset),
                ("Studio stance", str(selected_scenario["stance"] if selected_scenario is not None else "Monitor")),
                ("Risk score", f"{selected_trend.get('risk_score', 0):.2f}"),
                ("Skill vs naive", f"{float(asset_row['skill_vs_naive'] if asset_row is not None else 0):+.3f}"),
                ("Market regime", str(selected_scenario["market_regime"] if selected_scenario is not None else selected_trend.get("market_regime", "n/a"))),
            ]
        ),
        eyebrow="Scenario studio",
        note="The product goal is decision support. If the naive baseline stays ahead, the app still publishes the scenario, risk, and horizon evidence instead of overstating predictive edge.",
    )
    portfolio_story = article_card(
        "Portfolio story",
        f"<p>{decision_memos.get('portfolio_summary', 'No portfolio summary available.')}</p>"
        + key_value_list(
            [
                ("Sector", str(selected_scenario["sector"] if selected_scenario is not None else "n/a")),
                ("Regime", str(selected_scenario["market_regime"] if selected_scenario is not None else "n/a")),
                ("Risk warning", str(report.get("warning", "Forecasts are uncertainty-aware scenario analytics."))),
            ]
        ),
        eyebrow="Published framing",
        note="This app is intentionally locked to a risk-and-scenario studio until the saved evidence clears the learned-edge gate.",
    )
    next_step_lines = [
        f"Keep {selected_asset} on a {str(selected_scenario['stance']).lower() if selected_scenario is not None else 'monitor'} stance unless the next evidence refresh changes the regime.",
        f"Use the {horizon}-day horizon only as a scenario lens, not as a live alpha claim.",
        f"Anchor any portfolio recommendation to the current regime: {str(selected_scenario['market_regime']) if selected_scenario is not None else selected_trend.get('market_regime', 'n/a')}.",
    ]
    if selected_scenario is not None and float(selected_scenario.get("risk_score", 0)) >= 0.7:
        next_step_lines.append("Risk is elevated on the saved evidence, so keep position sizing and follow-up review conservative.")
    elif selected_scenario is not None:
        next_step_lines.append("Risk is moderate enough for scenario tracking, but the naive baseline still owns the honesty check.")
    action_story = article_card(
        "What to do next",
        bullet_list(next_step_lines)
        + key_value_list(
            [
                ("Portfolio stance", decision_memos.get("portfolio_stance", "Scenario studio")),
                ("Selected horizon", f"{horizon} day"),
                ("Learned-edge gate", f"{int(basket_summary.get('learned_edge_count', 0))}/{int(basket_summary.get('asset_count', len(assets)))} cleared"),
            ]
        ),
        eyebrow="Decision-support output",
        note="The product ceiling here is clarity about next action, not a stronger predictive claim than the saved evidence supports.",
    )

    if current_view == "evidence":
        content = raw_html('<div class="split">') + section(
            "Cross-asset scorecard",
            preview_table(scenario_frame.loc[scenario_frame["horizon_day"] == horizon] if not scenario_frame.empty else pd.DataFrame(), 12)
            + preview_table(horizon_summary[horizon_summary["horizon_day"] == horizon] if not horizon_summary.empty else pd.DataFrame(), 12)
            + preview_table(horizon_winners, 12),
        ) + section(
            "Sector + regime evidence",
            preview_table(sector_summary, 12) + preview_table(regime_summary, 12),
        ) + raw_html("</div>")
    elif current_view == "diagnostics":
        content = raw_html('<div class="split">') + section(
            "Baseline audit",
            preview_table(selected_comparison, 12) + preview_table(selected_walk_forward, 12) + preview_table(prediction_errors, 12),
        ) + section(
            "Residual diagnostics",
            preview_table(residual_diagnostics[residual_diagnostics["symbol"] == selected_asset] if not residual_diagnostics.empty else pd.DataFrame(), 12)
            + preview_table(selected_feature_groups, 12),
        ) + raw_html("</div>")
    elif current_view == "data":
        content = raw_html('<div class="split">') + section(
            "Basket summary",
            article_card(
                "Promotion decision",
                key_value_list(
                    [
                        ("Learned edge count", basket_summary.get("learned_edge_count", 0)),
                        ("Asset count", basket_summary.get("asset_count", len(assets))),
                        ("Portfolio summary", decision_memos.get("portfolio_summary", "")),
                    ]
                ),
                eyebrow="Published portfolio story",
            ),
        ) + section("Asset leaderboard", preview_table(asset_leaderboard, 12)) + raw_html("</div>")
    else:
        content = raw_html('<div class="split">') + panel("Scenario controls", form_html) + panel("Scenario memo", stance_body + portfolio_story + action_story + studio_body + market_story) + raw_html("</div>")

    return "".join(
        [
            hero(
                "Forecasting",
                "AI-Powered Financial Forecasting",
                "Multi-asset scenario and risk studio with walk-forward audits, regime interpretation, and honest baseline reporting on a plain Python HTML UI.",
                badges=["12-symbol open basket", "Sector summary", "Cross-asset scorecard", "Naive-baseline audit"],
                note="This product is intentionally settled as a scenario-and-risk studio. The value is in cross-asset interpretation, stance memos, and next-step guidance, not in implying a near-term learned-edge promotion.",
            ),
            summary_cards,
            tabs,
            content,
        ]
    )


def main() -> None:
    serve_app(title="AI-Powered Financial Forecasting", render=render_request, allowed_roots=[ROOT_DIR], default_port=8622)


if __name__ == "__main__":
    main()
