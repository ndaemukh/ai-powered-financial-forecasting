from __future__ import annotations

import math
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .features import build_features, engineer_features_from_cleaned
from .util import append_jsonl, read_csv, utc_now_iso, write_csv, write_json


def _feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {config.TARGET_COLUMN, "next_return", "next_log_return", "row_id", *config.ID_COLUMNS}
    return [column for column in frame.select_dtypes(include=[np.number]).columns if column not in excluded]


def _regression_metrics(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    rmse = float(mean_squared_error(y_true, predictions) ** 0.5)
    mae = float(mean_absolute_error(y_true, predictions))
    mape = float((np.abs((y_true - predictions) / y_true.replace(0, np.nan))).dropna().mean())
    return {"rmse": rmse, "mae": mae, "mape": mape}


def _risk_metrics(cleaned: pd.DataFrame) -> tuple[dict, dict]:
    prices = cleaned.copy()
    prices["return_1d"] = prices["close"].pct_change()
    returns = prices["return_1d"].dropna()
    cumulative = (1 + returns).cumprod()
    drawdown = cumulative / cumulative.cummax() - 1
    volatility = float(returns.std() * np.sqrt(252))
    downside = float(returns[returns < 0].std() * np.sqrt(252)) if (returns < 0).any() else 0.0
    trend_30d = float(prices["close"].iloc[-1] / prices["close"].iloc[-31] - 1) if len(prices) > 31 else 0.0
    max_drawdown = float(drawdown.min()) if not drawdown.empty else 0.0
    returns_std = float(returns.std()) if not returns.empty else 0.0
    sharpe_proxy = float((returns.mean() / returns_std) * np.sqrt(252)) if returns_std > 0 else 0.0
    risk_score = float(np.clip((volatility * 1.7) + abs(max_drawdown) + max(0, -trend_30d), 0, 1))
    regime = "bullish" if trend_30d > 0.05 and volatility < 0.35 else "bearish" if trend_30d < -0.05 else "range-bound"
    return (
        {
            "annualized_volatility": volatility,
            "downside_volatility": downside,
            "max_drawdown": max_drawdown,
            "trend_30d": trend_30d,
            "sharpe_proxy": sharpe_proxy,
        },
        {
            "trend_direction": "up" if trend_30d > 0 else "down",
            "risk_score": risk_score,
            "market_regime": regime,
            "interpretation": "Scenario analytics only; not investment advice.",
        },
    )


def _feature_importance_frame(fitted_model, columns: list[str]) -> pd.DataFrame:
    if fitted_model is not None and hasattr(fitted_model, "feature_importances_"):
        importance_values = fitted_model.feature_importances_
    elif fitted_model is not None and hasattr(fitted_model, "named_steps") and hasattr(fitted_model.named_steps["model"], "coef_"):
        importance_values = np.abs(fitted_model.named_steps["model"].coef_)
    else:
        importance_values = np.zeros(len(columns))
    return pd.DataFrame({"feature": columns, "importance": importance_values}).sort_values("importance", ascending=False)


def _feature_group_name(feature: str) -> str:
    if feature.startswith(("rolling_", "ema_", "sma_", "lag_")):
        return "trend_and_memory"
    if feature.startswith(("return_", "momentum_", "rsi", "macd")):
        return "momentum"
    if feature.startswith(("volatility_", "atr_", "range_", "high_low")):
        return "volatility_and_range"
    if feature.startswith(("volume", "obv")):
        return "volume"
    if feature.startswith(("day_", "month", "weekday", "is_")):
        return "calendar"
    return "price_structure"


def _stance(expected_move: float, risk_score: float, market_regime: str, skill_vs_naive: float) -> str:
    if risk_score >= 0.78 or market_regime == "bearish":
        return "Defensive"
    if expected_move > 0.02 and skill_vs_naive > 0:
        return "Constructive"
    if expected_move < -0.02:
        return "Guarded"
    return "Monitor"


def _decision_memo(symbol: str, row: pd.Series, horizon_row: pd.Series) -> str:
    direction = "upside" if float(horizon_row["expected_move"]) >= 0 else "downside"
    interval = f"[{float(horizon_row['lower_bound']):.2f}, {float(horizon_row['upper_bound']):.2f}]"
    return (
        f"{symbol} sits in a {row['market_regime']} regime with risk score {float(row['risk_score']):.2f}. "
        f"The selected {int(horizon_row['horizon_day'])}-day scenario implies {direction} of {float(horizon_row['expected_move']):+.2%} "
        f"with an 80% interval of {interval}. "
        f"Best model: {row['best_model']} on {row['target_family']}. "
        f"Skill vs naive: {float(row['skill_vs_naive']):+.3f}. "
        f"{'Naive remains the honest benchmark leader.' if bool(row['naive_best']) else 'A learned model currently beats the naive benchmark on this asset.'}"
    )


def _scenario_score(row: pd.Series) -> float:
    interval_scale = abs(float(row["upper_bound"]) - float(row["lower_bound"]))
    anchor = max(abs(float(row["forecast"])), 1.0) if "forecast" in row else max(abs(float(row["upper_bound"])), 1.0)
    uncertainty_penalty = min(interval_scale / anchor, 1.0) * 0.03
    return float(row["expected_move"] + max(float(row["skill_vs_naive"]), 0.0) - (float(row["risk_score"]) * 0.02) - uncertainty_penalty)


def _promotion_threshold(asset_count: int) -> int:
    return max(1, min(3, math.ceil(asset_count * 0.25)))


def _candidate_specs() -> list[dict[str, object]]:
    families = [
        (
            "elastic_net",
            Pipeline(
                steps=[
                    ("scale", StandardScaler()),
                    ("model", ElasticNet(alpha=0.01, l1_ratio=0.1, max_iter=24000, tol=0.003, random_state=42)),
                ]
            ),
        ),
        ("random_forest", RandomForestRegressor(n_estimators=48, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=-1)),
        ("extra_trees", ExtraTreesRegressor(n_estimators=72, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1)),
        ("hist_gradient_boosting", HistGradientBoostingRegressor(max_depth=4, learning_rate=0.06, max_iter=80, random_state=42)),
    ]
    specs: list[dict[str, object]] = []
    for model_name, estimator in families:
        for target_family in ["next_close", "next_log_return"]:
            specs.append({"model": model_name, "target_family": target_family, "estimator": estimator})
    return specs


def _baseline_predictions(validation: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "naive_last_close": validation["close"].to_numpy(),
        "moving_average_5": validation["rolling_mean_5"].fillna(validation["close"]).to_numpy(),
    }


def _walk_forward_splits(frame: pd.DataFrame, min_train_size: int = 120, max_folds: int = 2) -> list[tuple[int, slice]]:
    total_rows = len(frame)
    if total_rows <= min_train_size + 14:
        start = max(int(total_rows * 0.7), 30)
        return [(1, slice(start, total_rows))]

    validation_size = max(14, min(20, total_rows // 12))
    start = max(min_train_size, total_rows - (validation_size * max_folds))
    folds: list[tuple[int, slice]] = []
    fold_number = 1
    while start < total_rows:
        end = min(total_rows, start + validation_size)
        folds.append((fold_number, slice(start, end)))
        start = end
        fold_number += 1
    return folds


def _predict_model(spec: dict[str, object], train: pd.DataFrame, validation: pd.DataFrame, columns: list[str]) -> np.ndarray:
    target_family = str(spec["target_family"])
    fitted = clone(spec["estimator"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fitted.fit(train[columns], train[target_family])
    raw_predictions = np.asarray(fitted.predict(validation[columns]), dtype=float)
    if target_family == "next_log_return":
        return validation["close"].to_numpy(dtype=float) * np.exp(raw_predictions)
    return raw_predictions


def _fit_final_model(best_model_name: str, best_target_family: str, frame: pd.DataFrame, columns: list[str]):
    if best_model_name in {"naive_last_close", "moving_average_5"}:
        return None
    estimator_lookup = {
        (str(spec["model"]), str(spec["target_family"])): spec["estimator"]
        for spec in _candidate_specs()
    }
    estimator = clone(estimator_lookup[(best_model_name, best_target_family)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        estimator.fit(frame[columns], frame[best_target_family])
    return estimator


def _recursive_forecast(
    cleaned: pd.DataFrame,
    fitted_model,
    best_model_name: str,
    best_target_family: str,
    columns: list[str],
    residuals: np.ndarray,
    symbol: str,
    horizon: int = 30,
) -> pd.DataFrame:
    history = cleaned.copy().sort_values("date").reset_index(drop=True)
    recent_range = float(((history["high"] - history["low"]) / history["close"].replace(0, np.nan)).tail(20).mean())
    recent_volume = float(history["volume"].tail(20).mean())
    recent_volume_trend = float(history["volume"].pct_change().tail(10).mean())
    lower_80, upper_80 = np.quantile(residuals, [0.1, 0.9]) if len(residuals) >= 10 else (-np.std(residuals), np.std(residuals))
    lower_95, upper_95 = np.quantile(residuals, [0.025, 0.975]) if len(residuals) >= 20 else (lower_80 * 1.4, upper_80 * 1.4)
    rows = []
    next_date = pd.to_datetime(history["date"].iloc[-1])

    for step in range(1, horizon + 1):
        feature_row = engineer_features_from_cleaned(history, include_target=False).tail(1)
        if best_model_name == "naive_last_close":
            forecast_value = float(history["close"].iloc[-1])
        elif best_model_name == "moving_average_5":
            forecast_value = float(history["close"].tail(5).mean())
        elif best_target_family == "next_log_return":
            predicted_return = float(fitted_model.predict(feature_row[columns])[0])
            forecast_value = float(history["close"].iloc[-1] * np.exp(predicted_return))
        else:
            forecast_value = float(fitted_model.predict(feature_row[columns])[0])
        next_open = float(history["close"].iloc[-1])
        swing = max(recent_range, 0.004)
        next_high = max(next_open, forecast_value) * (1 + swing * 0.5)
        next_low = min(next_open, forecast_value) * (1 - swing * 0.5)
        next_volume = max(1.0, recent_volume * (1 + (recent_volume_trend * 0.25)))
        next_date = next_date + pd.offsets.BDay(1)
        rows.append(
            {
                "date": next_date,
                "symbol": symbol,
                "forecast": forecast_value,
                "lower_bound": forecast_value + float(lower_80),
                "upper_bound": forecast_value + float(upper_80),
                "lower_bound_95": forecast_value + float(lower_95),
                "upper_bound_95": forecast_value + float(upper_95),
                "horizon_day": step,
                "model": best_model_name,
                "target_family": best_target_family,
            }
        )
        history = pd.concat(
            [
                history,
                pd.DataFrame(
                    [
                        {
                            "date": next_date,
                            "open": next_open,
                            "high": next_high,
                            "low": next_low,
                            "close": forecast_value,
                            "volume": next_volume,
                            "symbol": symbol,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
    return pd.DataFrame(rows)


def train_model(run_name: str = "baseline") -> dict:
    frame = read_csv(config.FEATURES_PATH) if config.FEATURES_PATH.exists() else build_features()
    cleaned = read_csv(config.CLEANED_DATA_PATH)
    if "symbol" not in frame.columns:
        frame["symbol"] = "AAPL"
    if "symbol" not in cleaned.columns:
        cleaned["symbol"] = "AAPL"
    frame["symbol"] = frame["symbol"].astype(str).str.upper()
    cleaned["symbol"] = cleaned["symbol"].astype(str).str.upper()

    candidate_specs = _candidate_specs()
    all_fold_rows: list[dict] = []
    comparison_frames: list[pd.DataFrame] = []
    prediction_frames: list[pd.DataFrame] = []
    importance_frames: list[pd.DataFrame] = []
    forecast_frames: list[pd.DataFrame] = []
    asset_rows: list[dict] = []
    residual_rows: list[dict] = []
    risk_payload = {"assets": {}}
    trend_payload = {"assets": {}}
    bundle_assets: dict[str, dict[str, object]] = {}

    for symbol in sorted(frame["symbol"].unique()):
        asset_frame = frame.loc[frame["symbol"] == symbol].sort_values("date").reset_index(drop=True)
        cleaned_asset = cleaned.loc[cleaned["symbol"] == symbol].sort_values("date").reset_index(drop=True)
        if asset_frame.empty or cleaned_asset.empty:
            continue

        columns = _feature_columns(asset_frame)
        baseline_names = list(_baseline_predictions(asset_frame.head(1)).keys())
        fold_metric_rows: list[dict] = []
        prediction_rows: dict[tuple[str, str], list[pd.DataFrame]] = {
            (name, "rule_based"): [] for name in baseline_names
        }
        for spec in candidate_specs:
            prediction_rows[(str(spec["model"]), str(spec["target_family"]))] = []

        for fold, validation_slice in _walk_forward_splits(asset_frame):
            validation = asset_frame.iloc[validation_slice].copy()
            train = asset_frame.iloc[: validation_slice.start].copy()
            baseline_predictions = _baseline_predictions(validation)
            naive_rmse = None

            for model_name in baseline_names:
                predictions = baseline_predictions[model_name]
                metrics = _regression_metrics(validation[config.TARGET_COLUMN], predictions)
                if model_name == "naive_last_close":
                    naive_rmse = metrics["rmse"]
                fold_metric_rows.append(
                    {
                        "symbol": symbol,
                        "fold": fold,
                        "model": model_name,
                        "target_family": "rule_based",
                        "train_rows": int(len(train)),
                        "validation_rows": int(len(validation)),
                        **metrics,
                    }
                )
                fold_frame = validation[["row_id", "date", "close", config.TARGET_COLUMN]].copy()
                fold_frame["symbol"] = symbol
                fold_frame["prediction"] = predictions
                fold_frame["fold"] = fold
                prediction_rows[(model_name, "rule_based")].append(fold_frame)

            for spec in candidate_specs:
                predictions = _predict_model(spec, train, validation, columns)
                metrics = _regression_metrics(validation[config.TARGET_COLUMN], predictions)
                fold_metric_rows.append(
                    {
                        "symbol": symbol,
                        "fold": fold,
                        "model": str(spec["model"]),
                        "target_family": str(spec["target_family"]),
                        "train_rows": int(len(train)),
                        "validation_rows": int(len(validation)),
                        **metrics,
                    }
                )
                fold_frame = validation[["row_id", "date", "close", config.TARGET_COLUMN]].copy()
                fold_frame["symbol"] = symbol
                fold_frame["prediction"] = predictions
                fold_frame["fold"] = fold
                prediction_rows[(str(spec["model"]), str(spec["target_family"]))].append(fold_frame)

            if naive_rmse is not None:
                for row in fold_metric_rows[-(len(candidate_specs) + len(baseline_names)) :]:
                    row["naive_rmse"] = float(naive_rmse)
                    row["baseline_gap"] = float(naive_rmse - row["rmse"])
                    row["skill_vs_naive"] = float(1 - (row["rmse"] / naive_rmse)) if naive_rmse else 0.0

        asset_comparison_rows = []
        for (model_name, target_family), frames in prediction_rows.items():
            if not frames:
                continue
            predictions = pd.concat(frames, ignore_index=True)
            metrics = _regression_metrics(predictions[config.TARGET_COLUMN], predictions["prediction"].to_numpy())
            asset_comparison_rows.append(
                {
                    "symbol": symbol,
                    "model": model_name,
                    "target_family": target_family,
                    **metrics,
                    "validation_points": int(len(predictions)),
                    "folds": int(predictions["fold"].nunique()),
                }
            )

        asset_comparison = pd.DataFrame(asset_comparison_rows).sort_values(["rmse", "mae"]).reset_index(drop=True)
        naive_rmse = float(
            asset_comparison.loc[
                (asset_comparison["model"] == "naive_last_close") & (asset_comparison["target_family"] == "rule_based"),
                "rmse",
            ].iloc[0]
        )
        asset_comparison["naive_rmse"] = naive_rmse
        asset_comparison["baseline_gap"] = naive_rmse - asset_comparison["rmse"]
        asset_comparison["skill_vs_naive"] = 1 - (asset_comparison["rmse"] / naive_rmse)

        best_row = asset_comparison.iloc[0]
        best_model_name = str(best_row["model"])
        best_target_family = str(best_row["target_family"])
        prediction_frame = pd.concat(prediction_rows[(best_model_name, best_target_family)], ignore_index=True)
        prediction_frame["model"] = best_model_name
        prediction_frame["target_family"] = best_target_family
        prediction_frame["error"] = prediction_frame["prediction"] - prediction_frame[config.TARGET_COLUMN]
        prediction_frame["absolute_error"] = prediction_frame["error"].abs()
        prediction_frames.append(prediction_frame)
        comparison_frames.append(asset_comparison)
        all_fold_rows.extend(fold_metric_rows)

        fitted_model = _fit_final_model(best_model_name, best_target_family, asset_frame, columns)
        importance = _feature_importance_frame(fitted_model, columns)
        importance["symbol"] = symbol
        importance["model"] = best_model_name
        importance["target_family"] = best_target_family
        importance_frames.append(importance)

        residuals = prediction_frame["error"].to_numpy()
        forecast = _recursive_forecast(
            cleaned_asset,
            fitted_model,
            best_model_name,
            best_target_family,
            columns,
            residuals,
            symbol=symbol,
            horizon=30,
        )
        forecast_frames.append(forecast)
        risk, trend = _risk_metrics(cleaned_asset)
        risk_payload["assets"][symbol] = risk
        trend_payload["assets"][symbol] = trend
        sector = config.SYMBOL_SECTOR_MAP.get(symbol, "Other")

        skill_vs_naive = float(best_row["skill_vs_naive"])
        naive_best = skill_vs_naive <= 0.05
        asset_rows.append(
            {
                "symbol": symbol,
                "sector": sector,
                "best_model": best_model_name,
                "target_family": best_target_family,
                "rmse": float(best_row["rmse"]),
                "mae": float(best_row["mae"]),
                "mape": float(best_row["mape"]),
                "naive_rmse": naive_rmse,
                "baseline_gap": float(best_row["baseline_gap"]),
                "skill_vs_naive": skill_vs_naive,
                "naive_best": bool(naive_best),
                "market_regime": trend["market_regime"],
                "risk_score": trend["risk_score"],
            }
        )
        residual_rows.append(
            {
                "symbol": symbol,
                "best_model": best_model_name,
                "target_family": best_target_family,
                "mean_error": float(prediction_frame["error"].mean()),
                "median_error": float(prediction_frame["error"].median()),
                "rmse": float(np.sqrt(np.mean(np.square(prediction_frame["error"])))),
                "mae": float(prediction_frame["absolute_error"].mean()),
                "p10_error": float(prediction_frame["error"].quantile(0.1)),
                "p90_error": float(prediction_frame["error"].quantile(0.9)),
            }
        )
        bundle_assets[symbol] = {
            "model": fitted_model,
            "feature_columns": columns,
            "best_model": best_model_name,
            "target_family": best_target_family,
            "residual_quantiles": np.quantile(residuals, [0.1, 0.9]).tolist() if len(residuals) else [0.0, 0.0],
        }

    comparison = pd.concat(comparison_frames, ignore_index=True).sort_values(["symbol", "rmse", "mae"]).reset_index(drop=True)
    prediction_frame = pd.concat(prediction_frames, ignore_index=True)
    importance = pd.concat(importance_frames, ignore_index=True)
    forecast = pd.concat(forecast_frames, ignore_index=True)
    asset_leaderboard = pd.DataFrame(asset_rows).sort_values(["skill_vs_naive", "rmse"], ascending=[False, True]).reset_index(drop=True)
    published_asset = str(asset_leaderboard.iloc[0]["symbol"])
    published_best_model = str(asset_leaderboard.iloc[0]["best_model"])
    published_target_family = str(asset_leaderboard.iloc[0]["target_family"])
    created_at = utc_now_iso()
    source_refreshed_at = (
        pd.Timestamp.fromtimestamp(config.PRICES_RAW_PATH.stat().st_mtime, tz="UTC").isoformat()
        if config.PRICES_RAW_PATH.exists()
        else created_at
    )
    learned_edge_assets = asset_leaderboard.loc[asset_leaderboard["skill_vs_naive"] > 0.05, "symbol"].astype(str).tolist()
    promotion_threshold_count = _promotion_threshold(len(asset_leaderboard))
    naive_story_locked = len(learned_edge_assets) < promotion_threshold_count

    write_csv(prediction_frame, config.PREDICTIONS_PATH)
    write_csv(comparison, config.MODEL_COMPARISON_PATH)
    write_csv(pd.DataFrame(all_fold_rows), config.WALK_FORWARD_METRICS_PATH)
    write_csv(importance, config.FEATURE_IMPORTANCE_PATH)
    write_csv(forecast, config.FORECAST_PATH)
    write_csv(asset_leaderboard, config.ASSET_LEADERBOARD_PATH)
    write_csv(pd.DataFrame(residual_rows), config.RESIDUAL_DIAGNOSTICS_PATH)
    feature_group_summary = (
        importance.assign(feature_group=importance["feature"].map(_feature_group_name))
        .groupby(["symbol", "feature_group"], as_index=False)["importance"]
        .sum()
        .sort_values(["symbol", "importance"], ascending=[True, False])
    )
    write_csv(feature_group_summary, config.FEATURE_GROUP_SUMMARY_PATH)

    horizon_rows = []
    for symbol, group in forecast.groupby("symbol"):
        last_close = float(cleaned.loc[cleaned["symbol"] == symbol, "close"].iloc[-1])
        for horizon_day in config.PUBLISHED_HORIZONS:
            selected = group.loc[group["horizon_day"] == horizon_day]
            if selected.empty:
                continue
            row = selected.iloc[0]
            horizon_rows.append(
                {
                    "symbol": symbol,
                    "model": str(row["model"]),
                    "target_family": str(row["target_family"]),
                    "horizon_day": int(horizon_day),
                    "forecast": float(row["forecast"]),
                    "lower_bound": float(row["lower_bound"]),
                    "upper_bound": float(row["upper_bound"]),
                    "expected_move": float(row["forecast"] / last_close - 1),
                    "sector": config.SYMBOL_SECTOR_MAP.get(symbol, "Other"),
                }
            )
    horizon_frame = pd.DataFrame(horizon_rows)
    write_csv(horizon_frame, config.HORIZON_SUMMARY_PATH)
    scenario_rows = []
    decision_memos: dict[str, object] = {"assets": {}, "portfolio_summary": ""}
    for row in asset_leaderboard.itertuples():
        symbol_horizons = horizon_frame.loc[horizon_frame["symbol"] == row.symbol].copy()
        for horizon_row in symbol_horizons.itertuples():
            stance = _stance(float(horizon_row.expected_move), float(row.risk_score), str(row.market_regime), float(row.skill_vs_naive))
            interval_width = float(horizon_row.upper_bound - horizon_row.lower_bound)
            scenario_rows.append(
                {
                    "symbol": row.symbol,
                    "sector": str(row.sector),
                    "horizon_day": int(horizon_row.horizon_day),
                    "expected_move": float(horizon_row.expected_move),
                    "forecast": float(horizon_row.forecast),
                    "lower_bound": float(horizon_row.lower_bound),
                    "upper_bound": float(horizon_row.upper_bound),
                    "interval_width": interval_width,
                    "best_model": row.best_model,
                    "target_family": row.target_family,
                    "skill_vs_naive": float(row.skill_vs_naive),
                    "naive_best": bool(row.naive_best),
                    "risk_score": float(row.risk_score),
                    "market_regime": str(row.market_regime),
                    "stance": stance,
                }
            )
        selected = symbol_horizons.loc[symbol_horizons["horizon_day"] == 14]
        if not selected.empty:
            decision_memos["assets"][row.symbol] = _decision_memo(row.symbol, pd.Series(row._asdict()), selected.iloc[0])
    scenario_frame = pd.DataFrame(scenario_rows)
    if not scenario_frame.empty:
        scenario_frame["scenario_score"] = scenario_frame.apply(_scenario_score, axis=1)
    write_csv(scenario_frame, config.ASSET_SCENARIOS_PATH)
    horizon_winners = (
        scenario_frame.sort_values(["horizon_day", "scenario_score", "skill_vs_naive"], ascending=[True, False, False])
        .groupby("horizon_day", as_index=False)
        .head(1)
        .reset_index(drop=True)
        if not scenario_frame.empty
        else pd.DataFrame()
    )
    write_csv(horizon_winners, config.HORIZON_WINNERS_PATH)
    sector_summary = (
        asset_leaderboard.groupby("sector", as_index=False)
        .agg(
            assets=("symbol", "count"),
            avg_skill_vs_naive=("skill_vs_naive", "mean"),
            avg_rmse=("rmse", "mean"),
            avg_risk_score=("risk_score", "mean"),
            learned_edge_assets=("skill_vs_naive", lambda values: int((values > 0.05).sum())),
        )
        .sort_values(["avg_skill_vs_naive", "avg_rmse"], ascending=[False, True])
        .reset_index(drop=True)
    )
    write_csv(sector_summary, config.SECTOR_SUMMARY_PATH)
    regime_summary = (
        asset_leaderboard.groupby("market_regime", as_index=False)
        .agg(
            assets=("symbol", "count"),
            avg_skill_vs_naive=("skill_vs_naive", "mean"),
            avg_risk_score=("risk_score", "mean"),
        )
        .sort_values(["avg_skill_vs_naive", "avg_risk_score"], ascending=[False, True])
        .reset_index(drop=True)
    )
    write_csv(regime_summary, config.REGIME_SUMMARY_PATH)

    basket_summary = {
        "evaluated_at": created_at,
        "source_refreshed_at": source_refreshed_at,
        "assets_evaluated": sorted(bundle_assets),
        "asset_count": int(len(asset_leaderboard)),
        "sectors": sorted(sector_summary["sector"].astype(str).tolist()) if not sector_summary.empty else [],
        "learned_edge_assets": learned_edge_assets,
        "learned_edge_count": int(len(learned_edge_assets)),
        "promotion_threshold_count": int(promotion_threshold_count),
        "learned_edge_claimed": bool(not naive_story_locked),
        "published_horizon": 14,
        "published_horizon_winner": (
            horizon_winners.loc[horizon_winners["horizon_day"] == 14].head(1).to_dict(orient="records")[0]
            if not horizon_winners.empty and 14 in set(horizon_winners["horizon_day"])
            else None
        ),
    }
    if asset_leaderboard.empty:
        decision_memos["portfolio_summary"] = "No assets were evaluated."
    elif naive_story_locked:
        decision_memos["portfolio_summary"] = (
            f"The portfolio story remains a risk-and-scenario studio. Only {len(learned_edge_assets)} of {len(asset_leaderboard)} assets cleared skill_vs_naive > 0.05, short of the {promotion_threshold_count}-asset threshold needed to claim a learned edge."
        )
    else:
        decision_memos["portfolio_summary"] = (
            f"{len(learned_edge_assets)} assets cleared skill_vs_naive > 0.05, so the studio can show both decision support and a modest learned edge without hiding the naive baseline."
        )
    basket_summary["portfolio_summary"] = decision_memos["portfolio_summary"]
    write_json(decision_memos, config.DECISION_MEMOS_PATH)
    write_json(basket_summary, config.BASKET_SUMMARY_PATH)
    risk_payload["published_asset"] = published_asset
    trend_payload["published_asset"] = published_asset
    write_json(risk_payload, config.RISK_METRICS_PATH)
    write_json(trend_payload, config.TREND_RISK_SCORE_PATH)

    published_predictions = prediction_frame.loc[prediction_frame["symbol"] == published_asset].copy()
    metrics = _regression_metrics(published_predictions[config.TARGET_COLUMN], published_predictions["prediction"].to_numpy())
    if naive_story_locked:
        ceiling_note = (
            f"No more than {len(learned_edge_assets)} assets cleared skill_vs_naive > 0.05 across the "
            f"{len(asset_leaderboard)}-asset basket, so the default portfolio story stays anchored on honest naive-best reporting."
        )
    else:
        ceiling_note = (
            f"{len(learned_edge_assets)} assets cleared skill_vs_naive > 0.05 across the "
            f"{len(asset_leaderboard)}-asset basket, so the studio can promote a modest learned edge."
        )

    report = {
        "project": config.PROJECT_NAME,
        "run_name": run_name,
        "created_at": created_at,
        "evidence_refreshed_at": created_at,
        "source_refreshed_at": source_refreshed_at,
        "problem_type": config.PROBLEM_TYPE,
        "rows": int(len(frame)),
        "best_model": published_best_model,
        "best_model_target_family": published_target_family,
        "published_asset": published_asset,
        "metrics": metrics,
        "validation_strategy": "expanding_walk_forward",
        "forecast_horizons": config.PUBLISHED_HORIZONS,
        "assets_evaluated": sorted(bundle_assets),
        "asset_count": int(len(asset_leaderboard)),
        "learned_edge_assets": learned_edge_assets,
        "promotion_threshold_count": int(promotion_threshold_count),
        "naive_story_locked": naive_story_locked,
        "ceiling_reached": naive_story_locked,
        "ceiling_note": ceiling_note,
        "default_story": "multi_asset_scenario_studio",
        "dataset": "prices_csv_multi_asset" if config.PRICES_RAW_PATH.exists() and cleaned["symbol"].nunique() > 1 else "prices_csv" if config.PRICES_RAW_PATH.exists() else "sample_fallback",
        "warning": "Forecasts are uncertainty-aware scenario analytics, not investment advice.",
    }
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"assets": bundle_assets, "published_asset": published_asset}, config.MODEL_ARTIFACT_PATH)
    write_json(report, config.MODEL_REPORT_PATH)
    write_json(report, config.EVALUATION_REPORT_PATH)
    append_jsonl(report, config.RUNS_PATH)
    return report


if __name__ == "__main__":
    train_model()
