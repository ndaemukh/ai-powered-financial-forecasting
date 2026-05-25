# AI-Powered Financial Forecasting

## Problem

Estimate short-horizon price scenarios, quantify uncertainty, and turn OHLCV data into a usable multi-asset risk-and-decision workflow.

## Data

The primary path uses a local CSV at:

```text
data/raw/prices.csv
```

Run `python scripts/bootstrap_open_data.py --overwrite` from the repo root to populate a small open multi-asset daily-price bundle. If no CSV is present, the project falls back to generated OHLCV data.

## Run

```powershell
pip install -r requirements.txt
$env:PYTHONPATH="src"
python -m financial_forecasting.cli all
python app.py
```

## Results

- Current real-data walk-forward run publishes per-asset leaderboards, cross-asset scenario scorecards, recursive 7-day, 14-day, and 30-day forecasts, downloadable decision memos, sector summaries, regime summaries, and horizon winners.
- The strongest default browser path is the scenario memo and cross-asset comparison flow, not a model leaderboard chase.
- Compares naive, moving-average, elastic-net, random-forest, extra-trees, and histogram-boosting models under expanding walk-forward validation, including `next_close` and `next_log_return` target families.
- Publishes residual diagnostics, fold-level baseline gaps, `skill_vs_naive`, risk metrics, market-regime tags, scenario stances, horizon tradeoff summaries, grouped feature-importance outputs, and explicit next-step action guidance for each tracked symbol.
- The evidence refresh on `2026-05-24` keeps the 12-symbol basket at `2` assets above `skill_vs_naive > 0.05` (`NVDA` and `JNJ`), which is not enough to clear the `3`-asset promotion threshold for a repo-wide learned-edge claim.
- The UI now leans fully into cross-asset decision support: stance memos, gate-cleared counts, sector context, and next-step guidance stay in front of any model-ranking details.

## Limitations

- The open sample is still a curated daily-price basket, so it is best suited to portfolio demonstration rather than research claims.
- The best current published asset (`NVDA`) is modeled by `hist_gradient_boosting` on `next_log_return`, but only `2/12` assets clear `skill_vs_naive > 0.05`, so the official default story remains a decision-support studio rather than an alpha claim.
- The portfolio story is now intentionally locked as a scenario-and-risk studio unless a future evidence refresh clears the same `3`-asset threshold under the published walk-forward protocol.

## Demo Asset

![AI-Powered Financial Forecasting demo asset](data/research/demo-card.svg)
