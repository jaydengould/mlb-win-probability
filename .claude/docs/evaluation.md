# Evaluation record — detail

Read when writing or editing any performance claim, README evaluation text, or
dashboard stats. The three standing facts are summarized in `CLAUDE.md`; this
file holds the reasoning behind them.

## Artifacts (the only citable sources)

| File | What it holds | Regenerate |
|---|---|---|
| `models/temporal_eval_2025.json` | Train 2019, 2021–2024 → score 2025 blind; metrics, synthetic-market backtest, `market_efficiency_sweep`, `break_even_alpha` | `python -m mlb_win_probability.temporal_eval --holdout-season 2025` |
| `models/temporal_eval_2026.json` | Same, 2026 partial-season holdout | `--holdout-season 2026` |
| `models/live_grading.json` | Published `outputs/edges_*.csv` graded against real final scores at real bookmaker odds; all bets + `high_confidence` subset | `python scripts/grade_live.py` |
| `models/metrics_*.json` | Production model, **random 80/20 split** — contaminated, never quote as out-of-sample | `model.save_model` |

## Two distinct defects — never write "leakage" unqualified

1. **Random-split temporal leakage** — `models/metrics_*.json` and
   `backtest.run_backtest()` use a random split, so games from one season sit on
   both sides. The temporal holdout removes this.
2. **Team-stat look-ahead** — `training_data._build_season()` joins team stats
   from `fetch_stats(date(season, 9, 28))`, so every row (holdout included)
   carries the finished season's team performance. The temporal holdout does
   **not** remove this. 2025 holdout beats a no-input constant by only ~0.006
   log loss — the look-ahead could account for all of it. Treat holdout
   numbers as an upper bound, not measured skill. 2026 partial holdout is worse
   than its constant.

The same look-ahead causes **train/serve skew**: live inference in May–August
gets partial-season team stats (noisier, more extreme) that training never saw.

## Synthetic-market numbers

The temporal-eval ROI is measured against `simulate_market_odds(0.5, vig=0.0476)`
— an uninformed counterparty pricing every game −110/−110. Sanity check only; no
information about real profitability. Quote it with that label or not at all.
`break_even_alpha` measures sensitivity to counterparty informedness, not any
real market.

## Live grading findings

- **Decisive:** calibration failure on the *selected* subset — mean `model_prob`
  on flagged bets sits far above realized win rate (many SEs), stable as n grew.
  The `high_confidence` badge selects a *worse* subset than all flagged bets.
- **Not decisive:** ROI. About 2 SE below zero once standard errors are
  clustered by day (`roi_se_day_clustered`), post hoc. Weak evidence at most;
  never present it as a demonstrated loss.
- **Model provenance:** the CI retrain has never succeeded (string dtypes from
  the MLB Stats API on a cache miss), so all picks came from `xgb_2026-05-12`
  (first six output files) or `xgb_2026-05-26`. See README, Automation.
- **Ungraded rows:** doubleheader matchups (no game number in the edge CSV;
  `features.py` cross-joins starters on doubleheaders), postponed games, and
  postseason games.
- **Mechanism unresolved.** Two candidates both fit:
  (a) adverse selection — flagging max model/market divergence selects the
  model's largest residuals; (b) train/serve skew from the team-stat
  look-ahead. Separating them requires roadmap item 1 (time-matched team stats)
  then re-grading. Neither is evidence about market efficiency.

## No market baseline

No historical odds in the repo (`data/raw/odds_2025-07-01.csv` is header-only;
Odds API history needs a paid plan). No de-vigging anywhere —
`win_probability.market_implied_prob()` returns raw vig-inclusive probability and
only drives the `high_confidence` display flag.
