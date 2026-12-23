# MLB Win Probability

[![CI](https://github.com/jaydengould/mlb-win-probability/actions/workflows/ci.yml/badge.svg)](https://github.com/jaydengould/mlb-win-probability/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**I built a model to find MLB games the betting market had mispriced. It lost, so
I worked out why.**

- **It failed live.** Over the 2026 season, the model gave its 569 graded picks a
  67.5% chance of winning on average. They won 44.3%.
- **It adds nothing detectable to the market price.** On 2,216 games in 2026, no
  blend of the Kalshi price with any version of the model beat the Kalshi price
  alone.
- **There was no single cause.** The model had little real skill to begin with, and
  several data bugs made it worse. The tests I set in advance didn't pin the failure
  on any one of them.

![Improvement in log loss over a constant guess, 2026. Kalshi price alone +13.8, Kalshi blended with the simple model +13.2, simple model +5.6, original model with known data problems fixed +2.9, original model recreated -27.5 (all x 1,000).](analysis/main_chart.png)

*Drawn by [analysis/main_chart.py](analysis/main_chart.py). The blend shown is the
best of the three tested.*

During the season, the pipeline runs every day and commits its predictions to
`outputs/` before the games are played. **[Live dashboard](https://jaydengould.github.io/mlb-win-probability/)**

## Model against market

Every forecast below is scored on the same 2,216 games from 2026. The models were
trained on 2019 and 2021 to 2024, and the blends were fit on 2025. Lower log loss is
better.

| Forecast | Log loss |
|---|---|
| Same home-win chance for every game | 0.6916 |
| Headline model (B: original recipe, team stats fixed) | 0.6999 |
| Logistic regression (L) | 0.6860 |
| **Kalshi price alone** | **0.6777** |
| Kalshi blended with B | 0.6794 |
| Kalshi blended with L | 0.6784 |

The headline blend gave the model a weight of −0.18, with a 95% interval from −0.36
to 0.01. That interval includes zero, and so does the one for every other model I
blended. The best use of the model, once you know the price, is to ignore it.

Source: [analysis/results_2026.json](analysis/results_2026.json). The market price is
the midpoint on Kalshi five minutes before scheduled first pitch, scaled so the two
teams sum to 100%. Doubleheaders are left out.

## Why it failed

I tested five possible causes. The rules for the first four were written before I saw
any of their results. The fifth came out of the 2025 results, so it had to pass on
other seasons.

| Possible cause | Verdict | What happened |
|---|---|---|
| (a) **Winner's curse.** Flagging the biggest disagreements picks out the model's biggest errors | Not supported | The test needs a model that is calibrated on all games. This one wasn't |
| (b) **Mismatched team stats.** Trained on end-of-season stats, used on mid-season ones | Not supported, but close | The fix had to pass two checks. It passed one in 2025 and the other in 2026 |
| (c) **Banded probabilities.** The calibration step rounds every game to a few fixed levels | Not supported | No detectable effect on flagged games in either season |
| (d) **Missing pitcher stats.** Blank for three of the training seasons | Not supported | No detectable effect in either season |
| (e) **Overfitting.** The XGBoost recipe is too flexible for a signal this weak | Suggestive | Logistic regression on the same inputs clearly won in 2022 to 2024, but not detectably in 2026 |

Two more results matter as much as the table:

- **The model had little skill on any set of games.** On all 2025 games, using only
  stats available on the day, the recreated original scored 0.7174 log loss. Guessing
  the same home-win chance every time scored 0.6898.
- **Two data bugs did real damage.** Arizona's games were silently dropped, because
  one source calls the team "AZ" and the code expected "ARI". Doubleheader games were
  repeated in training. Fixing both together improved log loss by 0.013 in 2025 and
  0.017 in 2026, and both 95% intervals exclude zero.

The recreated original was overconfident by 18.0 points on its flagged picks over the
live record's dates, against 23.2 points live. The intervals overlap, which was the
check I set, but the recreation doesn't account for the whole gap.

Sources: [results_2025.json](analysis/results_2025.json),
[results_walk_forward.json](analysis/results_walk_forward.json),
[results_2026.json](analysis/results_2026.json).

## How I tested it

1. **Rules first.** [analysis/PLAN.md](analysis/PLAN.md) sets out each test and what
   would count as support. Every later change is a dated amendment that says what had
   already been seen.
2. **No future data.** Team stats, pitcher stats and recent form are rebuilt for each
   game from games finished before that day. The tests fail if a later result gets in.
   This includes suspended games, which the MLB API files under the day they started.
3. **One change at a time.** Six versions of the model are scored on the same inputs
   and differ only in how they were trained.
4. **2026 was scored once,** by code committed beforehand.
5. **Uncertainty by day.** Intervals resample whole days, because games on the same
   day aren't independent.

To rerun the analysis from the repo root, after the setup below:

```bash
python analysis/asof_stats.py        # team stats as of each date, checked against v1
python analysis/arms.py              # train each version, predict every 2025 game
python analysis/evaluate_2025.py     # causes (a) to (d) on 2025
python analysis/walk_forward.py      # cause (e) on 2022 to 2024
python analysis/main_chart.py        # the chart above
```

The 2026 scoring, `analysis/step7.py`, refuses to run again while its results file
exists. The predictions, market prices and results are all committed. Retraining also
needs v1's cached stats files, which aren't, so a fresh clone may not match exactly.

## What this does not show

- **That the market is efficient.** It shows that these models add nothing detectable
  to it.
- **That 2026 was a clean test.** I had already seen the live 2026 record, and it
  shaped the plan.
- **That the picks were proven to lose money.** The live return was −9.03%, about two
  standard errors below zero. That is weak evidence. The calibration failure is not:
  it is about 11 standard errors.
- **That a better model is impossible.** Logistic regression got about 40% of the way
  from a constant guess to the market price in 2026.

## The live record

`scripts/grade_live.py` grades every prediction in `outputs/` against final scores,
at the odds the pipeline saw when it ran. Source: `models/live_grading.json`.

| | All flagged | `high_confidence` subset |
|---|---|---|
| Graded picks | 569 | 194 |
| Mean model probability | 67.5% | 74.4% |
| Actual win rate | 44.3% | 39.7% |
| Gap (standard error) | 23.2 points (2.1) | 34.7 points (3.4) |
| Return (standard error) | −9.03% (4.34) | −15.00% (7.37) |

The picks marked `high_confidence` did worse. Standard errors are clustered by day.
[analysis/disagreement.png](analysis/disagreement.png) shows the same pattern by how
far the model disagreed with the price.

The pipeline published 608 rows from 2026-05-19 on, and 39 are not graded: 24 on
doubleheaders (the file doesn't say which game), 8 on postponed or cancelled games,
and 7 in the postseason. The odds are the best line across sportsbooks, and only the
flagged side was saved, so the bookmaker's margin can't be removed from this record.

## The original 2025 holdout was misleading

Before any of this, I tested the model by training on 2019 and 2021 to 2024 and scoring 2025.
It looked slightly better than a constant guess: 0.6836 log loss against 0.6899
(`models/temporal_eval_2025.json`; the constant is from the training file).

That test had a **team-stat look-ahead**. Every game carried its teams' end-of-season
stats, so an April game was scored with information from September. With stats as of
each day, the same trained model scored 0.7174 against a constant's 0.6898, so the
apparent skill was gone. The second test also has one row per game and leaves out
Arizona, so the two aren't an exact like-for-like.

The dashboard still shows the original holdout numbers, along with a simulated return
against a made-up opponent that prices every game at −110/−110. That simulation is a
sanity check only and says nothing about real betting.

## Dashboard

**Live:** https://jaydengould.github.io/mlb-win-probability/

The daily workflow rebuilds it with the day's flagged games, a 30-day history and the
original holdout metrics.

*The color scheme uses the SF Giants' official black (#27251F) and orange
(#FD5A1E), a small personal touch from a lifelong Giants fan.*

![MLB Win Probability dashboard showing the flagged-games table, 30-day history chart, holdout evaluation stats, and the simulated-return sweep](docs/assets/dashboard-screenshot.png)

## How It Works

1. **Odds ingestion**: fetches the day's MLB moneyline odds from
   [The Odds API](https://the-odds-api.com), drops games already in progress,
   and keeps the best line per game across bookmakers.
2. **Stats ingestion**: pulls current-season team batting and pitching stats
   from FanGraphs (via pybaseball), falling back to the MLB Stats API.
3. **Pitcher ingestion**: fetches individual pitcher season stats and the day's
   probable starters. Pitchers below 30 IP are excluded from all joins.
4. **Feature engineering**: joins odds, team stats, 15-game rolling form, and
   starting-pitcher stats into one row per game.
5. **Inference**: the calibrated classifier predicts home-team win probability.
   For each side, the model probability is compared against the posted line and
   the divergence is expressed as an EV figure and a half-Kelly fraction.
6. **Output**: games where that divergence clears the configured threshold are
   written to `data/processed/edges_YYYY-MM-DD.csv` and printed. The
   `high_confidence` flag marks the largest divergences. Per the live record
   above, that flag is *inversely* related to realized accuracy.
7. **Automation**: a GitHub Actions workflow runs the pipeline every morning
   and commits the results to `outputs/`.
8. **Evaluation**: `temporal_eval.py` trains a fresh model on prior seasons and
   scores a held-out season, writing `models/temporal_eval_YYYY.json`.
   `scripts/grade_live.py` grades the published history against real results,
   writing `models/live_grading.json`.

## Model

This is the original model (v1), the one that runs live. It was trained on 15,837 rows
from 2019 and 2021 to 2026 (2020 left out as a 60-game season). Rows are not quite
games: doubleheaders repeat and Arizona is missing, as described above.

**Features (40 total):**
- Team batting: `bat_avg`, `obp`, `slg`, `ops`, `runs_per_game`
- Team pitching: `era`, `whip`, `k_per_9`, `bb_per_9`
- Rolling form (15-game window, shift-1 for training): `rolling_runs_scored`,
  `rolling_runs_allowed`, `rolling_win_pct`, `rolling_run_diff`
- Starting pitcher: `era`, `whip`, `k_per_9`, `bb_per_9`, `ip`, `fip_computed`
  (home/away prefixed; only pitchers with ≥ 30 IP)

**Production model:** `models/xgb_2026-05-26.pkl`. Its own test metrics
(`models/metrics_2026-05-26.json`) have **random-split temporal leakage**: games from
one season land on both sides of a random split. Don't read them as out-of-sample.

### Probability calibration

Raw XGBoost outputs are overconfident, so the model is wrapped in isotonic regression
fit on a held-out 20% of the data. That step maps every game onto a few fixed levels.
The live model has 19 of them, which is cause (c) above.

### Pitcher snapshots

`.github/workflows/snapshot.yml` saves pitcher stats on four dates a season, and each
training game uses the latest snapshot before it. Games before the first snapshot get
blank pitcher stats. So does every game in 2023, 2024 and 2025, because the saved
results for those seasons have no starting pitcher names. That is cause (d) above.

## Automation

`.github/workflows/daily.yml` runs the full pipeline at **9:30 AM ET** on days with
a regular season game, on GitHub's hosted runners.

- **Schedule:** `30 13 * 3-10 *` UTC. A first step asks MLB's schedule whether there is a
  regular season game that day, and the job stops if not.
- **Output:** commits `outputs/edges_YYYY-MM-DD.csv` back to the repo. Days with
  no flagged games still write a header-only file, so every run leaves a commit
  and the prediction history has no silent gaps.
- **Feedback loop:** `feedback.run_feedback_loop()` refreshes the current
  season's results and is meant to retrain once 15 new games have accumulated
  (`config.RETRAIN_THRESHOLD`). **In practice the retrain has never succeeded in
  CI.** On a fresh runner there is no cached stats file, so
  `stats_ingestion.fetch_stats()` returns the MLB Stats API's batting rates as
  strings (`".245"`), and XGBoost rejects them. The error is caught and logged as
  `Retrain failed`, and the step is `continue-on-error`, so the run still shows
  green. Locally the stats come from a cached CSV, which parses them as numbers,
  so the bug never appeared there. As a result every published prediction came
  from one of two hand-trained models: `xgb_2026-05-12` for the first six output
  files (2026-05-19 through 2026-05-26) and `xgb_2026-05-26` for everything
  after. This is read from which model file existed in each daily commit's
  parent.
- **Run time:** the cron asks for 13:30 UTC, but GitHub's scheduler delayed most
  runs to between 14:00 and 19:00 UTC, and a few ran around midnight UTC. Games
  that had already started when the run happened were excluded.
- **Dashboard:** regenerates and commits `docs/index.html`.
- **Job summary:** writes the day's table to `$GITHUB_STEP_SUMMARY`.
- **Secret required:** `ODDS_API_KEY` in repo Settings → Secrets → Actions.

Network-facing fetches retry 3× with exponential backoff (2s/4s/8s). If all
retries fail and a stale cache exists, `historical_ingestion.fetch_historical()`
logs a warning and returns the cache rather than crashing the workflow: a
transient 503 should not orphan a day's output.

`.github/workflows/ci.yml` runs the test suite on push.

## Prediction history

`outputs/` holds every published prediction, committed by the workflow before
the games were played: 165 files, `edges_2026-05-19.csv` through
`edges_2026-11-02.csv`, 608 flagged rows total. GitHub renders them as tables.

**Known defect: doubleheaders.** `features.build_features()` joins probable
starters on (home team, away team) only. On a doubleheader day the two games
and the two pairs of starters cross-join, so each game is scored under both
pairings and can appear twice with different probabilities. On 2026-05-24 the
same Orioles-Tigers game was flagged on both sides (home at 0.70, away at 0.82).
22 published rows are affected; all fall on doubleheader matchups, which the
grader drops.

**Output schema:** the CSV columns (`ev`, `kelly_fraction`, `high_confidence`,
`bet_side`) and the `edges_` filename stem are retained as legacy names for
continuity with the committed history: `backtest.grade_live_edges()` and
`generate_site.py` read the whole archive, so renaming them would orphan it.

## Setup

```bash
# 1. Install in editable mode
pip install -e .
# For notebooks + tests:
# pip install -e ".[dev]"

# 2. Configure secrets
cp .env.template .env
# Edit .env: ODDS_API_KEY=your_key_here

# 3. Fetch historical data and train (one-time)
jupyter notebook notebooks/01_exploration.ipynb

# 4. Run the pipeline
python -m mlb_win_probability
```

## CLI

```bash
python -m mlb_win_probability                            # today, cache-first
python -m mlb_win_probability --date 2026-05-12          # specific date
python -m mlb_win_probability --force                    # bypass all caches

python -m mlb_win_probability.temporal_eval --holdout-season 2025 --force
python scripts/grade_live.py                         # regenerate live_grading.json
python -m mlb_win_probability.generate_site              # regenerate docs/index.html
```

**Exit codes:** 0 on success (including "no games flagged"), 1 on invalid date
or pipeline failure.

## Thresholds

A game is flagged when both hold:

```
EV > EV_THRESHOLD                    # default 0.20
american_odds >= MIN_AMERICAN_ODDS   # default -300, skips heavy favorites
```

`EV` here is the divergence between the model's probability and the posted
payout, in expected-value units:

```python
EV = prob * payout - (1 - prob)
# payout = 100 / abs(odds) for negative odds, odds / 100 for positive
```

`EV_THRESHOLD=0.20` was chosen by a sweep against the made-up −110/−110 market, not
real prices. `high_confidence=True` marks games with `EV > 0.40` and a gap above 0.15
between the model and the market.

## Project Structure

```
src/mlb_win_probability/
├── __main__.py              # CLI entry point
├── config.py                # env loading, paths, thresholds
├── odds_ingestion.py        # fetch/cache moneyline odds (The Odds API)
├── stats_ingestion.py       # fetch/cache team batting + pitching stats
├── historical_ingestion.py  # fetch/cache game results per season
├── pitcher_ingestion.py     # pitcher stats, time-matched snapshots, probable starters
├── rolling_stats.py         # 15-game rolling form per team
├── features.py              # merge all sources into per-game rows
├── training_data.py         # build the labeled training set
├── model.py                 # train, calibrate, evaluate, persist
├── win_probability.py           # probability vs posted line; flag divergences
├── pipeline.py              # end-to-end orchestration
├── backtest.py              # synthetic-market simulation; grade the live record
├── temporal_eval.py         # train on prior seasons, score a holdout season
├── feedback.py              # in-season retraining loop
└── generate_site.py         # render docs/index.html

scripts/grade_live.py        # write models/live_grading.json

models/
├── xgb_*.pkl, metrics_*.json    # trained artifacts
├── temporal_eval_2025.json      # 2025 blind holdout
├── temporal_eval_2026.json      # 2026 partial holdout
└── live_grading.json            # graded published predictions

analysis/
├── PLAN.md                      # the rules, set in advance, with dated amendments
├── kalshi_gonogo.md             # whether Kalshi prices were usable
├── asof_stats.py, game_inputs.py, kalshi_prices.py   # inputs known before each game
├── arms.py                      # train the six versions
├── evaluate_2025.py, walk_forward.py, step7.py       # the tests
├── results_*.json               # every reported number
└── main_chart.py                # the chart above

outputs/                     # committed daily predictions
docs/index.html              # deployed dashboard
```

## Running Tests

```bash
pytest tests/ -v
```

272 tests cover each ingestion stage, the EV and Kelly math, the pipeline end to end
against mocked APIs, and the analysis, including the checks that no future data gets
in. They run on every push.

## What I'd Do Next

1. **Let v1 finish a second season.** Under the plan's rules, 2027 runs v1 unchanged.
   No fix earned a place next to it.
2. **Build a second version with its own plan.** Start from logistic regression and
   improve the inputs: last season's numbers for pitchers and teams with little
   history, confirmed lineups, bullpen use, ballpark and rest. Develop it on 2019 to
   2025 and lock it before Opening Day. The goal would be real skill, not beating the
   market.
