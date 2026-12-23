# Data sources, joins, and schemas

Read when touching ingestion, `training_data.py`, `features.py`, or anything
that consumes stats columns.

## Team stats (`stats_ingestion.fetch_stats`) — schema depends on source

FanGraphs (pybaseball) first, MLB Stats API fallback. `data_source` column records
which (`"fangraphs"` / `"mlb_api"`) and is dropped before modeling.

- Always present: `team_abbr, bat_avg, obp, slg, ops, runs_per_game, era, whip, k_per_9, bb_per_9`
- FanGraphs only: `w_oba, bat_wrc_plus, fip`
- MLB API only: `fip_computed` = `(13*HR + 3*BB - 2*K) / IP + 3.15`

Guard source-specific columns with `col in df.columns`. `features.py` doesn't
check — its prefix-rename loop carries whatever exists.

`fetch_stats(game_date)` ignores the date: it always returns season-to-date
stats as of when it runs. For stats as of a past date, the MLB API
`teams_stats` with `stats="byDateRange"` works and includes games on
`endDate`, so use `endDate` = game date minus 1 day. It still leaks on suspended
games: the whole game is filed under its original date (TOR@BOS 2024-06-26 was
finished 2024-08-26). `analysis/asof_stats.py` avoids this by summing per-team
game logs and counting each game from the day it was finished.

`_build_mlb_api` reads innings with `float(inningsPitched)`, so "149.2"
(149 and 2/3) becomes 149.2. Small effect on `fip_computed`.

## Known v1 data bugs (kept on purpose, see `analysis/PLAN.md`)

- Arizona games are dropped in training and live: API stats say "AZ", the name
  maps say "ARI", and the join is inner.
- `historical_2023/2024/2025.csv` have no starter names, so those training
  seasons have no pitcher stats.
- Doubleheaders become 8 training rows per pair (rolling stats join on team and
  date), and suspended games appear twice in `historical_*.csv`.
- The MLB API `schedule` endpoint ignores `gameType`: filter on each game's own
  `gameType`.

## `analysis/` inputs and caches

`asof_stats.py` (team stats), `game_inputs.py` (games, pitchers, recent form) and
`kalshi_prices.py` (market) build everything from games finished before each day.
Reuse them for v2. Run scripts from the repo root with `python3`.

- Downloads cache to `data/raw/{gamelogs,games,pitcher_lines}_{season}.csv` and
  `data/raw/kalshi/`. All are gitignored, so they exist only on the machine that
  fetched them. Don't delete them: Kalshi took most of an hour.
- Kalshi answers 429 when asked in parallel. Keep it to one request at a time; a
  rerun resumes from the cache.
- The MLB API returns occasional 503s. `game_inputs._get` retries.
- `arms.py` also needs v1's gitignored `stats_{season}-09-28.csv` files.
- Match pitchers by MLB id, not name. Suspended games count from the day they finish.

## Historical game files miss rain-shortened games

`historical_ingestion` keeps only `status == "Final"`, so official games
ended early ("Completed Early", e.g. NYY 2025-04-11) are not in
`historical_*.csv`. The MLB API counts them. Don't count games from these CSVs
when checking API stats.

## Team name / abbreviation mapping

- `stats_ingestion.ODDS_NAME_TO_ABBR` — Odds API full names → abbr (inference).
- `rolling_stats.HISTORICAL_NAME_TO_ABBR` — MLB schedule names (incl. legacy:
  Cleveland Indians, Florida Marlins, Devil Rays, Expos) → **current** abbr
  (Oakland → `ATH`). Re-exported from `training_data` for back-compat.
- FanGraphs normalization: `WSN→WSH`, `KCR→KC`, `TBR→TB`.
- `training_data._LEGACY_ABBR_NORMALIZE = {"OAK": "ATH"}` for pre-2025 stats.
- Unmapped teams: warn and drop the row, never raise.

## Training set join (`training_data._build_season`, per season)

1. `load_cached_historical(season)` (raises if missing: "run fetch_historical first")
2. Team stats from `fetch_stats(date(season, 9, 28))` — end-of-season (**the look-ahead**, see `evaluation.md`)
3. Join stats twice with `home_` / `away_` prefix; add `season`
4. Rolling stats via `compute_rolling_stats` (shift-1, window 15, season-only lookback; NaN early season)
5. Pitcher snapshots: `_PITCHER_SNAPSHOT_MONTH_DAYS = [(4,30),(6,1),(7,31),(9,28)]`;
   each game → latest snapshot strictly before `game_date` (`_select_snapshot_date`);
   pre-snapshot games get NaN. Sept 28 falls back to `fetch_pitcher_stats` if no file.
6. Pitcher join on starter name with `home_sp_` / `away_sp_` prefix; pitchers
   under `MIN_PITCHER_IP` excluded (NaN)
7. Concat → `data/processed/training_{min}-{max}.csv`

Inference (`features.build_features`) mirrors this with live odds, latest stats,
`latest_rolling_stats` (no shift), and `fetch_probable_starters` (live, uncached).
Any mismatch between the two paths is train/serve skew — keep them in lockstep.

## Seasons

`historical_ingestion._HISTORICAL_SEASONS` and `feedback._TRAINING_SEASONS`
exclude **2020** (60-game season). The notebook keeps its own `seasons` list —
update all three together.

## Caching and what's committed

Every stage caches to a dated file and is cache-first; `force=True` bypasses.
`data/raw/*` and `data/processed/` are gitignored **except**
`data/raw/historical_*.csv` and `data/raw/pitcher_snapshot_*.csv` (committed —
CI and the feedback loop depend on them). `models/` and `outputs/` are committed.
Adding a new column to historical CSVs requires re-fetching with `force=True`.

## `v2_live/` (the locked v2.0)

- `model_v2.0.json` is written once by `analysis/v2/lock.py`. Never edit or refit it: a
  change is a new version. `tests/test_v2_live.py` fails if a code change alters v2.0.
- `history/` is what the live ratings start from: final scores for 2014 to 2026 and box
  scores for 2025 and 2026. 2026 is history only, never fitted or scored.
- `analysis/v2/live.py` is the morning script. It adds `history/games_{season}.csv`,
  `history/boxscores_{season}/` and `predictions/YYYY-MM-DD.csv`. Saved prediction rows
  are never changed. `analysis/v2/replay.py` checks it against past mornings.

## Workflows (`.github/workflows/`)

- `daily.yml` — 13:30 UTC, March to October: `season.py` asks MLB whether there is a
  regular season game today and the job stops if not (manual runs skip that check) →
  run pipeline → copy edges to `outputs/` (header-only
  CSV when empty; header must match current `select_flagged_games` columns) →
  feedback loop (retrain every `RETRAIN_THRESHOLD` new games) → regenerate
  `docs/index.html` → commit as bot.
- `v2_daily.yml` — 12:50 and 14:20 UTC, March to October, same season check: runs
  `analysis/v2/live.py`, commits `v2_live/`. Library versions are fixed in
  `v2_live/requirements.txt`; don't change them mid-season. The manual `rehearse_on`
  input runs a chosen game day and pushes nothing.
- `snapshot.yml` — pitcher snapshots Apr 30 / Jun 1 / Jul 31; `workflow_dispatch` to backfill.
- `ci.yml` — pytest on push/PR.
