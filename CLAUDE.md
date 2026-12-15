# CLAUDE.md — MLB Win Probability

Portfolio project: calibrated XGBoost (isotonic) home-win probability for MLB,
daily GitHub Actions pipeline, committed prediction history in `outputs/`,
dashboard at `docs/index.html` (GitHub Pages). The pipeline flags games where
model prob diverges from the posted moneyline. The hypothesis that those flags
are +EV was **tested and rejected**, and no model version adds anything detectable to
the Kalshi price (`analysis/`). The README says so and must keep saying so.

## Commands

```bash
pytest tests/ -v                                   # all tests must pass
python -m mlb_win_probability [--date YYYY-MM-DD] [--force]   # daily pipeline
python -m mlb_win_probability.temporal_eval --holdout-season 2025 [--force]
python scripts/grade_live.py                       # regrade published edges → models/live_grading.json
python -m mlb_win_probability.generate_site        # rebuild docs/index.html
```

## Performance claims — the rules most often broken

1. **Cite files, never prose.** Every number in README/docs must come from
   `models/temporal_eval_{2025,2026}.json`, `models/live_grading.json`,
   `models/metrics_*.json`, `analysis/results_*.json`, or
   `data/processed/training_2019-2026.csv`. Don't hard-code numbers into CLAUDE.md or `.claude/docs/` — they go stale daily.
2. **The market baseline is Kalshi, in `analysis/` only.** The finding is that these
   models add nothing detectable to it. Never claim the market is efficient or that
   vig was the binding constraint. The live record still has no de-vigged price.
3. **Team-stat look-ahead** inflates every `models/temporal_eval_*.json` metric
   (end-of-season team stats). On as-of-date stats v1 loses to a constant
   (`analysis/results_2025.json`, arm A).
4. **Name defects precisely:** "random-split temporal leakage" (`metrics_*.json`)
   vs "team-stat look-ahead" (all holdouts). Never write "leakage" unqualified.
5. **Synthetic-market ROI** (−110/−110 uninformed counterparty) is a sanity
   check only. Quote it with that label or drop it.
6. **Live ROI is weak evidence at most** (about 2 day-clustered SE; read
   `roi_se_day_clustered` in `models/live_grading.json`). The selected-subset
   calibration failure is decisive. Don't call the ROI a demonstrated loss.

Full reasoning, causes (a) to (e), artifact table → `.claude/docs/evaluation.md`.

## Conventions

- **Thresholds and paths live in `config.py`.** Never hardcode them elsewhere.
- **Logging:** `logger = logging.getLogger(__name__)` per module; only
  `config.setup_logging()` configures handlers, once per entry point. Log at
  every stage boundary.
- **Dates:** `datetime.date` everywhere; files named `*_YYYY-MM-DD.*`. Odds API
  `commence_time` is UTC — convert to `America/New_York` before comparing to a
  game date. Games already started are dropped (live odds invalid pre-game).
- **Odds dedup:** one row per `game_id`, best (highest) American line across books.
- **Errors:** ingestion raises `RuntimeError` on API failure — no silent empty
  DataFrames. Exceptions: `win_probability` returns empty on no edges/no games;
  `fetch_historical` falls back to stale cache after 3 retries (CI resilience).
- **Model persistence:** always `.pkl` + `.json` pair in `models/`. The `.pkl`
  is the `CalibratedClassifierCV(FrozenEstimator(xgb))` wrapper, not raw XGBoost.
- **Features are implicit:** any column not in `model.NON_FEATURE_COLS` is a
  feature. Adding a metadata column (names, ids) without listing it there
  silently trains on it.
- **Prefixes:** team stats `home_`/`away_`; starting pitcher `home_sp_`/`away_sp_`.
- **Training ↔ inference parity:** `training_data._build_season` and
  `features.build_features` must produce the same feature columns. Any change
  to one goes in the other.

## Recurring mistakes

- Forgetting `notebooks/01_exploration.ipynb` after a signature change — update
  calls, add `force=True` where caches must rebuild, mock new network deps.
- Changing `select_flagged_games` output columns without updating the
  header-only CSV in `.github/workflows/daily.yml` (`prob_flag` bug).
- Editing Chart.js inside Python f-strings in `generate_site.py`: every JS brace
  is `{{`/`}}`; an extra pair silently breaks the chart. Open the HTML and check
  the console.
- Adding a historical CSV column and not re-fetching with `force=True`.
- Touching seasons lists in one place only (`_HISTORICAL_SEASONS`,
  `feedback._TRAINING_SEASONS`, notebook). 2020 is excluded on purpose.

## Where to look

| Need | File |
|---|---|
| Evaluation detail, defect mechanisms, regen commands | `.claude/docs/evaluation.md` |
| Stats schemas, known v1 bugs, `analysis/` inputs and caches, team-name maps, training join flow, workflows | `.claude/docs/data-and-features.md` |
| Prioritized next work, 2027 pre-season checklist | `.claude/docs/roadmap.md` |
| Model-vs-market rules and amendments. 2026 is scored once: never rerun or retune on it | `analysis/PLAN.md` |
| Old design specs / plans (historical, may be stale) | `docs/superpowers/` |

## Maintaining these docs

Update the relevant `.claude/docs/` file when a convention, schema, or priority
changes; add to **Recurring mistakes** when one bites twice. Don't append
phase/changelog entries — git log is the history. Keep this file under ~100 lines.
