# Roadmap (priority order)

Completed-phase history lives in git log, not here. The model-vs-market phase
(as-of-date stats, Kalshi baseline, causes) is done: see `analysis/PLAN.md`.

1. **v1 through 2027, unchanged.** Required by PLAN.md's 2027 rule. Don't fix the CI
   retrain bug or the Arizona bug in the live pipeline: that would change the model
   under test.
2. **v2, a new model built from strength ratings.** Rules, seasons and order of work
   are in `analysis/PLAN_V2.md`. Goal: beat arm L, the logistic regression in
   `analysis/`. Lock before Opening Day 2027 and log beside v1 without flagging bets.
3. **v3 option: predict each team's runs**, then convert to a win probability.

## 2027 pre-season checklist (v1 run)

- **Re-enable the daily workflow.** It was disabled by hand after the 2026 season:
  `gh workflow enable daily.yml`. Do it in mid-March, then run it once by hand. GitHub
  also turns off scheduled jobs in public repos after 60 days without activity, so check
  `gh workflow list --all`. The job now skips days without a regular season game.
- **`daily.yml` hardcodes 2026** in `run_feedback_loop(2026)` and in the
  `git add data/raw/historical_2026.csv` line. `scripts/grade_live.py` and
  `feedback._TRAINING_SEASONS` need a look too. Changing these must not retrain or
  replace `models/xgb_2026-05-26.pkl`: v1 has to stay locked.
- **The CI retrain has only ever failed by accident** (string dtypes). Confirm it can't
  start succeeding mid-season.

## 2027 pre-season checklist (v2 run)

- **Mid-March:** check `gh workflow list --all` shows "Daily v2.0 predictions" as active,
  then rehearse: `gh workflow run v2_daily.yml -f rehearse_on=2027-03-25`.
- **After the first real morning (2027-03-24):** check that
  `v2_live/predictions/2027-03-24.csv` was committed before first pitch.
- **During the season:** only check that the job works. Results never change v2.0.

## Optional leftover

Kalshi prices at each 2026 publish time, compared with the published sportsbook line.
Listed in PLAN.md as descriptive, not a test. Never done.
