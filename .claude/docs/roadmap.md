# Roadmap (priority order)

Completed-phase history lives in git log, not here. The model-vs-market phase
(as-of-date stats, Kalshi baseline, causes) is done: see `analysis/PLAN.md`.

1. **v1 through 2027, unchanged.** Required by PLAN.md's 2027 rule. Don't fix the CI
   retrain bug or the Arizona bug in the live pipeline: that would change the model
   under test.
2. **v2, as its own phase with its own written plan.** Start from logistic regression
   on the as-of-date inputs in `analysis/`. Candidate inputs: prior-season numbers for
   pitchers and teams with little history, confirmed lineups, bullpen use, ballpark,
   rest. Develop on 2019 to 2025 only, lock before Opening Day 2027, and log
   predictions beside v1 without flagging bets. Goal: beat a constant clearly and
   close the gap to the market, not beat it.

## 2027 pre-season checklist (v1 run)

- **Re-enable the daily workflow.** It was disabled by hand after the 2026 season:
  `gh workflow enable daily.yml`.
- **`daily.yml` hardcodes 2026** in `run_feedback_loop(2026)` and in the
  `git add data/raw/historical_2026.csv` line. `scripts/grade_live.py` and
  `feedback._TRAINING_SEASONS` need a look too. Changing these must not retrain or
  replace `models/xgb_2026-05-26.pkl`: v1 has to stay locked.
- **The CI retrain has only ever failed by accident** (string dtypes). Confirm it can't
  start succeeding mid-season.

## Optional leftover

Kalshi prices at each 2026 publish time, compared with the published sportsbook line.
Listed in PLAN.md as descriptive, not a test. Never done.
