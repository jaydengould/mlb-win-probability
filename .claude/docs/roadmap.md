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
