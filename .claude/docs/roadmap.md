# Roadmap (priority order)

Items 1 and 2 block any honest performance claim. Do them before anything below.
Completed-phase history lives in git log, not here.

1. **Time-matched team stats.** Mirror `pitcher_ingestion.fetch_pitcher_snapshot`
   for team batting/pitching: snapshot at the four dates per season, commit the
   files, join each game to its latest preceding snapshot via
   `_select_snapshot_date`. Removes the team-stat look-ahead *and* the train/serve
   skew. Then retrain and re-grade the published history — that is what
   separates live-overconfidence mechanism (a) from (b) (see `evaluation.md`).
2. **Real-odds baseline.** Historical lines from The Odds API
   (`GET /v4/sports/baseball_mlb/odds-history?date=...`, paid plan; free tier
   401s). De-vig by normalizing both sides to sum to 1; compare log loss / Brier
   against the model on the same games. Cache like other raw data.
3. **Fix selection, not just calibration.** Aggregate calibration is fine; the
   flagged subset is badly calibrated. Find a selection rule that doesn't select
   on the model's own residuals, or drop flagging and ship the probability alone.
   After item 1.
4. **More features** (rest days, travel, park factors, weather). Only after
   item 1 — until then, apparent lift can't be told apart from look-ahead.
