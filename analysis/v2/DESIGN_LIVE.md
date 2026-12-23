# v2.0 live job: design

Drafted 2026-12-23, before any code. Status: **approved 2026-12-23**. This is step 8 of
`analysis/PLAN_V2.md`. The model is fixed in `RECIPE_V2.0.md` and is not reopened here.

## Goal

Every morning of the 2027 regular season, save v2.0's prediction for every game before it
starts, in a way nobody can doubt later. No bets are flagged. Outside the season, do nothing.

## Running only in season

v1 kept running after the season for two reasons: its schedule is "every day of the year",
and it saves an empty file even when it has nothing to say. Both jobs get two guards:

1. **Schedule limited to March through October**, so nothing starts from November to February.
2. **A first step that asks MLB's schedule whether there is a regular season game today.** If
   not, the job stops there: no odds request, no file, no commit. This handles the days before
   Opening Day, the All-Star break and the playoffs, and needs no dates typed in each year.

If MLB's schedule can't be reached, the job fails visibly. It never treats that as "no games".

**Regular season only, playoffs excluded.** v2 was built and tested on regular season games.
In 2026 v1 also flagged 6 playoff games after the season ended on September 27, and its graded
record stops on that date, so those were never counted.

**What this changes in v1:** only when it runs. Its model, inputs and thresholds stay the same,
as `analysis/PLAN.md` requires for 2027.

**A catch in the other direction.** GitHub switches off scheduled jobs in public repos after 60
days without activity. A quiet winter could therefore stop both jobs from starting in March.
The pre-season checklist gets a step: in mid-March, check that both are on and run each once
by hand. v1 is off now and stays off until then.

## Approaches to the data problem

The ratings need past box scores, which exist only on this Mac. The job runs on GitHub.

- **A. Commit a small starting history, then one small file per day (chosen).** The job needs
  only box scores from the last two seasons, plus final scores back to 2014: about 2 MB
  compressed. Each morning adds the newly finished games. Every prediction can be rebuilt from
  what is in the repo.
- **B. Download everything each morning.** Nothing to store, but thousands of requests a day,
  and MLB's later corrections would silently change the inputs behind old predictions.
- **C. Run on this Mac.** No data problem, but it misses any day the Mac is asleep, and there is
  no outside record of when a prediction was made.

A was checked on 2023 and 2024 using box scores from only the season itself and the one before.
Starter, bullpen and team ratings were identical to the full history. The lineup rating
differed by at most 0.16 points of wOBA x 1000, which is negligible.

## What happens each morning

1. Stop if there is no regular season game today.
2. Download box scores for any finished game not saved yet. A missed day fixes itself.
3. Get today's games and listed starters. An unannounced starter rates as average.
4. Build the ratings with the same `rate` function the tests used, then apply the fixed weights.
5. Save one row per game that hasn't started.
6. Commit and push. GitHub's record of the run and push is the outside proof of timing.

**Times:** 8:50 AM Eastern, with a backup at 10:20 AM. GitHub can delay or drop scheduled
runs. The backup only fills in games that have no prediction yet. It never changes a saved one,
even if the listed starter has changed.

**Games that start before the job runs**, such as games overseas, get no prediction. They are
listed as missed, never filled in afterward.

**Failures are loud.** A blank rating, an unknown team name or a failed download stops the
job, and GitHub marks the run as failed. The backup run then tries again.

## Files

Everything lives in a new top-level folder, `v2_live/`, away from `outputs/` and `models/`:

| Path | What it holds |
|---|---|
| `model_v2.0.json` | Rating constants and model weights, as plain numbers |
| `history/` | The starting history, then one box score file per day and the 2027 results |
| `predictions/YYYY-MM-DD.csv` | One row per game: ids, teams, start time, listed starters, all ratings, home win chance, version, time made, code commit |

- **The code** is one new script beside the existing v2 code, plus `.github/workflows/v2_daily.yml`.
- **Plain numbers instead of the usual `.pkl`:** the model is four weights, four averages, four
  spreads and a constant. A text file can't break when a library updates.
- **Library versions are fixed** for this job, so an update mid-season can't shift predictions.
- **The two jobs run at different times**, and v2 retries its push if v1 pushed first.

## Locking v2.0

- Weights and constants are fit once on 2015 to 2019 and 2021 to 2025, as the recipe says.
- 2026 box scores are downloaded only to start the 2027 ratings. No 2026 game is scored or
  used to fit anything.
- The lock is the commit that adds `model_v2.0.json`, made before March 24, 2027, Opening Day.
- A test rebuilds saved example predictions, so a later code change that would alter v2.0 fails.

## Judging 2027, decided now

- **Test:** v2.0 against arm L on the same games, after the regular season. L is refit on the
  same seasons as v2 and given the same listed starters v2 saw that morning.
- **Pass and wording:** the same as for 2025. Lower log loss passes, and an interval that also
  excludes zero lets us say v2 beat L.
- **Also reported, deciding nothing:** Kalshi's price, results by month, and missed games.
- **Postponed games** count once, with the prediction from the day the game started.
- **During the season** we only check that the job works. Results never change v2.0.

## Checks before it is trusted

1. **Replay:** run the live code on past mornings from 2024 and 2025. Ratings must match the
   saved ones, apart from the tiny lineup difference above and changed starters.
2. **Timing:** tests that a game finished today or later can't affect today's ratings, and that
   a game already started is never predicted.
3. **Season guard:** tests for a regular season day, an off day, a playoff day and a failed request.
4. **Second run:** running twice in one morning changes nothing.
5. **Rehearsal:** a manual run on GitHub before Opening Day.

## Not included

Bets, dashboard changes, playoffs, in-season retraining, and tools for running several versions
at once. That last one waits until there is a v2.1.

## Order of work

Stop for approval after each step.

1. Season guard, for v1's job first.
2. Download 2026 box scores, build the starting history, fit and save the model.
3. The morning script, with the replay and timing checks.
4. The GitHub job, and a manual rehearsal. This needs v2 merged to `main` and pushed, because
   GitHub only runs scheduled jobs from there.
5. In mid-March: turn both jobs on and check them.
