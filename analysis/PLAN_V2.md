# v2 plan: a new model built from strength ratings

Drafted 2026-12-22, before any v2 code. Status: **approved
2026-12-22**. Changes made after seeing results go in an "Amendment" section with
the date and the reason, as in `analysis/PLAN.md`.

## What this is

v2 is a new model, built from what the model-vs-market phase found. It is a new
decision: `analysis/PLAN.md` has 2027 running v1 only. v1 still runs through 2027
unchanged, and its results stay separate.

What we learned, and what v2 does about it:

| Finding | What v2 does |
|---|---|
| v1's XGBoost recipe looked too flexible (cause (e), suggestive only) | A small model with few inputs |
| 40 overlapping inputs | About 4 core ratings that each mean something |
| Starters under 30 innings have blank stats | Every player gets a rating, pulled toward average when there is little data |
| Training and live inputs were built differently | One function builds both |

## Goals

- **Main goal:** lower log loss than arm L, the existing logistic regression in
  `analysis/arms.py`. Beating a constant is not enough, because L already does.
- **Reported beside it:** how much of the gap from a constant to the market v2 closes.
- **Not goals:** beating the market, flagging bets, or measuring ROI.
- **It has failed if** it only looks good because we tried many things, or if we
  can't explain what each input does.

## Approaches considered

- **A. Strength ratings (chosen).** Rate starters, bullpens, lineups and teams, then
  combine the differences in a small model. Least room to overfit and easiest to
  explain. May miss complex patterns.
- **B. Predict runs.** Predict each team's runs, then convert to a win chance. Uses
  more information, but has more parts to get wrong. **Kept as the v3 option.**
- **C. Constrained trees.** Many inputs in a simpler XGBoost. Closest to what probably
  overfit in v1. Not chosen.

## Data and seasons

| Seasons | Use |
|---|---|
| 2018, 2020 | Player and team history only, to start the 2019 and 2021 ratings. Never training games. |
| 2019, 2021 | Training only |
| 2022, 2023, 2024 | Development: each is scored by a model trained only on earlier seasons |
| 2025 | Final check, scored once after everything is fixed |
| 2026 | Never scored or trained on. Its player stats may only start the 2027 ratings. |
| 2027 | The clean test, live |

- **2025 is not clean.** Arm L was chosen after 2025 was seen, and the check below used
  it. It is a useful check, not proof.
- **Games.** Regular season, one row per game, Arizona included, both games of a
  doubleheader. v2 and L are always compared on the same games.
  L is refit for each scored season on the same training seasons as v2.
- **Timing rule.** An input for a game on day D uses only games finished before D.
  Suspended games count from the day they finish. Tests must fail if this is broken.
- **New download.** One box score per game, from the free MLB API, cached in
  `data/raw/`. It gives lineups, hitter stats, and which team each reliever pitched for,
  none of which the current caches have.

## Core inputs

Each is one number, home minus away. These are chosen on baseball grounds and are all
in the model from the start.

1. **Starter.** Expected runs allowed, from strikeouts, walks and home runs.
2. **Bullpen.** The same measure for the team's relievers.
3. **Lineup.** Average hitting rating of the nine expected hitters: the nine with the
   most starts in the team's last 10 games.
4. **Team strength.** An opponent-adjusted rating, updated after each game and partly
   carried over from last season. Picks up what the others miss.

Home advantage is the model's constant term.

**How ratings handle small samples.** A rating mixes a player's own record with the
league average. The more he has played, the more his own record counts. Last season
counts too, at a reduced weight. A player with no history gets the league average, so
nothing is blank. The mixing strengths are set using training seasons only.

## Extra inputs, tested one at a time

Tested in this order, each added to the core plus any extras already kept:

1. Recent bullpen workload (last 3 days)
2. Starter's rest and usual innings
3. Left/right matchup between the lineup and the starter
4. Ballpark adjustment to the ratings
5. Team rest and travel
6. Defense (share of balls in play turned into outs)

**Keep rule.** Keep an input if, on 2022 to 2024 together, log loss improves by more
than one standard error of the game-by-game difference (resampling days, as below), and
it improves in at least two of the three seasons.

This is a loose bar on purpose. Our data can't prove small effects, and one useless
input costs a small model very little. With six tests, at least one useless input will
probably get through, so "kept" must never be reported as "shown to help".

**Left out of v2.0:** weather, because past games record actual weather and live we
would only have a forecast; pitch-level data, because it is a much bigger download; and
opponent adjustment for individual hitters and pitchers, because it is a lot of work for
a probably small gain. All three can be tried in a later version.

## The model

Logistic regression on the standardized inputs with scikit-learn's default strength
(`C=1.0`). No search over settings and no separate calibration step.

## Lineup test: when should v2 predict?

Run after the extra inputs are settled, on 2022 to 2024. Two versions, identical except
for the lineup input:

- **Expected lineup:** guessed from recent games, available in the morning.
- **Real lineup:** the nine who started, available only near first pitch.

**Rule.** v2 predicts close to first pitch if the real lineup improves log loss by at
least 0.0015, with a 95% interval that excludes zero. That is about what all of the
starting pitcher stats were worth to arm L. Otherwise v2 predicts in the morning beside
v1, and the measured gain is reported.

**Limit of this test.** Both versions use the starter MLB lists now, which can differ
from the one listed that morning. This makes both look slightly better than live.

## Judging v2

All intervals resample whole days (2,000 draws, fixed seed) and probabilities are limited
to 0.01 to 0.99, both as in `analysis/evaluate_2025.py`.

1. **Development, 2022 to 2024.** v2 must beat L with a 95% interval that excludes zero.
   This result is flattering, because choices were made on these seasons.
2. **Final check, 2025, once.** v2 must have lower log loss than L.

If both hold, v2.0 is locked and logged live. If the 2025 interval also excludes zero, we
say v2 beat L on 2025. If not, we say the result is suggestive.

If either fails, we report it and v2.0 does not go live. 2025 then counts as development
data for any later version.

Also reported, deciding nothing: Brier score, calibration slope, results by month, what
happens when each core input is removed, and the 2025 comparison with Kalshi.

## Live in 2027, and later versions

- Before Opening Day, the locked recipe is fit on 2019 and 2021 to 2025. Ratings update
  daily. The model's weights don't change within a version.
- Predictions for every game are committed before first pitch, with a timestamp, the
  version and the inputs. No bets are flagged.
- v2 has its own job and output folder. It never touches v1's models, outputs or workflow.

**We keep improving it, under these rules:**

- Every change that affects predictions is a new version (v2.1, v2.2).
- A version is judged only on games played after it was locked.
- Games already played can be used to build the next version. They can't also judge it.
- Old predictions are never edited. Older versions keep logging, so versions can be
  compared on the same games.

## Record of attempts

Every input, model and setting tried goes in `analysis/v2/ATTEMPTS.md`, including
failures, with its result. The writeup reports the count.

**Already looked at (2026-12-22), before this plan.** One check on arm L, trained on
earlier seasons and scored on 2022 to 2025:

- L beat a constant by 0.0097 log loss (standard error 0.0018).
- Removing all starter stats cost L 0.0016 (standard error 0.0008).
- At least one starter had blank stats in 45% of games from 2019 and 2021 to 2025.

These came from a throwaway script. Step 1 reproduces them in a saved results file, and
they shouldn't be quoted elsewhere until then.

## Order of work

Stop for approval after each step.

1. Save the check above as a script with a results file.
2. Download the box scores, and check them against the existing caches.
3. Build the ratings, with tests for the timing rule.
4. Core model against L on 2022 to 2024.
5. Extra inputs, one at a time.
6. Lineup test.
7. Fix everything, then score 2025 once.
8. If it passes, build the live job and lock before Opening Day 2027.

## Amendment 1 (2026-12-22): more seasons to test on

Written after step 3 and before v2 had been compared with arm L, a constant or the market
on any season. What had been seen: arm L's own scores (step 1) and the ratings' constants,
spread and overlap (step 3).

**Reason.** Noise is the main limit. Three test seasons can't separate small useful inputs
from luck. The gain is in testing: v2 has few weights to learn, so more training data
should help it very little.

**Change 1: seasons.** This replaces the first four rows of the season table.

| Seasons | Use |
|---|---|
| 2014, 2020 | Player and team history only. Never training games. |
| 2015, 2016 | Training only |
| 2017, 2018, 2019, 2021, 2022, 2023, 2024 | Development: each is scored by a model trained on all earlier training and development seasons |
| 2025 | Final check, scored once, as before |

Arm L is refit on the same seasons as v2, so its scores from step 1 are recalculated.
The live model is fit on 2015 to 2019 and 2021 to 2025.

**Change 2: rules that named 2022 to 2024 now use all seven development seasons.**

- **Keeping an extra input:** it must improve log loss by more than one standard error over
  all seven, and improve it in at least four of the seven.
- **Lineup test:** the same 0.0015 bar and 95% interval, over all seven.
- **Beating L in development:** the 95% interval over all seven must exclude zero, and v2
  must also have lower log loss than L on 2022 to 2024 together. The second part is new. It
  stops v2 from passing on older baseball alone.

**Limit.** The game has changed since 2017 (the designated hitter in both leagues, the pitch
clock, more relievers). Results for 2022 to 2024 are always reported separately.
