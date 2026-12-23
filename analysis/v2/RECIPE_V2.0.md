# v2.0 recipe

Written 2026-12-23, before v2 had been scored on 2025. The code in the commit that adds
this file is the exact recipe. This page describes it. Changing anything that affects a
prediction makes a new version (`analysis/PLAN_V2.md`).

## What it predicts

The home team's chance of winning each regular season game, made in the morning. It uses
only games finished before that day.

## Inputs

Four ratings, each home minus away, all built by `rate` in `ratings.py`:

| Input | What it is |
|---|---|
| Starter | Strikeouts, walks, hit batters and home runs per batter faced, against the league average. Starts and relief outings are each compared with their own kind |
| Bullpen | The same measure for the team's relievers as a group |
| Lineup | Average hitting value of nine guessed hitters: the most starts in the team's last 10 games, ties to the most recent |
| Team strength | Run margin rating, adjusted for opponents, updated after each day |

Each of the first three mixes this season, last season at a reduced weight, and the league
average. An unannounced starter rates as average.

**Tested and left out:** bullpen workload, starter's rest and usual innings, left/right
matchup, ballpark, rest and travel, defense, and real lineups (`ATTEMPTS.md`).

## Settings

- **Rating constants** are not typed in by hand. `fit_constants` picks them from fixed lists
  using the training seasons only. Player constants are chosen by how well they predict the
  player's or bullpen's next game, team constants by how well they predict run margins.
- **Model:** standardized inputs, then scikit-learn's `LogisticRegression(C=1.0)`. Home
  advantage is the constant term. No calibration step.
- **Limits:** probabilities are kept between 0.01 and 0.99 when scored.

## Seasons

| | Player and team history | Constants and weights fit on |
|---|---|---|
| 2025 check | 2014 to 2025, each game seeing only earlier days | 2015 to 2019, 2021 to 2024 |
| Live in 2027, if it passes | 2014 onward, including 2026 | 2015 to 2019, 2021 to 2025 |

2026 results never train or score the model.

## The 2025 check

`python3 analysis/v2/final_check.py --final`, run once. It refuses to run if anything in
`analysis/` is uncommitted or if a 2025 result already exists.

- **Games:** all 2,430 of 2025, the same ones arm L was scored on.
- **Pass:** v2's log loss is lower than arm L's, which is 0.68265 (`results_baseline.json`).
- **Wording:** if the 95% interval of the difference also excludes zero, we say v2 beat L on
  2025. If it passes without that, we say the result is suggestive.
- **Fail:** we report it, v2.0 does not go live, and 2025 becomes development data.
- **Reported, deciding nothing:** Brier score, calibration slope, results by month, what each
  input was worth, and v2 and L against Kalshi on the games with a price.

## Known limits

- 2025 is not clean. Arm L was chosen after 2025 was seen. 2027 is the clean test.
- Past games use the pitcher who actually started. Live, v2 uses the one listed that morning,
  so live results may be slightly worse. Arm L uses MLB's listed starter, which differs from
  the actual one in 9 of 4,860 cases in 2025 (`results_box_scores.json`).
- The Kalshi price is taken close to first pitch and v2 predicts in the morning, so the
  market has more information.
