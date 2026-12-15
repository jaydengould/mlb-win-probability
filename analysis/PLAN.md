# Analysis plan: why the live model failed against the market

Written 2026-12-15, before any as-of-date team stats, all-game predictions or
Kalshi price series were built. Anything changed after results are seen goes
in an "Amendment" section with the date and the reason, as in
`analysis/kalshi_gonogo.md`.

## Question

The live 2026 picks were badly overconfident: on flagged games, mean
`model_prob` sat far above the realized win rate (README, `models/live_grading.json`).
Three causes could each produce that. This plan says how to tell them apart.

- **(a) Winner's curse.** Flagging the games where the model disagrees most with
  the market picks out the games where the model's error is largest. A model
  that is calibrated on all games can still look overconfident on the games it
  selects.
- **(b) Train/serve skew.** Training rows carry end-of-season team stats. Live
  scoring used partial-season stats, which are noisier and more extreme. The
  model never saw inputs like that in training.
- **(c) Isotonic staircase.** The live calibrator maps scores onto 19 flat
  levels. The top levels (0.7355, 0.8333, 0.8511, 1.0) were each fit on few
  games, and 541 of 551 picks from `xgb_2026-05-26` sit exactly on a level.
  Coarse, extreme levels can overstate confidence on their own.

The causes are not exclusive. The plan measures how much of the overconfidence
is left after each one is removed.

## Data

- **Seasons.** Train on 2019 and 2021 to 2024 (2020 excluded, as everywhere in
  the repo). Develop on 2025. Lock everything. Score 2026 once.
- **2026 is not a clean test.** The live 2026 record has already been seen and
  shaped this plan. The writeup must say so. Live 2027 on a locked model is the
  clean test.
- **Games.** Regular season only. Analyses that need no market price use every
  game. Market analyses use single games only (Amendment 2 of the go/no-go) and,
  for 2025, games from 2025-04-16 on (Amendment 1). Games with no Kalshi quote
  in the final hour before first pitch are dropped and counted.
- **Never touched:** v1 models, `outputs/`, `models/live_grading.json`, the
  daily workflow. All new code and artifacts go in `analysis/`.

## Definitions

- **As-of-date team stats (step 4).** For a game on day D, team stats are built
  only from games completed on or before D minus 1. Tests in step 4 must fail if
  any game on or after D contributes. Same-day doubleheader Game 1 does not feed
  Game 2.
- **Pitcher stats.** Unchanged from v1 (latest of 4 snapshots in training,
  that day's stats live). This is a second, smaller skew. It is a known
  limitation, not part of this plan's tests.
- **Market price.** Kalshi `KXMLBGAME`, midpoint of the one-minute candle ending
  5 minutes before scheduled first pitch, for both teams' markets.
  `market_home = mid_home / (mid_home + mid_away)`. Normalizing across the two
  markets removes the small amount by which they don't sum to 1. Kalshi has no
  bookmaker margin built into the price; trading fees are not in the price and
  are ignored.
- **Live odds caveat.** The live record used the best line across sportsbooks
  and saved only the bet side, so its margin cannot be removed. Live-record
  numbers are not directly comparable with Kalshi-based numbers and are never
  mixed with them.
- **Model probability.** The calibrated home-win probability for every game
  (step 5), not only flagged ones.

## Model variants (step 6)

All three use the same XGBoost settings and calibration as v1 unless stated.

| Arm | Train team stats | Score team stats | Purpose |
|---|---|---|---|
| A. Recreate live | end of season | as of date | reproduces the live setup |
| B. Fix | as of date | as of date | removes (b) |
| B-sig. Fix, sigmoid | as of date | as of date | B with sigmoid calibration in place of isotonic; tests (c) |

Arm A on 2026 should look like the live record. If it doesn't, the
reproduction is wrong and we stop before interpreting anything else.

## Flagging rule

Same rule as live: flag a side when EV > 0.20 (`config.EV_THRESHOLD`),
with the Kalshi price as the odds. With payout `b = (1 - p_mkt) / p_mkt`,
EV = `p_model / p_mkt - 1`, so a side is flagged when the model's probability
is more than 1.2 times the market's. Because it is a ratio, the rule flags
underdogs at a smaller absolute gap than favorites. This is kept on purpose,
since it is what ran live.

## Metrics

On every evaluated set:

- Log loss and Brier score.
- Mean predicted minus realized win rate ("overconfidence" on flagged sets).
- Calibration slope and intercept: logistic regression of the outcome on
  `logit(p)`. Slope below 1 means too extreme.
- Baseline: a constant equal to the training seasons' home-win rate.

Uncertainty: bootstrap that resamples whole days (2,000 draws, fixed seed),
95% percentile intervals. "A difference" means its interval excludes zero.
Anything else is reported as "no detectable difference", not as "no
difference".

## What result supports each cause

Primary comparison is on 2025 (development). 2026 is reported once, after
everything is locked.

**(b) Train/serve skew.** Supported if arm B has a calibration slope closer
to 1 than arm A on all games, and flagged-set overconfidence in B is smaller
than in A, both with intervals that exclude zero. Extra check: in arm A the
gap should be largest in April and May, when as-of stats are noisiest. Not
supported if A and B show no detectable difference.

**(a) Winner's curse.** Needs a benchmark for how much overconfidence
selection alone produces. Benchmark: on the flagged set, mean model
probability minus mean blend probability (step 7 blend, fit on earlier data).
If the blend is right, that is the overconfidence we would expect even with no
other defect. Supported if arm B is close to calibrated on all games
(slope interval includes 1) but the flagged set is still overconfident, and the
realized win rate on flagged games is inside the interval of the mean blend
probability. Not supported if flagged overconfidence in arm B is near zero.

**(c) Isotonic staircase.** Supported if B-sig has smaller flagged-set
overconfidence than B, with an interval that excludes zero, and the gap in B
is concentrated on the top isotonic levels (realized win rate on picks at each
level compared with the level value). Not supported if B and B-sig show no
detectable difference.

**If none is supported**, that is reported as the result, with the remaining
gap.

## Model plus market (step 7)

- Blend: `logit(p) = c + w_mkt * logit(market_home) + w_model * logit(model_home)`,
  fit on 2025 (from 04-16, single games, arm B), scored on 2026.
- Compare log loss and Brier for: constant, model alone, market alone, blend.
- Report `w_model` with its interval. "The model deserves zero weight next to
  the market" is an acceptable result: it holds if the `w_model` interval
  includes zero and the blend does not beat market alone.
- **Volume caveat.** 2025 Kalshi volume is about 25 times thinner than 2026
  (go/no-go criterion 4). Thin markets are noisier, so a blend fit on 2025 may
  give the market too little weight for 2026. Sensitivity check, labeled as
  such: fit on 2026 through June, score July onward. This uses 2026 for
  fitting, so it can't be the headline number.

## What runs live in 2027

This plan is diagnosis only. Nothing here changes the daily pipeline, which
keeps running the v1 model. Whether a fix ships is decided after step 7, by
this rule set now:

- If the `w_model` interval includes zero and the blend does not beat market
  alone, the model adds nothing next to the market. 2027 runs v1 unchanged, as
  a second season of the failure, and no fix is shipped.
- Otherwise, the better of arm B and B-sig on 2025 is locked and run alongside
  v1 in 2027, starting before Opening Day and frozen from then on. 2027 is
  then the out-of-sample test of the fix.

"Better" means lower 2025 log loss on all games. The choice is made on 2025
only, never on 2026.

## Descriptive extra (not a test)

Kalshi price at each 2026 publish time (from commit timestamps) compared with
the published sportsbook line, to show how far the live comparison was from a
clean market price.

## Not done here

- No search over thresholds, features or hyperparameters on 2026.
- No betting-strategy evaluation. ROI is not a metric in this plan.
- No claim about market efficiency beyond what the blend weights show.
- Winner's curse and optimizer's curse are known results. The writeup cites
  them as known, with papers checked before citing.

## Amendment 1 (2026-12-15): two v1 bugs, and arm C

Written after step 4 and before any arm was trained or scored. No model result
has been seen.

**Reason.** Building step 4 turned up two bugs in v1:

- **Arizona is missing.** The MLB API calls the team "AZ" and v1's name map says
  "ARI", so the join silently drops every Arizona game, in training and live.
  v1's training file has 29 teams, and no published 2026 pick involves Arizona.
- **Doubleheaders are repeated in training.** Recent-form stats are joined on
  team and date, so each two-game doubleheader becomes eight training rows. Game
  1 rows can also carry form that includes Game 1's own result, a small leak.

**Change 1: a fourth arm.** Arms A, B and B-sig keep both bugs in training, so
that A still recreates live and each comparison changes one thing. A new arm
fixes them:

| Arm | Train team stats | Score team stats | v1 bugs | Purpose |
|---|---|---|---|---|
| C. Clean | as of date | as of date | fixed | B with both bugs fixed |

C uses isotonic calibration, like B. It has Arizona games, one row per game, and
recent form built only from games before that day. C compared with B measures the
two bugs together, not separately.

**Change 2: scoring games.** Every arm is scored on one row per game, with
recent form entering that day, as live did. Arms are compared only on games they
can all score, which excludes Arizona. C's results on Arizona games are reported
separately.

**Change 3: step 7.** The headline blend still uses arm B. The same blend with
arm C is reported as a secondary result.

**Change 4: 2027.** The condition for shipping a fix is unchanged and still uses
the arm B blend. If it is met, the candidates are B, B-sig and C, and the choice
is still the lowest 2025 log loss on the shared games.

## Amendment 2 (2026-12-15): the pitcher data gap, cause (d) and arm B-sp

Written after Amendment 1 and before any arm was trained or scored. No model
result has been seen.

**Reason.** The "Pitcher stats" definition above calls the pitcher mismatch a
"second, smaller skew" and leaves it out of the tests. That was wrong. v1's
saved game files for 2023, 2024 and 2025 have no starting pitcher names, so
every pitcher stat in those training seasons is blank. In 2019, 2021 and 2022
about half are filled. On the two 2026 days whose live inputs were saved with
games in them after pitcher features were added (05-18 and 05-26), nearly all
were filled. How much this matters has not been measured.

**Change 1: a fourth cause.** **(d) Pitcher data gap.** The model trained mostly
on blank pitcher stats and was scored live on nearly complete ones.

**Change 2: a fifth arm.**

| Arm | Train team stats | Train pitcher stats | Other v1 bugs | Calibration |
|---|---|---|---|---|
| A. Recreate live | end of season | as v1 (gap) | kept | isotonic |
| B. Fix team stats | as of date | as v1 (gap) | kept | isotonic |
| B-sig | as of date | as v1 (gap) | kept | sigmoid |
| B-sp | as of date | as of date, all seasons | kept | isotonic |
| C. Clean | as of date | as of date, all seasons | fixed | isotonic |

B-sp compared with B measures the pitcher data alone. That covers both the gap
and v1's use of only four pitcher snapshots a season. C compared with B-sp
measures the Arizona and doubleheader bugs together. This replaces Amendment 1's
comparison of C with B.

**Change 3: scoring inputs.** Every arm is scored on the same inputs, one row per
game: team stats, pitcher stats and recent form, all from games finished before
that day. Only the training data and the calibrator differ between arms. Pitchers
need at least 30 innings, as in v1; below that their stats are blank. The starter
is the one the MLB API lists now, which can differ from the one listed before the
game.

**Change 4: what supports (d).** B-sp has a calibration slope closer to 1 than B
on all games, and smaller flagged-set overconfidence than B, both with intervals
that exclude zero. Not supported if B and B-sp show no detectable difference.

**Change 5: 2027.** B-sp joins the candidates. The condition for shipping any fix
is unchanged.

Five arms means more comparisons, so more chance that one looks good by luck. The
writeup reports all of them.

### Correction to Amendment 2 (2026-12-15, while building step 5)

Amendment 2 says nearly all live pitcher stats were filled, based on 05-18 and
05-26. Those two files were saved before v1 added its 30-inning minimum at midday
on 05-26. After that, live blanked pitchers below 30 innings, as our scoring does,
and 551 of the 608 published picks come from after that date. So the gap is real
but smaller than Amendment 2 implies: home starter stats are filled in 32% of v1's
2019 to 2024 training rows and in 68% of scored 2025 games. Cause (d), arm B-sp and
the test for it are unchanged. Only coverage had been looked at when this was
written, not how well any arm did.

## Amendment 3 (2026-12-15): extreme probabilities, and the benchmark for (a)

Written after step 5 and before any arm was evaluated. What had been seen: how
many 2025 predictions are near 0 or 1, and each arm's range. No prediction had
been compared with results or with the market.

**Change 1: limit every probability to between 0.01 and 0.99.**

- **Reason.** An isotonic calibrator can output exactly 0 or 1 when every game at
  one end of its calibration data had the same result. Log loss for a wrong "1"
  is infinite, and `logit(1)` is undefined, so one game could decide a comparison.
- **Rule.** Apply the limit to all arms, the market and the blend, before every
  metric, the calibration slope and the flagging rule.
- **Who it affects.** Of 2,430 games in 2025: A 5, B 8, B-sig 0, B-sp 20, C 4.
- **Cost.** It slightly flatters the arms that make extreme predictions. The
  writeup reports the counts. As a sensitivity check, log loss is repeated with
  limits of 0.001 and 0.999. If that changes which arm is better, the writeup says
  so and calls the comparison unsettled.

**Change 2: the benchmark for (a) on 2025.**

- **Reason.** The test for (a) needs a blend "fit on earlier data" and is read
  mainly on 2025, but Kalshi has no MLB games before 2025-04-16. The plan didn't
  say what earlier data to use.
- **Rule.** For each month from June to September 2025, fit the blend on all 2025
  games before that month and apply it to that month. The test for (a) uses only
  those months, for both the flagged set and the all-games check.
- **Cost.** April and May drop out of this one test, and the June blend is fit on
  about six weeks of games.
- **Unchanged.** Step 7 still fits on all of 2025 and scores 2026 once.

## Amendment 4 (2026-12-15): overfitting as cause (e), and arm L

**Written after seeing the 2025 results** (`analysis/results_2025.json`), unlike
Amendments 1 to 3. Everything here about cause (e) is exploratory. The results
for (a) to (d) stand as reported and their rules don't change.

**Reason.** No arm beat a constant home-win rate on 2025 log loss, including C,
which has every known data bug fixed. To check for broken inputs, a plain logistic
regression was fit once on arm C's training data, with one setting and no search.
On the same 2025 games it had log loss 0.681 and calibration slope 0.87, against
0.695 and 0.22 for C. So the inputs carry signal that the XGBoost model loses.

**Change 1: a fifth cause.** **(e) Overfitting.** v1's XGBoost settings are too
flexible for a signal this weak, so the model learns noise.

**Change 2: arm L.** Same training rows and inputs as C. Blanks are filled with
the training median, inputs are standardized, and the model is scikit-learn
logistic regression with `C=0.01`. No separate calibration step. These are the
settings already tried and they are now fixed. L compared with C changes only the
model.

**Change 3: how (e) is tested.** 2025 suggested (e), so it can't confirm it.

- **Test 1, before 2026 is scored.** Walk forward through earlier seasons: train on
  2019 and 2021 and score 2022, add 2022 and score 2023, add 2023 and score 2024.
  L and C have not been compared on these seasons.
- **Test 2.** The single 2026 scoring.
- **Supported** if, in both tests, L has lower log loss than C and a calibration
  slope closer to 1, with intervals that exclude zero. Test 1 pools its three
  seasons. If only one test passes, (e) is reported as suggestive.

**Change 4: step 7.** The headline blend still uses arm B. Blends with C and with L
are secondary results. L was chosen after seeing 2025 and its blend weights are
fit on 2025, so its 2026 result is the one that counts.

**Change 5: what "locked" means for 2026.** The plan didn't say whether arms are
retrained before 2026 is scored. They are not. Every arm stays trained on 2019 and
2021 to 2024, so the model scored on 2026 is the same one its blend was fit for.

**Change 6: the arm A check.** The plan says arm A on 2026 "should look like the
live record" but gives no rule. Rule: over the live record's dates (2026-05-19 to
2026-09-27), the 95% interval of arm A's flagged-set overconfidence must overlap
the live record's, which is 0.19 to 0.27 (`models/live_grading.json`, gap plus or
minus 1.96 standard errors). If it doesn't, the results for (a) to (d) are not
presented as explaining the live failure. Some difference is expected: live used
the best sportsbook line, and its model also trained on 2025 and early 2026.

**Change 7: 2027.** The original rule, based on the arm B blend, is applied and
reported as written. Separately, if on 2026 the interval for L's blend weight
excludes zero and L's blend beats the market alone on log loss, with an interval
that excludes zero, L is locked and run alongside v1 in 2027. Because L was found
after the fact, 2027 would be its first clean test.

## Clarifications before scoring 2026 (2026-12-15)

Written after the step 7 code was tried on 2025 with no estimates printed, and
before any 2026 prediction existed.

- **L's blend weight (Amendment 4, change 7).** "On 2026 the interval for L's
  blend weight excludes zero" could mean the weight fit on 2025 or one refit on
  2026. Both must exclude zero, and L's 2025-fit blend must beat the market alone on
  2026 log loss with an interval that excludes zero. This is the stricter reading,
  and it matters because L was found on 2025.
- **Arm B's blend weight (step 7).** The headline `w_model` is the one fit on 2025,
  as planned. A weight refit on 2026 is reported next to it and decides nothing.
- **Blend intervals.** Weight intervals resample the days the weights were fit on.
  Score intervals resample 2026 days with the blend held fixed.
- **Cause (a) on 2026.** Uses the blend fit on all of 2025.
- **Publish-time Kalshi prices** (the "descriptive extra") are done separately,
  after scoring. They are not a test.
