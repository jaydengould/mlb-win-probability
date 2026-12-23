# Record of attempts

Every input, model and setting tried for v2, including failures (`analysis/PLAN_V2.md`).
Gains are in log loss; positive is better. "SE" is the standard error.

| # | Date | What was tried | Seasons scored | Result | Decision |
|---|---|---|---|---|---|
| 0 | 2026-12-22 | Arm L with and without starter stats, before the plan was written | 2022 to 2025 | Starter stats worth 0.0016 (SE 0.0008) | None. Baseline only. Results file is in commit 462918d |
| 0b | 2026-12-22 | The same check with training from 2015 (Amendment 1) | 2017 to 2019, 2021 to 2024 | Starter stats worth 0.0024 (SE 0.0006) | None. Baseline only, in `results_baseline.json` |
| 1 | 2026-12-22 | Core model: starter, bullpen, expected lineup, team strength | 2017 to 2019, 2021 to 2024 | Beat arm L by 0.0063 (SE 0.0010). On 2022 to 2024, 0.0046 (SE 0.0016) | Meets both development rules so far. In `results_core.json`. Extras next |
| 2 | 2026-12-22 | Extra: bullpen workload (relief pitches in the last 3 days), added to the core | 2017 to 2019, 2021 to 2024 | 0.0001 worse (SE 0.00004), improved 1 of 7 seasons | Dropped. In `results_extras.json` |
| 3 | 2026-12-22 | Extra: starter's rest and usual innings, as a pair, added to the core | 2017 to 2019, 2021 to 2024 | 0.00004 better (SE 0.00015), improved 4 of 7 seasons. On 2022 to 2024, 0.0004 better (SE 0.0002) | Dropped: total gain under one SE. Usual innings is a candidate for a later version. In `results_extras.json` |
| 4 | 2026-12-22 | Extra: left/right matchup of the expected lineup and the starter, added to the core | 2017 to 2019, 2021 to 2024 | 0.0001 worse (SE 0.0001), improved 4 of 7 seasons | Dropped. Uses guessed lineups, which can't see a manager's lineup choice for that starter. In `results_extras.json` |
| 5 | 2026-12-22 | Extra: ballpark effects taken out of the starter, bullpen and lineup ratings | 2017 to 2019, 2021 to 2024 | 0.0001 worse (SE 0.0001), improved 2 of 7 seasons | Dropped. In `results_extras.json` |
| 6 | 2026-12-22 | Extra: days off and miles traveled since each team's last game, as a pair, added to the core | 2017 to 2019, 2021 to 2024 | 0.00004 worse (SE 0.00005), improved 2 of 7 seasons | Dropped. In `results_extras.json` |
| 7 | 2026-12-22 | Extra: defense (share of balls in play kept from becoming hits), added to the core | 2017 to 2019, 2021 to 2024 | 0.0001 better (SE 0.0001), improved 5 of 7 seasons | Dropped: total gain under one SE. Candidate for a later version. In `results_extras.json` |
| 8 | 2026-12-22 | Lineup test: the real nine hitters instead of the guessed nine, in the core model | 2017 to 2019, 2021 to 2024 | 0.0002 better (SE 0.00015, 95% interval includes zero). Bar was 0.0015 | v2 predicts in the morning. In `results_lineup.json` |
| 9 | 2026-12-23 | Final check: the locked v2.0 recipe (commit 16f9138) against arm L, run once | 2025 | Beat arm L by 0.0045 (SE 0.0023, 95% interval 0.0002 to 0.0090) | Passed. v2.0 can go live in 2027. Most of the lead came from March and April. In `results_2025.json` |
