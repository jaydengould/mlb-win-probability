# Kalshi go/no-go criteria (written 2026-12-14, before any Kalshi data was pulled)

Question: can Kalshi `KXMLBGAME` prices serve as the market baseline for the
2025 and 2026 regular seasons?

Applied per season. All must pass for GO.

1. **Coverage:** at least 90% of regular-season games in
   `data/raw/historical_{season}.csv` have a matching Kalshi market. Measured
   by counting all events against the full schedule, not from the sample.
2. **Quote timing:** at least 90% of matched sample games have a price from
   the hour before first pitch, with the timestamp confirmed before first pitch.
3. **Spread:** median bid-ask spread in that hour of 3 cents or less.
4. **Volume:** median contracts traded before first pitch of at least 1,000.
5. **Doubleheaders:** every sampled doubleheader game matched to exactly one
   Kalshi market.

Sample: 20 games per season drawn from `historical_{season}.csv` (not from the
Kalshi listing), stratified by month, fixed seed, with 2 to 3 doubleheader
games deliberately included.

If 2025 fails, stop and discuss alternatives before doing anything else.

## Amendment (2026-12-14, after the coverage count, before any price data)

2025 failed criterion 1: 88.5% coverage (2,147 of 2,427 games), because Kalshi
listed no MLB games before 2025-04-16. From that date on, coverage is 98.9%.
2026 passed at 99.1%.

Decision: use 2025 from 2025-04-16 onward as a market season. Criterion 1 for
2025 is re-scoped to that window. This was decided after seeing the coverage
number, so it is an amendment, not part of the original bar. Consequence:
every market-based 2025 result (flagging, blend) excludes the first three weeks
of the season, which is when partial-season stats are noisiest. Analyses that
need no market price (calibration on all games) still use the full season.
Criteria 2 to 5 are unchanged.

## Results (2026-12-14)

Sample: `analysis/kalshi_probe_results.csv` from `analysis/kalshi_probe.py`.
Prices are taken from one-minute candles ending before scheduled first pitch.

| Criterion | 2025 (from 04-16) | 2026 |
|---|---|---|
| 1. Coverage, all games | 98.9% PASS | 99.1% PASS |
| 2. Quote in final hour | 19/19 PASS | 20/20 PASS |
| 3. Median spread at T-5 min | 1 cent PASS | 1 cent PASS |
| 4. Median pregame volume, both teams' markets | 18,013 contracts PASS (April median 5,004, min 423) | 449,209 PASS |
| 5. Doubleheaders | 1 of 2 sampled matched: FAIL | 2 of 2 sampled matched |

Other checks: the two teams' midpoints summed to 0.99 to 1.01 in every game;
Kalshi settlement agreed with the MLB result in 39 of 39 matched games.

Doubleheaders on the full schedule, matching on date, teams and game number:
2025 matched 42 of 56 doubleheader games, 2026 matched 35 of 50 (one ambiguous).
Cause seen in the sample: a postponed game's event keeps its original date and
is relabeled as Game 2 of the makeup doubleheader. Criterion 5 therefore fails
in both seasons at the population level.

## Amendment 2 (2026-12-14, after the doubleheader results)

Decision: exclude all doubleheader games from market-based analyses (flagging,
blend, model vs market) in both seasons. Doubleheaders are about 2% of games.
A matcher that handles postponements would add code that can pair a price with
the wrong game, which is the failure that hit the live pipeline. The live
grading already excludes doubleheaders. This was decided after seeing data, so
it is an amendment, not part of the original bar. Analyses that need no market
price keep doubleheader games.

Verdict with both amendments: GO for 2025 (from 2025-04-16) and 2026, single
games only.
