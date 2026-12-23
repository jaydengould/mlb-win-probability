"""PLAN_V2 step 1: the score v2 has to beat.

Arm L (the old 40-input logistic regression) is refit for each season on earlier
seasons only (from 2015), then scored on 2017 to 2025, without 2020. Also measured: what its starter stats
were worth, and how often starter stats are blank. 2026 is not used.

Run from the repo root:  python analysis/v2/baseline.py
Output: analysis/v2/results_baseline.json
        analysis/v2/baseline_predictions.csv, one row per game, for later steps to compare with
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import arms  # noqa: E402
import evaluate_2025 as ev  # noqa: E402
import game_inputs as gi  # noqa: E402

HERE = Path(__file__).resolve().parent
SEASONS = [2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025]
DEVELOPMENT = [2017, 2018, 2019, 2021, 2022, 2023, 2024]  # Amendment 1
SCORED = [*DEVELOPMENT, 2025]
GROUPS = {"2017-2024": DEVELOPMENT, "2022-2024": [2022, 2023, 2024]} | {str(s): [s] for s in SCORED}


def game_loss(p, y) -> np.ndarray:
    """Log loss of each game, with PLAN.md's limits on p."""
    p = ev.clip(np.asarray(p, dtype=float))
    return -np.where(np.asarray(y) == 1, np.log(p), np.log(1 - p))


def gain(old, new, y, day) -> dict:
    """How much lower `new`'s log loss is than `old`'s, on the same games.

    Positive means `new` is better. Whole days are resampled, as in evaluate_2025.py.
    """
    diff = game_loss(old, y) - game_loss(new, y)
    draws = [np.average(diff, weights=w) for w in ev.day_weights(day, ev.DRAWS)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"est": round(float(diff.mean()), 5), "se": round(float(np.std(draws, ddof=1)), 5),
            "lo": round(float(lo), 5), "hi": round(float(hi), 5)}


def predict(rows: dict[int, pd.DataFrame], features: list[str]) -> pd.DataFrame:
    no_starter = [c for c in features if "_sp_" not in c]
    out = []
    for season in SCORED:
        train = pd.concat([rows[s] for s in SEASONS if s < season], ignore_index=True)
        games = rows[season]
        scored = games[["game_pk", "season", "game_date", "home_abbr", "away_abbr", "home_win"]].copy()
        scored["p_constant"] = train["home_win"].mean()
        for name, cols in (("p_L", features), ("p_L_no_starter", no_starter)):
            scored[name] = arms.fit(train, cols, "logistic").predict_proba(games[cols])[:, 1]
        out.append(scored)
    return pd.concat(out, ignore_index=True).round(6).sort_values(["game_date", "game_pk"], ignore_index=True)


def blank_starters(games: pd.DataFrame) -> dict:
    blank = games["home_sp_era"].isna() | games["away_sp_era"].isna()
    month = pd.to_datetime(games["game_date"]).dt.month
    return {"n_games": len(games), "either_starter_blank": round(float(blank.mean()), 4),
            "by_month": {str(m): round(float(v), 4) for m, v in blank.groupby(month).mean().items()}}


def main() -> None:
    with ProcessPoolExecutor(4) as pool:
        rows = dict(zip(SEASONS, pool.map(gi.clean_rows, SEASONS)))
    features = [c for c in arms.v1_rows(2019) if c not in arms.NON_FEATURE_COLS]
    pred = predict(rows, features)
    result = {"n_inputs": len(features),
              "blank_starters": blank_starters(pd.concat(rows.values(), ignore_index=True))}
    for name, seasons in GROUPS.items():
        g = pred[pred["season"].isin(seasons)]
        y, day = g["home_win"], g["game_date"]
        result[name] = {
            "n_games": len(g),
            "constant_log_loss": round(float(game_loss(g["p_constant"], y).mean()), 5),
            "L_log_loss": round(float(game_loss(g["p_L"], y).mean()), 5),
            "L_over_constant": gain(g["p_constant"], g["p_L"], y, day),
            "starter_stats_worth": gain(g["p_L_no_starter"], g["p_L"], y, day),
        }
    pred.to_csv(HERE / "baseline_predictions.csv", index=False)
    (HERE / "results_baseline.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
