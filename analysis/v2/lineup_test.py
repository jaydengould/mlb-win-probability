"""PLAN_V2 step 6: should v2 predict in the morning or close to first pitch?

Two versions of the core model, the same except for the lineup rating: the nine hitters
guessed from the last 10 games, or the nine who started. Rule: predict close to first
pitch only if the real lineup improves log loss by at least 0.0015 over the seven
development seasons, with a 95% interval that excludes zero.

Run from the repo root:  python3 analysis/v2/lineup_test.py
Output: analysis/v2/results_lineup.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import core
import ratings
from baseline import gain
from extras import score

HERE = Path(__file__).resolve().parent
BAR = 0.0015
REAL = ["d_lineup_real" if c == "d_lineup" else c for c in core.CORE]


def guessed_right(games: pd.DataFrame, box: pd.DataFrame) -> dict:
    """How many of the guessed nine started, per team and game."""
    slate = pd.concat([ratings.slate_from_history(games, box, s) for s in ratings.SCORED])
    rows = pd.concat([slate[["game_pk", "game_date"]].assign(team_abbr=slate[f"{s}_abbr"]) for s in ("home", "away")])
    both = ratings.expected_lineups(rows, box).merge(ratings.real_lineups(rows, box),
                                                     on=["game_pk", "team_abbr", "player_id"])
    right = both.groupby(["game_pk", "team_abbr"]).size().reindex(
        pd.MultiIndex.from_frame(rows[["game_pk", "team_abbr"]]), fill_value=0)
    return {"mean": round(float(right.mean()), 2),
            "share_of_lineups": {str(n): round(float(v), 3) for n, v in right.value_counts(normalize=True).sort_index().items()}}


def main() -> None:
    folds = {s: rated for s, (rated, _) in ratings.all_folds().items()}
    g, weights = score(folds, core.CORE, folds, REAL)
    saved = pd.read_csv(HERE / "core_predictions.csv").set_index("game_pk")["p_v2"]
    if not np.allclose(g["p_old"], g["game_pk"].map(saved), atol=1e-6):
        raise RuntimeError("Does not reproduce core_predictions.csv")

    def compare(d):
        return gain(d["p_old"], d["p_new"], d["home_win"], d["game_date"])
    every = compare(g)
    now = pd.concat([r[r["season"] == s] for s, r in folds.items()])
    result = {
        "predict_close_to_first_pitch": bool(every["est"] >= BAR and every["lo"] > 0),
        "n_games": len(g), "real_over_guessed": {
            "2017-2024": every, "2022-2024": compare(g[g["season"] >= 2022]),
            **{str(s): compare(d) for s, d in g.groupby("season")}},
        "weights_per_standard_deviation": weights,
        "correlation_of_the_two_ratings": round(float(now["d_lineup"].corr(now["d_lineup_real"])), 3),
        "guessed_hitters_who_started": guessed_right(*ratings.load_history(ratings.HISTORY)),
    }
    (HERE / "results_lineup.json").write_text(json.dumps(result, indent=1) + "\n")
    for k, v in result.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
