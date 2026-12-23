"""PLAN_V2 step 8: fit v2.0 once and save it, with the history the live job starts from.

The recipe is RECIPE_V2.0.md. Constants and weights use 2015 to 2019 and 2021 to 2025.
2026 is only copied into the starting history: nothing here fits on it or scores it.

Run from the repo root, once:  python3 analysis/v2/lock.py
Output: v2_live/model_v2.0.json, v2_live/example_v2.0.csv
        v2_live/history/, final scores for 2014 to 2026 and box scores for 2025 and 2026
"""
import json

import numpy as np
import pandas as pd

import core
import live
import ratings

FIT_SEASONS = [*ratings.TRAINABLE, 2025]
GZIP = {"method": "gzip", "mtime": 0}  # the same data always gives the same file


def fit_model() -> dict:
    games, box = ratings.load_history([*ratings.HISTORY, 2025])
    constants = ratings.fit_constants(games, box, FIT_SEASONS)
    slate = pd.concat([ratings.slate_from_history(games, box, s) for s in FIT_SEASONS], ignore_index=True)
    rated = ratings.rate(slate, games, box, constants).merge(games[["game_pk", "home_win"]], on="game_pk")
    fitted = core.fit(rated, core.CORE)
    scaler, logistic = fitted[0], fitted[-1]
    model = {"version": "v2.0", "fit_seasons": FIT_SEASONS, "n_games": len(rated), "rating_constants": constants,
             "inputs": core.CORE, "mean": scaler.mean_.tolist(), "spread": scaler.scale_.tolist(),
             "weights": logistic.coef_[0].tolist(), "constant": float(logistic.intercept_[0])}
    if not np.allclose(live.home_win_chance(model, rated), fitted.predict_proba(rated[core.CORE])[:, 1], rtol=0, atol=1e-12):
        raise RuntimeError("The saved numbers do not reproduce the fitted model")
    return model


def save_history() -> None:
    games, _ = ratings.load_history([*ratings.HISTORY, 2025, 2026])
    box = pd.concat([ratings.load_box_scores(s) for s in (2025, 2026)], ignore_index=True)
    live.HISTORY.mkdir(parents=True, exist_ok=True)
    games[live.GAME_COLS].to_csv(live.START_GAMES, index=False, compression=GZIP)
    box.to_csv(live.START_BOX, index=False, compression=GZIP)


def example_slate(games: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """Fifteen made-up games on Opening Day 2027, each team with its last 2026 starter."""
    last = box[box["pitch_order"] == 1].sort_values(["completed_on", "game_pk"]).groupby("team_abbr")["player_id"].last()
    teams = sorted(last.index)
    slate = pd.DataFrame({"game_pk": range(1, 16), "season": 2027, "game_date": pd.Timestamp("2027-03-24"),
                          "home_abbr": teams[:15], "away_abbr": teams[15:]})
    return slate.assign(home_starter_id=slate["home_abbr"].map(last), away_starter_id=slate["away_abbr"].map(last))


def main() -> None:
    if live.MODEL.exists():
        raise SystemExit("v2.0 is already locked. A change is a new version.")
    model = fit_model()
    save_history()
    games, box = live.load_history()
    rated = ratings.rate(example_slate(games, box), games, box, model["rating_constants"])
    rated.assign(p_home=live.home_win_chance(model, rated)).to_csv(live.LIVE / "example_v2.0.csv", index=False)
    live.MODEL.write_text(json.dumps(model, indent=1) + "\n")  # last, so a failed run doesn't look locked
    print(json.dumps(model, indent=1))


if __name__ == "__main__":
    main()
