"""PLAN_V2 step 5: extra inputs, tested one at a time in the plan's order.

Each is added to the core ratings plus any extras already kept. Keep rule (Amendment 1):
log loss over the seven development seasons improves by more than one standard error, and
improves in at least four of them. "Kept" does not mean "shown to help".

Each input has one definition, written before it was scored:

    pen_work   pitches thrown by the team's relievers in games finished in the 3 days
               before this one

Run from the repo root:  python3 analysis/v2/extras.py pen_work
Output: analysis/v2/results_extras.json, one entry per input tried
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import core
import ratings
from baseline import gain

HERE = Path(__file__).resolve().parent
OUT = HERE / "results_extras.json"
KEPT: list[str] = []  # extras that passed, in the order tested


def pen_work(slate: pd.DataFrame, box: pd.DataFrame, days: int = 3) -> pd.DataFrame:
    """The slate's game_pk with each side's recent relief pitches and the difference."""
    relief = box[box["pitch_order"] > 1].groupby(["team_abbr", "completed_on"])["p_pitches"].sum()
    out = slate[["game_pk"]].copy()
    for side in ("home", "away"):
        out[f"{side}_pen_work"] = sum(
            relief.reindex(pd.MultiIndex.from_arrays([slate[f"{side}_abbr"], slate["game_date"] - pd.Timedelta(days=d)]),
                           fill_value=0).to_numpy() for d in range(1, days + 1))
    return out.assign(d_pen_work=out["home_pen_work"] - out["away_pen_work"])


EXTRAS = {"pen_work": pen_work}


def verdict(g: pd.DataFrame) -> dict:
    """The keep rule, on games with p_old, p_new, home_win, game_date and season."""
    def compare(d):
        return gain(d["p_old"], d["p_new"], d["home_win"], d["game_date"])
    every = compare(g)
    seasons = {str(s): compare(d) for s, d in g.groupby("season")}
    better = sum(s["est"] > 0 for s in seasons.values())
    return {"kept": bool(every["est"] > every["se"] and better >= 4), "seasons_improved": better,
            "2017-2024": every, "2022-2024": compare(g[g["season"] >= 2022]), **seasons}


def main(name: str) -> None:
    before = [k for k in KEPT if k != name]
    games, box = ratings.load_history(ratings.HISTORY)
    added = games[["game_pk", "game_date"]]
    for extra in [*before, name]:
        added = added.merge(EXTRAS[extra](games, box), on="game_pk", validate="one_to_one")
    old = [*core.CORE, *(f"d_{k}" for k in before)]
    parts, weights = [], {}
    for season, (rated, _) in ratings.all_folds().items():
        rated = rated.drop(columns="game_date").merge(added, on="game_pk", validate="one_to_one")
        now = rated.loc[rated["season"] == season, ["game_pk", "season", "game_date", "home_win"]].copy()
        now["p_old"], _ = core.predict_season(rated, season, old)
        now["p_new"], w = core.predict_season(rated, season, [*old, f"d_{name}"])
        weights[season] = w[f"d_{name}"]
        parts.append(now)
    g = pd.concat(parts, ignore_index=True)
    if not before:  # with no extras kept yet, "old" must be step 4's model
        saved = pd.read_csv(HERE / "core_predictions.csv").set_index("game_pk")["p_v2"]
        if not np.allclose(g["p_old"], g["game_pk"].map(saved), atol=1e-6):
            raise RuntimeError("Does not reproduce core_predictions.csv")

    result = json.loads(OUT.read_text()) if OUT.exists() else {}
    result[name] = {"added_to": old, "n_games": len(g), "weight_per_standard_deviation": weights,
                    "input": added.set_index("game_pk").loc[g["game_pk"], [f"home_{name}", f"d_{name}"]]
                    .describe().round(2).to_dict()} | verdict(g)
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result[name], indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
