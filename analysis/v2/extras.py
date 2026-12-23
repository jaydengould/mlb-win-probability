"""PLAN_V2 step 5: extra inputs, tested one at a time in the plan's order.

Each is added to the core ratings plus any extras already kept. Keep rule (Amendment 1):
log loss over the seven development seasons improves by more than one standard error, and
improves in at least four of them. "Kept" does not mean "shown to help".

Each input has one definition, written before it was scored:

    pen_work   pitches thrown by the team's relievers in games finished in the 3 days
               before this one
    starter_use  two numbers, kept or dropped together:
               rest: days since the starter last pitched in any game, at most 7. No
               earlier outing also counts as 7.
               length: outs per start above the league's average start, this season plus
               half of last season, with 5 average starts mixed in
    platoon    the expected lineup's average left/right edge over the starter, compared
               with each hitter's usual edge, which his rating already includes. With r
               the share of starts made by righties (2014, a history-only season):
               left-handed hitter: 1 - r against a righty, -r against a lefty
               right-handed hitter: -(1 - r) against a righty, r against a lefty
               switch hitter, or unknown starter: 0

All inputs are run in order, and one that passes is part of the model for the next.

Run from the repo root:  python3 analysis/v2/extras.py
Output: analysis/v2/results_extras.json, one entry per input tried
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import core
import ratings
from box_scores import RAW, gi
from baseline import gain

HERE = Path(__file__).resolve().parent
OUT = HERE / "results_extras.json"
MAX_REST = 7
LENGTH = {"k": 5, "w": 0.5}  # k in starts


def pen_work(slate: pd.DataFrame, box: pd.DataFrame, days: int = 3) -> pd.DataFrame:
    """The slate's game_pk with each side's recent relief pitches and the difference."""
    relief = box[box["pitch_order"] > 1].groupby(["team_abbr", "completed_on"])["p_pitches"].sum()
    out = slate[["game_pk"]].copy()
    for side in ("home", "away"):
        out[f"{side}_pen_work"] = sum(
            relief.reindex(pd.MultiIndex.from_arrays([slate[f"{side}_abbr"], slate["game_date"] - pd.Timedelta(days=d)]),
                           fill_value=0).to_numpy() for d in range(1, days + 1))
    return out.assign(d_pen_work=out["home_pen_work"] - out["away_pen_work"])


def starter_use(slate: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    pitched = box[box["pitch_order"] > 0]
    starts = pitched[pitched["pitch_order"] == 1].assign(num=lambda d: d["p_outs"].astype(float), n=1.0)
    outings = pitched[["player_id", "completed_on"]].drop_duplicates().sort_values("completed_on")
    out = slate[["game_pk"]].reset_index(drop=True)
    for side in ("home", "away"):
        rows = slate[["season", "game_date"]].assign(
            player_id=slate[f"{side}_starter_id"].fillna(0).astype(int)).reset_index(drop=True)
        rows["game_date"] = rows["game_date"].astype(outings["completed_on"].dtype)
        last = pd.merge_asof(rows.reset_index().sort_values("game_date"), outings, left_on="game_date",
                             right_on="completed_on", by="player_id", allow_exact_matches=False).set_index("index")
        out[f"{side}_rest"] = (last["game_date"] - last["completed_on"]).dt.days.clip(upper=MAX_REST).fillna(MAX_REST)
        out[f"{side}_length"] = ratings.shrink(ratings.above_average(rows, starts, "player_id"), **LENGTH)
    return out.assign(d_rest=out["home_rest"] - out["away_rest"], d_length=out["home_length"] - out["away_length"])


def load_hands(player_ids) -> pd.DataFrame:
    """bats (L, R or S) and throws for each player id. Downloads only players not yet cached."""
    path = RAW / "player_hands.csv"
    have = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["player_id", "bats", "throws"])
    missing = sorted({int(p) for p in player_ids} - set(have["player_id"]))
    if missing:
        chunks = [missing[i:i + 100] for i in range(0, len(missing), 100)]
        with ThreadPoolExecutor(4) as pool:
            pages = pool.map(lambda c: gi._get("people", {"personIds": ",".join(map(str, c))})["people"], chunks)
            rows = [{"player_id": p["id"], "bats": p["batSide"]["code"], "throws": p["pitchHand"]["code"]}
                    for page in pages for p in page]
        have = pd.concat([have, pd.DataFrame(rows)], ignore_index=True)
        if gone := set(missing) - set(have["player_id"]):
            raise RuntimeError(f"No batting or throwing hand for {len(gone)} players: {sorted(gone)[:5]}")
        have.to_csv(path, index=False)
    return have.astype({"player_id": int}).set_index("player_id")


def platoon_edge(bats: pd.Series, throws: pd.Series, righty_share: float) -> np.ndarray:
    lefty_hitter = np.where(throws == "R", 1 - righty_share, -righty_share)
    edge = np.select([bats == "L", bats == "R"], [lefty_hitter, -lefty_hitter], 0.0)
    return np.where(throws.isin(["L", "R"]), edge, 0.0)


def platoon(slate: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    hands = load_hands(box["player_id"].unique())
    first = box[(box["season"] == ratings.HISTORY[0]) & (box["pitch_order"] == 1)]
    righty_share = float((first["player_id"].map(hands["throws"]) == "R").mean())
    out = slate[["game_pk"]].reset_index(drop=True)
    for side, other in (("home", "away"), ("away", "home")):
        rows = slate[["game_pk", "game_date"]].assign(
            team_abbr=slate[f"{side}_abbr"], throws=slate[f"{other}_starter_id"].map(hands["throws"]))
        lineup = ratings.expected_lineups(rows, box)
        edge = platoon_edge(lineup["player_id"].map(hands["bats"]), lineup["throws"], righty_share)
        out[f"{side}_platoon"] = out["game_pk"].map(lineup.assign(edge=edge).groupby("game_pk")["edge"].mean())
    return out.assign(d_platoon=out["home_platoon"] - out["away_platoon"])


EXTRAS = {"pen_work": pen_work, "starter_use": starter_use, "platoon": platoon}  # in the plan's order


def verdict(g: pd.DataFrame) -> dict:
    """The keep rule, on games with p_old, p_new, home_win, game_date and season."""
    def compare(d):
        return gain(d["p_old"], d["p_new"], d["home_win"], d["game_date"])
    every = compare(g)
    seasons = {str(s): compare(d) for s, d in g.groupby("season")}
    better = sum(s["est"] > 0 for s in seasons.values())
    return {"kept": bool(every["est"] > every["se"] and better >= 4), "seasons_improved": better,
            "2017-2024": every, "2022-2024": compare(g[g["season"] >= 2022]), **seasons}


def score(folds: dict, old: list[str], new: list[str]) -> tuple[pd.DataFrame, dict]:
    """Every development game's chance from the `old` inputs and from `old` plus `new`."""
    parts, weights = [], {}
    for season, rated in folds.items():
        now = rated.loc[rated["season"] == season, ["game_pk", "season", "game_date", "home_win"]].copy()
        now["p_old"], _ = core.predict_season(rated, season, old)
        now["p_new"], w = core.predict_season(rated, season, [*old, *new])
        weights[season] = {c: w[c] for c in new}
        parts.append(now)
    return pd.concat(parts, ignore_index=True), weights


def main() -> None:
    games, box = ratings.load_history(ratings.HISTORY)
    slate = pd.concat([ratings.slate_from_history(games, box, s) for s in ratings.TRAINABLE], ignore_index=True)
    folds = {s: rated for s, (rated, _) in ratings.all_folds().items()}
    inputs, result = list(core.CORE), {}
    for name, build in EXTRAS.items():
        added = build(slate, box)
        new = [c for c in added if c.startswith("d_")]
        if added[new].isna().any(axis=None):
            raise RuntimeError(f"{name}: blank input")
        folds = {s: rated.merge(added[["game_pk", *new]], on="game_pk", validate="one_to_one")
                 for s, rated in folds.items()}
        g, weights = score(folds, inputs, new)
        if inputs == core.CORE:  # nothing kept yet, so "old" must be step 4's model
            saved = pd.read_csv(HERE / "core_predictions.csv").set_index("game_pk")["p_v2"]
            if not np.allclose(g["p_old"], g["game_pk"].map(saved), atol=1e-6):
                raise RuntimeError("Does not reproduce core_predictions.csv")
        scored = added.set_index("game_pk").loc[g["game_pk"]]
        result[name] = {"added_to": list(inputs), "n_games": len(g), "weight_per_standard_deviation": weights,
                        "input": scored.describe().round(2).to_dict()} | verdict(g)
        if result[name]["kept"]:
            inputs += new
        print(name, json.dumps({k: v for k, v in result[name].items() if k != "input"}, indent=1), flush=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
