"""PLAN_V2 step 3: starter, bullpen, lineup and team strength ratings.

Every rating is relative to league average (0) and higher is better:

    starter, bullpen   runs per 9 innings saved, from strikeouts, walks and home runs
    lineup             points of hitting value (wOBA x 1000), averaged over the hitters
    team               runs per game better than an average team, adjusted for opponents

A game on day D uses only games completed before D. The first three share one formula:

    rating = (this season + w * last season) / (chances this season + w * last season's + k)

where each season's total is measured against that season's league average. `k` is how
many average chances are mixed in, so little-used players stay near 0. `w` is how much
last season counts. Both are chosen by how well the rating predicts the player's own next
game, on training seasons only. Who won plays no part in it. The team rating's two
constants are chosen by how well it predicts run margins, also on training seasons only.

`rate` takes the games to be played and the history separately, so past seasons and a
live morning go through the same code.

Run from the repo root:  python analysis/v2/ratings.py
Output: analysis/v2/results_ratings.json (constants and coverage, no accuracy)
"""
import hashlib
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import game_inputs as gi  # noqa: E402
from box_scores import load_box_scores  # noqa: E402

HERE = Path(__file__).resolve().parent
HISTORY = [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024]
TRAINABLE = [2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024]  # 2014 and 2020 are history only
SCORED = [2017, 2018, 2019, 2021, 2022, 2023, 2024]  # 2025 waits for step 7
K_GRID = [25, 50, 100, 200, 400, 800, 1600, 3200, 6400]
W_GRID = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
STEP_GRID = [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06]
CARRY_GRID = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
LINEUP_GAMES = 10
BATTERS_PER_INNING = 4.3  # turns a per-batter rate into the usual per-9-innings FIP scale
# Standard approximate run values of each way to reach base.
WOBA = {"walk": 0.69, "b_hbp": 0.72, "single": 0.89, "b_2b": 1.27, "b_3b": 1.62, "b_hr": 2.10}
PARTS = ["num", "n", "num_prev", "n_prev"]
PARK_SEASONS = 3  # a season's park effects come from the three before it
PARK_K = 6000  # average plate appearances mixed in, about one season at a park
NEW_PARK = {"ATL": [2017], "TEX": [2020], "ATH": [2025], "TB": [2025]}  # older seasons say nothing about it
AWAY_FROM_HOME = {("TOR", 2020), ("TOR", 2021)}  # played many home games elsewhere


# --- History: one row per player per game, dated by when the game was finished ---

def load_history(seasons: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(games, box). Dates are timestamps."""
    games = pd.concat([gi.load_games(s) for s in seasons], ignore_index=True)
    for col in ("game_date", "completed_on"):
        games[col] = pd.to_datetime(games[col])
    box = pd.concat([load_box_scores(s) for s in seasons], ignore_index=True)
    box = box.merge(games[["game_pk", "season", "game_date", "completed_on", "home_abbr", "away_abbr"]], on="game_pk", validate="many_to_one")
    return games, box


def pitching_lines(box: pd.DataFrame) -> pd.DataFrame:
    """`num` is FIP's numerator, so lower is better. `n` is batters faced."""
    p = box[box["pitch_order"] > 0]
    return p[["player_id", "team_abbr", "game_pk", "season", "game_date", "completed_on"]].assign(
        started=p["pitch_order"] == 1, n=p["p_bf"].astype(float),
        num=(13 * p["p_hr"] + 3 * (p["p_bb"] + p["p_hbp"]) - 2 * p["p_so"]).astype(float))


def batting_lines(box: pd.DataFrame) -> pd.DataFrame:
    """`num` is run value (wOBA's numerator). Pitchers batting before the 2022 DH rule are left out."""
    b = box[(box["b_pa"] > 0) & ~_pitcher_batting(box)]
    parts = b.assign(walk=b["b_bb"] - b["b_ibb"], single=b["b_h"] - b["b_2b"] - b["b_3b"] - b["b_hr"])
    return b[["player_id", "season", "game_date", "completed_on"]].assign(
        num=sum(parts[c] * v for c, v in WOBA.items()),
        n=(b["b_pa"] - b["b_ibb"] - b["b_sh"]).astype(float)).query("n > 0")


def _pitcher_batting(box: pd.DataFrame) -> pd.Series:
    """Pitchers taking a turn at bat. Someone who has already started as a hitter (Ohtani) is a hitter."""
    hit = box.loc[box["started_lineup"] & (box["pitch_order"] != 1)]
    first = hit.groupby("player_id")["completed_on"].min()
    return (box["pitch_order"] > 0) & ~(box["player_id"].map(first) < box["game_date"])


# --- Ballparks (step 5's fourth extra) ---

def park_effects(lines: pd.DataFrame, box: pd.DataFrame) -> pd.Series:
    """By (season, home team): how much its park raises `num` per chance, from earlier seasons only.

    Both teams' rate in its home games minus both teams' rate in its road games.
    """
    where = box.loc[lines.index, ["home_abbr", "away_abbr"]]
    d = lines[["season", "num", "n"]].join(where)
    home = d.groupby(["season", "home_abbr"])[["num", "n"]].sum()
    road = d.groupby(["season", "away_abbr"])[["num", "n"]].sum()
    out = {}
    for season, team in home.index:
        opened = max([y for y in NEW_PARK.get(team, []) if y <= season], default=0)
        use = [(y, team) for y in range(max(season - PARK_SEASONS, opened), season)
               if (y, team) in home.index and (y, team) in road.index and (team, y) not in AWAY_FROM_HOME]
        if not use or (team, season) in AWAY_FROM_HOME:
            out[season, team] = 0.0
            continue
        h, r = home.loc[use].sum(), road.loc[use].sum()
        out[season, team] = (h["num"] / h["n"] - r["num"] / r["n"]) * h["n"] / (h["n"] + PARK_K)
    return pd.Series(out, dtype=float)


def player_lines(box: pd.DataFrame, park: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(pitching, batting), with each park's effect taken out if `park`."""
    both = pitching_lines(box), batting_lines(box)
    if not park:
        return both
    out = []
    for lines in both:
        at = pd.MultiIndex.from_arrays([lines["season"], box.loc[lines.index, "home_abbr"]])
        effect = park_effects(lines, box).reindex(at).to_numpy()
        out.append(lines.assign(num=lines["num"] - lines["n"] * effect))
    return tuple(out)


# --- Ratings from counts ---

def _entering(rows: pd.DataFrame, lines: pd.DataFrame, key: str) -> pd.DataFrame:
    """Totals of `lines` for each row's `key`, this season before game_date and all of last season."""
    by_day = lines.groupby([key, "season", "completed_on"], as_index=False)[["num", "n"]].sum()
    by_day = by_day.sort_values("completed_on")
    by_day[["num", "n"]] = by_day.groupby([key, "season"])[["num", "n"]].cumsum()
    left = rows[[key, "season", "game_date"]].reset_index(drop=True)
    left["game_date"] = left["game_date"].astype(by_day["completed_on"].dtype)  # same date precision
    left["row"] = left.index
    now = pd.merge_asof(left.sort_values("game_date"), by_day, left_on="game_date", right_on="completed_on",
                        by=[key, "season"], allow_exact_matches=False).set_index("row").sort_index()
    last = lines.groupby([key, "season"], as_index=False)[["num", "n"]].sum()
    last["season"] += 1
    prev = left.merge(last, on=[key, "season"], how="left", validate="many_to_one")
    return pd.DataFrame({"num": now["num"], "n": now["n"], "num_prev": prev["num"], "n_prev": prev["n"]}).fillna(0.0)


def above_average(rows: pd.DataFrame, lines: pd.DataFrame, key: str) -> pd.DataFrame:
    """_entering, with the league's rate at that moment taken out of each season."""
    own = _entering(rows, lines, key)
    league = _entering(rows.assign(league=0), lines.assign(league=0), "league")
    for num, n in (("num", "n"), ("num_prev", "n_prev")):
        rate = (league[num] / league[n].where(league[n] > 0)).fillna(0.0)
        own[num] -= own[n] * rate
    return own


def shrink(t: pd.DataFrame, k: float, w: float) -> np.ndarray:
    return ((t["num"] + w * t["num_prev"]) / (t["n"] + w * t["n_prev"] + k)).to_numpy()


def starter_totals(rows: pd.DataFrame, pitching: pd.DataFrame) -> pd.DataFrame:
    """Starts are compared with other starts, relief outings with other relief outings.

    An unannounced starter (blank id) has no history, so they rate as average.
    """
    rows = rows.assign(player_id=rows["player_id"].fillna(0).astype(int))
    return sum(above_average(rows, pitching[pitching["started"] == s], "player_id") for s in (True, False))


# --- Constants, from training seasons only ---

def _best_k_w(totals: pd.DataFrame, target: pd.DataFrame) -> dict:
    """The k and w whose ratings best predict what each player or team did in that game."""
    league = target.groupby("season")["num"].sum() / target.groupby("season")["n"].sum()
    n = target["n"].to_numpy()
    actual = (target["num"] / target["n"] - target["season"].map(league)).to_numpy()
    loss = {(k, w): np.average((actual - shrink(totals, k, w)) ** 2, weights=n) for k, w in product(K_GRID, W_GRID)}
    k, w = min(loss, key=loss.get)
    return {"k": k, "w": w}


def fit_constants(games: pd.DataFrame, box: pd.DataFrame, seasons: list[int], park: bool = False) -> dict:
    last = max(seasons)
    games, box = games[games["season"] <= last], box[box["season"] <= last]
    pitching, batting = player_lines(box, park)
    relief = pitching[~pitching["started"]]

    starts = pitching[pitching["started"] & pitching["season"].isin(seasons) & (pitching["n"] > 0)]
    pens = relief[relief["season"].isin(seasons)].groupby(
        ["team_abbr", "game_pk", "season", "game_date"], as_index=False)[["num", "n"]].sum().query("n > 0")
    bats = batting[batting["season"].isin(seasons)]
    return {"starter": _best_k_w(starter_totals(starts, pitching), starts.reset_index(drop=True)),
            "bullpen": _best_k_w(above_average(pens, relief, "team_abbr"), pens.reset_index(drop=True)),
            "hitter": _best_k_w(above_average(bats, batting, "player_id"), bats.reset_index(drop=True)),
            "team": _best_team(games, seasons)}


# --- Team strength ---

def team_strength(games: pd.DataFrame, step: float, carry: float, home: float) -> tuple[pd.DataFrame, np.ndarray]:
    """Ratings after each day, and each game's predicted home margin (in `games` order).

    After a game, both teams move by `step` times how far the margin was from the
    prediction. At a new season every rating is multiplied by `carry`.
    """
    teams = sorted({*games["home_abbr"], *games["away_abbr"]})
    index = {t: i for i, t in enumerate(teams)}
    g = pd.DataFrame({"h": games["home_abbr"].map(index), "a": games["away_abbr"].map(index),
                      "m": games["home_score"] - games["away_score"], "season": games["season"],
                      "day": games["completed_on"]}).reset_index(drop=True)
    rating, season, after = np.zeros(len(teams)), None, []
    predicted = np.empty(len(g))
    for (now, day), rows in g.groupby(["season", "day"]).indices.items():
        if season is not None and now != season:
            rating = rating * carry ** (now - season)
        season = now
        h, a = g["h"].to_numpy()[rows], g["a"].to_numpy()[rows]
        predicted[rows] = rating[h] - rating[a] + home
        move = step * (g["m"].to_numpy()[rows] - predicted[rows])
        rating = rating.copy()
        np.add.at(rating, h, move)
        np.add.at(rating, a, -move)
        after.append((day, now, rating))
    days, seasons, values = zip(*after)
    return pd.DataFrame({"team_abbr": np.tile(teams, len(days)), "completed_on": np.repeat(days, len(teams)),
                         "rated_season": np.repeat(seasons, len(teams)), "team": np.concatenate(values)}), predicted


def _best_team(games: pd.DataFrame, seasons: list[int]) -> dict:
    use = games["season"].isin(seasons).to_numpy()
    margin = (games["home_score"] - games["away_score"]).to_numpy()
    home = float(margin[use].mean())
    loss = {}
    for step, carry in product(STEP_GRID, CARRY_GRID):
        _, predicted = team_strength(games, step, carry, home)
        loss[step, carry] = np.mean((margin - predicted)[use] ** 2)
    step, carry = min(loss, key=loss.get)
    return {"step": step, "carry": carry, "home": round(home, 4)}


# --- Lineups ---

def expected_lineups(rows: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """The nine hitters with the most starts in the team's last 10 finished games.

    Ties go to whoever started most recently. Early in a season the last 10 games
    reach back into the previous one. Returns one row per game side and hitter.
    """
    hit = box[box["started_lineup"] & ~_pitcher_batting(box)].sort_values(["completed_on", "game_pk"])
    by_team = {t: d for t, d in hit.groupby("team_abbr")}
    picked: dict[tuple, np.ndarray] = {}
    for team, day in set(zip(rows["team_abbr"], rows["game_date"])):
        d = by_team[team]
        d = d.iloc[:np.searchsorted(d["completed_on"].to_numpy(), np.datetime64(day), side="left")].tail(150)
        order = {pk: i for i, pk in enumerate(dict.fromkeys(d["game_pk"].to_numpy()[::-1]))}
        ago = d["game_pk"].map(order)
        d = pd.DataFrame({"player_id": d["player_id"], "ago": ago})[ago < LINEUP_GAMES]
        s = d.groupby("player_id")["ago"].agg(["size", "min"]).reset_index()
        picked[team, day] = s.sort_values(["size", "min", "player_id"], ascending=[False, True, True])[
            "player_id"].to_numpy()[:9]
    out = rows.assign(player_id=[picked[k] for k in zip(rows["team_abbr"], rows["game_date"])])
    return out.explode("player_id").dropna(subset="player_id").astype({"player_id": int})


def real_lineups(rows: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """Who actually started. For past games only (the lineup test, step 6)."""
    hit = box.loc[box["started_lineup"] & ~_pitcher_batting(box), ["game_pk", "team_abbr", "player_id"]]
    return rows.merge(hit, on=["game_pk", "team_abbr"])


# --- Putting it together ---

def slate_from_history(games: pd.DataFrame, box: pd.DataFrame, season: int) -> pd.DataFrame:
    """Past games as they would have been listed: teams, date and the pitcher who started."""
    starter = box[box["pitch_order"] == 1].set_index(["game_pk", "is_home"])["player_id"].unstack()
    slate = games.loc[games["season"] == season, ["game_pk", "season", "game_date", "home_abbr", "away_abbr"]]
    return slate.assign(home_starter_id=slate["game_pk"].map(starter[True]),
                        away_starter_id=slate["game_pk"].map(starter[False])).reset_index(drop=True)


def rate(slate: pd.DataFrame, games: pd.DataFrame, box: pd.DataFrame, constants: dict,
         real_lineup: bool = False, park: bool = False) -> pd.DataFrame:
    """Each game's ratings for both sides, from history completed before its date.

    `slate` needs game_pk, season, game_date, home_abbr, away_abbr and both starter ids.
    """
    slate = slate.assign(game_date=slate["game_date"].astype(games["completed_on"].dtype))
    pitching, batting = player_lines(box, park)
    sides = pd.concat([slate[["game_pk", "season", "game_date"]].assign(
        side=s, team_abbr=slate[f"{s}_abbr"], player_id=slate[f"{s}_starter_id"]) for s in ("home", "away")],
        ignore_index=True)

    c = constants["starter"]
    # Minus: fewer runs allowed is better.
    sides["starter"] = -BATTERS_PER_INNING * shrink(starter_totals(sides, pitching), c["k"], c["w"])
    c = constants["bullpen"]
    sides["bullpen"] = -BATTERS_PER_INNING * shrink(
        above_average(sides, pitching[~pitching["started"]], "team_abbr"), c["k"], c["w"])

    c, rows = constants["hitter"], sides[["game_pk", "season", "game_date", "side", "team_abbr"]]
    lineups = {"lineup": expected_lineups(rows, box)}
    if real_lineup:
        lineups["lineup_real"] = real_lineups(rows, box)
    for name, lineup in lineups.items():
        value = 1000 * shrink(above_average(lineup, batting, "player_id"), c["k"], c["w"])
        mean = lineup.assign(value=value).groupby(["game_pk", "side"])["value"].mean().rename(name)
        sides = sides.join(mean, on=["game_pk", "side"])

    c = constants["team"]
    strength, _ = team_strength(games, c["step"], c["carry"], c["home"])
    sides["row"] = sides.index
    sides = pd.merge_asof(sides.sort_values("game_date"), strength.sort_values("completed_on"),
                          left_on="game_date", right_on="completed_on", by="team_abbr",
                          allow_exact_matches=False).sort_values("row")
    sides["team"] *= c["carry"] ** (sides["season"] - sides["rated_season"])

    names = ["starter", "bullpen", *lineups, "team"]
    if sides[names].isna().any(axis=None):
        raise RuntimeError("Blank rating")
    wide = sides.pivot(index="game_pk", columns="side", values=names)
    wide.columns = [f"{side}_{name}" for name, side in wide.columns]
    out = slate.join(wide, on="game_pk")
    for name in names:
        out[f"d_{name}"] = out[f"home_{name}"] - out[f"away_{name}"]
    return out


def fold(games: pd.DataFrame, box: pd.DataFrame, season: int, park: bool = False) -> tuple[pd.DataFrame, dict]:
    """Ratings for `season` and the seasons that train it, with constants from the training seasons."""
    train = [s for s in TRAINABLE if s < season]
    constants = fit_constants(games, box, train, park)
    slate = pd.concat([slate_from_history(games, box, s) for s in [*train, season]], ignore_index=True)
    rated = rate(slate, games, box, constants, real_lineup=True, park=park)
    return rated.merge(games[["game_pk", "home_win"]], on="game_pk", validate="one_to_one"), constants


def scored_fold(season: int, park: bool = False) -> tuple[pd.DataFrame, dict]:
    """`fold` from the caches, loading nothing after `season`."""
    return fold(*load_history([s for s in HISTORY if s <= season]), season, park)


def all_folds(park: bool = False) -> dict[int, tuple[pd.DataFrame, dict]]:
    """Every season's fold, from data/raw/ if neither the code nor the data has changed since."""
    key = hashlib.sha256(repr((park, pd.__version__)).encode())
    for f in (HERE / "ratings.py", HERE / "box_scores.py", HERE.parent / "game_inputs.py"):
        key.update(f.read_bytes())
    for f in sorted(p for s in HISTORY for p in gi.RAW.glob(f"*_{s}.csv")):
        key.update(repr((f.name, f.stat().st_size, f.stat().st_mtime_ns)).encode())
    path = gi.RAW / f"v2_folds_{'park' if park else 'plain'}.pkl"
    if path.exists():
        saved_key, saved = pickle.loads(path.read_bytes())
        if saved_key == key.hexdigest():
            return saved
    longest_first = SCORED[::-1]
    with ProcessPoolExecutor(4) as pool:
        done = dict(zip(longest_first, pool.map(scored_fold, longest_first, [park] * len(SCORED))))
    done = {s: done[s] for s in SCORED}
    path.write_bytes(pickle.dumps((key.hexdigest(), done)))
    return done


def main() -> None:
    result = {}
    for season, (rated, constants) in all_folds().items():
        now = rated[rated["season"] == season]
        names = [c for c in rated if c.startswith("d_")]
        result[str(season)] = {"constants": constants, "n_train": int((rated["season"] < season).sum()),
                               "n_scored": len(now), "blank": int(rated[names].isna().sum().sum()),
                               "sd_of_home_minus_away": now[names].std().round(3).to_dict(),
                               "correlations": now[names].corr().round(2).to_dict()}
        print(season, json.dumps(constants), flush=True)
    (HERE / "results_ratings.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
