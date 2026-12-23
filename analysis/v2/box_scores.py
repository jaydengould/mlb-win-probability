"""PLAN_V2 step 2: one row per player per game, from MLB box scores.

Cached in data/raw/boxscores_{season}.csv (gitignored). 2014 and 2020 are only for
starting the next season's ratings. 2026 is not downloaded here.

Rows are keyed by game_pk, not date. Join load_games(season) for completed_on, the
date a game's stats become known.

Run from the repo root (downloads, then checks against the existing caches):
    python analysis/v2/box_scores.py
Output: analysis/v2/results_box_scores.json
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import game_inputs as gi  # noqa: E402
from asof_stats import HITTING, PITCHING, RAW, load_logs  # noqa: E402

HERE = Path(__file__).resolve().parent
SEASONS = [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
KEY = ["game_pk", "team_abbr"]

BATTING = {"plateAppearances": "pa", "atBats": "ab", "hits": "h", "doubles": "2b", "triples": "3b",
           "homeRuns": "hr", "baseOnBalls": "bb", "intentionalWalks": "ibb", "hitByPitch": "hbp",
           "strikeOuts": "so", "sacFlies": "sf", "sacBunts": "sh", "totalBases": "tb", "runs": "r"}
PITCH = {"outs": "outs", "battersFaced": "bf", "atBats": "ab", "hits": "h", "homeRuns": "hr",
         "baseOnBalls": "bb", "intentionalWalks": "ibb", "hitBatsmen": "hbp", "strikeOuts": "so",
         "sacFlies": "sf", "sacBunts": "sh", "runs": "r", "earnedRuns": "er", "numberOfPitches": "pitches"}


def parse_side(side: dict, game_pk: int, team_abbr: str, is_home: bool) -> list[dict]:
    """Everyone who batted, pitched or was in the starting lineup for one team."""
    pitch_order = {pid: i for i, pid in enumerate(side["pitchers"], start=1)}
    rows = []
    for player in side["players"].values():
        pid, stats = player["person"]["id"], player["stats"]
        bat, pit = stats.get("batting", {}), stats.get("pitching", {})
        order = player.get("battingOrder")
        if not (bat or pit or order):
            continue
        rows.append({
            "game_pk": game_pk, "team_abbr": team_abbr, "is_home": is_home, "player_id": pid,
            # "300" started in the 3 slot; "301" replaced them. side["battingOrder"] is no
            # use here: it lists whoever held each slot at the end of the game.
            "lineup_slot": int(order) // 100 if order else 0,
            "started_lineup": bool(order) and order.endswith("00"),
            "position": (player.get("allPositions") or [player["position"]])[0]["abbreviation"],
            "pitch_order": pitch_order.get(pid, 0),  # 1 is the starting pitcher
            **{f"b_{new}": bat.get(old, 0) for old, new in BATTING.items()},
            **{f"p_{new}": pit.get(old, 0) for old, new in PITCH.items()},
        })
    return rows


def download(season: int) -> pd.DataFrame:
    games = gi.load_games(season)

    def one_game(g) -> list[dict]:
        teams = gi._get("game_boxscore", {"gamePk": g.game_pk})["teams"]
        return (parse_side(teams["home"], g.game_pk, g.home_abbr, True)
                + parse_side(teams["away"], g.game_pk, g.away_abbr, False))

    with ThreadPoolExecutor(4) as pool:
        return pd.DataFrame([r for rows in pool.map(one_game, games.itertuples()) for r in rows])


def load_box_scores(season: int) -> pd.DataFrame:
    return gi._cached(RAW / f"boxscores_{season}.csv", lambda: download(season), [])


def check(season: int) -> dict:
    """Compare with the schedule, and with v2-independent caches where they exist."""
    box, games = load_box_scores(season), gi.load_games(season)
    sides = box.groupby(KEY)
    lineup = box[box["started_lineup"]].groupby(KEY)["lineup_slot"].agg(["size", "nunique"])
    scores = pd.concat([
        games[["game_pk", f"{s}_abbr", f"{s}_score", f"{s}_starter_id"]].set_axis(
            [*KEY, "score", "listed_starter"], axis=1) for s in ("home", "away")]).set_index(KEY)
    starter = box[box["pitch_order"] == 1].set_index(KEY)["player_id"]
    out = {
        "games": len(games),
        "games_missing": len(set(games["game_pk"]) - set(box["game_pk"])),
        "team_games_without_nine_starters":
            int(2 * len(games) - ((lineup["size"] == 9) & (lineup["nunique"] == 9)).sum()),
        "team_games_without_starting_pitcher": 2 * len(games) - int(starter.index.nunique()),
        "duplicate_player_rows": int(box.duplicated([*KEY, "player_id"]).sum()),
        "team_games_runs_differ_from_score": int(sides["b_r"].sum().ne(scores["score"]).sum()),
        "team_games_listed_starter_differs": int(starter.ne(scores["listed_starter"]).sum()),
    }
    if (RAW / f"gamelogs_{season}.csv").exists():
        logs = load_logs(season).set_index(KEY).sort_index()
        short = {"runs": "r", "hits": "h", "atBats": "ab", "baseOnBalls": "bb", "hitByPitch": "hbp",
                 "sacFlies": "sf", "totalBases": "tb", "earnedRuns": "er", "strikeOuts": "so", "homeRuns": "hr"}
        ours = pd.DataFrame(
            {new: sides[f"b_{short[old]}"].sum() for old, new in HITTING.items()}
            | {new: sides[f"p_{short[old]}"].sum() for old, new in PITCHING.items()}
            | {"p_outs": sides["p_outs"].sum()}).sort_index()
        both = ours.index.intersection(logs.index)
        out["team_games_only_in_one_source"] = len(ours.index.symmetric_difference(logs.index))
        out["team_game_stats_compared"] = int(ours.loc[both].size)
        out["team_game_stats_differ"] = int((ours.loc[both] != logs.loc[both, ours.columns]).sum().sum())
    if (RAW / f"pitcher_lines_{season}.csv").exists():
        cols = {"outs": "p_outs", "hits": "p_h", "earned_runs": "p_er", "walks": "p_bb",
                "strikeouts": "p_so", "home_runs": "p_hr"}
        lines = gi.load_pitcher_lines(season).groupby("pitcher_id")[list(cols)].sum()
        ours = box[box["pitch_order"] > 0].groupby("player_id")[list(cols.values())].sum()
        ours.columns = list(cols)
        a, b = lines.align(ours, fill_value=0)
        out["pitcher_seasons_compared"] = len(a)
        out["pitcher_seasons_differ"] = int((a != b).any(axis=1).sum())
    return out


def main() -> None:
    for season in SEASONS:
        print(season, len(load_box_scores(season)), "player rows", flush=True)
    result = {}
    for season in SEASONS:
        result[str(season)] = check(season)
        print(season, json.dumps(result[str(season)]), flush=True)
    (HERE / "results_box_scores.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
