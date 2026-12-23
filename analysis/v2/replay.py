"""PLAN_V2 step 8: does the morning script rebuild the ratings the model was tested with?

For past mornings, MLB's real schedule is put back to how it looked that day: later games
unplayed, suspended games unfinished. The live code then runs on it, with a clock set to
8:50 AM Eastern. Its ratings are compared with ones built the way the tests built them,
from a full season's files. No prediction is scored.

Limit: MLB's schedule now shows its latest listed starter, not always that morning's.

Run from the repo root:  python3 analysis/v2/replay.py
Output: analysis/v2/results_replay.json
"""
import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import core
import live
import ratings

MORNINGS = 30  # per season, evenly spread, plus every morning around a suspended game


def rewind(schedule: dict, today: str) -> dict:
    """The schedule as it stood on the morning of `today`."""
    s = copy.deepcopy(schedule)
    for day in s["dates"]:
        for g in day["games"]:
            done = g.get("resumeGameDate") or day["date"]
            if done < today or g["status"]["detailedState"] == "Postponed":
                continue
            if g["officialDate"] >= today:  # not started yet
                g["status"] |= {"abstractGameState": "Preview", "detailedState": "Scheduled"}
            else:
                g["status"] |= {"abstractGameState": "Live", "detailedState": "Suspended: Rain"}
                g.pop("resumeGameDate", None)
            for team in g["teams"].values():
                team.pop("score", None)
    return s


def replay_season(season: int) -> dict:
    model, schedule = live.load_model(), ratings.gi.fetch_schedule(season)
    games, box = ratings.load_history([s for s in [*ratings.HISTORY, 2025] if s <= season])
    raw = pd.concat([ratings.load_box_scores(s) for s in (season - 1, season)], ignore_index=True)
    by_game = {pk: d.to_dict("records") for pk, d in raw.groupby("game_pk")}
    tested_slate = ratings.slate_from_history(games, box, season)
    tested = ratings.rate(tested_slate, games, box, model["rating_constants"]).set_index("game_pk")

    days = sorted(tested_slate["game_date"].dt.strftime("%Y-%m-%d").unique())
    late = games[(games["season"] == season) & (games["completed_on"] > games["game_date"])]
    near = {str((d + timedelta(days=i)).date()) for d in [*late["game_date"], *late["completed_on"]] for i in (0, 1)}
    chosen = sorted(set(days[:3]) | {days[i] for i in np.linspace(0, len(days) - 1, MORNINGS).astype(int)} | (near & set(days)))

    before = games.loc[games["season"] < season, live.GAME_COLS]
    out = {"mornings": len(chosen), "games": 0, "missed": 0, "same_starters": 0, "largest_rating_difference": dict.fromkeys(core.CORE, 0.0),
           "largest_chance_difference": 0.0, "games_with_a_changed_starter": 0}
    have = raw[raw["game_pk"].isin(before["game_pk"])]
    for text in chosen:
        today = datetime.fromisoformat(text)
        now = today.replace(hour=8, minute=50, tzinfo=ZoneInfo("America/New_York"))
        seen = rewind(schedule, text)
        finished = live.finished_before(seen, season, today.date())
        fresh = live.new_box_scores(finished, set(have["game_pk"]), fetch=lambda g: by_game[g.game_pk])
        have = live.stack(have, fresh)  # only what earlier mornings saved
        slate = live.todays_games(seen, season, today.date(), now)
        rows = live.predict(model, slate, *live.join_history(live.stack(before, finished), have), now, "replay")
        if set(rows["game_pk"]) != set(tested_slate.loc[tested_slate["game_date"] == today, "game_pk"]):
            raise RuntimeError(f"{text}: not the games that were played")
        out["games"] += len(rows)
        out["missed"] += int((rows["status"] == "missed").sum())
        rows = rows[rows["status"] == "predicted"].set_index("game_pk")
        ref = tested.loc[rows.index]
        same = ((rows["home_starter_id"] == ref["home_starter_id"]) & (rows["away_starter_id"] == ref["away_starter_id"])).fillna(False).astype(bool)
        out["same_starters"] += int(same.sum())
        out["games_with_a_changed_starter"] += int((~same).sum())
        for c in core.CORE:
            use = slice(None) if c != "d_starter" else same
            gap = (rows.loc[use, c] - ref.loc[use, c]).abs().max()
            out["largest_rating_difference"][c] = max(out["largest_rating_difference"][c], round(float(np.nan_to_num(gap)), 6))
        gap = np.abs(rows["p_home"] - live.home_win_chance(model, ref))[same].max()
        out["largest_chance_difference"] = max(out["largest_chance_difference"], round(float(np.nan_to_num(gap)), 6))
    return out


def main() -> None:
    seasons = [2024, 2025]
    with ProcessPoolExecutor(2) as pool:
        result = dict(zip(map(str, seasons), pool.map(replay_season, seasons)))
    text = json.dumps(result, indent=1)
    print(text)
    (ratings.HERE / "results_replay.json").write_text(text + "\n")
    if any(v["largest_chance_difference"] > 0.001 for v in result.values()):
        sys.exit("The live code does not rebuild the tested predictions")


if __name__ == "__main__":
    main()
