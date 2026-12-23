"""PLAN_V2 step 8: v2.0 as it runs in 2027 (design: DESIGN_LIVE.md).

Each morning: save the box scores of games finished since the last run, rate today's
teams, and save one prediction per game that hasn't started. A second run the same day
only adds games that have no row yet. Saved rows are never changed.

Everything it reads and writes is in v2_live/, so a prediction can be rebuilt from the
repo alone. Nothing is written until every step has worked.

Run by .github/workflows/v2_daily.yml:  python analysis/v2/live.py
A rehearsal writes files too, so only run one in a copy that is thrown away:
    python analysis/v2/live.py --rehearse YYYY-MM-DD
Output: v2_live/predictions/YYYY-MM-DD.csv
        v2_live/history/games_{season}.csv and boxscores_{season}/YYYY-MM-DD.csv
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import ratings
from box_scores import parse_side
from ratings import gi

LIVE = ratings.HERE.parents[1] / "v2_live"
MODEL = LIVE / "model_v2.0.json"
HISTORY = LIVE / "history"
START_GAMES = HISTORY / "games_2014-2026.csv.gz"
START_BOX = HISTORY / "boxscores_2025-2026.csv.gz"
GAME_COLS = ["game_pk", "season", "game_date", "completed_on", "home_abbr", "away_abbr", "home_score", "away_score"]
SLATE_COLS = ["game_pk", "season", "game_date", "first_pitch_utc", "home_abbr", "away_abbr",
              "home_starter_id", "home_starter_name", "away_starter_id", "away_starter_name"]
RATING_COLS = [f"{x}_{r}" for r in ("starter", "bullpen", "lineup", "team") for x in ("home", "away", "d")]
MARGIN = timedelta(minutes=10)  # time to commit and push before first pitch


def load_model() -> dict:
    return json.loads(MODEL.read_text())


def home_win_chance(model: dict, rated: pd.DataFrame) -> np.ndarray:
    z = (rated[model["inputs"]].to_numpy(dtype=float) - model["mean"]) / model["spread"]
    return 1 / (1 + np.exp(-(z @ np.array(model["weights"]) + model["constant"])))


# --- History ---

def stack(*frames: pd.DataFrame) -> pd.DataFrame:
    """Rows of every table that has any. On Opening Day this season's are empty."""
    return pd.concat([f for f in frames if len(f)], ignore_index=True)


def join_history(games: pd.DataFrame, box: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(games, box), in the form ratings.rate expects."""
    games = games.assign(**{c: pd.to_datetime(games[c]) for c in ("game_date", "completed_on")})
    return games, box.merge(games[["game_pk", "season", "game_date", "completed_on", "home_abbr", "away_abbr"]],
                            on="game_pk", validate="many_to_one")


def saved_box_scores() -> pd.DataFrame:
    return stack(*(pd.read_csv(f) for f in [START_BOX, *sorted(HISTORY.glob("boxscores_*/*.csv"))]))


def saved_games(before: int = 9999) -> pd.DataFrame:
    """Final scores in the repo, for seasons before `before`."""
    df = stack(*(pd.read_csv(f) for f in [START_GAMES, *sorted(HISTORY.glob("games_????.csv"))]))
    return df[df["season"] < before]


def load_history() -> tuple[pd.DataFrame, pd.DataFrame]:
    """What the repo holds, without asking MLB for anything."""
    return join_history(saved_games(), saved_box_scores())


# --- Reading MLB's schedule ---

def _abbr(name: str) -> str:
    return gi.HISTORICAL_NAME_TO_ABBR[name]  # an unknown team name is an error


def finished_before(schedule: dict, season: int, today: date) -> pd.DataFrame:
    """Every game completed before today, one row each. Dates are text."""
    rows = [{"game_pk": r["game_pk"], "season": season, "game_date": r["official_date"], "completed_on": r["completed_on"],
             "home_abbr": _abbr(r["home_name"]), "away_abbr": _abbr(r["away_name"]),
             "home_score": r["home_score"], "away_score": r["away_score"]} for r in gi.finished_listings(schedule)]
    df = pd.DataFrame(rows, columns=GAME_COLS)
    df["completed_on"] = df.groupby("game_pk")["completed_on"].transform("max")  # suspended games are listed twice
    df = df.drop_duplicates("game_pk")
    return df[df["completed_on"] < str(today)].sort_values(["completed_on", "game_pk"], ignore_index=True)


def todays_games(schedule: dict, season: int, today: date, now: datetime) -> pd.DataFrame:
    """Today's regular season games, with `open`: is there still time to predict it?

    Left out: postponed and cancelled games, and the rest of a game suspended earlier.
    """
    rows = []
    for g in (g for day in schedule["dates"] if day["date"] == str(today) for g in day["games"]):
        if g["gameType"] != "R" or g["officialDate"] != str(today):
            continue
        if g["status"]["detailedState"].split(":")[0] in ("Postponed", "Cancelled"):
            continue
        tbd = g["status"].get("startTimeTBD", False)  # gameDate is then a placeholder
        start = datetime.fromisoformat(g["gameDate"].replace("Z", "+00:00"))
        row = {"game_pk": g["gamePk"], "season": season, "game_date": str(today),
               "first_pitch_utc": None if tbd else g["gameDate"],
               "open": g["status"]["abstractGameState"] == "Preview" and (tbd or start > now + MARGIN)}
        for side in ("home", "away"):
            team = g["teams"][side]
            pitcher = team.get("probablePitcher", {})
            row |= {f"{side}_abbr": _abbr(team["team"]["name"]), f"{side}_starter_id": pitcher.get("id"),
                    f"{side}_starter_name": pitcher.get("fullName")}
        rows.append(row)
    df = pd.DataFrame(rows, columns=[*SLATE_COLS, "open"])
    return df.astype({"home_starter_id": "Int64", "away_starter_id": "Int64"})


# --- Box scores ---

def fetch_box(g) -> list[dict]:
    teams = gi._get("game_boxscore", {"gamePk": g.game_pk})["teams"]
    return parse_side(teams["home"], g.game_pk, g.home_abbr, True) + parse_side(teams["away"], g.game_pk, g.away_abbr, False)


def new_box_scores(finished: pd.DataFrame, have: set[int], fetch=fetch_box) -> pd.DataFrame:
    """Box scores for finished games not saved yet. Raises if one is incomplete."""
    todo = [g for g in finished.itertuples() if g.game_pk not in have]
    if not todo:
        return pd.DataFrame()
    with ThreadPoolExecutor(4) as pool:
        box = pd.DataFrame([r for rows in pool.map(fetch, todo) for r in rows])
    for g in todo:
        for team, runs in ((g.home_abbr, g.home_score), (g.away_abbr, g.away_score)):
            b = box[(box["game_pk"] == g.game_pk) & (box["team_abbr"] == team)]
            if b["started_lineup"].sum() != 9 or (b["pitch_order"] == 1).sum() != 1 or b["b_r"].sum() != runs:
                raise RuntimeError(f"Incomplete box score: game {g.game_pk}, {team}")
    return box


# --- Predictions ---

def predict(model: dict, slate: pd.DataFrame, games: pd.DataFrame, box: pd.DataFrame, now: datetime, commit: str) -> pd.DataFrame:
    """One row per game. A game that has already started is marked missed, with no prediction."""
    out = slate[SLATE_COLS].assign(version=model["version"], status=np.where(slate["open"], "predicted", "missed"),
                                   made_at_utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"), code_commit=commit)
    still_open = slate.loc[slate["open"], SLATE_COLS]
    if len(still_open):
        rated = ratings.rate(still_open.assign(game_date=pd.to_datetime(still_open["game_date"])),
                             games, box, model["rating_constants"])
        rated["p_home"] = home_win_chance(model, rated)
        out = out.merge(rated[["game_pk", *RATING_COLS, "p_home"]].round(6), on="game_pk", how="left", validate="one_to_one")
    return out.reindex(columns=[*SLATE_COLS, *RATING_COLS, "p_home", "version", "status", "made_at_utc", "code_commit"])


def main(clock=lambda: datetime.now(timezone.utc), version: str | None = None) -> None:
    now = clock()
    today = now.astimezone(ZoneInfo("America/New_York")).date()
    season = today.year
    schedule = gi.fetch_schedule(season)
    if todays_games(schedule, season, today, now).empty:
        print(f"No regular season games on {today}. Nothing to do.")
        return

    finished, saved = finished_before(schedule, season, today), saved_box_scores()
    fresh = new_box_scores(finished, set(saved["game_pk"]), fetch_box)
    games = stack(saved_games(before=season), finished)
    games, box = join_history(games, stack(saved, fresh))

    path = LIVE / "predictions" / f"{today}.csv"
    done = set(pd.read_csv(path)["game_pk"]) if path.exists() else set()
    now = clock()  # the downloads took time
    slate = todays_games(schedule, season, today, now)
    slate = slate[~slate["game_pk"].isin(done)]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=LIVE, check=True, capture_output=True, text=True).stdout.strip()
    model = load_model()
    rows = predict(model | {"version": version or model["version"]}, slate, games, box, now, commit)

    if len(fresh):
        day_file = HISTORY / f"boxscores_{season}" / f"{today}.csv"
        day_file.parent.mkdir(parents=True, exist_ok=True)
        # Appending: the backup run may find a game MLB had not marked final at the first run.
        fresh.to_csv(day_file, mode="a", header=not day_file.exists(), index=False)
    finished.to_csv(HISTORY / f"games_{season}.csv", index=False)
    if len(rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        rows.to_csv(path, mode="a", header=not path.exists(), index=False)  # appending can't change a saved row
    print(f"{today}: {len(fresh['game_pk'].unique()) if len(fresh) else 0} new box scores, "
          f"{(rows['status'] == 'predicted').sum()} predicted, {(rows['status'] == 'missed').sum()} missed, "
          f"{len(done)} already saved")


def rehearse(day: str) -> None:
    """Run as if it were 8:50 AM Eastern on `day`. The rows say "rehearsal", not "v2.0"."""
    morning = datetime.fromisoformat(day).replace(hour=8, minute=50, tzinfo=ZoneInfo("America/New_York"))
    main(lambda: morning.astimezone(timezone.utc), version="rehearsal")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--rehearse"]:
        rehearse(sys.argv[2])
    else:
        main()
