"""Step 5 inputs: every game, with team stats, pitcher stats and recent form
entering that day. Nothing from a game finished on or after the day is used.

Downloads are cached in data/raw/ (gitignored). No API key is needed.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd
import statsapi

from asof_stats import FIP_CONSTANT, RAW, _outs, _round, asof_stats, load_logs
from mlb_win_probability.config import MIN_PITCHER_IP
from mlb_win_probability.rolling_stats import HISTORICAL_NAME_TO_ABBR

FORM_WINDOW = 15  # same as rolling_stats.compute_rolling_stats
LINE_COLS = {"hits": "hits", "earnedRuns": "earned_runs", "baseOnBalls": "walks",
             "strikeOuts": "strikeouts", "homeRuns": "home_runs"}


def _get(endpoint: str, params: dict) -> dict:
    """statsapi.get with retries: the API returns occasional 503s."""
    for delay in (2, 4, 8):
        try:
            return statsapi.get(endpoint, params)
        except Exception as exc:
            print(f"  retrying {endpoint}: {str(exc)[:80]}")
            time.sleep(delay)
    return statsapi.get(endpoint, params)


def _cached(path, build, date_cols: list[str]) -> pd.DataFrame:
    if not path.exists():
        build().to_csv(path, index=False)
    df = pd.read_csv(path)
    for col in date_cols:
        df[col] = pd.to_datetime(df[col]).dt.date
    return df


# --- Games ---

def fetch_schedule(season: int) -> dict:
    return _get("schedule", {
        "sportId": 1, "gameType": "R", "hydrate": "probablePitcher",
        "startDate": f"{season}-03-01", "endDate": f"{season}-11-30",
    })


def finished_listings(schedule: dict) -> list[dict]:
    """One row per schedule listing of a finished game.

    A suspended game is listed twice, under its original date and its resumption
    date (v1's game files contain both). `official_date` is the original date.
    """
    rows = []
    for day in schedule.get("dates", []):
        for g in day["games"]:
            home, away = g["teams"]["home"], g["teams"]["away"]
            if g["gameType"] != "R":  # the API ignores the gameType parameter here
                continue
            if g["status"]["detailedState"].split(":")[0] not in ("Final", "Completed Early"):
                continue
            rows.append({
                "game_pk": g["gamePk"], "listed_on": day["date"], "official_date": g["officialDate"],
                "completed_on": g.get("resumeGameDate") or g["officialDate"],
                "doubleheader": g["doubleHeader"] != "N",
                "home_name": home["team"]["name"], "away_name": away["team"]["name"],
                "home_score": home["score"], "away_score": away["score"],
                "home_starter_id": home.get("probablePitcher", {}).get("id"),
                "away_starter_id": away.get("probablePitcher", {}).get("id"),
            })
    return rows


def download_games(season: int) -> pd.DataFrame:
    rows = finished_listings(fetch_schedule(season))
    if not rows:
        raise RuntimeError(f"MLB API returned no finished games for {season}")
    df = pd.DataFrame(rows)
    df["completed_on"] = df.groupby("game_pk")["completed_on"].transform("max")
    return df


def load_listings(season: int) -> pd.DataFrame:
    df = _cached(RAW / f"games_{season}.csv", lambda: download_games(season),
                 ["listed_on", "official_date", "completed_on"])
    for side in ("home", "away"):
        df[f"{side}_abbr"] = df[f"{side}_name"].map(HISTORICAL_NAME_TO_ABBR)
    if df[["home_abbr", "away_abbr"]].isna().any(axis=None):
        raise RuntimeError(f"{season}: unmapped team name")
    return df


def load_games(season: int) -> pd.DataFrame:
    """One row per game, dated by the day it was scheduled to start."""
    games = load_listings(season).drop_duplicates("game_pk").drop(columns="listed_on")
    games = games.rename(columns={"official_date": "game_date"}).reset_index(drop=True)
    games["home_win"] = (games["home_score"] > games["away_score"]).astype(int)
    games["season"] = season
    return games


# --- Pitchers ---

def _line(pitcher_id: int, stat: dict, day: date, sign: int = 1) -> dict:
    return {"pitcher_id": pitcher_id, "completed_on": day,
            "outs": sign * _outs(stat["inningsPitched"]),
            **{new: sign * stat[old] for old, new in LINE_COLS.items()}}


def download_pitcher_lines(season: int, games: pd.DataFrame) -> pd.DataFrame:
    """Each pitcher's counts per day, dated by when the game was finished.

    The API files a suspended game's lines under its original date, so those
    lines are subtracted there and added back on the day it finished.
    """
    def one_day(day: date) -> list[dict]:
        data = _get("stats", {
            "stats": "byDateRange", "group": "pitching", "season": season, "sportIds": 1,
            "gameType": "R", "playerPool": "ALL", "limit": 2000,
            "startDate": str(day), "endDate": str(day),
        })
        splits = data["stats"][0]["splits"]
        if not splits:
            raise RuntimeError(f"No pitching lines for {day}, which has finished games")
        return [_line(s["player"]["id"], s["stat"], day) for s in splits]

    with ThreadPoolExecutor(4) as pool:
        rows = [r for day in pool.map(one_day, sorted(games["official_date"].unique())) for r in day]

    moved = games[games["official_date"] != games["completed_on"]].drop_duplicates("game_pk")
    for g in moved.itertuples():
        teams = _get("game_boxscore", {"gamePk": g.game_pk})["teams"]
        for side in ("home", "away"):
            for pid in teams[side]["pitchers"]:
                stat = teams[side]["players"][f"ID{pid}"]["stats"]["pitching"]
                rows.append(_line(pid, stat, g.official_date, sign=-1))
                rows.append(_line(pid, stat, g.completed_on))
    return pd.DataFrame(rows)


def load_pitcher_lines(season: int) -> pd.DataFrame:
    return _cached(RAW / f"pitcher_lines_{season}.csv",
                   lambda: download_pitcher_lines(season, load_listings(season)), ["completed_on"])


def asof_pitchers(lines: pd.DataFrame, day: date) -> pd.DataFrame:
    """Pitcher stats entering `day`, with v1's definitions and 30-inning minimum."""
    t = lines[lines["completed_on"] < day].groupby("pitcher_id")[["outs", *LINE_COLS.values()]].sum()
    ip_v1 = t["outs"] // 3 + (t["outs"] % 3) / 10  # v1 reads "30.2" as the number 30.2
    t, ip_v1 = t[ip_v1 >= MIN_PITCHER_IP], ip_v1[ip_v1 >= MIN_PITCHER_IP]
    ip = t["outs"] / 3
    return pd.DataFrame({
        "era": _round(9 * t["earned_runs"] / ip, 2),
        "whip": _round((t["hits"] + t["walks"]) / ip, 2),
        "k_per_9": _round(9 * t["strikeouts"] / ip, 2),
        "bb_per_9": _round(9 * t["walks"] / ip, 2),
        "ip": ip_v1,
        "fip_computed": (13 * t["home_runs"] + 3 * t["walks"] - 2 * t["strikeouts"]) / ip_v1 + FIP_CONSTANT,
    }).reset_index()


# --- Recent form ---

def recent_form(games: pd.DataFrame, day: date) -> pd.DataFrame:
    """Each team's averages over its last 15 games finished before `day`."""
    past = games[games["completed_on"] < day]
    sides = [pd.DataFrame({
        "team_abbr": past[f"{us}_abbr"], "completed_on": past["completed_on"],
        "rolling_runs_scored": past[f"{us}_score"], "rolling_runs_allowed": past[f"{them}_score"],
    }) for us, them in (("home", "away"), ("away", "home"))]
    # sort_index first: doubleheader games keep schedule order.
    long = pd.concat(sides).sort_index(kind="stable").sort_values("completed_on", kind="stable")
    long = long.groupby("team_abbr").tail(FORM_WINDOW)
    long["rolling_win_pct"] = long["rolling_runs_scored"] > long["rolling_runs_allowed"]
    long["rolling_run_diff"] = long["rolling_runs_scored"] - long["rolling_runs_allowed"]
    cols = ["rolling_runs_scored", "rolling_runs_allowed", "rolling_win_pct", "rolling_run_diff"]
    return long.astype(dict.fromkeys(cols, float)).groupby("team_abbr")[cols].mean().reset_index()


# --- Joining ---

def attach(rows: pd.DataFrame, table: pd.DataFrame, key: str, row_key: str, prefix: str) -> pd.DataFrame:
    """Left-join `table` (one row per game_date and `key`) onto both sides of each game."""
    for side in ("home", "away"):
        renamed = table.rename(columns={key: row_key.format(side=side)} | {
            c: prefix.format(side=side) + c for c in table.columns if c not in (key, "game_date")})
        rows = rows.merge(renamed, on=["game_date", row_key.format(side=side)],
                          how="left", validate="many_to_one")
    return rows


def _daily(build, days) -> pd.DataFrame:
    frames = [build(day).assign(game_date=day) for day in days]
    return pd.concat([f for f in frames if len(f)], ignore_index=True)


def attach_team_stats(rows: pd.DataFrame, season: int) -> pd.DataFrame:
    logs = load_logs(season)
    table = _daily(lambda d: asof_stats(logs, d), rows["game_date"].unique())
    return attach(rows, table.drop(columns="games_played"), "team_abbr", "{side}_abbr", "{side}_")


def attach_pitchers(rows: pd.DataFrame, season: int) -> pd.DataFrame:
    """Needs home_starter_id and away_starter_id."""
    lines = load_pitcher_lines(season)
    table = _daily(lambda d: asof_pitchers(lines, d), rows["game_date"].unique())
    return attach(rows, table, "pitcher_id", "{side}_starter_id", "{side}_sp_")


def clean_rows(season: int) -> pd.DataFrame:
    """One row per game with every input as of that day. Scores all arms; trains arm C."""
    games = load_games(season)
    form = _daily(lambda d: recent_form(games, d), games["game_date"].unique())
    rows = attach(games, form, "team_abbr", "{side}_abbr", "{side}_")
    return attach_pitchers(attach_team_stats(rows, season), season)
