"""Step 4: team stats as of each game date, built only from games finished before it.

For a game on day D, a team's stats are the sum of its game logs with
completed_on < D. Two cases need care:

- Suspended games. The MLB API files the whole game under its original date, so
  TOR@BOS of 2024-06-26, finished 2024-08-26, would leak two months of future
  into late June. completed_on is the day the game was finished.
- Doubleheaders. Game 1 does not feed Game 2, because both are on day D.

Stat definitions, rounding and the FIP innings quirk match v1
(`stats_ingestion._build_mlb_api`). Teams with no completed game get no row.
Arizona is "ARI" here, as in HISTORICAL_NAME_TO_ABBR; v1 stats files say "AZ".

Run from the repo root (downloads logs, checks them against v1, writes the table):
    python analysis/asof_stats.py
Output: data/processed/asof_team_stats.csv (gitignored), one row per date and team.
"""
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import statsapi

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "asof_team_stats.csv"
SEASONS = [2019, 2021, 2022, 2023, 2024, 2025, 2026]
FIP_CONSTANT = 3.15  # same as stats_ingestion._FIP_CONSTANT
V1_SNAPSHOT = {2026: date(2026, 5, 26)}
CURRENT_ABBR = {"OAK": "ATH", "AZ": "ARI"}

HITTING = {"runs": "runs", "hits": "hits", "atBats": "at_bats", "baseOnBalls": "walks",
           "hitByPitch": "hit_by_pitch", "sacFlies": "sac_flies", "totalBases": "total_bases"}
PITCHING = {"hits": "p_hits", "earnedRuns": "p_earned_runs", "baseOnBalls": "p_walks",
            "strikeOuts": "p_strikeouts", "homeRuns": "p_home_runs"}
COUNTS = [*HITTING.values(), *PITCHING.values(), "p_outs"]


def _outs(innings: str) -> int:
    """'8.2' means 8 innings and 2 outs."""
    whole, _, part = innings.partition(".")
    return int(whole) * 3 + int(part or 0)


def _completion_dates(season: int) -> dict[int, str]:
    """gamePk -> local date the game was finished."""
    schedule = statsapi.get("schedule", {
        "sportId": 1, "gameType": "R",
        "startDate": f"{season}-03-01", "endDate": f"{season}-11-30",
    })
    done: dict[int, str] = {}
    for day in schedule.get("dates", []):
        for g in day["games"]:
            # A suspended game is listed twice; keep the later date. resumeGameDate
            # is local, resumeDate is UTC and can be a day late.
            finished = g.get("resumeGameDate") or g["officialDate"]
            done[g["gamePk"]] = max(done.get(g["gamePk"], ""), finished)
    return done


def _game_log(team_id: int, group: str, season: int) -> list[dict]:
    data = statsapi.get("team_stats", {
        "teamId": team_id, "stats": "gameLog", "group": group,
        "season": season, "gameType": "R",
    })
    stats = data.get("stats") or [{}]
    splits = stats[0].get("splits", [])
    if not splits:
        raise RuntimeError(f"No {group} game log for team {team_id}, {season}")
    return splits


def download_logs(season: int) -> pd.DataFrame:
    """One row per team per regular-season game, with raw counts and completed_on."""
    teams = statsapi.get("teams", {"sportId": 1, "season": season}).get("teams", [])
    completed = _completion_dates(season) if teams else {}
    if not teams or not completed:
        raise RuntimeError(f"MLB API returned no teams or schedule for {season}")

    rows = []
    for team in teams:
        hitting = {s["game"]["gamePk"]: s["stat"] for s in _game_log(team["id"], "hitting", season)}
        pitching = {s["game"]["gamePk"]: s["stat"] for s in _game_log(team["id"], "pitching", season)}
        if hitting.keys() != pitching.keys():
            raise RuntimeError(f"{team['abbreviation']} {season}: hitting and pitching logs differ")
        for pk, hit in hitting.items():
            pit = pitching[pk]
            rows.append({
                "game_pk": pk,
                "team_abbr": CURRENT_ABBR.get(team["abbreviation"], team["abbreviation"]),
                "completed_on": date.fromisoformat(completed[pk]),  # KeyError if unknown: no guessing
                **{new: hit[old] for old, new in HITTING.items()},
                **{new: pit[old] for old, new in PITCHING.items()},
                "p_outs": _outs(pit["inningsPitched"]),
            })
    return pd.DataFrame(rows)


def load_logs(season: int, force: bool = False) -> pd.DataFrame:
    """download_logs, cached in data/raw/ (gitignored)."""
    path = RAW / f"gamelogs_{season}.csv"
    if force or not path.exists():
        download_logs(season).to_csv(path, index=False)
    logs = pd.read_csv(path)
    logs["completed_on"] = pd.to_datetime(logs["completed_on"]).dt.date
    return logs


def _round(x: pd.Series, places: int) -> pd.Series:
    """Round ties up like the MLB API (0.3085 -> 0.309); pandas rounds them to even."""
    return (x + 1e-9).round(places)


def asof_stats(logs: pd.DataFrame, day: date) -> pd.DataFrame:
    """Team stats entering `day`, from games completed strictly before it."""
    past = logs[logs["completed_on"] < day].groupby("team_abbr")
    t = past[COUNTS].sum()
    games = past.size()

    ip = t["p_outs"] / 3
    ip_v1 = t["p_outs"] // 3 + (t["p_outs"] % 3) / 10  # v1 reads "149.2" as 149.2
    on_base = t["hits"] + t["walks"] + t["hit_by_pitch"]
    obp = _round(on_base / (t["at_bats"] + t["walks"] + t["hit_by_pitch"] + t["sac_flies"]), 3)
    slg = _round(t["total_bases"] / t["at_bats"], 3)

    return pd.DataFrame({
        "bat_avg": _round(t["hits"] / t["at_bats"], 3),
        "obp": obp,
        "slg": slg,
        "ops": _round(obp + slg, 3),
        "runs_per_game": t["runs"] / games,
        "era": _round(9 * t["p_earned_runs"] / ip, 2),
        "whip": _round((t["p_hits"] + t["p_walks"]) / ip, 2),
        "k_per_9": _round(9 * t["p_strikeouts"] / ip, 2),
        "bb_per_9": _round(9 * t["p_walks"] / ip, 2),
        "fip_computed": (13 * t["p_home_runs"] + 3 * t["p_walks"] - 2 * t["p_strikeouts"]) / ip_v1
        + FIP_CONSTANT,
        "games_played": games,  # metadata, not a v1 feature: drop before training
    }).rename_axis("team_abbr").reset_index()


def compare_to_v1(logs: pd.DataFrame, season: int) -> pd.DataFrame:
    """Our totals vs v1's cached season stats; returns the cells that differ.

    v1's 2026 "end of season" file was really saved on 2026-05-26, before that
    day's games, so it is compared as of that date: a mid-season check.
    """
    day = V1_SNAPSHOT.get(season, date(season, 12, 31))
    v1 = pd.read_csv(RAW / f"stats_{season}-09-28.csv").drop(columns="data_source")
    v1["team_abbr"] = v1["team_abbr"].replace(CURRENT_ABBR)
    v1 = v1.set_index("team_abbr").sort_index()
    ours = asof_stats(logs, day).set_index("team_abbr").sort_index()[v1.columns]
    if not ours.index.equals(v1.index):
        raise RuntimeError(f"{season}: teams differ from v1")
    both = pd.DataFrame({"ours": ours.stack(), "v1": v1.stack()})
    return both[(both["ours"] - both["v1"]).abs() > 1e-6]


def main() -> None:
    frames = []
    for season in SEASONS:
        logs = load_logs(season)
        diff = compare_to_v1(logs, season)
        print(f"{season}: {len(logs)} team-games, {logs['team_abbr'].nunique()} teams, "
              f"{len(diff)} of 300 season stats differ from v1")
        if len(diff):
            print(diff.to_string())
        day, last = logs["completed_on"].min(), logs["completed_on"].max()
        while day <= last:
            stats = asof_stats(logs, day)
            stats.insert(0, "game_date", day)
            frames.append(stats)
            day += timedelta(days=1)
    table = pd.concat([f for f in frames if len(f)], ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    print(f"Wrote {len(table)} rows to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
