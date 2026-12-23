"""Is there a regular season game today? The daily jobs stop here if not.

Standard library only, so the workflow can run it before installing anything:

    python src/mlb_win_probability/season.py [YYYY-MM-DD]

Prints game_today=true or game_today=false, the format $GITHUB_OUTPUT expects. Any
failure to get an answer raises: it must never look like a day with no games.
"""
import json
import sys
import time
from datetime import date, datetime
from urllib.request import urlopen
from zoneinfo import ZoneInfo

URL = "https://statsapi.mlb.com/api/v1/schedule?sportId=1&date={day}"
RETRY_DELAYS = (5, 20, 60)  # seconds


def fetch_schedule(day: date) -> dict:
    for delay in (*RETRY_DELAYS, None):
        try:
            with urlopen(URL.format(day=day), timeout=30) as response:
                return json.load(response)
        except (OSError, ValueError) as exc:  # network errors and bad JSON
            if delay is None:
                raise RuntimeError(f"MLB schedule unavailable for {day}") from exc
            time.sleep(delay)


def has_regular_season_game(schedule: dict) -> bool:
    """The API also lists spring training, All-Star and playoff games; only type R counts."""
    return any(g["gameType"] == "R" for day in schedule["dates"] for g in day["games"])


if __name__ == "__main__":
    today = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else datetime.now(ZoneInfo("America/New_York")).date()
    print(f"game_today={str(has_regular_season_game(fetch_schedule(today))).lower()}")
