"""Steps 6 and 7 input: the Kalshi pregame home-win probability for single games.

Price: midpoint of the last one-minute candle ending at least 5 minutes before
scheduled first pitch and within the final hour, for each team's market, then
normalized so the two sum to 1 (analysis/PLAN.md). Doubleheaders are excluded
and 2025 starts on 04-16. Games are matched by date and teams with the step 2
probe's code; Kalshi's settlement is checked against the MLB result.

Run from the repo root:  python analysis/kalshi_prices.py [2025|2026]
Output: analysis/kalshi_{season}.csv. Raw responses are cached in data/raw/kalshi/.
"""
import sys
import time
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests

import kalshi_probe as probe
from asof_stats import ROOT
from game_inputs import _get, load_games

START = {2025: "2025-04-16", 2026: "2026-03-01"}  # 2025: Kalshi's first MLB games


def _kalshi(path: str, params: dict) -> dict:
    for delay in (2, 5, 15, 30, 60, 60):  # Kalshi answers 429 when asked too fast
        try:
            return probe.get(path, params)
        except requests.RequestException:
            time.sleep(delay)
    return probe.get(path, params)


def pregame_mid(candles: list[dict], first_pitch: int) -> float | None:
    hour = [c for c in candles if c["end_period_ts"] >= first_pitch - 3600]
    q = probe.quote_at(hour, first_pitch - 300)
    if q["bid"] is None or q["bid"] <= 0 or q["ask"] >= 1:  # no quote, or one side of the book empty
        return None
    return (q["bid"] + q["ask"]) / 2


def home_prob(home_mid: float, away_mid: float) -> float:
    return home_mid / (home_mid + away_mid)


def first_pitches(season: int) -> dict[int, datetime]:
    """Scheduled first pitch per game, from its original schedule listing."""
    schedule = _get("schedule", {"sportId": 1, "startDate": f"{season}-03-01", "endDate": f"{season}-11-30"})
    out: dict[int, datetime] = {}
    for day in schedule["dates"]:
        for g in day["games"]:
            when = datetime.fromisoformat(g["gameDate"].replace("Z", "+00:00"))
            if str(when.astimezone(ZoneInfo("America/New_York")).date()) == g["officialDate"]:
                out.setdefault(g["gamePk"], when)
    return out


def price(game, events: pd.DataFrame, when: datetime | None) -> dict:
    row = {"game_pk": game.game_pk}
    match = events[(events.date == str(game.game_date))
                   & (events.pair == frozenset([game.home_abbr, game.away_abbr]))]
    if when is None or len(match) != 1:
        return row | {"status": "no single matching market"}
    event, fp = match.event.iloc[0], int(when.timestamp())
    markets = _kalshi("/historical/markets", {"event_ticker": event})["markets"]
    by_team = {probe.KALSHI_TO_REPO.get(t, t): m for m in markets for t in [m["ticker"].rsplit("-", 1)[1]]}
    if set(by_team) != {game.home_abbr, game.away_abbr}:
        return row | {"status": "market teams differ"}
    if (by_team[game.home_abbr]["result"] == "yes") != bool(game.home_win):
        return row | {"status": "settlement disagrees with MLB"}
    mids = [pregame_mid(_kalshi(f"/historical/markets/{by_team[t]['ticker']}/candlesticks",
                                {"start_ts": fp - 3600, "end_ts": fp - 300, "period_interval": 1})["candlesticks"], fp)
            for t in (game.home_abbr, game.away_abbr)]
    if None in mids:
        return row | {"status": "no quote in final hour"}
    return row | {"status": "ok", "event": event, "first_pitch_utc": when.isoformat(),
                  "home_mid": mids[0], "away_mid": mids[1], "market_home": round(home_prob(*mids), 6)}


def main(season: int) -> None:
    games = load_games(season)
    games = games[(games["game_date"].astype(str) >= START[season]) & ~games["doubleheader"]]
    events, when = probe.all_events(), first_pitches(season)
    df = pd.DataFrame([price(g, events, when.get(g.game_pk)) for g in games.itertuples()])
    print(len(df), "single games from", START[season], dict(Counter(df["status"])))
    df.to_csv(ROOT / "analysis" / f"kalshi_{season}.csv", index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2025)
