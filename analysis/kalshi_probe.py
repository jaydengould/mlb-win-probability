"""Step 2 go/no-go probe: are Kalshi KXMLBGAME prices usable as a pregame market baseline?

Samples games from data/raw/historical_{season}.csv (not from Kalshi's listing),
finds each game's scheduled first pitch in the MLB schedule, matches the Kalshi
event, and reads one-minute candles that END BEFORE first pitch. Kalshi markets
stay open during the game, so anything after first pitch is in-game and ignored.

Criteria live in analysis/kalshi_gonogo.md. Raw API responses are cached in
data/raw/kalshi/ (gitignored). No API key is needed for market data.

Run from the repo root:  python analysis/kalshi_probe.py
"""
import json
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
import statsapi

from mlb_win_probability import config
from mlb_win_probability.rolling_stats import HISTORICAL_NAME_TO_ABBR

BASE = "https://api.elections.kalshi.com/trade-api/v2"
CACHE = config.DATA_RAW_DIR / "kalshi"
OUT = Path(__file__).with_name("kalshi_probe_results.csv")
KALSHI_TO_REPO = {"AZ": "ARI"}
SEED = 20261214
WINDOWS = {2025: ("2025-04-16", "2025-09-30"), 2026: ("2026-04-01", "2026-09-30")}
PER_MONTH = 3  # Apr..Sep = 18 games, plus both games of one doubleheader = 20


def get(path: str, params: dict | None = None) -> dict:
    key = re.sub(r"[^A-Za-z0-9]+", "_", path + json.dumps(params or {}, sort_keys=True))
    f = CACHE / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text())
    r = requests.get(BASE + path, params=params, timeout=30)
    r.raise_for_status()
    time.sleep(0.15)
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(r.text)
    return r.json()


def all_events() -> pd.DataFrame:
    events, cur = [], None
    while True:
        p = {"series_ticker": "KXMLBGAME", "limit": 200} | ({"cursor": cur} if cur else {})
        j = get("/events", p)
        events += j["events"]
        cur = j.get("cursor")
        if not cur or not j["events"]:
            break
    rows = []
    for e in events:
        m = re.match(r"(\w+) (?:at|vs) (\w+) \((\w+ \d+)(?:, (?:Game |G)(\d))?\)", e["sub_title"])
        if not m:
            continue
        yr = 2000 + int(e["event_ticker"].split("-")[1][:2])
        d = datetime.strptime(f"{m.group(3)} {yr}", "%b %d %Y").date()
        teams = frozenset(KALSHI_TO_REPO.get(t, t) for t in m.group(1, 2))
        rows.append({"event": e["event_ticker"], "date": str(d), "pair": teams,
                     "game_num": int(m.group(4) or 1)})
    return pd.DataFrame(rows)


def sample(season: int) -> pd.DataFrame:
    """Stratified by month from our results file, plus both games of one doubleheader."""
    lo, hi = WINDOWS[season]
    h = pd.read_csv(config.DATA_RAW_DIR / f"historical_{season}.csv")
    h = h[(h.game_date >= lo) & (h.game_date <= hi)].copy()
    key = ["game_date", "home_name", "away_name"]
    dh = h.duplicated(key, keep=False)
    singles = h[~dh].groupby(h.game_date.str[:7], group_keys=False).sample(PER_MONTH, random_state=SEED)
    dh_day = h[dh][key].drop_duplicates().sample(1, random_state=SEED)
    return pd.concat([singles.assign(dh=False), h.merge(dh_day, on=key).assign(dh=True)])


def schedule_rows(game_date: str, home: str, away: str) -> list[dict]:
    out = [g for g in statsapi.schedule(date=game_date)
           if g["home_name"] == home and g["away_name"] == away and g["status"] == "Final"]
    return sorted(out, key=lambda g: g["game_num"])


def quote_at(candles: list[dict], t: int) -> dict:
    """Bid/ask as of the last one-minute candle ending at or before t."""
    before = [c for c in candles if c["end_period_ts"] <= t]
    if not before:
        return {"bid": None, "ask": None, "age_min": None}
    c = before[-1]
    bid, ask = float(c["yes_bid"]["close"]), float(c["yes_ask"]["close"])
    return {"bid": bid, "ask": ask, "age_min": (t - c["end_period_ts"]) / 60}


def probe_game(ev: pd.DataFrame, g: dict) -> dict:
    home = HISTORICAL_NAME_TO_ABBR[g["home_name"]]
    away = HISTORICAL_NAME_TO_ABBR[g["away_name"]]
    first_pitch = datetime.fromisoformat(g["game_datetime"].replace("Z", "+00:00"))
    fp = int(first_pitch.timestamp())
    row = {"game_date": g["game_date"], "home": home, "away": away, "game_num": g["game_num"],
           "doubleheader": g["doubleheader"] != "N", "first_pitch_utc": first_pitch.isoformat()}
    cand = ev[(ev.date == g["game_date"]) & (ev.pair == frozenset([home, away]))]
    if g["doubleheader"] != "N":
        cand = cand[cand.game_num == g["game_num"]]
    row["n_events_matched"] = len(cand)
    if len(cand) != 1:
        return row
    row["event"] = cand.event.iloc[0]
    markets = get("/historical/markets", {"event_ticker": row["event"]})["markets"]
    by_team = {KALSHI_TO_REPO.get(m["ticker"].rsplit("-", 1)[1], m["ticker"].rsplit("-", 1)[1]): m
               for m in markets}
    if set(by_team) != {home, away}:
        row["note"] = f"market teams {sorted(by_team)}"
        return row
    for side, team in (("home", home), ("away", away)):
        m = by_team[team]
        start = min(int(datetime.fromisoformat(m["open_time"].replace("Z", "+00:00")).timestamp()),
                    fp - 24 * 3600)
        candles = get(f"/historical/markets/{m['ticker']}/candlesticks",
                      {"start_ts": start, "end_ts": fp, "period_interval": 1})["candlesticks"]
        pre = [c for c in candles if c["end_period_ts"] <= fp]
        row[f"{side}_pregame_volume"] = sum(float(c["volume"]) for c in pre)
        row[f"{side}_last_trade_min_before"] = next(
            ((fp - c["end_period_ts"]) / 60 for c in reversed(pre) if c["price"]["close"] is not None), None)
        for label, t in (("t60", fp - 3600), ("t5", fp - 300)):
            q = quote_at(pre, t)
            row[f"{side}_{label}_bid"], row[f"{side}_{label}_ask"] = q["bid"], q["ask"]
            row[f"{side}_{label}_quote_age_min"] = q["age_min"]
        row[f"{side}_result"] = m["result"]
    row["settles_correctly"] = (row["home_result"] == "yes") == (g["home_score"] > g["away_score"])
    for label in ("t60", "t5"):
        hm = (row[f"home_{label}_bid"] + row[f"home_{label}_ask"]) / 2
        am = (row[f"away_{label}_bid"] + row[f"away_{label}_ask"]) / 2
        row[f"{label}_spread_home"] = round(row[f"home_{label}_ask"] - row[f"home_{label}_bid"], 4)
        row[f"{label}_mid_sum"] = round(hm + am, 4)
        row[f"{label}_home_prob_devig"] = round(hm / (hm + am), 4)
    return row


def main() -> pd.DataFrame:
    ev = all_events()
    rows = []
    for season in WINDOWS:
        for _, s in sample(season).iterrows():
            games = schedule_rows(s.game_date, s.home_name, s.away_name)
            # Both doubleheader rows map to the same two schedule games; dedup below.
            for g in (games if s.dh else games[:1]):
                rows.append(probe_game(ev, g) | {"season": season})
    df = pd.DataFrame(rows).drop_duplicates(["game_date", "home", "away", "game_num"])
    df.to_csv(OUT, index=False)
    return df


if __name__ == "__main__":
    df = main()
    print(df.to_string(max_cols=None), file=sys.stderr)
    print(f"Wrote {OUT}")
