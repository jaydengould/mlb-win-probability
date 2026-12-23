"""Timing and shrinkage tests for analysis/v2/ratings.py, on a made-up league. No network."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "v2"))

import ratings  # noqa: E402
from box_scores import BATTING, PITCH  # noqa: E402

CONSTANTS = {"starter": {"k": 100, "w": 0.5}, "bullpen": {"k": 100, "w": 0.5},
             "hitter": {"k": 100, "w": 0.5}, "team": {"step": 0.05, "carry": 0.5, "home": 0.1}}
TEAMS = ["AAA", "BBB", "CCC", "DDD"]


def _league(seed=0):
    """Two seasons of 30 days, two games a day, with random box scores."""
    rng = np.random.default_rng(seed)
    games, box, pk = [], [], 0
    for season in (2021, 2022):
        for day in pd.date_range(f"{season}-04-01", periods=30):
            order = rng.permutation(TEAMS)
            for home, away in (order[:2], order[2:]):
                pk += 1
                hs, as_ = rng.choice(10, 2, replace=False)
                games.append({"game_pk": pk, "season": season, "game_date": day, "completed_on": day,
                              "home_abbr": home, "away_abbr": away, "home_score": hs, "away_score": as_})
                for team, is_home in ((home, True), (away, False)):
                    base = 1000 * (TEAMS.index(team) + 1)
                    for slot, pid in enumerate(base + rng.permutation(12)[:9], start=1):
                        row = dict.fromkeys([f"b_{c}" for c in BATTING.values()] + [f"p_{c}" for c in PITCH.values()], 0)
                        hits = rng.integers(0, 4)
                        box.append(row | {"game_pk": pk, "team_abbr": team, "is_home": is_home, "player_id": pid,
                                          "lineup_slot": slot, "started_lineup": True, "pitch_order": 0,
                                          "b_pa": 4, "b_ab": 4, "b_h": hits, "b_hr": rng.integers(0, hits + 1)})
                    for i, pid in enumerate((base + 100 + pk % 5, base + 200), start=1):
                        box.append(row | {"game_pk": pk, "team_abbr": team, "is_home": is_home, "player_id": pid,
                                          "lineup_slot": 0, "started_lineup": False, "pitch_order": i, "p_bf": 20,
                                          "p_so": rng.integers(0, 10), "p_bb": rng.integers(0, 4),
                                          "p_hr": rng.integers(0, 3)})
    return pd.DataFrame(games), pd.DataFrame(box)


def _dated(games, box):
    return games, box.merge(games[["game_pk", "season", "game_date", "completed_on"]], on="game_pk")


def _rate(games, box, day):
    slate = ratings.slate_from_history(games, box, 2022)
    return ratings.rate(slate[slate["game_date"] == day], games, box, CONSTANTS).reset_index(drop=True)


DAY = pd.Timestamp("2022-04-12")


def test_nothing_on_or_after_the_day_changes_its_ratings():
    games, box = _league()
    before = _rate(*_dated(games, box), DAY)
    late = games.loc[games["completed_on"] >= DAY, "game_pk"]
    games.loc[games["game_pk"].isin(late), "home_score"] += 50
    counts = [c for c in box if c[:2] in ("b_", "p_")]
    box.loc[box["game_pk"].isin(late), counts] *= 7
    hitters = box["game_pk"].isin(late) & box["started_lineup"]
    box.loc[hitters, "player_id"] += 500  # different lineups too
    pd.testing.assert_frame_equal(before, _rate(*_dated(games, box), DAY))


def test_the_day_before_does_change_them():
    games, box = _league()
    before = _rate(*_dated(games, box), DAY)
    # One team only: the same boost for everyone would cancel out.
    prior = games.loc[games["completed_on"] == DAY - pd.Timedelta(days=1)].iloc[0]
    games.loc[games["game_pk"] == prior["game_pk"], "home_score"] += 50
    box.loc[(box["game_pk"] == prior["game_pk"]) & box["is_home"], ["b_hr", "b_h", "p_hr"]] += 3
    after = _rate(*_dated(games, box), DAY)
    for name in ("starter", "bullpen", "lineup", "team"):
        assert not np.allclose(before[f"d_{name}"], after[f"d_{name}"]), name


def test_suspended_game_counts_only_once_it_is_finished():
    games, box = _league()
    pk = games.loc[games["game_date"] == pd.Timestamp("2022-04-05"), "game_pk"].iloc[0]
    games.loc[games["game_pk"] == pk, "completed_on"] = pd.Timestamp("2022-04-20")
    before = _rate(*_dated(games, box), DAY)
    games.loc[games["game_pk"] == pk, "home_score"] += 50
    box.loc[box["game_pk"] == pk, ["b_h", "b_hr", "p_hr"]] += 3
    pd.testing.assert_frame_equal(before, _rate(*_dated(games, box), DAY))
    late = pd.Timestamp("2022-04-21")
    assert not np.allclose(_rate(*_dated(*_league()), late)["d_team"], _rate(*_dated(games, box), late)["d_team"])


def test_constants_ignore_the_season_being_scored():
    games, box = _league()
    one = ratings.fit_constants(*_dated(games, box), [2021])
    games.loc[games["season"] == 2022, "home_score"] += 50
    box.loc[box["game_pk"] > 60, ["b_hr", "p_hr"]] += 5
    assert ratings.fit_constants(*_dated(games, box), [2021]) == one


def test_unknown_pitcher_is_average_and_little_data_is_pulled_toward_average():
    games, box = _dated(*_league())
    pitching = ratings.pitching_lines(box)
    rows = pd.DataFrame({"player_id": [999999.0, np.nan], "season": 2022, "game_date": DAY})
    assert (ratings.shrink(ratings.starter_totals(rows, pitching), 100, 0.5) == 0).all()
    small = pd.DataFrame({"num": [-10.0, -100.0], "n": [20.0, 200.0], "num_prev": 0.0, "n_prev": 0.0})
    few, many = ratings.shrink(small, 100, 0)  # same rate, different amounts of evidence
    assert many < few < 0 and few == pytest.approx(-10 / 120)


def test_pitchers_at_bat_are_not_hitters_but_two_way_players_are():
    row = {"season": 2021, "started_lineup": True}
    box = pd.DataFrame([
        row | {"player_id": 1, "pitch_order": 1, "game_date": pd.Timestamp("2021-05-02")},
        row | {"player_id": 2, "pitch_order": 0, "game_date": pd.Timestamp("2021-05-01")},
        row | {"player_id": 2, "pitch_order": 1, "game_date": pd.Timestamp("2021-05-02")},
    ]).assign(completed_on=lambda d: d["game_date"])
    assert ratings._pitcher_batting(box).tolist() == [True, False, False]


def test_park_effects_come_from_earlier_seasons_and_are_taken_out():
    games, box = _league()
    _, box = _dated(games, box)
    box = box.merge(games[["game_pk", "home_abbr", "away_abbr"]], on="game_pk")
    box.loc[(box["home_abbr"] == "AAA") & (box["b_pa"] > 0), "b_hr"] += 2  # AAA's park helps hitters
    lines = ratings.batting_lines(box)
    effect = ratings.park_effects(lines, box)
    assert (effect[2021] == 0).all()  # no earlier season to learn from
    assert effect[2022, "AAA"] == effect[2022].max() > 0

    later = box.copy()
    later.loc[later["season"] == 2022, "b_hr"] += 5
    pd.testing.assert_series_equal(effect, ratings.park_effects(ratings.batting_lines(later), later))

    _, adjusted = ratings.player_lines(box, park=True)
    here = (lines["season"] == 2022) & (box.loc[lines.index, "home_abbr"] == "AAA")
    assert np.allclose((lines["num"] - adjusted["num"])[here], lines["n"][here] * effect[2022, "AAA"])


def test_new_parks_and_seasons_away_from_home_are_left_out(monkeypatch):
    games, box = _league()
    _, box = _dated(games, box)
    box = box.merge(games[["game_pk", "home_abbr", "away_abbr"]], on="game_pk")
    monkeypatch.setattr(ratings, "NEW_PARK", {"AAA": [2022]})
    monkeypatch.setattr(ratings, "AWAY_FROM_HOME", {("BBB", 2021)})
    effect = ratings.park_effects(ratings.batting_lines(box), box)[2022]
    assert effect["AAA"] == effect["BBB"] == 0 and effect["CCC"] != 0
