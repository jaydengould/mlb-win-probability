"""Checks on v2's extra inputs (analysis/v2/extras.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "v2"))

import extras  # noqa: E402


def test_pen_work_counts_only_relievers_in_the_three_days_before():
    day = pd.Timestamp("2022-06-10")
    slate = pd.DataFrame({"game_pk": [1], "game_date": [day], "home_abbr": ["AAA"], "away_abbr": ["BBB"]})
    box = pd.DataFrame([
        ("AAA", 0, 2, 1000),  # same day (such as a doubleheader's first game): not known
        ("AAA", 1, 1, 100),   # a starter
        ("AAA", 1, 2, 20), ("AAA", 1, 3, 10), ("AAA", 3, 2, 5),
        ("AAA", 4, 2, 500),   # too long ago
        ("BBB", -1, 2, 700),  # the future
        ("BBB", 2, 2, 8), ("BBB", 2, 0, 0),
    ], columns=["team_abbr", "ago", "pitch_order", "p_pitches"])
    box["completed_on"] = day - pd.to_timedelta(box["ago"], unit="D")
    row = extras.pen_work(slate, box).iloc[0]
    assert (row["home_pen_work"], row["away_pen_work"], row["d_pen_work"]) == (35, 8, 27)


def test_starter_use_knows_only_earlier_outings():
    day = pd.Timestamp("2022-06-10")
    slate = pd.DataFrame({"game_pk": [1], "season": [2022], "game_date": [day],
                          "home_starter_id": [1], "away_starter_id": [np.nan]})
    box = pd.DataFrame([
        (1, 5, 1, 21), (1, 10, 1, 21),  # two 7-inning starts, the last one 5 days ago
        (2, 5, 1, 15), (2, 10, 1, 15),  # the rest of the league goes 5 innings
        (1, 0, 1, 0), (1, -3, 1, 0),    # this game and a later one: not known
    ], columns=["player_id", "ago", "pitch_order", "p_outs"])
    box["completed_on"], box["season"] = day - pd.to_timedelta(box["ago"], unit="D"), 2022
    row = extras.starter_use(slate, box).iloc[0]
    assert (row["home_rest"], row["away_rest"]) == (5, extras.MAX_REST)
    assert row["home_length"] == 2 * (21 - 18) / (2 + 5)  # 3 outs above average over 2 starts, 5 mixed in
    assert row["away_length"] == 0


def test_platoon_edge_is_measured_against_the_hitters_usual_edge():
    bats = pd.Series(["L", "L", "R", "R", "S", "L"])
    throws = pd.Series(["R", "L", "R", "L", "L", None])
    assert np.allclose(extras.platoon_edge(bats, throws, 0.7), [0.3, -0.7, -0.3, 0.7, 0, 0])


def test_platoon_faces_the_other_teams_starter(monkeypatch):
    # AAA bats right, BBB bats left. AAA starts a righty (91), BBB a lefty (92): both have the edge.
    monkeypatch.setattr(extras, "load_hands", lambda ids: pd.DataFrame(
        {"bats": ["R"] * 9 + ["L"] * 9 + ["R", "R"], "throws": ["R"] * 18 + ["R", "L"]},
        index=[*range(1, 10), *range(11, 20), 91, 92]))
    day = pd.Timestamp("2014-06-10")
    rows = [(t, p, True, 0) for t, ids in (("AAA", range(1, 10)), ("BBB", range(11, 20))) for p in ids]
    rows += [("AAA", 91, False, 1), ("BBB", 92, False, 1)]
    box = pd.DataFrame(rows, columns=["team_abbr", "player_id", "started_lineup", "pitch_order"]).assign(
        game_pk=1, season=2014, game_date=day - pd.Timedelta(days=1), completed_on=day - pd.Timedelta(days=1))
    slate = pd.DataFrame({"game_pk": [2], "season": [2014], "game_date": [day], "home_abbr": ["AAA"],
                          "away_abbr": ["BBB"], "home_starter_id": [91], "away_starter_id": [92]})
    row = extras.platoon(slate, box).iloc[0]  # half of 2014's starts are by righties here
    assert (row["home_platoon"], row["away_platoon"], row["d_platoon"]) == (0.5, 0.5, 0)


def test_travel_starts_from_the_last_earlier_game():
    day = pd.Timestamp("2022-06-10")
    slate = pd.DataFrame({"game_pk": [9], "season": [2022], "game_date": [day],
                          "home_abbr": ["LAD"], "away_abbr": ["NYY"]})
    box = pd.DataFrame([
        ("LAD", 1, 2, "NYY"), ("LAD", 2, 1, "LAD"),  # flew to New York and back; home again yesterday
        ("LAD", 9, 0, "LAD"), ("NYY", 9, 0, "LAD"),  # today: not known
    ], columns=["team_abbr", "game_pk", "ago", "home_abbr"]).assign(season=2022)
    box["completed_on"] = day - pd.to_timedelta(box["ago"], unit="D")
    row = extras.travel(slate, box).iloc[0]
    assert (row["home_days_off"], row["home_miles"]) == (1, 0)
    assert (row["away_days_off"], row["away_miles"]) == (extras.MAX_DAYS_OFF, 0)  # first game this season

    box.loc[len(box)] = ("NYY", 3, 2, "NYY", 2022, day - pd.Timedelta(days=2))
    row = extras.travel(slate, box).iloc[0]
    assert row["away_days_off"] == 2 and 2430 < row["away_miles"] < 2480  # New York to Los Angeles


def test_defense_counts_balls_in_play_before_the_day():
    day = pd.Timestamp("2022-06-10")
    slate = pd.DataFrame({"game_pk": [9], "season": [2022], "game_date": [day],
                          "home_abbr": ["AAA"], "away_abbr": ["BBB"]})
    # 40 batters, 10 of them not in play: 30 in play. AAA allows 6 hits on them and BBB 12.
    line = {"season": 2022, "p_bf": 40, "p_so": 5, "p_bb": 3, "p_hbp": 1, "p_hr": 1}
    box = pd.DataFrame([line | {"team_abbr": "AAA", "pitch_order": 1, "ago": 1, "p_h": 7},
                        line | {"team_abbr": "BBB", "pitch_order": 1, "ago": 1, "p_h": 13},
                        line | {"team_abbr": "AAA", "pitch_order": 1, "ago": 0, "p_h": 31}])  # today: not known
    box["completed_on"] = day - pd.to_timedelta(box["ago"], unit="D")
    row = extras.defense(slate, box).iloc[0]
    expected = 1000 * (24 - 21) / (30 + extras.DEFENSE["k"])  # the league turns 21 of 30 into outs
    assert np.allclose([row["home_defense"], row["away_defense"]], [expected, -expected])


def _games(better_in):
    rng = np.random.default_rng(0)
    g = pd.DataFrame({"season": np.repeat(np.arange(2017, 2024), 200)})
    g["game_date"] = np.arange(len(g)) // 10
    g["home_win"] = rng.integers(0, 2, len(g))
    toward = np.where(g["season"].isin(better_in), 0.05, -0.01) * np.where(g["home_win"] == 1, 1, -1)
    return g.assign(p_old=0.5, p_new=0.5 + toward)


def test_keep_rule_needs_four_seasons_as_well_as_the_total():
    assert extras.verdict(_games([2017, 2018, 2019, 2020]))["kept"]
    three = extras.verdict(_games([2017, 2018, 2019]))
    assert three["2017-2024"]["est"] > three["2017-2024"]["se"] and not three["kept"]
