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
