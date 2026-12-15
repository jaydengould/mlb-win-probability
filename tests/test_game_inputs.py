"""Leak and parity tests for step 5: analysis/game_inputs.py and analysis/arms.py."""
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import arms  # noqa: E402
import game_inputs as gi  # noqa: E402

D = date(2024, 6, 27)
BEFORE = date(2024, 6, 26)


def _line(pid, completed_on, outs=93, er=10):
    return {"pitcher_id": pid, "completed_on": completed_on, "outs": outs, "earned_runs": er,
            "hits": 30, "walks": 10, "strikeouts": 30, "home_runs": 3}


def _result(pk, completed_on, home_score, away_score, home="BOS", away="TOR"):
    return {"game_pk": pk, "completed_on": completed_on, "home_abbr": home, "away_abbr": away,
            "home_score": home_score, "away_score": away_score}


@pytest.mark.parametrize("day", [D, date(2024, 8, 26)])
def test_pitching_on_or_after_day_never_contributes(day):
    past = [_line(1, BEFORE)]
    clean = gi.asof_pitchers(pd.DataFrame(past), D)
    pd.testing.assert_frame_equal(clean, gi.asof_pitchers(pd.DataFrame([*past, _line(1, day, er=99)]), D))


def test_pitcher_innings_threshold_and_values_match_v1():
    lines = pd.DataFrame([_line(1, BEFORE, outs=89), _line(2, BEFORE, outs=92)])
    out = gi.asof_pitchers(lines, D)
    assert out["pitcher_id"].tolist() == [2]        # 29.2 innings is below v1's 30
    row = out.iloc[0]
    assert row["ip"] == 30.2                        # v1 stores 30 2/3 innings as 30.2
    assert row["era"] == 2.93                       # 9 * 10 / (92/3)
    assert row["fip_computed"] == pytest.approx((39 + 30 - 60) / 30.2 + 3.15)


@pytest.mark.parametrize("day", [D, date(2024, 8, 26)])
def test_results_on_or_after_day_never_reach_recent_form(day):
    past = [_result(1, BEFORE, 4, 2)]
    clean = gi.recent_form(pd.DataFrame(past), D)
    pd.testing.assert_frame_equal(clean, gi.recent_form(pd.DataFrame([*past, _result(2, day, 30, 0)]), D))


def test_recent_form_uses_last_15_games():
    games = [_result(i, date(2024, 5, i), 10 if i == 1 else 3, 1) for i in range(1, 17)]
    form = gi.recent_form(pd.DataFrame(games), D).set_index("team_abbr")
    assert form.loc["BOS", "rolling_runs_scored"] == 3.0   # game 1 has dropped out
    assert form.loc["TOR", "rolling_win_pct"] == 0.0
    assert form.loc["TOR", "rolling_run_diff"] == -2.0


def test_suspended_game_lines_move_to_the_day_it_finished(monkeypatch):
    games = pd.DataFrame([
        {"game_pk": 9, "official_date": BEFORE, "completed_on": date(2024, 8, 26)},
        {"game_pk": 10, "official_date": BEFORE, "completed_on": BEFORE},
    ])
    stat = {"hits": 1, "earnedRuns": 1, "baseOnBalls": 1, "strikeOuts": 1, "homeRuns": 0}

    def get(endpoint, params):
        if endpoint == "game_boxscore":
            player = {"person": {"id": 1}, "stats": {"pitching": {**stat, "inningsPitched": "1.1"}}}
            return {"teams": {"home": {"pitchers": [1], "players": {"ID1": player}},
                              "away": {"pitchers": [], "players": {}}}}
        return {"stats": [{"splits": [
            {"player": {"id": 1}, "stat": {**stat, "inningsPitched": "1.1"}},
            {"player": {"id": 2}, "stat": {**stat, "inningsPitched": "6.0"}},
        ]}]}

    monkeypatch.setattr(gi.statsapi, "get", get)
    lines = gi.download_pitcher_lines(2024, games)
    totals = lines.groupby(["completed_on", "pitcher_id"])["outs"].sum()
    assert totals[(BEFORE, 1)] == 0
    assert totals[(date(2024, 8, 26), 1)] == 4
    assert totals[(BEFORE, 2)] == 18


def test_attach_never_changes_row_count_and_leaves_unknowns_blank():
    rows = pd.DataFrame({"game_date": [D, D], "home_abbr": ["BOS", "NYY"], "away_abbr": ["TOR", "BOS"]})
    table = pd.DataFrame({"game_date": [D], "team_abbr": ["BOS"], "era": [4.0]})
    out = gi.attach(rows, table, "team_abbr", "{side}_abbr", "{side}_")
    assert out["home_era"].iloc[0] == 4.0 and pd.isna(out["home_era"].iloc[1])
    assert out["away_era"].iloc[1] == 4.0 and len(out) == 2


def test_attach_rejects_duplicate_keys():
    rows = pd.DataFrame({"game_date": [D], "home_abbr": ["BOS"], "away_abbr": ["TOR"]})
    table = pd.DataFrame({"game_date": [D, D], "team_abbr": ["BOS", "BOS"], "era": [4.0, 5.0]})
    with pytest.raises(pd.errors.MergeError):
        gi.attach(rows, table, "team_abbr", "{side}_abbr", "{side}_")


def test_step_5_never_touches_2026():
    assert arms.SCORE_SEASON == 2025
    assert max(arms.TRAIN_SEASONS) < arms.SCORE_SEASON
