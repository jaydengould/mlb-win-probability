"""Leak tests for analysis/asof_stats.py: stats for day D use only games completed before D."""
import importlib.util
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "asof_stats", Path(__file__).resolve().parents[1] / "analysis" / "asof_stats.py"
)
asof = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(asof)

D = date(2024, 6, 27)


def _game(pk, completed_on, runs=4, team="BOS"):
    """One team's counts for one game. `runs` also drives hits and earned runs."""
    return {
        "game_pk": pk, "team_abbr": team, "completed_on": completed_on,
        "runs": runs, "hits": runs + 4, "at_bats": 34, "walks": 3, "hit_by_pitch": 1,
        "sac_flies": 1, "total_bases": runs + 8, "p_outs": 26, "p_hits": 8,
        "p_earned_runs": runs, "p_walks": 2, "p_strikeouts": 9, "p_home_runs": 1,
    }


def _logs(*games):
    return pd.DataFrame(games)


PAST = [_game(1, date(2024, 6, 25)), _game(2, date(2024, 6, 26), runs=2)]


@pytest.mark.parametrize("future_day", [D, date(2024, 6, 28), date(2024, 8, 26)])
def test_games_on_or_after_day_never_contribute(future_day):
    clean = asof.asof_stats(_logs(*PAST), D)
    leaky = asof.asof_stats(_logs(*PAST, _game(3, future_day, runs=30)), D)
    pd.testing.assert_frame_equal(clean, leaky)


def test_game_completed_the_day_before_does_contribute():
    stats = asof.asof_stats(_logs(*PAST), D).set_index("team_abbr")
    assert stats.loc["BOS", "runs_per_game"] == 3.0
    assert stats.loc["BOS", "games_played"] == 2


def test_doubleheader_game_one_does_not_feed_game_two():
    logs = _logs(*PAST, _game(3, D, runs=30), _game(4, D, runs=30))
    assert asof.asof_stats(logs, D)["games_played"].tolist() == [2]


def test_no_prior_games_gives_no_row():
    assert asof.asof_stats(_logs(_game(1, D)), D).empty


def test_stats_match_hand_computed_values():
    row = asof.asof_stats(_logs(_game(1, date(2024, 6, 25))), D).iloc[0]
    assert row["bat_avg"] == 0.235                # 8 / 34
    assert row["obp"] == 0.308                    # 12 / 39
    assert row["slg"] == 0.353                    # 12 / 34
    assert row["ops"] == 0.661
    assert row["era"] == 4.15                     # 9 * 4 / (26/3)
    assert row["whip"] == 1.15                    # 10 / (26/3)
    # v1 reads 8 2/3 innings as the float 8.2 in FIP only; kept for parity.
    assert row["fip_computed"] == pytest.approx((13 + 6 - 18) / 8.2 + 3.15)


def test_rounding_ties_go_up_like_the_mlb_api():
    assert asof._round(pd.Series([0.3085]), 3).iloc[0] == 0.309  # TB 2022 OBP


def _api(suspended):
    """Fake statsapi.get: one BOS game officially dated 2024-06-26."""
    game = {"gamePk": 9, "officialDate": "2024-06-26"}
    entries = [dict(game)]
    if suspended:
        entries = [
            {**game, "resumeDate": "2024-08-27T00:05:00Z", "resumeGameDate": "2024-08-26"},
            {**game, "resumedFrom": "2024-06-26T23:10:00Z"},
        ]
    hit = {"runs": 1, "hits": 5, "atBats": 31, "baseOnBalls": 2, "hitByPitch": 0,
           "sacFlies": 0, "totalBases": 6}
    pit = {"inningsPitched": "8.2", "hits": 8, "earnedRuns": 4, "baseOnBalls": 2,
           "strikeOuts": 9, "homeRuns": 1}

    def get(endpoint, params):
        if endpoint == "teams":
            return {"teams": [{"id": 111, "abbreviation": "BOS"}]}
        if endpoint == "schedule":
            return {"dates": [{"games": entries}]}
        stat = hit if params["group"] == "hitting" else pit
        return {"stats": [{"splits": [{"date": "2024-06-26", "game": {"gamePk": 9}, "stat": stat}]}]}
    return get


def test_suspended_game_counts_only_after_it_is_finished(monkeypatch):
    monkeypatch.setattr(asof.statsapi, "get", _api(suspended=True))
    logs = asof.download_logs(2024)
    assert asof.asof_stats(logs, date(2024, 6, 27)).empty
    assert asof.asof_stats(logs, date(2024, 8, 26)).empty
    assert len(asof.asof_stats(logs, date(2024, 8, 27))) == 1


def test_normal_game_counts_the_next_day(monkeypatch):
    monkeypatch.setattr(asof.statsapi, "get", _api(suspended=False))
    logs = asof.download_logs(2024)
    assert logs["p_outs"].tolist() == [26]
    assert len(asof.asof_stats(logs, date(2024, 6, 27))) == 1


def test_empty_api_response_raises(monkeypatch):
    monkeypatch.setattr(asof.statsapi, "get", lambda *a: {})
    with pytest.raises(RuntimeError):
        asof.download_logs(2024)
