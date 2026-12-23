"""Checks on the locked v2.0 (v2_live/) and the morning script that applies it. No network."""
import io
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "v2"))

import core  # noqa: E402
import live  # noqa: E402
import ratings  # noqa: E402


def test_saved_model_follows_the_recipe():
    model = live.load_model()
    assert model["inputs"] == core.CORE
    assert model["fit_seasons"] == [2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025]
    assert min(model["weights"]) > 0  # a better rating never lowers a team's chance


def test_todays_code_still_gives_v2_0s_predictions():
    """If this fails, a code change has altered v2.0. That needs a new version."""
    saved = pd.read_csv(live.LIVE / "example_v2.0.csv", parse_dates=["game_date"])
    slate = saved[["game_pk", "season", "game_date", "home_abbr", "away_abbr", "home_starter_id", "away_starter_id"]]
    model = live.load_model()
    rated = ratings.rate(slate, *live.load_history(), model["rating_constants"])
    assert np.allclose(rated[core.CORE], saved[core.CORE], rtol=0, atol=1e-8)
    assert np.allclose(live.home_win_chance(model, rated), saved["p_home"], rtol=0, atol=1e-10)


def test_starting_history_is_complete():
    games, box = live.load_history()
    assert sorted(games["season"].unique()) == list(range(2014, 2027))
    assert not games["game_pk"].duplicated().any()
    recent = games[games["season"] >= 2025]
    assert set(box["game_pk"]) == set(recent["game_pk"])
    assert (box[box["pitch_order"] == 1].groupby("game_pk").size() == 2).all()


# --- The morning script, on a made-up week in 2027 with real 2026 history ---

NAMES = {abbr: name for name, abbr in live.gi.HISTORICAL_NAME_TO_ABBR.items()}
MORNING = datetime(2027, 4, 2, 12, 50, tzinfo=timezone.utc)  # 8:50 AM Eastern


def _game(pk, home, away, day, start, state="Preview", detail="Scheduled", score=None, tbd=False, kind="R", **extra):
    def side(team, runs):
        return {"team": {"name": NAMES[team]}} | ({} if runs is None else {"score": runs})
    return {"gamePk": pk, "gameType": kind, "officialDate": day, "gameDate": start, "doubleHeader": "N",
            "status": {"abstractGameState": state, "detailedState": detail, "startTimeTBD": tbd},
            "teams": {"home": side(home, score and score[0]), "away": side(away, score and score[1])}, **extra}


def _schedule(*games):
    days = {}
    for g in games:
        days.setdefault(g.pop("listed", g["officialDate"]), []).append(g)
    return {"dates": [{"date": d, "games": gs} for d, gs in sorted(days.items())]}


def _week():
    done = {"state": "Final", "detail": "Final"}
    return [
        _game(1, "NYY", "BOS", "2027-04-01", "2027-04-01T23:05:00Z", score=(5, 3), **done),
        _game(2, "CHC", "STL", "2027-04-02", "2027-04-02T18:20:00Z"),
        _game(3, "SEA", "TEX", "2027-04-02", "2027-04-02T07:33:00Z", tbd=True),           # placeholder time
        _game(4, "LAD", "SF", "2027-04-02", "2027-04-02T10:00:00Z", state="Live", detail="In Progress"),
        _game(5, "SD", "COL", "2027-04-02", "2027-04-02T12:55:00Z"),                      # too close to start
        _game(6, "PHI", "ATL", "2027-04-02", "2027-04-02T22:40:00Z", state="Final", detail="Postponed"),
        _game(7, "DET", "MIN", "2027-04-01", "2027-04-02T17:10:00Z", listed="2027-04-02"),  # suspended yesterday
        _game(8, "HOU", "KC", "2027-04-02", "2027-04-02T22:40:00Z", kind="E"),            # exhibition
    ]


def _box(g):
    """Nine hitters and a starter per side, with the runs the schedule says."""
    rows = []
    for team, runs, first in ((g.home_abbr, g.home_score, 0), (g.away_abbr, g.away_score, 100)):
        for i in range(1, 11):
            rows.append(dict.fromkeys(BOX_COLS, 0) | {
                "game_pk": g.game_pk, "team_abbr": team, "is_home": first == 0, "player_id": 10**7 + first + i, "position": "P" if i == 10 else "DH",
                "lineup_slot": i % 10, "started_lineup": i < 10, "pitch_order": int(i == 10), "b_pa": 4 * (i < 10), "b_r": runs * (i == 1),
                "p_bf": 30 * (i == 10), "p_so": 9 * (i == 10)})
    return rows


BOX_COLS = pd.read_csv(live.START_BOX, nrows=0).columns


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LIVE", tmp_path)
    monkeypatch.setattr(live, "HISTORY", tmp_path / "history")
    live.HISTORY.mkdir()
    monkeypatch.setattr(live, "fetch_box", _box)
    monkeypatch.setattr(live.gi, "fetch_schedule", lambda season: _schedule(*_week()))
    monkeypatch.setattr(live.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="abc\n"))
    return tmp_path


def _files(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_a_morning_saves_one_row_per_game_and_a_second_run_changes_nothing(folder, monkeypatch):
    live.main(lambda: MORNING)
    rows = pd.read_csv(folder / "predictions" / "2027-04-02.csv").set_index("game_pk")
    assert rows["status"].to_dict() == {2: "predicted", 3: "predicted", 4: "missed", 5: "missed"}
    assert rows["p_home"].notna().to_dict() == {2: True, 3: True, 4: False, 5: False}
    assert pd.isna(rows.loc[3, "first_pitch_utc"])
    before = _files(folder)
    assert set(before) == {"predictions/2027-04-02.csv", "history/games_2027.csv", "history/boxscores_2027/2027-04-02.csv"}

    later = _week()
    later[1]["teams"]["home"]["probablePitcher"] = {"id": 1, "fullName": "New Starter"}  # changed since
    monkeypatch.setattr(live.gi, "fetch_schedule", lambda season: _schedule(*later))
    live.main(lambda: MORNING.replace(hour=14, minute=20))
    assert _files(folder) == before


def test_the_backup_run_adds_only_games_that_have_no_row(folder, monkeypatch):
    first, second = _week(), _week()
    first.pop(1)
    monkeypatch.setattr(live.gi, "fetch_schedule", lambda season: _schedule(*first))
    live.main(lambda: MORNING)
    path = folder / "predictions" / "2027-04-02.csv"
    before = path.read_bytes()
    monkeypatch.setattr(live.gi, "fetch_schedule", lambda season: _schedule(*second))
    live.main(lambda: MORNING.replace(hour=14, minute=20))
    assert path.read_bytes().startswith(before)
    assert pd.read_csv(path)["game_pk"].tolist() == [3, 4, 5, 2]


def test_games_finished_today_or_later_change_nothing(folder, monkeypatch):
    live.main(lambda: MORNING)
    before = _files(folder)
    for f in before:
        (folder / f).unlink()
    later = _week() + [_game(9, "CHC", "STL", "2027-04-02", "2027-04-02T05:00:00Z", "Final", "Final", (30, 0)),
                       _game(10, "CHC", "STL", "2027-04-03", "2027-04-03T05:00:00Z", "Final", "Final", (30, 0))]
    monkeypatch.setattr(live.gi, "fetch_schedule", lambda season: _schedule(*later))
    live.main(lambda: MORNING)
    now = pd.read_csv(folder / "predictions" / "2027-04-02.csv").set_index("game_pk").loc[[2, 3, 4, 5]]
    was = pd.read_csv(io.BytesIO(before["predictions/2027-04-02.csv"])).set_index("game_pk")
    pd.testing.assert_frame_equal(now, was)
    assert _files(folder)["history/games_2027.csv"] == before["history/games_2027.csv"]


def test_the_day_after_opening_day(folder, monkeypatch):
    """Opening Day saves a results file with no games in it. The next morning reads it back."""
    opener = _game(1, "NYY", "BOS", "2027-04-01", "2027-04-01T23:05:00Z")
    monkeypatch.setattr(live.gi, "fetch_schedule", lambda season: _schedule(opener, *_week()[1:]))
    live.main(lambda: MORNING.replace(day=1))
    monkeypatch.setattr(live.gi, "fetch_schedule", lambda season: _schedule(*_week()))
    live.main(lambda: MORNING)
    assert pd.read_csv(folder / "history" / "games_2027.csv")["game_pk"].tolist() == [1]
    assert (pd.read_csv(folder / "predictions" / "2027-04-02.csv")["status"] == "predicted").sum() == 2


def test_an_incomplete_box_score_stops_everything(folder, monkeypatch):
    monkeypatch.setattr(live, "fetch_box", lambda g: _box(g)[1:])
    with pytest.raises(RuntimeError, match="Incomplete"):
        live.main(lambda: MORNING)
    assert _files(folder) == {}


def test_a_day_without_games_writes_nothing(folder):
    live.main(lambda: MORNING.replace(day=6))
    assert _files(folder) == {}


def test_a_rehearsal_can_not_pass_for_a_real_prediction(folder):
    live.rehearse("2027-04-02")
    rows = pd.read_csv(folder / "predictions" / "2027-04-02.csv")
    assert set(rows["version"]) == {"rehearsal"}
    assert set(rows["made_at_utc"]) == {"2027-04-02T12:50:00Z"}


def test_an_unknown_team_name_is_an_error():
    g = _game(1, "NYY", "BOS", "2027-04-02", "2027-04-02T18:20:00Z")
    g["teams"]["home"]["team"]["name"] = "Portland Sluggers"
    with pytest.raises(KeyError):
        live.todays_games(_schedule(g), 2027, date(2027, 4, 2), MORNING)
