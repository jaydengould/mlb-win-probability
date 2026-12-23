"""The season check that decides whether the daily jobs run. No network."""
import io
from datetime import date

import pytest

from mlb_win_probability import season


def _schedule(*types):
    return {"dates": [{"games": [{"gameType": t} for t in types]}] if types else []}


@pytest.mark.parametrize("types, expected", [
    (("R", "R"), True),
    (("S", "R"), True),   # late March can mix spring training and regular season
    ((), False),          # off day
    (("S",), False),      # spring training
    (("A",), False),      # All-Star Game
    (("F", "D", "L", "W"), False),  # playoffs
])
def test_only_regular_season_games_count(types, expected):
    assert season.has_regular_season_game(_schedule(*types)) is expected


def test_an_unexpected_answer_is_an_error_not_a_day_off():
    with pytest.raises(KeyError):
        season.has_regular_season_game({"message": "oops"})


def test_failed_requests_raise_after_retries(monkeypatch):
    calls = []

    def down(*args, **kwargs):
        calls.append(1)
        raise OSError("down")
    monkeypatch.setattr(season, "urlopen", down)
    monkeypatch.setattr(season.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="unavailable"):
        season.fetch_schedule(date(2027, 4, 1))
    assert len(calls) == len(season.RETRY_DELAYS) + 1


def test_recovers_after_one_failure(monkeypatch):
    answers = [io.BytesIO(b"<html>busy</html>"), io.BytesIO(b'{"dates": []}')]
    monkeypatch.setattr(season, "urlopen", lambda *a, **k: answers.pop(0))
    monkeypatch.setattr(season.time, "sleep", lambda s: None)
    assert season.fetch_schedule(date(2027, 4, 1)) == {"dates": []}
