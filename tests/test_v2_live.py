"""Checks on the locked v2.0 (v2_live/) and the code that applies it."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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
