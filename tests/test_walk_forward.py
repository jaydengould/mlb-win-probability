"""Arm L and the walk-forward test: no season may learn from itself or later ones."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import arms  # noqa: E402
import walk_forward as wf  # noqa: E402


def test_each_season_trains_only_on_earlier_seasons_and_never_2025_or_2026():
    assert list(wf.FOLDS) == [2022, 2023, 2024]
    for season, train in wf.FOLDS.items():
        assert max(train) < season


def test_logistic_fills_blanks_from_training_data_only():
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"x": rng.normal(5, 1, 400), "home_win": rng.integers(0, 2, 400)})
    model = arms.fit(train, ["x"], "logistic")
    blank = model.predict_proba(pd.DataFrame({"x": [np.nan, 1000.0]}))[0, 1]
    at_median = model.predict_proba(pd.DataFrame({"x": [train["x"].median()]}))[0, 1]
    assert blank == at_median
