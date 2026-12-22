"""Checks on the comparison used to judge v2 (analysis/v2/baseline.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "v2"))

import baseline  # noqa: E402


def test_gain_is_positive_when_new_is_better():
    y = np.array([1, 0] * 50)
    day = np.repeat(np.arange(20), 5)
    good, coin = np.where(y == 1, 0.6, 0.4), np.full(100, 0.5)
    g = baseline.gain(coin, good, y, day)
    assert g["est"] == pytest.approx(np.log(0.6 / 0.5), abs=1e-5)
    assert baseline.gain(good, coin, y, day)["est"] == -g["est"]


def test_se_resamples_days_not_games():
    # Ten identical games a day carry one day's worth of information, not ten.
    rng = np.random.default_rng(0)
    y_day = rng.integers(0, 2, 200)
    one = baseline.gain(np.full(200, 0.5), np.full(200, 0.6), y_day, np.arange(200))
    ten = baseline.gain(np.full(2000, 0.5), np.full(2000, 0.6), np.repeat(y_day, 10), np.repeat(np.arange(200), 10))
    assert ten["se"] == pytest.approx(one["se"], rel=0.01)


def test_extreme_probabilities_are_limited():
    assert baseline.game_loss([1.0], [0])[0] == pytest.approx(-np.log(0.01))
