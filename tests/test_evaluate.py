"""Checks on the step 6 statistics in analysis/evaluate_2025.py."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import evaluate_2025 as ev  # noqa: E402

RNG = np.random.default_rng(0)


def test_calibration_slope_recovers_known_overconfidence():
    truth = RNG.normal(0, .6, 200_000)
    y = RNG.random(truth.size) < 1 / (1 + np.exp(-truth))
    intercept, slope = ev.calibration(1 / (1 + np.exp(-2 * truth)), y, np.ones(truth.size))
    assert slope == pytest.approx(.5, abs=.02)     # logits twice too extreme
    assert intercept == pytest.approx(0, abs=.02)


def test_weights_act_like_repeated_rows():
    p, y, w = RNG.uniform(.2, .8, 50), RNG.integers(0, 2, 50), RNG.integers(0, 3, 50)
    np.testing.assert_allclose(ev.calibration(p, y, w),
                               ev.calibration(np.repeat(p, w), np.repeat(y, w), np.ones(w.sum())), rtol=1e-6)


def test_flagging_rule_is_ev_above_twenty_percent_on_either_side():
    p, market = np.array([.61, .59, .40, .45]), np.array([.50, .50, .55, .50])
    home, away = ev.flags(p, market)
    assert home.tolist() == [True, False, False, False]    # .61/.50 > 1.2
    assert away.tolist() == [False, False, True, False]    # .60/.45 > 1.2


def test_overconfidence_is_measured_on_the_flagged_side():
    p, market, y = np.array([.70, .30]), np.array([.50, .50]), np.array([0, 0])
    r = ev.flagged_summary(p, market, y, np.ones(2))
    assert r["mean_prob"] == pytest.approx(.70)            # home .70 and away .70
    assert r["win_rate"] == pytest.approx(.5)              # home lost, away won
    assert r["overconfidence"] == pytest.approx(.20)


def test_monthly_blend_ignores_results_from_the_same_month_on():
    n = 600
    month = np.repeat([4, 5, 6, 7, 8, 9], n // 6)
    p, m, y = RNG.uniform(.3, .7, n), RNG.uniform(.3, .7, n), RNG.integers(0, 2, n)
    before = ev.monthly_blend(p, m, y, month, np.ones(n))
    changed = np.where(month >= 7, 1 - y, y)
    after = ev.monthly_blend(p, m, changed, month, np.ones(n))
    assert np.isnan(before[month < 6]).all()
    np.testing.assert_array_equal(before[(month == 6) | (month == 7)], after[(month == 6) | (month == 7)])
    assert not np.allclose(before[month == 8], after[month == 8])


def test_bootstrap_resamples_whole_days():
    day = np.array([0, 0, 0, 1, 1, 2])
    for w in ev.day_weights(day, 20):
        assert len(set(w[:3])) == 1 and w[3] == w[4]
        assert w[0] + w[3] + w[5] == 3
