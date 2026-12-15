"""Step 7: the blend is fit on one set of games and only applied to the other."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import step7  # noqa: E402


def _games(n, seed, model_matters=True, start="2025-05-01"):
    rng = np.random.default_rng(seed)
    market, model = rng.normal(0, .5, n), rng.normal(0, .5, n)
    truth = market + (.5 * model if model_matters else 0)
    sigmoid = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    days = pd.date_range(start, periods=100).strftime("%Y-%m-%d")
    return pd.DataFrame({"game_date": rng.choice(days, n), "market_home": sigmoid(market),
                         "p_B": sigmoid(model), "home_win": (rng.random(n) < sigmoid(truth)).astype(int)})


def test_blend_recovers_known_weights():
    _, w_market, w_model = step7.fit_blend(_games(100_000, 0), "B")
    assert w_market == pytest.approx(1, abs=.04)
    assert w_model == pytest.approx(.5, abs=.04)


def test_test_results_never_change_the_blend():
    dev, test = _games(2000, 1), _games(1000, 2, start="2026-05-01")
    flipped = test.assign(home_win=1 - test["home_win"])
    a, b = step7.blend_report(dev, test, "B", .53, 50), step7.blend_report(dev, flipped, "B", .53, 50)
    assert a["weights_fit_on_dev"] == b["weights_fit_on_dev"]
    assert a["test"] != b["test"]


def test_a_useless_model_gets_a_weight_near_zero():
    r = step7.blend_report(_games(4000, 3, False), _games(4000, 4, False), "B", .53, 200)
    w = r["weights_fit_on_dev"]["w_model"]
    assert w["lo"] < 0 < w["hi"]


def test_live_check_needs_overlapping_intervals():
    live = {"lo": .19, "hi": .27}
    assert step7.overlaps({"lo": .15, "hi": .20}, live)
    assert not step7.overlaps({"lo": .10, "hi": .18}, live)


def test_2026_cannot_be_scored_by_accident(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        step7.main([])
    done = tmp_path / "results_2026.json"
    done.write_text("{}")
    monkeypatch.setattr(step7, "OUT", done)
    with pytest.raises(SystemExit):
        step7.main(["--score-2026"])
