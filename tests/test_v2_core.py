"""Checks on v2's core model (analysis/v2/core.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "v2"))

import core  # noqa: E402


def _rated(n=600):
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.normal(size=(n, 4)), columns=core.CORE)
    d["season"] = np.repeat([2021, 2022, 2023], n // 3)
    d["home_win"] = (d["d_team"] + rng.normal(size=n) > 0).astype(int)
    return d


def test_a_season_is_never_scored_with_its_own_or_later_results():
    rated = _rated()
    changed = rated.copy()
    changed.loc[changed["season"] >= 2022, "home_win"] = 1 - changed["home_win"]
    before, _ = core.predict_season(rated, 2022, core.CORE)
    after, _ = core.predict_season(changed, 2022, core.CORE)
    assert np.allclose(before, after, rtol=0, atol=1e-12)  # rounding only


def test_better_home_team_gets_a_higher_chance():
    p, weights = core.predict_season(_rated(), 2023, core.CORE)
    assert weights["d_team"] > 0
    assert len(p) == 200
