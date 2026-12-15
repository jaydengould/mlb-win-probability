import importlib.util
from pathlib import Path

import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "grade_live", Path(__file__).resolve().parents[1] / "scripts" / "grade_live.py"
)
grade_live = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(grade_live)


def test_day_clustered_se_hand_computed():
    # residuals +.5,+.5 on day a and -.5,-.5 on day b -> day sums 1, -1
    # se = sqrt(G/(G-1) * (1^2 + 1^2)) / n = sqrt(2 * 2) / 4 = 0.5
    x = pd.Series([1.0, 1.0, 0.0, 0.0])
    days = pd.Series(["a", "a", "b", "b"])
    assert grade_live._day_clustered_se(x, days) == 0.5


def test_day_clustered_se_needs_two_days():
    assert grade_live._day_clustered_se(pd.Series([1.0, 0.0]), pd.Series(["a", "a"])) is None
