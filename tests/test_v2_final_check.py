"""Checks on the one-time 2025 check (analysis/v2/final_check.py). None of them score 2025."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "v2"))

import final_check  # noqa: E402


@pytest.mark.parametrize("raw, lo, expected", [
    (-0.001, -0.004, "fail"), (0.0, -0.002, "fail"),
    (0.002, -0.001, "pass: suggestive"), (0.005, 0.001, "pass: v2 beat L")])
def test_verdict_follows_the_recipe(raw, lo, expected):
    assert final_check.verdict({"lo": lo}, raw) == expected


def test_it_refuses_a_second_run(tmp_path, monkeypatch):
    done = tmp_path / "results_2025.json"
    done.write_text("{}")
    monkeypatch.setattr(final_check, "OUT", done)
    monkeypatch.setattr(final_check, "score", lambda season: pytest.fail("scored 2025 again"))
    with pytest.raises(SystemExit, match="already"):
        final_check.final()


def test_market_comparison_runs_on_made_up_predictions():
    games = pd.read_csv(final_check.HERE.parent / "kalshi_2025.csv").query("status == 'ok'").head(50)
    pred = pd.DataFrame({"game_pk": games["game_pk"], "game_date": games["first_pitch_utc"].str[:10],
                         "home_win": [0, 1] * 25, "p_constant": 0.53, "p_L": 0.5, "p_v2": games["market_home"]})
    out = final_check.against_market(pred)
    assert out["n_games"] == 50
    assert out["share_of_constant_to_market_gap_closed"]["v2"] == 1
    assert out["market_over_v2"]["est"] == 0
