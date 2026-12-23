"""Box score parsing (analysis/v2/box_scores.py). No network."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "v2"))

import box_scores  # noqa: E402


def _player(pid, order=None, batting=None, pitching=None):
    p = {"person": {"id": pid}, "position": {"abbreviation": "OF"}, "allPositions": [],
         "stats": {"batting": batting or {}, "pitching": pitching or {}}}
    return p | ({"battingOrder": order} if order else {})


SIDE = {
    "battingOrder": [2],  # the substitute, who finished the game
    "pitchers": [11, 10],
    "players": {
        "ID1": _player(1, "300", {"plateAppearances": 2, "hits": 1}),
        "ID2": _player(2, "301", {"plateAppearances": 1}),
        "ID10": _player(10, pitching={"outs": 3}),
        "ID11": _player(11, pitching={"outs": 24, "strikeOuts": 9}),
        "ID99": _player(99),  # never left the bench
    },
}


def _rows():
    return {r["player_id"]: r for r in box_scores.parse_side(SIDE, 7, "NYY", True)}


def test_starter_is_told_apart_from_the_substitute_in_the_same_slot():
    rows = _rows()
    assert (rows[1]["lineup_slot"], rows[1]["started_lineup"]) == (3, True)
    assert (rows[2]["lineup_slot"], rows[2]["started_lineup"]) == (3, False)


def test_pitching_order_and_counts():
    rows = _rows()
    assert rows[11]["pitch_order"] == 1 and rows[10]["pitch_order"] == 2
    assert rows[11]["p_so"] == 9 and rows[11]["b_pa"] == 0
    assert rows[1]["pitch_order"] == 0 and rows[1]["b_h"] == 1


def test_players_who_did_not_play_are_left_out():
    assert 99 not in _rows()
