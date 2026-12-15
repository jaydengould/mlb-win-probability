"""The market price must come from the hour before first pitch, never after T-5."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import kalshi_prices as kp  # noqa: E402

FP = 1_750_000_000


def _candle(minutes_before, bid, ask):
    return {"end_period_ts": FP - minutes_before * 60,
            "yes_bid": {"close": str(bid)}, "yes_ask": {"close": str(ask)}}


def test_uses_last_quote_at_or_before_five_minutes_to_first_pitch():
    candles = [_candle(30, .40, .42), _candle(5, .50, .52), _candle(4, .90, .92), _candle(-10, .98, .99)]
    assert kp.pregame_mid(candles, FP) == pytest.approx(.51)


def test_no_quote_in_the_final_hour_gives_none():
    assert kp.pregame_mid([_candle(61, .40, .42)], FP) is None
    assert kp.pregame_mid([_candle(3, .40, .42)], FP) is None


def test_empty_order_book_is_not_a_quote():
    assert kp.pregame_mid([_candle(10, 0, 1)], FP) is None


def test_home_probability_is_normalized_across_both_markets():
    assert kp.home_prob(.56, .46) == pytest.approx(.56 / 1.02)
