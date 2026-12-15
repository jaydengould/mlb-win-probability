"""Grade the published edge history against real results and persist the summary.

Reads every outputs/edges_*.csv, joins real final scores, and writes
models/live_grading.json so the README can cite a file instead of
hard-coded numbers.

Usage:
    python scripts/grade_live.py
"""
import json
from datetime import date

import pandas as pd

from mlb_win_probability import config
from mlb_win_probability.backtest import compute_summary, grade_live_edges

OUT_PATH = config.MODELS_DIR / "live_grading.json"


def _day_clustered_se(x: pd.Series, days: pd.Series) -> float | None:
    """Standard error of mean(x), treating bets on the same day as one cluster.

    Same formula as statsmodels OLS(x, const) with cov_type="cluster":
    sqrt(G/(G-1) * sum over days of (sum of residuals that day)^2) / n.
    """
    g = days.nunique()
    if g < 2:
        return None
    resid = x - x.mean()
    meat = (resid.groupby(days.values).sum() ** 2).sum()
    return round(float((g / (g - 1) * meat) ** 0.5 / len(x)), 4)


def _summarize(bets: pd.DataFrame) -> dict:
    """Summary block for one slice of graded bets."""
    s = compute_summary(bets)
    ret = bets["pnl"] / 100.0  # per-unit return; grade_live_edges uses unit=100
    miss = bets["won"].astype(float) - bets["model_prob"]
    return {
        "n_bets": s["n_bets"],
        "date_range": (
            [str(bets["game_date"].min()), str(bets["game_date"].max())]
            if not bets.empty
            else None
        ),
        "win_rate": s["win_rate"],
        "roi": s["roi_pct"],
        "sharpe": s["sharpe_ratio"],
        "max_drawdown": s["max_drawdown"],
        "mean_model_prob_on_flagged_bets": (
            round(float(bets["model_prob"].mean()), 4) if not bets.empty else None
        ),
        # Same quantity as win_rate, named for the calibration comparison it
        # anchors: mean predicted probability vs. the rate actually realized.
        "realized_win_rate": s["win_rate"],
        # Bets on the same day share news, weather and line moves, so they are
        # not independent. Cluster by day; the day count is the effective n.
        "n_days": int(bets["game_date"].nunique()),
        "roi_se_day_clustered": (
            _day_clustered_se(ret, bets["game_date"]) if not bets.empty else None
        ),
        "calibration_gap": round(float(miss.mean()), 4) if not bets.empty else None,
        "calibration_gap_se_day_clustered": (
            _day_clustered_se(miss, bets["game_date"]) if not bets.empty else None
        ),
    }


def main() -> dict:
    graded = grade_live_edges()
    result = {
        "generated_on": date.today().isoformat(),
        "source": "outputs/edges_*.csv graded against final scores from data/raw/historical_*.csv",
        "all": _summarize(graded),
        "high_confidence": _summarize(graded[graded["high_confidence"]]),
    }
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"\nWritten to {OUT_PATH}")
    return result


if __name__ == "__main__":
    config.setup_logging()
    main()
