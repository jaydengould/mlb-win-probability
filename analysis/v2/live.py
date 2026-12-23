"""PLAN_V2 step 8: v2.0 as it runs in 2027 (design: DESIGN_LIVE.md).

Everything it reads and writes is in v2_live/, so a prediction can be rebuilt from the
repo alone. The morning script itself comes in the next step.
"""
import json

import numpy as np
import pandas as pd

import ratings

LIVE = ratings.HERE.parents[1] / "v2_live"
MODEL = LIVE / "model_v2.0.json"
HISTORY = LIVE / "history"
START_GAMES = HISTORY / "games_2014-2026.csv.gz"
START_BOX = HISTORY / "boxscores_2025-2026.csv.gz"
GAME_COLS = ["game_pk", "season", "game_date", "completed_on", "home_abbr", "away_abbr", "home_score", "away_score"]


def load_model() -> dict:
    return json.loads(MODEL.read_text())


def load_history() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(games, box), in the form ratings.rate expects."""
    games = pd.read_csv(START_GAMES, parse_dates=["game_date", "completed_on"])
    box = pd.read_csv(START_BOX)
    return games, box.merge(games[["game_pk", "season", "game_date", "completed_on", "home_abbr", "away_abbr"]],
                            on="game_pk", validate="many_to_one")


def home_win_chance(model: dict, rated: pd.DataFrame) -> np.ndarray:
    z = (rated[model["inputs"]].to_numpy(dtype=float) - model["mean"]) / model["spread"]
    return 1 / (1 + np.exp(-(z @ np.array(model["weights"]) + model["constant"])))
