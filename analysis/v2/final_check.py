"""PLAN_V2 step 7: score v2.0 on 2025, once. The rules are in RECIPE_V2.0.md.

Rehearse on 2024, which must reproduce core_predictions.csv. Writes nothing:
    python3 analysis/v2/final_check.py
The real run, only after everything is committed:
    python3 analysis/v2/final_check.py --final
Output: analysis/v2/results_2025.json
        analysis/v2/predictions_2025.csv, one row per game
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

import core
import ratings
from baseline import gain, game_loss

HERE = core.HERE
OUT, PREDICTIONS = HERE / "results_2025.json", HERE / "predictions_2025.csv"


def verdict(v2_over_l: dict, raw_gain: float) -> str:
    if raw_gain <= 0:
        return "fail"
    return "pass: v2 beat L" if v2_over_l["lo"] > 0 else "pass: suggestive"


def against_market(pred: pd.DataFrame) -> dict:
    prices = pd.read_csv(HERE.parent / "kalshi_2025.csv")
    g = pred.merge(prices.loc[prices["status"] == "ok", ["game_pk", "market_home"]], on="game_pk", validate="one_to_one")
    y, day = g["home_win"], g["game_date"]
    loss = {n: float(game_loss(g[c], y).mean()) for n, c in
            (("constant", "p_constant"), ("L", "p_L"), ("v2", "p_v2"), ("market", "market_home"))}
    gap = loss["constant"] - loss["market"]
    return {"n_games": len(g), "log_loss": {n: round(v, 5) for n, v in loss.items()},
            "market_over_v2": gain(g["p_v2"], g["market_home"], y, day),
            "v2_over_L": gain(g["p_L"], g["p_v2"], y, day),
            "share_of_constant_to_market_gap_closed": {n: round((loss["constant"] - loss[n]) / gap, 3) for n in ("L", "v2")}}


def score(season: int) -> tuple[pd.DataFrame, dict]:
    history = [s for s in [*ratings.HISTORY, 2025] if s <= season]
    rated, constants = ratings.fold(*ratings.load_history(history), season)
    now = rated.loc[rated["season"] == season, ["game_pk"]].copy()
    now["p_v2"], weights = core.predict_season(rated, season, core.CORE)
    for c in core.CORE:
        now[f"p_without_{c}"], _ = core.predict_season(rated, season, [x for x in core.CORE if x != c])
    base = pd.read_csv(HERE / "baseline_predictions.csv")
    pred = base[base["season"] == season].merge(now, on="game_pk", how="outer", validate="one_to_one", indicator=True)
    if (pred["_merge"] != "both").any():
        raise RuntimeError("v2 and arm L were not scored on the same games")
    pred = pred.drop(columns="_merge").round(6).sort_values(["game_date", "game_pk"], ignore_index=True)
    result = {"constants": constants, "weights_per_standard_deviation": weights, "all_games": core.summary(pred)}
    month = pred["game_date"].str[5:7].replace({"03": "04", "10": "09"})  # as in core.py
    result["by_month"] = {m: {"n_games": len(g), "v2_over_L": gain(g["p_L"], g["p_v2"], g["home_win"], g["game_date"])}
                          for m, g in pred.groupby(month)}
    raw = float((game_loss(pred["p_L"], pred["home_win"]) - game_loss(pred["p_v2"], pred["home_win"])).mean())
    return pred, {"verdict": verdict(result["all_games"]["v2_over_L"], raw)} | result


def rehearse() -> None:
    pred, result = score(2024)
    saved = pd.read_csv(HERE / "core_predictions.csv").set_index("game_pk")
    for c in [c for c in pred if c.startswith("p_")]:
        if not np.allclose(pred[c], pred["game_pk"].map(saved[c]), rtol=0, atol=1.5e-6):
            raise RuntimeError(f"{c} does not reproduce core_predictions.csv")
    print(json.dumps(result, indent=1))
    print("Rehearsal on 2024 reproduces core_predictions.csv. Nothing written.")


def final() -> None:
    def git(*args):
        return subprocess.run(["git", *args], cwd=HERE, check=True, capture_output=True, text=True).stdout.strip()
    if OUT.exists() or PREDICTIONS.exists():
        raise SystemExit("2025 has already been scored. It is scored once.")
    if git("status", "--porcelain", "--", str(HERE.parent)):
        raise SystemExit("Commit everything in analysis/ first.")
    pred, result = score(2025)
    pred.to_csv(PREDICTIONS, index=False)
    result = {"recipe_commit": git("rev-parse", "HEAD")} | result | {"kalshi_games": against_market(pred)}
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    final() if sys.argv[1:] == ["--final"] else rehearse()
