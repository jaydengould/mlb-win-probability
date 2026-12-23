"""PLAN_V2 step 4: the four core ratings in a small model, against arm L.

Logistic regression on starter, bullpen, expected lineup and team strength, each home
minus away. Each season is scored by a model fit on earlier seasons only. Settings were
fixed in the plan, and nothing is chosen here. The real lineups (step 6) and 2025
(step 7) are not used.

Run from the repo root:  python analysis/v2/core.py
Output: analysis/v2/results_core.json
        analysis/v2/core_predictions.csv, one row per game
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import ratings
from baseline import DEVELOPMENT, ev, gain, game_loss

HERE = Path(__file__).resolve().parent
CORE = ["d_starter", "d_bullpen", "d_lineup", "d_team"]
GROUPS = {"2017-2024": DEVELOPMENT, "2022-2024": [2022, 2023, 2024]} | {str(s): [s] for s in DEVELOPMENT}


def fit(train: pd.DataFrame, inputs: list[str]):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0)).fit(train[inputs], train["home_win"])


def predict_season(rated: pd.DataFrame, season: int, inputs: list[str]) -> tuple[np.ndarray, dict]:
    """(home win probability for each of the season's games, the model's weights)."""
    model = fit(rated[rated["season"] < season], inputs)
    weights = dict(zip(inputs, model[-1].coef_[0].round(4).tolist()), home=round(float(model[-1].intercept_[0]), 4))
    return model.predict_proba(rated.loc[rated["season"] == season, inputs])[:, 1], weights


def summary(g: pd.DataFrame) -> dict:
    y, day = g["home_win"], g["game_date"]
    out = {"n_games": len(g)}
    for name in ("constant", "L", "v2"):
        p = ev.clip(g[f"p_{name}"].to_numpy())
        out[name] = {"log_loss": round(float(game_loss(p, y).mean()), 5),
                     "brier": round(float(np.mean((p - y) ** 2)), 5)}
        if name != "constant":
            out[name]["slope"] = round(float(ev.calibration(p, y.to_numpy(), np.ones(len(g)))[1]), 3)
    out["v2_over_L"] = gain(g["p_L"], g["p_v2"], y, day)
    out["v2_over_constant"] = gain(g["p_constant"], g["p_v2"], y, day)
    out["worth_of"] = {c: gain(g[f"p_without_{c}"], g["p_v2"], y, day) for c in CORE}
    return out


def main() -> None:
    base = pd.read_csv(HERE / "baseline_predictions.csv")
    parts, weights = [], {}
    for season, (rated, _) in ratings.all_folds().items():
        now = rated.loc[rated["season"] == season, ["game_pk"]].copy()
        now["p_v2"], weights[season] = predict_season(rated, season, CORE)
        for c in CORE:
            now[f"p_without_{c}"], _ = predict_season(rated, season, [x for x in CORE if x != c])
        parts.append(now)
    pred = base[base["season"].isin(DEVELOPMENT)].merge(
        pd.concat(parts), on="game_pk", how="outer", validate="one_to_one", indicator=True)
    if (pred["_merge"] != "both").any():
        raise RuntimeError("v2 and arm L were not scored on the same games")
    pred = pred.drop(columns="_merge").round(6).sort_values(["game_date", "game_pk"], ignore_index=True)

    result = {"weights_per_standard_deviation": weights}
    for name, seasons in GROUPS.items():
        result[name] = summary(pred[pred["season"].isin(seasons)])
    month = pred["game_date"].str[5:7].replace({"03": "04", "10": "09"})  # few games in March and October
    result["by_month"] = {m: {"n_games": len(g), "v2_over_L": gain(g["p_L"], g["p_v2"], g["home_win"], g["game_date"])}
                          for m, g in pred.groupby(month)}
    pred.to_csv(HERE / "core_predictions.csv", index=False)
    (HERE / "results_core.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
