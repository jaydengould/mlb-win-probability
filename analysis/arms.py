"""Steps 5 and 6: train the six arms of analysis/PLAN.md and save a prediction for every 2025 game.

    arm    training team stats  training pitcher stats  Arizona/doubleheader bugs  calibration
    A      end of season        as v1 (2023-24 blank)   kept                       isotonic
    B      as of date           as v1 (2023-24 blank)   kept                       isotonic
    B_sig  as of date           as v1 (2023-24 blank)   kept                       sigmoid
    B_sp   as of date           as of date              kept                       isotonic
    C      as of date           as of date              fixed                      isotonic
    L      as of date           as of date              fixed                      none (logistic regression)

Every arm is scored on the same inputs (game_inputs.clean_rows). This script
prints coverage only, never accuracy: evaluation is step 6. 2026 is not touched.

Run from the repo root:  python analysis/arms.py
Output: analysis/predictions_2025.csv, one row per game.
"""
import json

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import game_inputs as gi
from asof_stats import ROOT
from mlb_win_probability import config
from mlb_win_probability.model import NON_FEATURE_COLS, TARGET_COL
from mlb_win_probability.training_data import _build_season

TRAIN_SEASONS = [2019, 2021, 2022, 2023, 2024]
SCORE_SEASON = 2025
OUT = ROOT / "analysis" / "predictions_2025.csv"
METHOD = {"A": "isotonic", "B": "isotonic", "B_sig": "sigmoid", "B_sp": "isotonic", "C": "isotonic",
          "L": "logistic"}


def v1_rows(season: int) -> pd.DataFrame:
    """v1's own training rows, bugs included."""
    df = _build_season(season)
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.date
    return df


def with_asof_team_stats(v1: pd.DataFrame, season: int) -> pd.DataFrame:
    team_cols = [c for c in v1 if c.startswith(("home_", "away_")) and c not in NON_FEATURE_COLS
                 and "_sp_" not in c and "_rolling_" not in c]
    return gi.attach_team_stats(v1.drop(columns=team_cols), season)


def with_asof_pitchers(rows: pd.DataFrame, season: int) -> pd.DataFrame:
    """Fill pitcher stats by looking each v1 row's starters up in the MLB schedule."""
    key = ["game_date", "home_abbr", "away_abbr", "home_score", "away_score"]
    starters = gi.load_listings(season).rename(columns={"listed_on": "game_date"})
    # Both games of a doubleheader can end with the same score; the key can't tell them apart.
    starters = starters.drop_duplicates(key)[[*key, "home_starter_id", "away_starter_id"]]
    rows = rows.drop(columns=[c for c in rows if "_sp_" in c])
    out = rows.merge(starters, on=key, how="left", validate="many_to_one", indicator=True)
    missing = int((out.pop("_merge") != "both").sum())
    if missing:
        raise RuntimeError(f"{season}: {missing} v1 rows not found in the MLB schedule")
    return gi.attach_pitchers(out, season)


def fit(train: pd.DataFrame, features: list[str], method: str):
    """v1's temporal_eval recipe: fit on 75%, calibrate on the other 25%.

    "logistic" is arm L instead: fixed settings from Amendment 4, fit on every row.
    """
    if method == "logistic":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.01, max_iter=5000)).fit(train[features], train[TARGET_COL])
    X_fit, X_val, y_fit, y_val = train_test_split(
        train[features], train[TARGET_COL], test_size=0.25, random_state=42, stratify=train[TARGET_COL])
    clf = XGBClassifier(n_estimators=config.XGB_N_ESTIMATORS, max_depth=config.XGB_MAX_DEPTH,
                        eval_metric="logloss", random_state=42)
    clf.fit(X_fit, y_fit)
    return CalibratedClassifierCV(FrozenEstimator(clf), method=method).fit(X_val, y_val)


def check_recipe_matches_v1(train: pd.DataFrame, features: list[str]) -> None:
    """Arm A on v1's own 2025 rows must give v1's published holdout log loss."""
    published = json.loads((config.MODELS_DIR / "temporal_eval_2025.json").read_text())
    test = v1_rows(SCORE_SEASON)
    ours = log_loss(test[TARGET_COL], fit(train, features, "isotonic").predict_proba(test[features])[:, 1])
    if len(train) != published["n_train"] or len(test) != published["n_test"] \
            or round(ours, 4) != published["log_loss"]:
        raise RuntimeError(f"v1 not reproduced: {len(train)} rows, log loss {ours:.4f}, "
                           f"published {published['n_train']}, {published['log_loss']}")
    print(f"v1 recipe reproduced: {len(train)} training rows, published 2025 log loss matches")


def train_arms() -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Each arm's training rows (2019 and 2021 to 2024 only) and the feature list."""
    parts = {"A": [], "B": [], "B_sp": [], "C": []}
    for season in TRAIN_SEASONS:
        v1 = v1_rows(season)
        fixed_team = with_asof_team_stats(v1, season)
        parts["A"].append(v1)
        parts["B"].append(fixed_team)
        parts["B_sp"].append(with_asof_pitchers(fixed_team, season))
        parts["C"].append(gi.clean_rows(season))
        print(f"built {season}")
    train = {arm: pd.concat(frames, ignore_index=True) for arm, frames in parts.items()}
    train["B_sig"], train["L"] = train["B"], train["C"]
    features = [c for c in train["A"] if c not in NON_FEATURE_COLS]
    check_recipe_matches_v1(train["A"], features)
    return train, features


def predict(season: int) -> pd.DataFrame:
    """Every arm's prediction for every game of a season after the training seasons."""
    train, features = train_arms()
    games = gi.clean_rows(season)
    out = games[["game_pk", "game_date", "home_abbr", "away_abbr", "doubleheader", "home_win"]].copy()
    # Arms are compared only on games v1 could have scored (Amendment 1).
    out["shared"] = ~games[["home_abbr", "away_abbr"]].eq("ARI").any(axis=1)
    for arm, method in METHOD.items():
        rows = train[arm]
        model = fit(rows, features, method)
        out[f"p_{arm}"] = model.predict_proba(games[features])[:, 1].round(6)
        print(f"{arm:6} {len(rows):6} training rows, home starter stats filled: "
              f"{rows['home_sp_era'].notna().mean():.0%}")
    print(f"{season}  {len(games):6} games scored, home starter stats filled: "
          f"{games['home_sp_era'].notna().mean():.0%}")
    if out.isna().any(axis=None) or out["game_pk"].duplicated().any():
        raise RuntimeError("Missing or duplicated predictions")
    return out.sort_values(["game_date", "game_pk"])


def main() -> None:
    out = predict(SCORE_SEASON)
    out.to_csv(OUT, index=False)
    print(f"Wrote {len(out)} games ({out['shared'].sum()} shared) to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
