"""Amendment 4, test 1 of cause (e): arm L against arm C on 2022, 2023 and 2024.

Each season is scored by models trained only on earlier seasons. Same games,
probability limits and day bootstrap as evaluate_2025.py. 2025 and 2026 are not used.

Run from the repo root:  python analysis/walk_forward.py
Output: analysis/results_walk_forward.json
"""
import json

import numpy as np
import pandas as pd

import arms
import evaluate_2025 as ev
import game_inputs as gi
from asof_stats import ROOT

FOLDS = {2022: [2019, 2021], 2023: [2019, 2021, 2022], 2024: [2019, 2021, 2022, 2023]}
OUT = ROOT / "analysis" / "results_walk_forward.json"


def score_folds() -> pd.DataFrame:
    rows = {s: gi.clean_rows(s) for s in sorted({*FOLDS, *FOLDS[2024]})}
    features = [c for c in arms.v1_rows(2019) if c not in arms.NON_FEATURE_COLS]
    out = []
    for season, train_seasons in FOLDS.items():
        train, test = pd.concat([rows[s] for s in train_seasons], ignore_index=True), rows[season]
        scored = test[["season", "game_date", "home_abbr", "away_abbr", "home_win"]].copy()
        scored["constant"] = train["home_win"].mean()
        for arm in ("C", "L"):
            scored[arm] = arms.fit(train, features, arms.METHOD[arm]).predict_proba(test[features])[:, 1]
        out.append(scored)
    df = pd.concat(out, ignore_index=True)
    return df[~df[["home_abbr", "away_abbr"]].eq("ARI").any(axis=1)].reset_index(drop=True)


def compare(df: pd.DataFrame) -> dict:
    y = df["home_win"].to_numpy()
    P = {a: ev.clip(df[a].to_numpy()) for a in ("C", "L")}
    loose = {a: ev.clip(df[a].to_numpy(), ev.LOOSE_LIMIT) for a in ("C", "L")}

    def stat(w):
        s = {"constant.log_loss": ev.log_loss(df["constant"].to_numpy(), y, w)}
        for a, p in P.items():
            s[f"{a}.log_loss"], s[f"{a}.slope"] = ev.log_loss(p, y, w), ev.calibration(p, y, w)[1]
            s[f"{a}.brier"] = np.average((p - y) ** 2, weights=w)
            s[f"{a}.log_loss_vs_constant"] = s[f"{a}.log_loss"] - s["constant.log_loss"]
        # Positive means L is better.
        s["C_to_L.log_loss_gain"] = s["C.log_loss"] - s["L.log_loss"]
        s["C_to_L.log_loss_loose_gain"] = ev.log_loss(loose["C"], y, w) - ev.log_loss(loose["L"], y, w)
        s["C_to_L.slope_closer_to_1"] = abs(s["C.slope"] - 1) - abs(s["L.slope"] - 1)
        return s

    return {"n_games": len(df)} | ev.intervals(stat, ev.day_weights(df["game_date"], ev.DRAWS), len(df))


def main() -> None:
    df = score_folds()
    result = {"pooled": compare(df)}
    for season in FOLDS:
        result[str(season)] = compare(df[df["season"] == season].reset_index(drop=True))
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    for name, r in result.items():
        print(f"== {name}: {r['n_games']} games")
        for k, v in r.items():
            if k != "n_games":
                print(f"  {k:30}{v['est']:8.4f} [{v['lo']:.4f}, {v['hi']:.4f}]")


if __name__ == "__main__":
    main()
