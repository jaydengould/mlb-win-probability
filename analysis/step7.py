"""Step 7: score 2026 once. Model vs market vs blend, plus the 2026 checks in PLAN.md.

    python analysis/step7.py --trial        2025 only: blend fit through June, scored from July.
                                            Checks that the code runs; prints no estimates.
    python analysis/step7.py --score-2026   the single 2026 scoring. Refuses to run twice.

Arms stay trained on 2019 and 2021 to 2024. Blends are fit on 2025 and not refit.
Output: analysis/predictions_2026.csv and analysis/results_2026.json
"""
import json
import sys

import numpy as np
import pandas as pd

import arms
import evaluate_2025 as ev
from asof_stats import ROOT
from game_inputs import load_games

ANALYSIS = ROOT / "analysis"
OUT = ANALYSIS / "results_2026.json"
ALL_ARMS = [*ev.ARMS, "L"]
PAIRS = [*ev.PAIRS, ("C", "L")]
BLEND_ARMS = ["B", "C", "L"]  # B is the headline, C and L are secondary
LIVE_DATES = ("2026-05-19", "2026-09-27")


def _xy(df, arm):
    return ev.clip(df[f"p_{arm}"].to_numpy()), ev.clip(df["market_home"].to_numpy()), df["home_win"].to_numpy()


def fit_blend(df, arm, w=None):
    """(constant, market weight, model weight) on the logit scale."""
    p, market, y = _xy(df, arm)
    X = np.column_stack([ev.logit(market), ev.logit(p)])
    return ev.logistic(X, y, np.ones(len(df)) if w is None else w)


def apply_blend(df, arm, beta):
    p, market, _ = _xy(df, arm)
    return ev.clip(1 / (1 + np.exp(-(beta[0] + beta[1] * ev.logit(market) + beta[2] * ev.logit(p)))))


def weight_intervals(df, arm, draws):
    names = ("constant", "w_market", "w_model")
    return ev.intervals(lambda w: dict(zip(names, fit_blend(df, arm, w))),
                        ev.day_weights(df["game_date"], draws), len(df))


def score_blend(df, arm, beta, base_rate, draws):
    """Constant, model, market and blend on the same games, with the blend held fixed."""
    p, market, y = _xy(df, arm)
    preds = {"constant": np.full(len(df), base_rate), "model": p, "market": market,
             "blend": apply_blend(df, arm, beta)}

    def stat(w):
        s = {}
        for name, q in preds.items():
            s[f"{name}.log_loss"] = ev.log_loss(q, y, w)
            s[f"{name}.brier"] = np.average((q - y) ** 2, weights=w)
        for m in ("log_loss", "brier"):  # positive means the blend is better
            s[f"blend_vs_market.{m}_gain"] = s[f"market.{m}"] - s[f"blend.{m}"]
            s[f"blend_vs_model.{m}_gain"] = s[f"model.{m}"] - s[f"blend.{m}"]
        return s

    return {"n_games": len(df)} | ev.intervals(stat, ev.day_weights(df["game_date"], draws), len(df))


def blend_report(dev, test, arm, base_rate, draws=ev.DRAWS):
    early, late = test[test["game_date"].str[5:7] < "07"], test[test["game_date"].str[5:7] >= "07"]
    report = {"weights_fit_on_dev": weight_intervals(dev, arm, draws),
              "test": score_blend(test, arm, fit_blend(dev, arm), base_rate, draws),
              "weights_refit_on_test": weight_intervals(test, arm, draws)}
    if len(early) and len(late):
        report["sensitivity_fit_through_june_score_from_july"] = score_blend(
            late, arm, fit_blend(early, arm), base_rate, draws)
    return report


def winners_curse(dev, test, arm="B", draws=ev.DRAWS):
    """Cause (a) with the blend fit on `dev`: the same quantities as on 2025."""
    p, market, y = _xy(test, arm)
    blend = apply_blend(test, arm, fit_blend(dev, arm))

    def stat(w):
        s = ev.flagged_summary(p, market, y, w, blend)
        return {k: v for k, v in s.items() if k != "n"} | {"all_games_slope": ev.calibration(p, y, w)[1]}

    return ev.intervals(stat, ev.day_weights(test["game_date"], draws), len(test))


def overlaps(a, b):
    return bool(a["lo"] <= b["hi"] and b["lo"] <= a["hi"])


def live_check(market):
    """Amendment 4, change 6: does arm A look like the live record?"""
    live = json.loads((ROOT / "models" / "live_grading.json").read_text())["all"]
    gap, se = -live["calibration_gap"], live["calibration_gap_se_day_clustered"]
    live_ci = {"est": round(gap, 4), "lo": round(gap - 1.96 * se, 4), "hi": round(gap + 1.96 * se, 4)}
    window = market[market["game_date"].between(*LIVE_DATES)]
    arm_a = ev.flagged_stats(window, ["A"], [])["A.overconfidence"]
    return {"live": live_ci, "arm_A": arm_a, "passes": overlaps(arm_a, live_ci)}


def with_market(preds, season):
    prices = pd.read_csv(ANALYSIS / f"kalshi_{season}.csv")
    shared = preds[preds["shared"]]
    return shared.merge(prices.loc[prices["status"] == "ok", ["game_pk", "market_home"]],
                        on="game_pk").reset_index(drop=True)


def arizona(preds, base_rate):
    """Arms C and L on the games v1 could never score (Amendment 1)."""
    games = preds[~preds["shared"]].reset_index(drop=True)
    return {"n_games": len(games)} | ev.all_games_stats(games, base_rate, ["C", "L"], [("C", "L")])


def base_rate():
    return float(pd.concat([load_games(s)["home_win"] for s in arms.TRAIN_SEASONS]).mean())


def report(preds, market, dev, rate):
    return {"all_games": ev.all_games_stats(preds[preds["shared"]].reset_index(drop=True), rate, ALL_ARMS, PAIRS),
            "flagged": ev.flagged_stats(market, ALL_ARMS, PAIRS),
            "winners_curse_B": winners_curse(dev, market),
            "arizona": arizona(preds, rate),
            "blends": {a: blend_report(dev, market, a, rate) for a in BLEND_ARMS}}


def _count_bad(node):
    if isinstance(node, dict):
        return sum(_count_bad(v) for v in node.values())
    return int(isinstance(node, float) and not np.isfinite(node))


def main(argv) -> None:
    if argv not in (["--trial"], ["--score-2026"]):
        raise SystemExit(__doc__)
    if argv == ["--score-2026"] and OUT.exists():
        raise SystemExit(f"{OUT.name} exists: 2026 has already been scored. It is scored once.")

    preds_2025 = pd.read_csv(ANALYSIS / "predictions_2025.csv")
    market_2025, rate = with_market(preds_2025, 2025), base_rate()

    if argv == ["--trial"]:
        july = "2025-07-01"
        result = report(preds_2025[preds_2025["game_date"] >= july],
                        market_2025[market_2025["game_date"] >= july].reset_index(drop=True),
                        market_2025[market_2025["game_date"] < july].reset_index(drop=True), rate)
        print(f"Trial finished. Sections: {list(result)}. Non-finite values: {_count_bad(result)}")
        return

    preds = arms.predict(2026)
    preds["game_date"] = preds["game_date"].astype(str)
    market = with_market(preds, 2026)
    result = {"n_games": len(preds), "n_shared": int(preds["shared"].sum()), "n_market_games": len(market),
              "live_check": live_check(market)} | report(preds, market, market_2025, rate)
    result["arizona_2025"] = arizona(preds_2025, rate)
    preds.to_csv(ANALYSIS / "predictions_2026.csv", index=False)
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
