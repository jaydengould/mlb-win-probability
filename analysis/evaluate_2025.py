"""Step 6: test causes (a) to (d) on 2025, as defined in analysis/PLAN.md.

Uncertainty: 2,000 bootstrap draws of whole days, 95% percentile intervals. Every
comparison uses the same draws for both arms. Nothing here uses 2026.

Run from the repo root:  python analysis/evaluate_2025.py
Output: analysis/results_2025.json
"""
import json

import numpy as np
import pandas as pd

from asof_stats import ROOT
from game_inputs import load_games
from mlb_win_probability.config import EV_THRESHOLD

ARMS = ["A", "B", "B_sig", "B_sp", "C"]
PAIRS = [("A", "B"), ("B", "B_sig"), ("B", "B_sp"), ("B_sp", "C")]
LIMIT, LOOSE_LIMIT = 0.01, 0.001
DRAWS, SEED = 2000, 20261215
TEST_MONTHS = (6, 7, 8, 9)
TRAIN_SEASONS = [2019, 2021, 2022, 2023, 2024]
OUT = ROOT / "analysis" / "results_2025.json"


def clip(p, limit=LIMIT):
    return np.clip(p, limit, 1 - limit)


def logit(p):
    return np.log(p / (1 - p))


def logistic(X, y, w):
    """Weighted logistic regression by Newton's method, no penalty."""
    X = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(X.shape[1])
    for _ in range(50):
        mu = 1 / (1 + np.exp(-X @ beta))
        step = np.linalg.solve((X * (w * mu * (1 - mu))[:, None]).T @ X, X.T @ (w * (y - mu)))
        beta += step
        if np.abs(step).max() < 1e-9:
            return beta
    raise RuntimeError("logistic regression did not converge")


def calibration(p, y, w):
    """(intercept, slope) of the outcome on logit(p). Slope below 1 means too extreme."""
    return logistic(logit(p)[:, None], y, w)


def log_loss(p, y, w):
    return np.average(-np.where(y == 1, np.log(p), np.log(1 - p)), weights=w)


def flags(p, market):
    """Home side flagged, away side flagged: EV = p_model / p_market - 1 above the live threshold."""
    return p / market - 1 > EV_THRESHOLD, (1 - p) / (1 - market) - 1 > EV_THRESHOLD


def flagged_summary(p, market, y, w, blend=None):
    home, away = flags(p, market)
    side_w = np.concatenate([w[home], w[away]])
    mean = lambda x: np.average(np.concatenate([x[home], 1 - x[away]]), weights=side_w)  # noqa: E731
    out = {"n": int(home.sum() + away.sum()), "mean_prob": mean(p), "win_rate": mean(y)}
    out["overconfidence"] = out["mean_prob"] - out["win_rate"]
    if blend is not None:
        out["mean_blend"] = mean(blend)
        out["selection_benchmark"] = out["mean_prob"] - out["mean_blend"]
        out["beyond_selection"] = out["mean_blend"] - out["win_rate"]
    return out


def monthly_blend(p, market, y, month, w):
    """Amendment 3: each test month's blend is fit on 2025 games before that month."""
    X = np.column_stack([logit(market), logit(p)])
    out = np.full(len(p), np.nan)
    for m in TEST_MONTHS:
        past, now = month < m, month == m
        beta = logistic(X[past], y[past], w[past])
        out[now] = clip(1 / (1 + np.exp(-(beta[0] + X[now] @ beta[1:]))))
    return out


def day_weights(day, draws):
    """Yield each game's weight: how many times its day was drawn."""
    rng = np.random.default_rng(SEED)
    codes, n = pd.factorize(day)[0], len(set(day))
    for _ in range(draws):
        yield np.bincount(rng.integers(0, n, n), minlength=n)[codes]


def intervals(stat, w_iter, n):
    """Point estimates plus 95% intervals for stat(weights) -> {name: value}."""
    point = stat(np.ones(n))
    draws = pd.DataFrame([stat(w.astype(float)) for w in w_iter])
    lo, hi = draws.quantile(.025), draws.quantile(.975)
    return {k: {"est": round(float(v), 4), "lo": round(float(lo[k]), 4), "hi": round(float(hi[k]), 4)}
            for k, v in point.items()}


def all_games_stats(df, base_rate, arms=ARMS, pairs=PAIRS):
    y = df["home_win"].to_numpy()
    P = {a: clip(df[f"p_{a}"].to_numpy()) for a in arms}
    loose = {a: clip(df[f"p_{a}"].to_numpy(), LOOSE_LIMIT) for a in arms}

    def stat(w):
        s = {"constant.log_loss": log_loss(np.full(len(y), base_rate), y, w),
             "constant.brier": np.average((base_rate - y) ** 2, weights=w)}
        for a, p in P.items():
            s[f"{a}.log_loss"], s[f"{a}.brier"] = log_loss(p, y, w), np.average((p - y) ** 2, weights=w)
            s[f"{a}.log_loss_loose"] = log_loss(loose[a], y, w)
            s[f"{a}.mean_minus_realized"] = np.average(p - y, weights=w)
            s[f"{a}.intercept"], s[f"{a}.slope"] = calibration(p, y, w)
            s[f"{a}.log_loss_vs_constant"] = s[f"{a}.log_loss"] - s["constant.log_loss"]
        for worse, better in pairs:
            pair = f"{worse}_to_{better}"
            # Positive means the second arm is better.
            s[f"{pair}.slope_closer_to_1"] = abs(s[f"{worse}.slope"] - 1) - abs(s[f"{better}.slope"] - 1)
            for m in ("log_loss", "log_loss_loose"):
                s[f"{pair}.{m}_gain"] = s[f"{worse}.{m}"] - s[f"{better}.{m}"]
        return s

    return intervals(stat, day_weights(df["game_date"], DRAWS), len(df))


def flagged_stats(df, arms=ARMS, pairs=PAIRS):
    y, market = df["home_win"].to_numpy(), clip(df["market_home"].to_numpy())
    P = {a: clip(df[f"p_{a}"].to_numpy()) for a in arms}

    def stat(w):
        s = {}
        for a, p in P.items():
            s |= {f"{a}.{k}": v for k, v in flagged_summary(p, market, y, w).items() if k != "n"}
        for worse, better in pairs:
            s[f"{worse}_to_{better}.overconfidence_drop"] = (
                s[f"{worse}.overconfidence"] - s[f"{better}.overconfidence"])
        return s

    out = intervals(stat, day_weights(df["game_date"], DRAWS), len(df))
    counts = {a: flagged_summary(p, market, y, np.ones(len(y)))["n"] for a, p in P.items()}
    return {"n_flagged": counts} | out


def winners_curse(df, arm="B"):
    """Cause (a), June to September. The blend is refit inside every bootstrap draw."""
    p, market = clip(df[f"p_{arm}"].to_numpy()), clip(df["market_home"].to_numpy())
    y, month = df["home_win"].to_numpy(), df["game_date"].str[5:7].astype(int).to_numpy()
    test = np.isin(month, TEST_MONTHS)

    def stat(w):
        blend = monthly_blend(p, market, y, month, w)
        s = flagged_summary(p[test], market[test], y[test], w[test], blend[test])
        return {k: v for k, v in s.items() if k != "n"} | {"all_games_slope": calibration(p[test], y[test], w[test])[1]}

    n = flagged_summary(p[test], market[test], y[test], np.ones(test.sum()))["n"]
    return {"n_games": int(test.sum()), "n_flagged": n} | intervals(stat, day_weights(df["game_date"], DRAWS), len(df))


def flagged_rows(df, arm):
    """One row per flagged side, for the month and level breakdowns."""
    p, market, y = clip(df[f"p_{arm}"].to_numpy()), clip(df["market_home"].to_numpy()), df["home_win"].to_numpy()
    home, away = flags(p, market)
    month = df["game_date"].str[5:7]
    return pd.concat([pd.DataFrame({"month": month[home], "prob": p[home], "won": y[home]}),
                      pd.DataFrame({"month": month[away], "prob": 1 - p[away], "won": 1 - y[away]})])


def breakdown(rows, by):
    g = rows.groupby(by).agg(n=("won", "size"), mean_prob=("prob", "mean"), win_rate=("won", "mean"))
    g["overconfidence"] = g["mean_prob"] - g["win_rate"]
    return g.round(4).reset_index().to_dict("records")


def main() -> None:
    preds = pd.read_csv(ROOT / "analysis" / "predictions_2025.csv")
    shared = preds[preds["shared"]].reset_index(drop=True)
    prices = pd.read_csv(ROOT / "analysis" / "kalshi_2025.csv")
    market = shared.merge(prices.loc[prices["status"] == "ok", ["game_pk", "market_home"]], on="game_pk")
    base_rate = pd.concat([load_games(s)["home_win"] for s in TRAIN_SEASONS]).mean()

    b = flagged_rows(market, "B")
    b["level"] = b["prob"].round(3)
    result = {
        "n_all_games": len(shared), "n_market_games": len(market), "n_days": shared["game_date"].nunique(),
        "constant": round(float(base_rate), 4),
        "all_games": all_games_stats(shared, base_rate),
        "flagged": flagged_stats(market),
        "winners_curse_B_jun_sep": winners_curse(market),
        "arm_A_flagged_by_month": breakdown(flagged_rows(market, "A"), "month"),
        "arm_B_flagged_by_level": breakdown(b, "level"),
    }
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
