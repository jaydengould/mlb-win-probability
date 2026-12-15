"""README chart: how much each forecast improved on a constant guess in 2026.

Reads the committed 2026 predictions and Kalshi prices. The model and market
scores must match analysis/results_2026.json, or the script stops. The 95%
intervals resample whole days, as in evaluate_2025.py.

Run from the repo root:  python analysis/main_chart.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import evaluate_2025 as ev
import step7

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"


def gains() -> dict:
    games = step7.with_market(pd.read_csv(step7.ANALYSIS / "predictions_2026.csv"), 2026)
    dev = step7.with_market(pd.read_csv(step7.ANALYSIS / "predictions_2025.csv"), 2025)
    published = json.loads(step7.OUT.read_text())["blends"]
    y, rate = games["home_win"].to_numpy(), step7.base_rate()
    forecasts = {"market": ev.clip(games["market_home"].to_numpy()),
                 **{a: ev.clip(games[f"p_{a}"].to_numpy()) for a in ("A", "C", "L")},
                 "blend_L": step7.apply_blend(games, "L", step7.fit_blend(dev, "L"))}
    ones = np.ones(len(y))
    for name, (arm, key) in {"market": ("L", "market"), "C": ("C", "model"), "L": ("L", "model"),
                             "blend_L": ("L", "blend")}.items():
        if round(ev.log_loss(forecasts[name], y, ones), 4) != published[arm]["test"][f"{key}.log_loss"]["est"]:
            raise RuntimeError(f"{name} does not match results_2026.json")

    def stat(w):
        constant = ev.log_loss(np.full(len(y), rate), y, w)
        s = {k: constant - ev.log_loss(p, y, w) for k, p in forecasts.items()}
        return s | {f"market_minus_{a}": s["market"] - s[a] for a in ("A", "C", "L")}

    return {"n": len(y)} | ev.intervals(stat, ev.day_weights(games["game_date"], ev.DRAWS), len(y))


def main() -> None:
    g = gains()
    print(json.dumps(g, indent=1))
    rows = [("market", "Kalshi price alone", ORANGE),
            ("blend_L", "Kalshi price blended\nwith simple model", ORANGE),
            ("L", "Simple model\n(logistic regression)", BLUE),
            ("C", "Original model, known\ndata problems fixed", BLUE),
            ("A", "Original model, recreated", BLUE)]
    fig, ax = plt.subplots(figsize=(8.6, 4.5), layout="constrained")
    plt.rcParams["font.family"] = "sans-serif"
    ax.axvline(0, color=AXIS, lw=1.5, zorder=1)
    for i, (key, _, color) in enumerate(rows):
        v = {k: 1000 * x for k, x in g[key].items()}
        ax.plot([v["lo"], v["hi"]], [i, i], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(v["est"], i, "o", color=color, ms=10, mec="white", mew=2, zorder=3)
        ax.annotate(f"{v['est']:+.1f}".replace("-", "−"), (v["est"], i), (0, 10),
                    textcoords="offset points", ha="center", color=INK, fontsize=10)
    ax.set_yticks(range(len(rows)), [label for _, label, _ in rows], color=INK, fontsize=10.5)
    ax.set_ylim(len(rows) - .5, -.75)
    ax.set_xlabel("Improvement over guessing the same home-win chance every game\n"
                  "(log loss x 1,000, right is better, lines are 95% intervals)", color=MUTED, fontsize=9.5)
    ax.tick_params(axis="x", colors=MUTED, length=0)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.annotate("worse than guessing", (0, -.62), (-8, 0), textcoords="offset points", ha="right",
                va="center", color=MUTED, fontsize=9)
    ax.annotate("better", (0, -.62), (8, 0), textcoords="offset points", ha="left", va="center",
                color=MUTED, fontsize=9)
    fig.suptitle(f"The market price beat every version of my model\n{g['n']:,} MLB games, 2026",
                 x=.01, ha="left", color=INK, fontsize=13)
    fig.savefig(step7.ANALYSIS / "main_chart.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
