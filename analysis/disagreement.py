"""Do bigger model-vs-market disagreements win less? Uses only committed repo files.
Run from the repo root:  python analysis/disagreement.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

frames = [d.assign(game_date=f.stem[6:]) for f in sorted(Path("outputs").glob("edges_*.csv"))
          if not (d := pd.read_csv(f)).empty]
bets = pd.concat(frames, ignore_index=True)
res = pd.read_csv("data/raw/historical_2026.csv")
key = ["game_date", "home_name", "away_name"]
res = res.drop_duplicates(key, keep=False)          # drop ambiguous doubleheaders
g = bets.merge(res[key + ["home_win"]], left_on=["game_date", "home_team", "away_team"], right_on=key)
n_before = len(g)
g = g.drop_duplicates(["game_date", "home_team", "away_team"], keep=False).reset_index(drop=True)  # same game published twice
print("dropped as double-published:", n_before - len(g))
o = g.american_odds
g["market"] = np.where(o > 0, 100 / (o + 100), -o / (-o + 100))   # includes the bookmaker's margin
g["pay"] = np.where(o > 0, o / 100, 100 / -o)
g["won"] = ((g.bet_side == "home") == (g.home_win == 1)).astype(int)
g["ret"] = np.where(g.won == 1, g.pay, -1)
g["gap"] = g.model_prob - g.market
print(f"published {len(bets)}, graded {len(g)}, {g.game_date.min()} to {g.game_date.max()}, days {g.game_date.nunique()}")
print(g[["model_prob", "market", "won", "ret", "gap"]].mean().round(4).to_dict())
print("gap range", g.gap.min().round(3), g.gap.max().round(3))

def clustered(y, X):
    return sm.OLS(y, sm.add_constant(X)).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.game_date)[0]})
def show(name, r): print(name, pd.DataFrame({"b": r.params, "se": r.bse, "p": r.pvalues}).round(4).to_dict("index"))
show("ret mean", sm.OLS(g.ret, np.ones(len(g))).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.game_date)[0]}))
show("won-market mean", sm.OLS(g.won - g.market, np.ones(len(g))).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.game_date)[0]}))
show("won-market ~ gap", clustered(g.won - g.market, g[["gap"]]))
g["mo"] = g.game_date.str[5:7]
print(g.groupby("mo").agg(n=("won", "size"), model=("model_prob", "mean"), market=("market", "mean"), won=("won", "mean")).round(3))
g["q"] = pd.qcut(g.gap, 4, labels=False)
t = g.groupby("q").agg(n=("won", "size"), lo=("gap", "min"), hi=("gap", "max"), gap=("gap", "mean"),
                       model=("model_prob", "mean"), market=("market", "mean"), won=("won", "mean"), roi=("ret", "mean")).round(3)
print(t.to_string())

lg = lambda p: np.log(p / (1 - p))
X = sm.add_constant(pd.DataFrame({"market": lg(g.market), "model": lg(g.model_prob.clip(.01, .99))}))
show("logit won ~ market + model", sm.Logit(g.won, X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(g.game_date)[0]}))
top = g[g.q == 3]; print("top group won minus market", round((top.won - top.market).mean(), 3), "se", round((top.won - top.market).std() / len(top) ** .5, 3))
x = np.arange(4); se = np.sqrt(t.won * (1 - t.won) / t.n)
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
ax.plot(x, t.model * 100, "o-", color="#FD5A1E", lw=2); ax.plot(x, t.market * 100, "o-", color="#6b7280", lw=2)
ax.errorbar(x, t.won * 100, 196 * se, fmt="o", color="#27251F", capsize=4, ms=8)
for y, s, c in [(t.model[3], "Model said", "#FD5A1E"), (t.market[3], "Market said", "#6b7280"), (t.won[3], "Actually won", "#27251F")]:
    ax.annotate(s, (3, y * 100), (12, 0), textcoords="offset points", va="center", color=c, weight="bold")
ax.set_xticks(x, [f"{a*100:.0f} to {b*100:.0f} pts\n(n={n})" for a, b, n in zip(t.lo, t.hi, t.n)])
ax.set_xlim(-.3, 3.85); ax.set_ylim(20, 85); ax.set_ylabel("Win probability (%)")
ax.set_xlabel("How far the model was above the market (four equal-sized groups)")
ax.set_title(f"My model was furthest off when it disagreed with the market most\n{len(g)} live 2026 picks, bars are 95% intervals", loc="left", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "analysis/disagreement.png", dpi=150)
