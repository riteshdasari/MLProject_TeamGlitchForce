"""Figure of the long-range backtest (app/backtest_recursive.py) for the reports -> figures/app/backtest_by_horizon.png"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

bt = json.load(open("app/data/live/recursive_backtest.json"))
B = bt["buckets"]
lab = ["1–14", "15–28", "29–56", "57–91", "92–140"]
S = [("WAPE 14-day forecast (RS-10)", "14-day forecast with real sales (best case)", "#8a94a3", "--"),
     ("WAPE recursive", "recursive", "#2a78d6", "-"),
     ("WAPE average", "average of both", "#1baf7a", "-"),
     ("WAPE direct", "direct (one model per distance)", "#6250d6", "-")]
fig, ax = plt.subplots(figsize=(8, 3.8), dpi=200)
for k, name, c, ls in S:
    v = [b[k] for b in B]
    ax.plot(range(len(lab)), v, ls, color=c, lw=2, marker="o", ms=5, label=name)
    if k != "WAPE average": ax.annotate(f"{v[-1]:.3f}", (len(lab) - 1, v[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color="#333")
ax.set_xticks(range(len(lab)), lab)
ax.set_xlabel("days after the newest sales used (pretend data end 14 Jan 2024)")
ax.set_ylabel("test WAPE (lower is better)")
ax.set_xlim(-0.2, len(lab) - 0.5)
ax.grid(axis="y", color="#e5e8ec", lw=0.8); ax.set_axisbelow(True)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
fig.tight_layout()
fig.savefig("figures/app/backtest_by_horizon.png")
print("saved figures/app/backtest_by_horizon.png")
