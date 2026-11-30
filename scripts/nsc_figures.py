"""Figures for the NSC report (reads the saved forecasts and out/nsc_*.csv). Run after nsc_analysis.py --margin."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OUT = "out/nsc_figures"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e3e3e3", "axes.edgecolor": "#888", "axes.titleweight": "bold", "axes.titlelocation": "left"})
RATIOS = [1, 2, 4, 9]
MARGINS = np.round(np.arange(0.70, 2.001, 0.01), 2)


def nsc(y, q, cu):
    return (cu * np.clip(y - q, 0, None) + np.clip(q - y, 0, None)).sum() / y.sum()


pol = pd.read_csv("out/nsc_policy.csv")
d = pd.read_parquet("kaggle_results/rs-10-lightgbm/pred_lightgbm.parquet")
V = {f: d[d.window == f] for f in ("seasonal", "recent")}

# 1. LightGBM: validation NSC against the margin, one line per cost ratio
fig, ax = plt.subplots(figsize=(9, 4.2))
for i, cu in enumerate(RATIOS):
    curve = [np.mean([nsc(v.y.values, m * v.pred.values, cu) for v in V.values()]) for m in MARGINS]
    best = MARGINS[int(np.argmin(curve))]
    ax.plot(MARGINS, curve, color=PAL[i], lw=2, label=f"{cu}:1  (best m = {best:.2f})")
    ax.scatter([best], [min(curve)], color=PAL[i], s=55, zorder=3, edgecolor="white", linewidth=1.5)
ax.axvline(1, color="#888", ls="--", lw=1); ax.text(1.005, ax.get_ylim()[1] * 0.97, "q = forecast", color="#555", fontsize=9, va="top")
ax.set_xlabel("safety margin m   (stock q = m × forecast)"); ax.set_ylabel("mean validation NSC")
ax.set_title("LightGBM: how the stocking margin changes the cost (validation, both folds)")
ax.legend(title="cost ratio understock : overstock", frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(f"{OUT}/nsc_margin_curve.png", dpi=150); plt.close(fig)

# 2. Test NSC per model, q = forecast vs margin, one panel per cost ratio
order = pol[pol["cost ratio"] == "4:1"].sort_values("test NSC, margin")["model"].tolist()
fig, axes = plt.subplots(1, 4, figsize=(13, 4.6), sharey=True)
for ax, cu in zip(axes, RATIOS):
    t = pol[pol["cost ratio"] == f"{cu}:1"].set_index("model").loc[order[::-1]]
    yy = np.arange(len(t))
    ax.barh(yy + 0.2, t["test NSC, q = y_hat"], height=0.38, color="#b9c7da", label="q = forecast")
    ax.barh(yy - 0.2, t["test NSC, margin"], height=0.38, color=PAL[0], label="q = m × forecast")
    for j, v in enumerate(t["test NSC, margin"]):
        ax.text(v, yy[j] - 0.2, f" {v:.3f}", va="center", fontsize=7.5)
    ax.set_title(f"cost ratio {cu}:1", fontsize=10); ax.set_yticks(yy, [m.replace("Baseline: same weekday, 4 weeks", "Baseline (same weekday)") for m in t.index])
    ax.grid(axis="y", visible=False); ax.set_xlim(0, t[["test NSC, q = y_hat", "test NSC, margin"]].values.max() * 1.18)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper right", ncol=2, fontsize=9)
fig.suptitle("Test NSC per model (lower is better)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(f"{OUT}/nsc_test_by_model.png", dpi=150); plt.close(fig)

# 3. LightGBM trade-off on validation: demand in stock vs leftover units, as the margin grows
y = np.concatenate([v.y.values for v in V.values()]); p = np.concatenate([v.pred.values for v in V.values()])
ms = np.round(np.arange(0.8, 1.81, 0.01), 2)
fill = [np.minimum(y, m * p).sum() / y.sum() * 100 for m in ms]
left = [np.clip(m * p - y, 0, None).sum() / y.sum() * 100 for m in ms]
fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.plot(left, fill, color=PAL[0], lw=2)
lg = pol[pol.model == "LightGBM"]
for i, cu in enumerate(RATIOS):
    m = float(lg.loc[lg["cost ratio"] == f"{cu}:1", "margin m (chosen on validation)"].iloc[0]); k = int(np.argmin(np.abs(ms - m)))
    ax.scatter(left[k], fill[k], color=PAL[i], s=60, zorder=3, edgecolor="white", linewidth=1.5)
    ax.annotate(f"{cu}:1  m = {m:.2f}", (left[k], fill[k]), textcoords="offset points", xytext=(8, -12), fontsize=9)
ax.set_xlabel("leftover units, % of units sold"); ax.set_ylabel("demand that was in stock (fill rate), %")
ax.set_title("LightGBM: fewer stock-outs cost more leftovers (validation)")
fig.tight_layout(); fig.savefig(f"{OUT}/nsc_tradeoff.png", dpi=150); plt.close(fig)
print("saved", os.listdir(OUT))
