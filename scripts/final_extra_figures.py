"""Extra figure for the final report: validation vs test WAPE per model (from the saved RS-14 benchmark table, no retraining)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAL = ["#2a78d6", "#eb6834"]
OUT = "out/analysis"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e3e3e3", "axes.edgecolor": "#888", "axes.titleweight": "bold", "axes.titlelocation": "left"})
b = pd.read_csv("kaggle_results/rs-14-benchmark-summary/benchmark_main.csv")
b["model"] = b["model"].str.replace(" (sklearn)", "", regex=False).str.replace("HistGradientBoosting (extra)", "HistGB", regex=False) \
    .str.replace("baseline: same weekday, mean of 4 weeks (t-14..t-35)", "Baseline (same weekday)", regex=False) \
    .str.replace("baseline: 28-day mean ending t-14", "Baseline (28-day mean)", regex=False)
b = b.sort_values("TEST WAPE", ascending=False)
y = np.arange(len(b))
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.barh(y + 0.2, b["validation WAPE mean"], height=0.38, color=PAL[0], label="validation (mean of the two folds)")
ax.barh(y - 0.2, b["TEST WAPE"], height=0.38, color=PAL[1], label="test (used once)")
for i, (v, t) in enumerate(zip(b["validation WAPE mean"], b["TEST WAPE"])):
    ax.text(v, y[i] + 0.2, f" {v:.3f}", va="center", fontsize=8); ax.text(t, y[i] - 0.2, f" {t:.3f}", va="center", fontsize=8)
ax.set_yticks(y, b["model"]); ax.grid(axis="y", visible=False); ax.set_xlim(0.15, 0.345)
ax.set_xlabel("WAPE (lower is better)"); ax.set_title("Validation vs test WAPE for every model")
ax.legend(frameon=False, loc="upper right", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/V1_validation_vs_test.png", dpi=150); plt.close(fig)
print("saved V1_validation_vs_test.png")
