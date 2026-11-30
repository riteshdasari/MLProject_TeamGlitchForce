"""Additional analyses B (prediction visualisation) and E (error analysis) from the saved test forecasts - no retraining.
Run from the project folder: python analysis_abe.py   -> out/analysis/*.csv and *.png"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates

PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OUT = "out/analysis"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e3e3e3", "axes.edgecolor": "#888", "axes.titleweight": "bold", "axes.titlelocation": "left"})
MODELS = {"Decision Tree": "rs-05-decision-tree/pred_decision_tree", "Random Forest": "rs-06-random-forest/pred_random_forest",
          "AdaBoost": "rs-07-adaboost/pred_adaboost", "Gradient Boosting": "rs-08-gradient-boosting/pred_gradient_boosting",
          "XGBoost": "rs-09-xgboost/pred_xgboost", "LightGBM": "rs-10-lightgbm/pred_lightgbm", "CatBoost": "rs-11-catboost/pred_catboost",
          "HistGB": "rs-12-hist-gradient-boosting/pred_hist_gradient_boosting"}
NAMES = list(MODELS)
COLOR = dict(zip(NAMES, PAL))

# ---------------------------------------------------------------- data: one table, one forecast column per model (test window)
T = None
for m, p in MODELS.items():
    d = pd.read_parquet(f"kaggle_results/{p}.parquet")
    d = d[d.window == "test"][["unique_id", "date", "y", "pred"]].rename(columns={"pred": m})
    T = d if T is None else T.merge(d, on=["unique_id", "date", "y"], how="inner", validate="one_to_one")
assert len(T) == 475_931, len(T)
inv = pd.read_csv("data/kaggle/inventory.csv")[["unique_id", "warehouse", "L1_category_name_en"]]
T = T.merge(inv, on="unique_id", how="left")
T["weekday"] = T.date.dt.day_name().str[:3]
size = T.groupby("unique_id").y.transform("mean")
T["size"] = pd.cut(size, [-1, 10, 50, 200, np.inf], labels=["< 10 / day", "10-50", "50-200", "> 200 / day"])
print(f"{len(T):,} test rows, {T.unique_id.nunique():,} series")


def wape(y, p): return np.abs(y - p).sum() / y.sum()


def table(by):
    rows = {}
    for g, s in T.groupby(by, observed=True):
        rows[g] = {"rows": len(s), "share of sales": s.y.sum() / T.y.sum(), **{m: wape(s.y.values, s[m].values) for m in NAMES}}
    return pd.DataFrame(rows).T


def heat(tab, title, fname, fmt="{:.3f}"):
    v = tab[NAMES].astype(float)
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(v) + 1.6))
    im = ax.imshow(v.values, cmap="Blues", aspect="auto", vmin=v.values.min() * 0.9, vmax=v.values.max())
    ax.set_xticks(range(len(NAMES)), NAMES, rotation=25, ha="right"); ax.set_yticks(range(len(v)), [f"{i}  ({int(r):,} rows)" for i, r in zip(v.index, tab["rows"])])
    for i in range(v.shape[0]):
        best = v.values[i].argmin()
        for j in range(v.shape[1]):
            ax.text(j, i, fmt.format(v.values[i, j]), ha="center", va="center", fontsize=8.5, fontweight="bold" if j == best else "normal",
                    color="white" if im.norm(v.values[i, j]) > 0.55 else "#1d2430")
    ax.grid(False); ax.set_title(title); fig.colorbar(im, ax=ax, fraction=0.025, label="test WAPE")
    fig.tight_layout(); fig.savefig(f"{OUT}/{fname}.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------- E1-E3: error by product size, warehouse, category, weekday
tabs = {"size": table("size"), "warehouse": table("warehouse"), "category": table("L1_category_name_en"),
        "weekday": table("weekday").loc[["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]]}
for k, t in tabs.items():
    t.to_csv(f"{OUT}/E_wape_by_{k}.csv")
heat(tabs["size"], "Test WAPE by product size (average units per day); bold = best model", "E1_size")
heat(tabs["warehouse"], "Test WAPE by warehouse; bold = best model", "E2_warehouse")
heat(tabs["category"], "Test WAPE by product category; bold = best model", "E3_category")

# ---------------------------------------------------------------- E4: error over time (daily WAPE), with holidays marked
cal = pd.read_csv("data/kaggle/calendar.csv", parse_dates=["date"])
hol = cal[(cal.holiday == 1) & cal.date.between(T.date.min(), T.date.max())].groupby("date").warehouse.nunique()
daily = pd.DataFrame({m: T.groupby("date").apply(lambda s, m=m: wape(s.y.values, s[m].values)) for m in NAMES})
daily.to_csv(f"{OUT}/E_daily_wape.csv")
fig, ax = plt.subplots(figsize=(11, 4))
for d in hol.index: ax.axvspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12), color="#fde8dc", lw=0)
for m in ["Decision Tree", "Random Forest", "XGBoost", "LightGBM"]:
    ax.plot(daily.index, daily[m], color=COLOR[m], lw=1.6 if m == "LightGBM" else 1.1, label=m, alpha=1 if m == "LightGBM" else 0.8)
ax.set_ylabel("WAPE that day"); ax.set_title("Daily test WAPE (shaded = public holiday in at least one warehouse)")
ax.legend(frameon=False, ncol=4, loc="upper left"); fig.tight_layout(); fig.savefig(f"{OUT}/E4_daily_wape.png", dpi=150); plt.close(fig)
worst = daily["LightGBM"].sort_values(ascending=False).head(8)
worst_tab = pd.DataFrame({"LightGBM WAPE": worst, "holiday in # warehouses": [int(hol.get(d, 0)) for d in worst.index],
                          "weekday": [d.strftime("%a") for d in worst.index]})
worst_tab.to_csv(f"{OUT}/E_worst_days_lightgbm.csv")

# ---------------------------------------------------------------- E5: under- vs over-forecasting share of the error, bias by size
rows = []
for m in NAMES:
    e = T[m].values - T.y.values
    rows.append({"model": m, "WAPE": wape(T.y.values, T[m].values), "bias": e.sum() / T.y.sum(),
                 "under-forecast share of error": np.clip(-e, 0, None).sum() / np.abs(e).sum(),
                 "rows under-forecast": (e < 0).mean(), "rows within 10%": (np.abs(e) <= 0.1 * T.y.values).mean(),
                 "rows off by more than 50%": (np.abs(e) > 0.5 * T.y.values).mean()})
dirn = pd.DataFrame(rows).set_index("model"); dirn.to_csv(f"{OUT}/E_direction.csv")
bias_size = pd.DataFrame({m: T.groupby("size", observed=True).apply(lambda s, m=m: (s[m] - s.y).sum() / s.y.sum()) for m in NAMES})
bias_size.to_csv(f"{OUT}/E_bias_by_size.csv")

# ---------------------------------------------------------------- E6: where the error comes from (concentration) - LightGBM
ae = (T.LightGBM - T.y).abs()
ser = ae.groupby(T.unique_id).sum().sort_values(ascending=False)
cum = ser.cumsum() / ser.sum()
conc = {f"top {p}% of series": float(cum.iloc[int(len(cum) * p / 100) - 1]) for p in (1, 5, 10, 20, 50)}
pd.Series(conc).to_csv(f"{OUT}/E_error_concentration.csv")
sales_share = (T.groupby("unique_id").y.sum().loc[ser.index].cumsum() / T.y.sum())
fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(1, len(cum) + 1) / len(cum) * 100
ax.plot(x, cum.values * 100, color=PAL[0], lw=2, label="share of total absolute error")
ax.plot(x, sales_share.values * 100, color=PAL[1], lw=2, ls="--", label="share of total units sold (same series)")
ax.set_xlabel("% of series, sorted by their absolute error (largest first)"); ax.set_ylabel("cumulative %")
ax.set_title("LightGBM: where the error comes from"); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/E6_error_concentration.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- E7: do the models make the same mistakes? correlation of errors
res = pd.DataFrame({m: T[m] - T.y for m in NAMES})
corr = res.corr(); corr.to_csv(f"{OUT}/E_error_correlation.csv")
fig, ax = plt.subplots(figsize=(7.2, 6))
im = ax.imshow(corr.values, cmap="Blues", vmin=corr.values.min() - 0.05, vmax=1)
ax.set_xticks(range(len(NAMES)), NAMES, rotation=35, ha="right"); ax.set_yticks(range(len(NAMES)), NAMES)
for i in range(len(NAMES)):
    for j in range(len(NAMES)):
        ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color="white" if im.norm(corr.values[i, j]) > 0.6 else "#1d2430")
ax.grid(False); ax.set_title("Correlation of forecast errors between models"); fig.colorbar(im, ax=ax, fraction=0.04)
fig.tight_layout(); fig.savefig(f"{OUT}/E7_error_correlation.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- B1: predicted vs actual, every model (log scale density)
fig, axes = plt.subplots(2, 4, figsize=(13, 6.6), sharex=True, sharey=True)
lim = (0.3, 30000)
for ax, m in zip(axes.ravel(), NAMES):
    ax.hexbin(np.clip(T.y, 0.3, None), np.clip(T[m], 0.3, None), gridsize=55, xscale="log", yscale="log", bins="log", cmap="Blues", mincnt=1,
              extent=(np.log10(lim[0]), np.log10(lim[1]), np.log10(lim[0]), np.log10(lim[1])))
    ax.plot(lim, lim, color=PAL[1], lw=1, ls="--")
    ax.set_title(f"{m}  (WAPE {wape(T.y.values, T[m].values):.3f})", fontsize=9.5); ax.grid(False)
for ax in axes[1]: ax.set_xlabel("actual units")
for ax in axes[:, 0]: ax.set_ylabel("forecast units")
fig.suptitle("Forecast vs actual on every test product-day (darker = more rows; dashed = perfect forecast)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(f"{OUT}/B1_pred_vs_actual.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- B2: calibration - mean actual per forecast bin
edges = np.unique(np.quantile(T.LightGBM, np.linspace(0, 1, 21)))
fig, ax = plt.subplots(figsize=(7, 5))
calib = {}
for m in NAMES:
    b = pd.cut(T[m], np.unique(np.quantile(T[m], np.linspace(0, 1, 21))), include_lowest=True)
    g = T.groupby(b, observed=True).agg(f=(m, "mean"), a=("y", "mean"))
    calib[m] = g
    ax.plot(g.f, g.a, marker="o", ms=3, lw=1.3, color=COLOR[m], label=m)
mx = max(g.f.max() for g in calib.values())
ax.plot([1, mx], [1, mx], color="#888", ls="--", lw=1)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("mean forecast in bin (20 equal-size bins)"); ax.set_ylabel("mean actual in bin")
ax.set_title("Calibration: is the forecast right on average?"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/B2_calibration.png", dpi=150); plt.close(fig)
cal_tab = pd.DataFrame({m: (g.a / g.f).values for m, g in calib.items()}).agg(["min", "median", "max"]).T
cal_tab.to_csv(f"{OUT}/B_calibration_ratio.csv")

# ---------------------------------------------------------------- B3: distribution of relative errors
fig, ax = plt.subplots(figsize=(9, 4.2))
bins = np.linspace(-1.5, 1.5, 121)
for m in ["Decision Tree", "AdaBoost", "Random Forest", "LightGBM"]:
    r = np.log((T[m].values + 1) / (T.y.values + 1))
    ax.hist(r, bins=bins, histtype="step", lw=1.6, color=COLOR[m], label=f"{m} (median |error| {np.median(np.abs(np.expm1(r))) * 100:.0f}%)", density=True)
ax.axvline(0, color="#888", lw=1, ls="--")
ax.set_xlabel("log( (forecast + 1) / (actual + 1) )     left = forecast too low, right = too high"); ax.set_ylabel("density")
ax.set_title("Distribution of forecast errors (test)"); ax.legend(frameon=False, fontsize=8.5)
fig.tight_layout(); fig.savefig(f"{OUT}/B3_error_distribution.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- B4: weekly total actual vs forecast per warehouse (LightGBM)
w = T.assign(week=T.date.dt.to_period("W").dt.start_time).groupby(["warehouse", "week"])[["y", "LightGBM"]].sum().reset_index()
fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True)
for ax, (wh, s) in zip(axes.ravel(), w.groupby("warehouse")):
    ax.plot(s.week, s.y / 1000, color=PAL[0], lw=1.8, label="actual"); ax.plot(s.week, s.LightGBM / 1000, color=PAL[1], lw=1.5, label="LightGBM forecast")
    ax.set_title(f"{wh}  (weekly WAPE {wape(s.y.values, s.LightGBM.values):.3f})", fontsize=9); ax.tick_params(axis="x", labelsize=8)
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator()); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
for ax in axes[:, 0]: ax.set_ylabel("thousand units / week")
axes.ravel()[-1].axis("off"); axes[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle("Weekly units per warehouse in the test window: actual vs LightGBM forecast", x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(f"{OUT}/B4_weekly_by_warehouse.png", dpi=150); plt.close(fig)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
for k, t in tabs.items(): print("\n== by", k); print(t.round(3).to_string())
print("\n== direction"); print(dirn.round(3).to_string())
print("\n== bias by size"); print(bias_size.round(3).to_string())
print("\n== concentration", {k: round(v, 3) for k, v in conc.items()})
print("\n== worst LightGBM days"); print(worst_tab.round(3).to_string())
print("\n== error correlation"); print(corr.round(2).to_string())
print("\n== calibration ratio actual/forecast per bin"); print(cal_tab.round(3).to_string())
print("\n== weekly WAPE per warehouse", {wh: round(wape(s.y.values, s.LightGBM.values), 3) for wh, s in w.groupby("warehouse")})
