"""Normalised Stocking Cost (NSC) from the saved forecasts - no retraining.

NSC = sum[ c_under * max(y - q, 0) + c_over * max(q - y, 0) ] / sum(y)

The brief names NSC but gives no cost values, so we report a sensitivity sweep over cost ratios
(c_over = 1, c_under = 1, 2, 4, 9). With 1:1 and q = y_hat, NSC equals WAPE (sanity check).

Two stocking rules:
  1. q = y_hat                 (required by the brief, used to compare models)
  2. q = m * y_hat             (safety margin m chosen on the two validation folds, applied to the test once)
Run from the project folder: python nsc_analysis.py            (step 1: q = y_hat only)
                              python nsc_analysis.py --margin   (also step 2: safety margin)
"""
import sys
import numpy as np
import pandas as pd
import polars as pl

MODELS = {"Decision Tree": "rs-05-decision-tree/pred_decision_tree", "Random Forest": "rs-06-random-forest/pred_random_forest",
          "AdaBoost": "rs-07-adaboost/pred_adaboost", "Gradient Boosting (sklearn)": "rs-08-gradient-boosting/pred_gradient_boosting",
          "XGBoost": "rs-09-xgboost/pred_xgboost", "LightGBM": "rs-10-lightgbm/pred_lightgbm", "CatBoost": "rs-11-catboost/pred_catboost",
          "HistGradientBoosting": "rs-12-hist-gradient-boosting/pred_hist_gradient_boosting"}
RATIOS = [1, 2, 4, 9]                       # c_under : c_over (= 1)
MARGINS = np.round(np.arange(0.70, 2.001, 0.01), 2)


def nsc(y, q, cu, co=1.0):
    return float((cu * np.clip(y - q, 0, None) + co * np.clip(q - y, 0, None)).sum() / y.sum())


def fill_rate(y, q):
    return float(np.minimum(y, q).sum() / y.sum())         # share of demand that was in stock


P = {m: pd.read_parquet(f"kaggle_results/{p}.parquet") for m, p in MODELS.items()}
ref = P["LightGBM"][["window", "unique_id", "date", "y"]]
for m, d in P.items():                                    # same rows in the same order for every model
    assert (d[["window", "unique_id", "date"]].values == ref[["window", "unique_id", "date"]].values).all(), m

# baseline: same weekday, mean of the last 4 weeks (t-14..t-35), as in notebooks 04a / 14
F = pl.read_parquet("out/nb/rohlik_features.parquet", columns=["unique_id", "date", "dow_mean", "rm28"]).to_pandas()
b = ref.merge(F, on=["unique_id", "date"], how="left")
P["Baseline: same weekday, 4 weeks"] = ref.assign(pred=b["dow_mean"].fillna(b["rm28"]).fillna(0).to_numpy(), pred_pca=np.nan)

rows, policy = [], []
for m, d in P.items():
    V = d[d.window != "test"]; T = d[d.window == "test"]
    yv, pv, yt, pt = V.y.to_numpy(), V.pred.to_numpy(), T.y.to_numpy(), T.pred.to_numpy()
    folds = {f: (d.window == f).to_numpy() for f in ("seasonal", "recent")}
    r = {"model": m, "test WAPE": nsc(yt, pt, 1)}
    for cu in RATIOS:
        r[f"NSC {cu}:1 (q = y_hat)"] = nsc(yt, pt, cu)
        r[f"val NSC {cu}:1 (q = y_hat)"] = np.mean([nsc(d.y.to_numpy()[k], d.pred.to_numpy()[k], cu) for k in folds.values()])
        if "--margin" not in sys.argv:
            continue
        # margin chosen on validation: mean NSC of the two folds
        val = [np.mean([nsc(d.y.to_numpy()[k], mm * d.pred.to_numpy()[k], cu) for k in folds.values()]) for mm in MARGINS]
        best = float(MARGINS[int(np.argmin(val))])
        r[f"NSC {cu}:1 (margin)"] = nsc(yt, best * pt, cu)
        policy.append({"model": m, "cost ratio": f"{cu}:1", "target service level": cu / (cu + 1), "margin m (chosen on validation)": best,
                       "validation NSC, q = y_hat": np.mean([nsc(d.y.to_numpy()[k], d.pred.to_numpy()[k], cu) for k in folds.values()]),
                       "validation NSC, margin": min(val), "test NSC, q = y_hat": nsc(yt, pt, cu), "test NSC, margin": nsc(yt, best * pt, cu),
                       "test fill rate, q = y_hat": fill_rate(yt, pt), "test fill rate, margin": fill_rate(yt, best * pt),
                       "test overstock units / sales, margin": float(np.clip(best * pt - yt, 0, None).sum() / yt.sum())})
    if not np.isnan(d.pred_pca).all():
        for cu in RATIOS:
            r[f"NSC {cu}:1 PCA (q = y_hat)"] = nsc(yt, T.pred_pca.to_numpy(), cu)
    rows.append(r)

main = pd.DataFrame(rows).set_index("model")
pol = pd.DataFrame(policy)
assert np.allclose(main["NSC 1:1 (q = y_hat)"], main["test WAPE"]), "1:1 NSC with q = y_hat must equal WAPE"
main.to_csv("out/nsc_main.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(main.round(4).to_string())
if policy:
    pol.to_csv("out/nsc_policy.csv", index=False); print(); print(pol.round(4).to_string())
