"""Collects everything the app shows into a few small files in app/data/ - no model is trained or changed.
Inputs: the forecasts every model notebook saved (kaggle_results/rs-05 ... rs-12), the feature table of notebook 03
(only a few columns, for history and day types), the inventory file and the stocking-cost results (out/nsc_policy.csv).
Run from the project folder:  python app/prepare_app_data.py"""
import json
import os
import shutil

import numpy as np
import pandas as pd
import polars as pl

OUT = "app/data"
os.makedirs(OUT, exist_ok=True)
MODELS = {"Decision Tree": "rs-05-decision-tree/pred_decision_tree", "Random Forest": "rs-06-random-forest/pred_random_forest",
          "AdaBoost": "rs-07-adaboost/pred_adaboost", "Gradient Boosting": "rs-08-gradient-boosting/pred_gradient_boosting",
          "XGBoost": "rs-09-xgboost/pred_xgboost", "LightGBM": "rs-10-lightgbm/pred_lightgbm", "CatBoost": "rs-11-catboost/pred_catboost",
          "HistGB": "rs-12-hist-gradient-boosting/pred_hist_gradient_boosting"}

# ---- 1. forecasts: one row per (series, day, window), one column per model and per model + PCA
P = None
for i, (m, path) in enumerate(MODELS.items()):
    d = pd.read_parquet(f"kaggle_results/{path}.parquet").rename(columns={"pred": f"m{i}", "pred_pca": f"m{i}_pca"})
    d[f"m{i}"] = d[f"m{i}"].astype(np.float32); d[f"m{i}_pca"] = d[f"m{i}_pca"].astype(np.float32)
    P = d if P is None else P.merge(d.drop(columns="y"), on=["unique_id", "date", "window"], how="inner", validate="one_to_one")
assert (P.window == "test").sum() == 475_931
P["y"] = P["y"].astype(np.float32)
P["date"] = pd.to_datetime(P["date"])

# ---- 2. day types (from the feature table: these are inputs known in advance or 14+ days old)
F = (pl.scan_parquet("out/nb/rohlik_features.parquet")
     .select(["unique_id", "date", "y", "on_offer", "holiday", "days_to_holiday", "max_disc05", "type_6_discount", "gap_before", "age", "log_price"])
     .collect())
day = F.select(["unique_id", "date", "holiday", "days_to_holiday", "max_disc05", "type_6_discount", "gap_before", "age", "log_price"]).to_pandas()
day["date"] = pd.to_datetime(day["date"])
P = P.merge(day, on=["unique_id", "date"], how="left", validate="one_to_one")
P["price"] = np.exp(P.pop("log_price")).astype(np.float32)
for c in ["holiday", "days_to_holiday", "max_disc05", "type_6_discount", "gap_before", "age"]:
    P[c] = P[c].astype(np.float32)

inv = pd.read_csv("data/kaggle/inventory.csv")[["unique_id", "name", "warehouse", "L1_category_name_en", "L2_category_name_en"]]
inv = inv.rename(columns={"L1_category_name_en": "category", "L2_category_name_en": "subcategory"})
P = P.merge(inv[["unique_id", "warehouse", "category"]], on="unique_id", how="left")
size = P.groupby(["window", "unique_id"]).y.transform("mean")
P["size"] = pd.cut(size, [-1, 10, 50, 200, np.inf], labels=["under 10 / day", "10-50 / day", "50-200 / day", "over 200 / day"]).astype(str)
P["warehouse"] = P["warehouse"].astype("category"); P["category"] = P["category"].astype("category")
for w in ("test", "recent", "seasonal"):     # one file per window, each well under GitHub's 100 MB file limit
    P[P.window == w].to_parquet(f"{OUT}/forecasts_{w}.parquet", index=False, compression="zstd", compression_level=19)
print(f"forecasts: {len(P):,} rows ({(P.window == 'test').sum():,} test)")

# ---- 3. full daily history of actual sales (for the charts); gap days stay empty
H = F.filter(pl.col("on_offer")).select(["unique_id", "date", "y"]).to_pandas()
H["date"] = pd.to_datetime(H["date"]); H["y"] = H["y"].astype(np.float32)
H.to_parquet(f"{OUT}/history.parquet", index=False)
print(f"history: {len(H):,} sales days")

# ---- 4. product list, model list, stocking margins, benchmark
inv[inv.unique_id.isin(P.unique_id.unique())].to_parquet(f"{OUT}/products.parquet", index=False)
json.dump({"models": list(MODELS), "columns": {m: f"m{i}" for i, m in enumerate(MODELS)}}, open(f"{OUT}/models.json", "w"), indent=1)
shutil.copy("out/nsc_policy.csv", f"{OUT}/nsc_policy.csv")
shutil.copy("kaggle_results/rs-14-benchmark-summary/benchmark_main.csv", f"{OUT}/benchmark_main.csv")
shutil.copy("kaggle_results/rs-14-benchmark-summary/benchmark_pca.csv", f"{OUT}/benchmark_pca.csv")
print("done ->", OUT)
