"""Direct multi-horizon models for the live page: one LightGBM per forecast distance, trained once, offline.

Our main model (RS-10, saved as app/model/lightgbm_final.txt) is a DIRECT 14-day model: its newest sales input is 14 days old. To forecast further ahead
without feeding forecasts back in (recursive), a model must be trained whose newest sales input is at least h days old:

    h = 28  -> used for days 15-28 after the data   (sales lags 28 ... 91, 182, 357-371)
    h = 56  -> days 29-56                           (lags 56 ... 91, 182, 357-371)
    h = 91  -> days 57-91                           (lags 91, 182, 357-371)
    h = 212 -> days 92-212 (to 31 Dec 2024)         (lags 357-371 only: last year's sales)

Every model also gets what is known in advance: calendar, planned price and discounts (types 0-5), product age,
weekday and the product / warehouse / category codes. Same training rows (2022-01-15 .. 2024-01-14), same LightGBM
settings and number of rounds as the chosen RS-10 model (no new tuning), scored once on the test window.
Category codes are the ones of the Kaggle feature run, so the models take the same input rows as the app.
Run from the project folder:  python app/train_direct.py   ->  app/model/direct_h*.txt, app/model/direct_models.json"""
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

MOD = "app/model"
card = json.load(open(f"{MOD}/lightgbm_model_card.json"))
R10 = json.load(open("kaggle_results/rs-10-lightgbm/results_lightgbm.json"))
PARAMS = dict(card["params"], num_threads=os.cpu_count())
ROUNDS = int(card["rounds"])
CATF = card["categorical"]
CODECOLS = [c for c in CATF if c != "dow"]
CALF = ["holiday", "shops_closed", "winter_school_holidays", "school_holidays", "is_event", "days_to_holiday", "days_since_holiday",
        "days_to_closed", "days_since_closed", "dom", "month", "doy", "trend", "sin_doy", "cos_doy"]
PRICEF = ["log_price", "price_rel", "max_disc05", "n_promo05"] + [f"type_{i}_discount" for i in range(6)]
LAGS = {28: [28, 35, 42, 49, 56, 63, 70, 77, 84, 91, 182, 357, 364, 371],
        56: [56, 63, 70, 77, 84, 91, 182, 357, 364, 371],
        91: [91, 182, 357, 364, 371],
        212: [357, 364, 371]}
TRAIN = (np.datetime64("2022-01-15"), np.datetime64("2024-01-14"))
TEST = (np.datetime64("2024-01-15"), np.datetime64("2024-06-02"))

all_lags = sorted({k for v in LAGS.values() for k in v})
cols = ["unique_id", "date", "y", "on_offer", "lag14"] + CALF + ["dow"] + CODECOLS + PRICEF + ["age"] + [f"lag{k}" for k in all_lags]
cols = list(dict.fromkeys(cols))
F = pl.scan_parquet("out/nb/rohlik_features.parquet")
missing = [c for c in cols if c not in F.collect_schema().names()]
assert not missing, missing
codes = pl.read_csv("app/data/live/category_codes.csv").select(["unique_id"] + CODECOLS) \
          .with_columns([pl.col(c).cast(pl.Float32) for c in CODECOLS])
t0 = time.time()
D = (F.select(cols).filter(pl.col("on_offer") & (pl.col("date") >= TRAIN[0]) & (pl.col("date") <= TEST[1]))
      .drop(CODECOLS).join(codes.lazy(), on="unique_id", how="left").collect())
seen = D.filter((pl.col("date") < TEST[0]))["unique_id"].unique()
tr = D.filter((pl.col("date") <= TRAIN[1]) & pl.col("lag14").is_not_null())
te = D.filter((pl.col("date") >= TEST[0]) & pl.col("unique_id").is_in(seen.implode()))
print(f"loaded in {time.time() - t0:.0f}s: train {tr.height:,} rows, test {te.height:,} rows", flush=True)
del D


def frame(d, lags):
    X = d.select(CALF + PRICEF + ["age"] + [f"lag{k}" for k in lags] + ["dow"] + CODECOLS).to_pandas().astype(np.float32)
    weekly = [f"lag{k}" for k in lags if k < 357]
    X["lagmean"] = X[weekly].mean(axis=1) if weekly else np.nan          # average of the usable recent same-weekday sales
    X["lastyear"] = X[["lag357", "lag364", "lag371"]].mean(axis=1)        # last year's level around the same date
    order = [c for c in X.columns if c not in ["dow"] + CODECOLS] + ["dow"] + CODECOLS
    return X[order]


def wape(y, p): return float(np.abs(y - p).sum() / y.sum())


out = {"note": "direct LightGBM per forecast distance; settings and rounds of the chosen RS-10 model, no new tuning",
       "params": PARAMS, "rounds": ROUNDS, "train_window": [str(TRAIN[0]), str(TRAIN[1])], "models": {}}
ytr, yte = tr["y"].to_numpy().astype(np.float64), te["y"].to_numpy().astype(np.float64)
preds = te.select(["unique_id", "date", "y"]).to_pandas()
for h, lags in LAGS.items():
    t = time.time()
    Xtr, Xte = frame(tr, lags), frame(te, lags)
    feats = list(Xtr.columns); ci = [feats.index(c) for c in ["dow"] + CODECOLS]
    m = lgb.train(PARAMS, lgb.Dataset(Xtr.to_numpy(), ytr, feature_name=feats, categorical_feature=ci), num_boost_round=ROUNDS)
    p = np.clip(m.predict(Xte.to_numpy(), num_iteration=ROUNDS), 0, None)
    m.save_model(f"{MOD}/direct_h{h}.txt", num_iteration=ROUNDS)
    preds[f"h{h}"] = p.astype(np.float32)
    out["models"][str(h)] = {"file": f"direct_h{h}.txt", "newest_sales_input_days": min(lags), "lags": lags, "features": feats,
                             "categorical": ["dow"] + CODECOLS, "test_wape": wape(yte, p), "test_bias": float((p.sum() - yte.sum()) / yte.sum()),
                             "train_seconds": round(time.time() - t)}
    print(f"h={h:3d}: test WAPE {wape(yte, p):.4f}, bias {(p.sum() - yte.sum()) / yte.sum():+.1%}, {len(feats)} inputs, "
          f"{time.time() - t:.0f}s", flush=True)
    json.dump(out, open(f"{MOD}/direct_models.json", "w"), indent=1)
out["models"]["14"] = {"file": "lightgbm_final.txt", "newest_sales_input_days": 14, "test_wape": R10["summary"][0]["TEST WAPE"],
                       "note": "the main model (RS-10)"}
json.dump(out, open(f"{MOD}/direct_models.json", "w"), indent=1)
os.makedirs("out", exist_ok=True)
preds.to_parquet("out/direct_test_preds.parquet", index=False)
print("saved app/model/direct_h*.txt, app/model/direct_models.json, out/direct_test_preds.parquet", flush=True)
