"""Backtest of the app's long-horizon forecasts (recursive, direct and their average): pretend the data ended on 14 Jan 2024 (the day before the test window), forecast
the whole test window (15 Jan - 2 Jun 2024, up to 140 days ahead) recursively with the saved LightGBM, and compare with the
actual sales. Same logic as the live page after 16 June: real sales while they exist, then the model's own forecasts.
Inputs that need other products' data (availability, orders, category stock-outs) are frozen at the first test day, as in the app.
Price and discounts (types 0-5) are planned in advance, so the actual planned values are used.
Run from the project folder: python app/backtest_recursive.py   ->  app/data/live/recursive_backtest.json"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, "app")
from live import DISC, H, Live  # noqa: E402

D = pd.Timestamp("2024-01-14")                      # pretend the newest sales are from this day
END = pd.Timestamp("2024-06-02")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400

hist = pd.read_parquet("app/data/history.parquet")
L = Live(hist)
P = pd.read_parquet("app/data/forecasts_test.parquet", columns=["unique_id", "date", "y", "m5", "warehouse"])
P["date"] = pd.to_datetime(P["date"])
ids = P.unique_id.drop_duplicates().sample(N, random_state=0).tolist()
t0 = time.time(); out = []
for n, uid in enumerate(ids, 1):
    rows_t = L.test.loc[uid]                                          # this product's test-window input rows (date index)
    wh = P.loc[P.unique_id == uid, "warehouse"].iloc[0]
    y = L.hist[uid].loc[:D].astype(np.float64)
    if len(y) == 0: continue
    t_first = rows_t.index.min()
    last = rows_t.loc[t_first].astype(np.float64).copy(); last["date"] = t_first
    hl = L.history_features(uid, t_first, y)
    d = D + pd.Timedelta(days=1)
    while d <= END:
        days = pd.date_range(d, min(d + pd.Timedelta(days=H - 1), END))
        X = []
        for t in days:
            r, _ = L._future_row(uid, wh, t, y, last, hl)
            if t in rows_t.index:                                     # planned price / discounts of that day
                pr = rows_t.loc[t]; price = float(np.exp(pr["log_price"])); disc = {k: float(pr[k]) for k in DISC}
            else:
                price, disc = float(np.exp(last["log_price"])), {k: 0.0 for k in DISC}
            X.append(L.apply(r, last, price, disc))
        y = pd.concat([y, pd.Series(L.predict(pd.DataFrame(X)), index=days)])
        d = days[-1] + pd.Timedelta(days=1)
    fc = y.loc[D + pd.Timedelta(days=1):]
    a = P[P.unique_id == uid]
    out.append(pd.DataFrame({"unique_id": uid, "date": a.date.values, "y": a.y.values, "direct": a.m5.values,
                             "recursive": fc.reindex(a.date).values}))
    if n % 50 == 0: print(f"{n}/{len(ids)} products, {time.time() - t0:.0f}s", flush=True)
R = pd.concat(out)
R["h"] = (R.date - D).dt.days
# direct forecasts of the same rows (app/train_direct.py): each row from the model trained for its distance, whose sales
# inputs are all at least h days old, so they end on or before the pretend data end
DP = "out/direct_test_preds.parquet"
if os.path.exists(DP):
    Dp = pd.read_parquet(DP); Dp["date"] = pd.to_datetime(Dp["date"])
    R = R.merge(Dp.drop(columns="y"), on=["unique_id", "date"], how="left")
    pick = np.select([R.h <= 14, R.h <= 28, R.h <= 56, R.h <= 91], [R.direct, R.h28, R.h56, R.h91], R.h212)
    R["direct_h"] = pick
    R["average"] = (R.recursive + R.direct_h) / 2
R.to_parquet("out/recursive_backtest_rows.parquet", index=False)
bins = [(1, 14, "1-14 days (no forecast needed as input)"), (15, 28, "15-28 days"), (29, 56, "29-56 days"), (57, 91, "57-91 days"), (92, 140, "92-140 days")]
def w(y, p): return float(np.abs(y - p).sum() / y.sum())
res = {"pretend_data_end": str(D.date()), "products": int(R.unique_id.nunique()), "rows": int(len(R)), "buckets": []}
for lo, hi, lab in bins:
    s = R[(R.h >= lo) & (R.h <= hi)]
    row = {"days after the data": lab, "rows": int(len(s)), "WAPE recursive": w(s.y, s.recursive)}
    if "direct_h" in R:
        row["WAPE direct"] = w(s.y, s.direct_h); row["WAPE average"] = w(s.y, s.average)
    row["WAPE 14-day forecast (RS-10)"] = w(s.y, s.direct)
    row["bias recursive"] = float((s.recursive.sum() - s.y.sum()) / s.y.sum())
    if "direct_h" in R:
        row["bias direct"] = float((s.direct_h.sum() - s.y.sum()) / s.y.sum())
    res["buckets"].append(row)
res["all"] = {"WAPE recursive": w(R.y, R.recursive), "WAPE 14-day forecast (RS-10)": w(R.y, R.direct)}
if "direct_h" in R:
    res["all"].update({"WAPE direct": w(R.y, R.direct_h), "WAPE average": w(R.y, R.average)})
json.dump(res, open("app/data/live/recursive_backtest.json", "w"), indent=1)
print(pd.DataFrame(res["buckets"]).to_string(index=False)); print(res["all"])
