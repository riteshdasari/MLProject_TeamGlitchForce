"""Collects what the live model page needs into app/data/live/ and app/model/ - nothing is trained.
  - calendar_features.parquet : the calendar features of notebook 03 for every warehouse and day up to 2024-12-31
  - latest_features.parquet   : the 64 model features of each product on its last day in the data (base for new days)
  - test_features.parquet     : the 64 model features of every test-window row (for what-if on real days)
  - sales_test.parquet        : the competition's planned prices and discounts for 3-16 June 2024 (no sales)
  - app/model/                : the saved final LightGBM (and other saved models when their files exist)
Run from the project folder:  python app/prepare_live_data.py"""
import json
import os
import shutil

import numpy as np
import polars as pl

OUT, MOD = "app/data/live", "app/model"
os.makedirs(OUT, exist_ok=True); os.makedirs(MOD, exist_ok=True)
card = json.load(open("kaggle_results/rs-16-lightgbm-final-model/lightgbm_model_card.json"))
FEATS = card["features_in_order"]

# ---- 1. calendar features: same code as notebook 03, section 2
cal = (pl.read_csv("data/kaggle/calendar.csv", try_parse_dates=True).with_columns(pl.col("date").cast(pl.Datetime("us")))
         .sort(["warehouse", "date"]))
def to_since(flag):
    hit = pl.when(pl.col(flag) == 1).then(pl.col("date"))
    nxt = (hit.backward_fill().over("warehouse") - pl.col("date")).dt.total_days()
    prv = (pl.col("date") - hit.forward_fill().over("warehouse")).dt.total_days()
    return nxt.clip(upper_bound=30).fill_null(30), prv.clip(upper_bound=30).fill_null(30)
t_h, s_h = to_since("holiday"); t_c, s_c = to_since("shops_closed")
cal = cal.with_columns(
    is_event=(pl.col("holiday_name").is_not_null() & (pl.col("holiday") == 0)).cast(pl.Int8),
    days_to_holiday=t_h, days_since_holiday=s_h, days_to_closed=t_c, days_since_closed=s_c,
    dow=pl.col("date").dt.weekday() - 1, dom=pl.col("date").dt.day(), month=pl.col("date").dt.month(),
    doy=pl.col("date").dt.ordinal_day(),
    trend=(pl.col("date") - pl.lit(np.datetime64("2020-01-01"))).dt.total_days())
cal = cal.with_columns(sin_doy=(2 * np.pi * pl.col("doy") / 365.25).sin(), cos_doy=(2 * np.pi * pl.col("doy") / 365.25).cos())
CALF = ["holiday", "shops_closed", "winter_school_holidays", "school_holidays", "is_event", "days_to_holiday", "days_since_holiday",
        "days_to_closed", "days_since_closed", "dow", "dom", "month", "doy", "trend", "sin_doy", "cos_doy"]
cal = cal.filter(pl.col("date") >= np.datetime64("2023-01-01")).select(["warehouse", "date", "holiday_name"] + CALF)
cal.write_parquet(f"{OUT}/calendar_features.parquet")
print("calendar:", cal.height, "rows up to", cal["date"].max())

# ---- 2./3. feature rows
# The integer codes of warehouse / category / family depend on the run of notebook 03. The models were trained on the Kaggle
# run, so the codes of our local copy are replaced by the Kaggle codes (exported from the Kaggle run).
F = pl.scan_parquet("out/nb/rohlik_features.parquet")
keep = ["unique_id", "date"] + FEATS
CODES = "app/data/live/category_codes.csv"  # category codes of the Kaggle feature run
codecols = [c for c in card["categorical"] if c != "dow"]
codes = pl.read_csv(CODES).select(["unique_id"] + codecols) if os.path.exists(CODES) else None
if codes is None:
    print("WARNING: category_codes.csv missing - live forecasts will use the local codes and be WRONG")
def recode(d):
    if codes is None: return d
    n = d.height
    d = d.drop(codecols).join(codes.with_columns([pl.col(c).cast(pl.Float32) for c in codecols]), on="unique_id", how="left")
    assert d.height == n and d[codecols[0]].null_count() == 0
    return d.select(keep)
latest = (F.filter(pl.col("on_offer")).sort(["unique_id", "date"]).group_by("unique_id").agg(pl.all().last())
           .select(keep).collect())
latest = recode(latest)
latest.write_parquet(f"{OUT}/latest_features.parquet")
print("latest features:", latest.height, "products, last day", latest["date"].max())
test = F.filter(pl.col("on_offer") & (pl.col("date") >= np.datetime64("2024-01-15"))).select(keep).collect()
test = recode(test.with_columns([pl.col(c).cast(pl.Float32) for c in FEATS]))
test.write_parquet(f"{OUT}/test_features.parquet", compression="zstd", compression_level=19)
print("test features:", test.height, "rows")

# ---- 4. planned prices and discounts for 3-16 June 2024
st = pl.read_csv("kaggle_results/rs-16-lightgbm-final-model/sales_test.csv", try_parse_dates=True)
st.select(["unique_id", "date", "sell_price_main"] + [f"type_{i}_discount" for i in range(7)]).write_parquet(f"{OUT}/sales_test.parquet")
print("sales_test:", st.height, "rows", st["date"].min(), "..", st["date"].max())

# ---- 5. models
for src in ["kaggle_results/rs-16-lightgbm-final-model/lightgbm_final.txt", "kaggle_results/rs-16-lightgbm-final-model/lightgbm_model_card.json"]:
    shutil.copy(src, MOD)
for d in sorted(os.listdir("kaggle_results")):
    if d.startswith("rs-17"):
        for f in os.listdir(f"kaggle_results/{d}"):
            if f.endswith(("_final.joblib", "_final.json", "_final.cbm", "_model_card.json")):
                size = os.path.getsize(f"kaggle_results/{d}/{f}") / 1e6
                if size > 95:
                    print(f"skipped {f}: {size:,.0f} MB is too big for GitHub (100 MB limit)"); continue
                shutil.copy(f"kaggle_results/{d}/{f}", MOD)
# ---- 6. check: the live model on the saved test features must give the forecasts RS-10 saved on Kaggle
import lightgbm as lgb
import pandas as pd
b = lgb.Booster(model_file=f"{MOD}/lightgbm_final.txt")
R = pd.read_parquet("kaggle_results/rs-10-lightgbm/pred_lightgbm.parquet")
R = R[R.window == "test"][["unique_id", "date", "pred"]]; R["date"] = pd.to_datetime(R["date"])
T = test.to_pandas().merge(R, on=["unique_id", "date"], how="inner")
p = np.clip(b.predict(T[FEATS].to_numpy(np.float32), num_iteration=card["rounds"]), 0, None)
chk = {"rows": int(len(T)), "mean_abs_difference": float(np.abs(p - T.pred).mean()), "max_abs_difference": float(np.abs(p - T.pred).max()),
       "correlation": float(np.corrcoef(p, T.pred)[0, 1]), "kaggle_codes_used": codes is not None}
chk["ok"] = bool(chk["kaggle_codes_used"] and chk["correlation"] > 0.9999)
json.dump(chk, open(f"{OUT}/live_check.json", "w"), indent=1)
print("live check vs RS-10 test forecasts:", chk)

for f in sorted(os.listdir(OUT)) + sorted(os.listdir(MOD)):
    p = f"{OUT}/{f}" if os.path.exists(f"{OUT}/{f}") else f"{MOD}/{f}"
    print(f"  {p}: {os.path.getsize(p) / 1e6:.1f} MB")
