"""3rd-place (Hardy Xu, Kaggle Rohlik v2) feature set as a baseline, on the same folds / model as sim_features.py.

Two versions:
  3rd-place ADAPTED : same feature ideas, but every outcome-based feature ends at t-14 and every statistic
                      uses only data before the validation fold (allowed under our spec)
  3rd-place AS-IS   : as published - yesterday's sales (shift 1), same-day total_orders, same-day listing
                      counts, price/sales stats over all data. BREAKS the 14-day rule -> reference only,
                      shows how much the Kaggle setting gains from information we may not use.
Model: LightGBM Tweedie 1.2, 600 rounds (as sim_features.py; the original used XGBoost).
Run: python sim_3rdplace.py
"""
import time, datetime as dt
import numpy as np
import polars as pl
import lightgbm as lgb

t0 = time.time()
TRAIN_DAYS, NT = 730, 140
TEST_START = dt.datetime(2024, 1, 15)
FOLDS = {"seasonal": TEST_START - dt.timedelta(days=364), "recent": TEST_START - dt.timedelta(days=NT)}
STATS_END = min(FOLDS.values())          # statistics for the adapted version use only data before this date

df = pl.read_parquet("data/kaggle/rohlik_combined.parquet").filter(pl.col("date") < TEST_START)
df = df.with_columns(pl.col("date").cast(pl.Datetime("us"))).sort(["unique_id", "date"])
disc = [f"type_{i}_discount" for i in range(7)]
df = df.with_columns(y=pl.col("sales").cast(pl.Float32), family=pl.col("name").str.split("_").list.first(),
                     **{c: pl.col(c).clip(0, 1) for c in disc})
df = df.with_columns(max_discount=pl.max_horizontal([pl.col(f"type_{i}_discount") for i in range(6)]),
                     log_price=pl.col("sell_price_main").log(),
                     year_=pl.col("date").dt.year(), trend=(pl.col("date") - dt.datetime(2020, 1, 1)).dt.total_days(),
                     sin_day=(2 * np.pi * pl.col("doy") / 365).sin(), cos_day=(2 * np.pi * pl.col("doy") / 365).cos(),
                     cn_wh=pl.col("family") + "_" + pl.col("warehouse"))

# calendar as in 3rd place: holiday only where a name exists (drops Easter Sat/Sun), day before / after holiday
cal = (df.select("warehouse", "date", "holiday", "holiday_name").unique(["warehouse", "date"]).sort(["warehouse", "date"])
         .with_columns(hol3=(pl.col("holiday") == 1) & pl.col("holiday_name").is_not_null()
                       & ~pl.col("holiday_name").is_in(["Easter Saturday", "Easter Sunday"])))
hit = pl.when(pl.col("hol3")).then(pl.col("date"))
cal = cal.with_columns(
    hol3=pl.col("hol3").cast(pl.Int8),
    day_before_holiday=((hit.backward_fill().over("warehouse") - pl.col("date")).dt.total_days() == 1).cast(pl.Int8),
    day_after_holiday=((pl.col("date") - hit.forward_fill().over("warehouse")).dt.total_days() == 1).cast(pl.Int8),
).select("warehouse", "date", "hol3", "day_before_holiday", "day_after_holiday")
df = df.join(cal, on=["warehouse", "date"], how="left")

# warehouse-level orders (median per warehouse-date), 14-day mean and EWM(1/56)
wo = (df.filter(pl.col("on_offer")).group_by(["warehouse", "date"]).agg(med_orders=pl.col("total_orders").median())
        .sort(["warehouse", "date"])
        .with_columns(mean_orders_14d=pl.col("med_orders").rolling_mean(14, min_samples=1).over("warehouse"),
                      ewm_orders_56=pl.col("med_orders").ewm_mean(alpha=1 / 56).over("warehouse")))

def build(shift, leaky):
    """shift = how many days old the newest sales / listing / orders information may be (1 as-is, 14 adapted)."""
    d = df
    # orders: same-day (as-is) or shifted by 14 days at warehouse level (adapted)
    w = wo if leaky else wo.with_columns(pl.col("date") + pl.duration(days=14))
    d = d.join(w, on=["warehouse", "date"], how="left")
    # listing-based counts
    if leaky:
        d = d.with_columns(cn_total_products=pl.col("on_offer").sum().over(["date", "warehouse", "family"]),
                           name_num_warehouses=pl.col("on_offer").sum().over(["date", "name"]))
    else:
        cnt = (d.group_by(["warehouse", "family", "date"]).agg(cn_total_products=pl.col("on_offer").sum())
                 .with_columns(pl.col("date") + pl.duration(days=14)))
        d = d.join(cnt, on=["warehouse", "family", "date"], how="left").with_columns(
            name_num_warehouses=pl.col("warehouse").n_unique().over("name"))
    d = d.with_columns(
        cn_discount_avg=pl.col("max_discount").mean().over(["date", "warehouse", "family"]),
        num_sales_days_28d=pl.col("on_offer").cast(pl.Int16).shift(shift).rolling_sum(28, min_samples=1).over("unique_id"),
        last_sales_ema005=pl.col("y").shift(shift).ewm_mean(alpha=0.005, ignore_nulls=True).over("unique_id"),
        total_orders_feat=(pl.col("total_orders") if leaky else pl.col("total_orders").shift(14).over("unique_id")),
        type6_feat=(pl.col("type_6_discount") if leaky else pl.col("type_6_discount").shift(14).over("unique_id")),
    )
    stats = d if leaky else d.filter(pl.col("date") < STATS_END)
    pstat = stats.group_by("unique_id").agg(p_mean=pl.col("log_price").mean(), p_std=pl.col("log_price").std())
    sstat = stats.group_by(["family", "warehouse"]).agg(s_mean=pl.col("y").mean(), s_std=pl.col("y").std())
    d = (d.join(pstat, on="unique_id", how="left").join(sstat, on=["family", "warehouse"], how="left")
           .with_columns(price_scaled=pl.when(pl.col("p_std") > 0).then((pl.col("log_price") - pl.col("p_mean")) / pl.col("p_std")).otherwise(0.0))
           .with_columns(price_detrended=pl.col("price_scaled") - pl.col("price_scaled").mean().over(["date", "warehouse"]),
                         cn_sales_sum=pl.col("last_sales_ema005").sum().over(["family", "warehouse", "date"]),
                         last_sales_zs=(pl.col("last_sales_ema005") - pl.col("s_mean")) / pl.col("s_std")))
    return d

CATS = ["warehouse", "L1_category_name_en", "L2_category_name_en", "L3_category_name_en", "L4_category_name_en", "family", "cn_wh"]
NUM = ["year_", "dow", "trend", "doy", "sin_day", "cos_day", "log_price", "max_discount"] + [f"type_{i}_discount" for i in range(6)] + \
      ["type6_feat", "total_orders_feat", "cn_total_products", "cn_discount_avg", "name_num_warehouses", "num_sales_days_28d",
       "price_detrended", "med_orders", "mean_orders_14d", "ewm_orders_56", "hol3", "day_before_holiday", "day_after_holiday",
       "shops_closed", "winter_school_holidays", "school_holidays", "last_sales_ema005", "cn_sales_sum", "last_sales_zs"]
FEATS = NUM + [c + "_c" for c in CATS]

P = dict(objective="tweedie", tweedie_variance_power=1.2, learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
         feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=8, seed=7)
def wape(y, p): return float(np.abs(y - p).sum() / y.sum())
def bias(y, p): return float((p - y).sum() / y.sum())

rows, imps = [], {}
for vname, shift, leaky in [("3rd-place ADAPTED (t-14)", 14, False), ("3rd-place AS-IS (breaks 14-day rule)", 1, True)]:
    d = build(shift, leaky)
    for c in CATS:
        d = d.with_columns(pl.col(c).cast(pl.Categorical).to_physical().alias(c + "_c"))
    d = d.with_columns([pl.col(c).cast(pl.Float32) for c in NUM]).select(
        ["unique_id", "date", "y", "on_offer", "holiday", "days_to_holiday", "type_6_discount"] + FEATS)
    print(f"{vname}: features ready in {time.time()-t0:.0f}s", flush=True)
    for fold, vstart in FOLDS.items():
        vend = vstart + dt.timedelta(days=NT)
        tr = d.filter((pl.col("date") >= vstart - dt.timedelta(days=TRAIN_DAYS)) & (pl.col("date") < vstart) & pl.col("on_offer"))
        hist = d.filter((pl.col("date") < vstart) & pl.col("on_offer"))["unique_id"].unique()
        va = d.filter((pl.col("date") >= vstart) & (pl.col("date") < vend) & pl.col("on_offer") & pl.col("unique_id").is_in(hist.implode()))
        y = va["y"].to_numpy().astype(np.float64)
        segs = {"all": np.ones(len(y), bool), "holiday days": va["holiday"].to_numpy() == 1,
                "1-3 days before holiday": ((va["days_to_holiday"] >= 1) & (va["days_to_holiday"] <= 3)).to_numpy(),
                "promo day (types 0-5)": va["max_discount"].fill_null(0).to_numpy() > 0,
                "type-6 promo day": va["type_6_discount"].fill_null(0).to_numpy() > 0}
        t1 = time.time()
        m = lgb.train(P, lgb.Dataset(tr.select(FEATS).to_pandas(), tr["y"].to_numpy(),
                                     categorical_feature=[c + "_c" for c in CATS] + ["dow"]), num_boost_round=600)
        p = np.clip(m.predict(va.select(FEATS).to_pandas()), 0, None)
        for sg, mk in segs.items():
            rows.append(dict(fold=fold, variant=vname, segment=sg, rows=int(mk.sum()), WAPE=wape(y[mk], p[mk]), bias=bias(y[mk], p[mk])))
        g = m.feature_importance("gain"); imps[(vname, fold)] = sorted(zip(FEATS, g / g.sum()), key=lambda x: -x[1])[:12]
        print(f"  {fold:9s} {vname:38s} WAPE={wape(y,p):.4f} bias={bias(y,p):+.3f} ({time.time()-t1:.0f}s)", flush=True)
        del tr, va, m
    del d

R = pl.DataFrame(rows); R.write_csv("out/sim_3rdplace.csv")
pl.Config.set_tbl_rows(100); pl.Config.set_tbl_formatting("ASCII_MARKDOWN"); pl.Config.set_tbl_width_chars(250)
print(R.pivot(on="fold", index=["segment", "variant"], values="WAPE").with_columns(pl.selectors.float().round(4)))
for k, v in imps.items():
    print(k, ", ".join(f"{a} {b:.3f}" for a, b in v))
print(f"total {time.time()-t0:.0f}s")
