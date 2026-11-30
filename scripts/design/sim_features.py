"""Feature-group simulation on Rohlik (Kaggle files, development data only; test window never used).

Adds feature groups one at a time (cumulative) and measures validation WAPE on two folds:
  F1 sales history     : lags >= 14, rolling stats ending t-14, same-weekday mean, days since sale, age
  F2 + calendar        : holiday / closure flags, days to/since, is_event, date parts, trend, sin/cos
  F3 + price & promo   : price_rel (vs 56-day mean ending t-14), log price, max discount types 0-5 (day t),
                          number of active promo types, type 6 lagged 14 (outcome-like)
  F4 + lagged outcomes : availability and total_orders, lag 14 and 28-day mean ending t-14
  F5 + family/hierarchy: product family (name prefix), family avg discount (day t), family products on offer
                          (t-14), family and L3 sales level (t-14), number of warehouses (static)
  F6 + smoothed level  : exponentially weighted past sales (ending t-14, skips gaps), days listed in last 28
  F6 + type6 same-day  : F6 but discount type 6 for day t itself (measures the cost of the safe choice)
Model: LightGBM Tweedie 1.2, 600 rounds (same settings everywhere). Run: python sim_features.py
"""
import time, datetime as dt
import numpy as np
import polars as pl
import lightgbm as lgb

t0 = time.time()
H, TRAIN_DAYS = 14, 730
TEST_START = dt.datetime(2024, 1, 15)
NT = 140
FOLDS = {"seasonal": TEST_START - dt.timedelta(days=364), "recent": TEST_START - dt.timedelta(days=NT)}

df = pl.read_parquet("data/kaggle/rohlik_combined.parquet").filter(pl.col("date") < TEST_START)
df = df.with_columns(pl.col("date").cast(pl.Datetime("us"))).sort(["unique_id", "date"])
disc = [f"type_{i}_discount" for i in range(7)]
df = df.with_columns(
    y=pl.col("sales").cast(pl.Float32),
    family=pl.col("name").str.split("_").list.first(),
    **{c: pl.col(c).clip(0, 1) for c in disc},
).with_columns(
    max_disc05=pl.max_horizontal([pl.col(f"type_{i}_discount") for i in range(6)]),
    n_promo05=pl.sum_horizontal([(pl.col(f"type_{i}_discount") > 0).cast(pl.Int8) for i in range(6)]),
)
print(f"loaded {len(df):,} grid rows ({df['on_offer'].sum():,} with sales) in {time.time()-t0:.0f}s", flush=True)

def s(e, k=H): return e.shift(k).over("unique_id")
y14 = pl.col("y").shift(H)
# ---------------- F1 sales history
ex = {f"lag{k}": s(pl.col("y"), k) for k in [14, 21, 28, 35, 42, 49, 56, 364]}
for w in [7, 28, 56, 182]:
    ex[f"rm{w}"] = y14.rolling_mean(w, min_samples=1).over("unique_id")
ex["rs28"] = y14.rolling_std(28, min_samples=2).over("unique_id")
ex["zero28"] = (pl.col("y") == 0).cast(pl.Float32).shift(H).rolling_mean(28, min_samples=1).over("unique_id")
ex["dow_mean"] = pl.mean_horizontal([s(pl.col("y"), k) for k in (14, 21, 28, 35)])
df = df.with_columns(**ex)
df = df.with_columns(_ls=pl.when(pl.col("y") > 0).then(pl.col("date")).forward_fill().over("unique_id"),
                     _fs=pl.col("date").min().over("unique_id"))
df = df.with_columns(days_since_sale=(pl.col("date") - s(pl.col("_ls"))).dt.total_days(),
                     age=(pl.col("date") - pl.col("_fs")).dt.total_days()).drop(["_ls", "_fs"])
F1 = list(ex) + ["days_since_sale", "age"]

# ---------------- F2 calendar (known in advance)
df = df.with_columns(trend=(pl.col("date") - dt.datetime(2020, 1, 1)).dt.total_days(),
                     sin_doy=(2 * np.pi * pl.col("doy") / 365.25).sin(), cos_doy=(2 * np.pi * pl.col("doy") / 365.25).cos())
F2 = ["holiday", "shops_closed", "winter_school_holidays", "school_holidays", "is_event", "days_to_holiday",
      "days_since_holiday", "days_to_closed", "days_since_closed", "dow", "dom", "month", "doy", "trend", "sin_doy", "cos_doy"]

# ---------------- F3 price & promotions
df = df.with_columns(
    price_rel=pl.col("sell_price_main") / pl.col("sell_price_main").shift(H).rolling_mean(56, min_samples=1).over("unique_id"),
    log_price=pl.col("sell_price_main").log(),
    disc6_lag14=s(pl.col("type_6_discount")),
)
F3 = ["price_rel", "log_price", "max_disc05", "n_promo05"] + [f"type_{i}_discount" for i in range(6)] + ["disc6_lag14"]

# ---------------- F4 lagged outcome-like columns
for c, nm in [("availability", "avail"), ("total_orders", "orders")]:
    df = df.with_columns(**{f"{nm}_lag14": s(pl.col(c)),
                            f"{nm}_rm28": pl.col(c).shift(H).rolling_mean(28, min_samples=1).over("unique_id")})
F4 = ["avail_lag14", "avail_rm28", "orders_lag14", "orders_rm28"]

# ---------------- F5 family / hierarchy
fam = (df.group_by(["warehouse", "family", "date"])
         .agg(fam_disc_avg=pl.col("max_disc05").mean(), _fam_on=pl.col("on_offer").sum(), _fam_rm28=pl.col("rm28").mean()))
fam_lag = fam.select("warehouse", "family", (pl.col("date") + pl.duration(days=H)).alias("date"),
                     pl.col("_fam_on").alias("fam_on_offer_lag14"))
df = (df.join(fam.select("warehouse", "family", "date", "fam_disc_avg", pl.col("_fam_rm28").alias("fam_rm28")),
              on=["warehouse", "family", "date"], how="left")
        .join(fam_lag, on=["warehouse", "family", "date"], how="left"))
nwh = df.group_by("product_unique_id").agg(n_warehouses=pl.col("warehouse").n_unique())
df = df.join(nwh, on="product_unique_id", how="left").with_columns(
    l3_rm28=pl.col("rm28").mean().over(["L3_category_name_en", "warehouse", "date"]))
F5 = ["fam_disc_avg", "fam_on_offer_lag14", "fam_rm28", "l3_rm28", "n_warehouses"]

# ---------------- F6 smoothed level that survives gaps + listing history
df = df.with_columns(
    ewm_fast=y14.ewm_mean(alpha=0.1, ignore_nulls=True).over("unique_id"),
    ewm_slow=y14.ewm_mean(alpha=0.01, ignore_nulls=True).over("unique_id"),
    days_listed28=pl.col("on_offer").cast(pl.Int16).shift(H).rolling_sum(28, min_samples=1).over("unique_id"),
)
F6 = ["ewm_fast", "ewm_slow", "days_listed28"]

CATS = ["warehouse", "L1_category_name_en", "L2_category_name_en", "L3_category_name_en", "L4_category_name_en", "family"]
for c in CATS:
    df = df.with_columns(pl.col(c).cast(pl.Categorical).to_physical().alias(c + "_c"))
CATC = [c + "_c" for c in CATS]

# segment label only (not a feature): gap before this day
df = df.with_columns(_lo=pl.when(pl.col("on_offer")).then(pl.col("date")).forward_fill().over("unique_id"))
df = df.with_columns(gap_before=(pl.col("date") - s(pl.col("_lo"), 1)).dt.total_days() - 1).drop("_lo")

VARIANTS = {
    "F1 sales history": F1 + CATC,
    "F2 +calendar": F1 + F2 + CATC,
    "F3 +price/promo": F1 + F2 + F3 + CATC,
    "F4 +lagged avail/orders": F1 + F2 + F3 + F4 + CATC,
    "F5 +family/hierarchy": F1 + F2 + F3 + F4 + F5 + CATC,
    "F6 +smoothed level": F1 + F2 + F3 + F4 + F5 + F6 + CATC,
    "F6 but type6 same-day": [f for f in F1 + F2 + F3 + F4 + F5 + F6 if f != "disc6_lag14"] + ["type_6_discount"] + CATC,
}
ALL = sorted(set(sum(VARIANTS.values(), [])))
num = [c for c in ALL if c not in CATC]
df = df.with_columns([pl.col(c).cast(pl.Float32) for c in num])
keep = ["unique_id", "date", "y", "on_offer", "gap_before"] + ALL
df = df.select(keep)
print(f"features ready ({len(ALL)}) in {time.time()-t0:.0f}s", flush=True)

P = dict(objective="tweedie", tweedie_variance_power=1.2, learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
         feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=8, seed=7)
def wape(y, p): return float(np.abs(y - p).sum() / y.sum())
def bias(y, p): return float((p - y).sum() / y.sum())

rows, imps = [], {}
for fold, vstart in FOLDS.items():
    vend = vstart + dt.timedelta(days=NT)
    tr = df.filter((pl.col("date") >= vstart - dt.timedelta(days=TRAIN_DAYS)) & (pl.col("date") < vstart)
                   & pl.col("on_offer") & pl.col("lag14").is_not_null())
    hist = df.filter((pl.col("date") < vstart) & pl.col("on_offer"))["unique_id"].unique()
    va = df.filter((pl.col("date") >= vstart) & (pl.col("date") < vend) & pl.col("on_offer")
                   & pl.col("unique_id").is_in(hist.implode()))
    y = va["y"].to_numpy().astype(np.float64)
    segs = {"all": np.ones(len(y), bool),
            "holiday days": va["holiday"].to_numpy() == 1,
            "1-3 days before holiday": ((va["days_to_holiday"] >= 1) & (va["days_to_holiday"] <= 3)).to_numpy(),
            "promo day (types 0-5)": va["max_disc05"].fill_null(0).to_numpy() > 0,
            "type-6 promo day": va["type_6_discount"].fill_null(0).to_numpy() > 0,
            "back after gap >=14d": va["gap_before"].fill_null(0).to_numpy() >= 14,
            "history < 56 days": va["age"].to_numpy() < 56}
    print(f"\n=== {fold}: val {vstart.date()}..{(vend-dt.timedelta(days=1)).date()} | train {len(tr):,} | val {len(va):,}", flush=True)
    base = {"SameDOW-mean4": va["dow_mean"].fill_null(va["rm28"]).fill_null(0).to_numpy(),
            "MA28@t-14": va["rm28"].fill_null(0).to_numpy()}
    for k, p in base.items():
        for sg, mk in segs.items():
            rows.append(dict(fold=fold, variant=k, segment=sg, rows=int(mk.sum()), WAPE=wape(y[mk], p[mk]), bias=bias(y[mk], p[mk])))
        print(f"  {k:24s} WAPE={wape(y,p):.4f}", flush=True)
    ytr = tr["y"].to_numpy()
    for vname, F in VARIANTS.items():
        t1 = time.time()
        cat = [c for c in F if c in CATC] + (["dow"] if "dow" in F else [])
        dtr = lgb.Dataset(tr.select(F).to_pandas(), ytr, categorical_feature=cat, free_raw_data=True)
        m = lgb.train(P, dtr, num_boost_round=600)
        p = np.clip(m.predict(va.select(F).to_pandas()), 0, None)
        for sg, mk in segs.items():
            rows.append(dict(fold=fold, variant=vname, segment=sg, rows=int(mk.sum()), WAPE=wape(y[mk], p[mk]), bias=bias(y[mk], p[mk])))
        if vname == "F6 +smoothed level":
            g = m.feature_importance("gain"); imps[fold] = sorted(zip(F, g / g.sum()), key=lambda x: -x[1])
        print(f"  {vname:24s} WAPE={wape(y,p):.4f} bias={bias(y,p):+.3f} ({time.time()-t1:.0f}s)", flush=True)
        del dtr, m

R = pl.DataFrame(rows); R.write_csv("out/sim_features.csv")
pl.Config.set_tbl_rows(200); pl.Config.set_tbl_formatting("ASCII_MARKDOWN"); pl.Config.set_tbl_width_chars(250)
order = ["SameDOW-mean4", "MA28@t-14"] + list(VARIANTS)
piv = R.pivot(on="fold", index=["segment", "variant"], values="WAPE").with_columns(pl.selectors.float().round(4))
for sg in R["segment"].unique(maintain_order=True):
    print(f"\n--- {sg}"); print(piv.filter(pl.col("segment") == sg).drop("segment")
                              .with_columns(o=pl.col("variant").replace_strict(order, list(range(len(order))))).sort("o").drop("o"))
for f, imp in imps.items():
    print(f"\nTop 20 features by gain ({f}):", ", ".join(f"{a} {b:.3f}" for a, b in imp[:20]))
    pl.DataFrame(imp, schema=["feature", "gain_share"], orient="row").write_csv(f"out/sim_features_importance_{f}.csv")
print(f"total {time.time()-t0:.0f}s")
