"""Holiday-feature ablation on Rohlik (development data only, same folds/features as sim.py).

Question: do holiday features buy anything, given the model already has day-of-year/month?
  V0 no-holiday   : drop holiday, shops_closed, school, wschool, xmas  (keeps doy/month/dow)
  V1 flags        : current sim.py features (4 flags + xmas)
  V2 flags+dist   : V1 + days_to/since holiday and days_to/since shops_closed (computed from the flags,
                    which are known in advance -> allowed for day t)
Model: LightGBM Tweedie 1.2 (best Rohlik model), 600 rounds, 2 seeds to see run-to-run noise.
Usage: python ablation_holiday.py
"""
import json, time, datetime as dt
import numpy as np
import polars as pl
import pyarrow.parquet as pq
import lightgbm as lgb

name = "rohlik_sales"
meta = json.load(open(f"out/{name}_meta.json"))
TEST_START = dt.datetime.fromisoformat(meta["test_start"])
NT, H, TRAIN_DAYS = meta["n_test"], 14, 730
HIST_DAYS = TRAIN_DAYS + 400
FOLDS = {"seasonal": TEST_START - dt.timedelta(days=364), "recent": TEST_START - dt.timedelta(days=NT)}
CAP = 30

t0 = time.time()
lo = min(FOLDS.values()) - dt.timedelta(days=HIST_DAYS)
parts = []
for rb in pq.ParquetFile(f"data/{name}.parquet").iter_batches(batch_size=2000):
    w = pl.from_arrow(rb)
    lc = [c for c, t in w.schema.items() if isinstance(t, pl.List)]
    parts.append(w.explode(lc).filter((pl.col("timestamp") >= lo) & (pl.col("timestamp") < TEST_START)))
df = pl.concat(parts); del parts
print(f"loaded {len(df):,} rows in {time.time()-t0:.0f}s", flush=True)

disc = [f"type_{i}_discount" for i in range(7)]
df = df.with_columns(
    y=pl.col("sales").fill_nan(None).cast(pl.Float32),
    price=pl.col("sell_price_main").fill_nan(None),
    disc_max=pl.max_horizontal([pl.col(c).fill_nan(None).clip(0, 1) for c in disc]),
    disc_n=pl.sum_horizontal([(pl.col(c).fill_nan(0) > 0).cast(pl.Int8) for c in disc]),
    holiday=pl.col("holiday").fill_nan(None), shops_closed=pl.col("shops_closed").fill_nan(None),
    school=pl.col("school_holidays").fill_nan(None), wschool=pl.col("winter_school_holidays").fill_nan(None),
    avail=pl.col("availability").fill_nan(None), orders=pl.col("total_orders").fill_nan(None),
)
# calendar per warehouse-date (flags are NaN on unlisted product-days)
cal = (df.group_by(["warehouse", "timestamp"])
         .agg(pl.col("holiday").max(), pl.col("shops_closed").max(), pl.col("school").max(),
              pl.col("wschool").max(), pl.col("orders").max())
         .sort(["warehouse", "timestamp"]))
# distance-to-holiday features, from the known-in-advance flags only
def dist(flag):
    hit = pl.when(pl.col(flag) == 1).then(pl.col("timestamp"))
    return [
        ((hit.backward_fill().over("warehouse") - pl.col("timestamp")).dt.total_days()
         .clip(0, CAP).fill_null(CAP).alias(f"to_{flag}")),
        ((pl.col("timestamp") - hit.forward_fill().over("warehouse")).dt.total_days()
         .clip(0, CAP).fill_null(CAP).alias(f"since_{flag}")),
    ]
cal = cal.with_columns(*dist("holiday"), *dist("shops_closed"))
df = (df.drop(["holiday", "shops_closed", "school", "wschool", "orders"])
        .join(cal, on=["warehouse", "timestamp"], how="left").sort(["id", "timestamp"]))

def s(e, k): return e.shift(k).over("id")
ex = {f"lag{k}": s(pl.col("y"), k) for k in [14, 21, 28, 35, 42, 49, 56, 364]}
for w_ in [7, 28, 56, 182]:
    ex[f"rm{w_}"] = pl.col("y").shift(H).rolling_mean(w_, min_samples=1).over("id")
ex["rs28"] = pl.col("y").shift(H).rolling_std(28, min_samples=2).over("id")
ex["zero28"] = (pl.col("y") == 0).cast(pl.Float32).shift(H).rolling_mean(28, min_samples=1).over("id")
ex["dow_mean"] = (s(pl.col("y"), 14) + s(pl.col("y"), 21) + s(pl.col("y"), 28) + s(pl.col("y"), 35)) / 4
df = df.with_columns(**ex)
df = df.with_columns(_ls=pl.when(pl.col("y") > 0).then(pl.col("timestamp")).forward_fill().over("id"),
                     _fs=pl.col("timestamp").filter(pl.col("y").is_not_null()).min().over("id"))
df = df.with_columns(days_since_sale=(pl.col("timestamp") - s(pl.col("_ls"), H)).dt.total_days(),
                     age=(pl.col("timestamp") - pl.col("_fs")).dt.total_days()).drop(["_ls", "_fs"])
for c in ["avail", "orders"]:
    df = df.with_columns(**{f"{c}_lag14": s(pl.col(c), H),
                            f"{c}_rm28": pl.col(c).shift(H).rolling_mean(28, min_samples=1).over("id")})
df = df.with_columns(grp_rm28=pl.col("rm28").mean().over(["L3_category_name_en", "warehouse", "timestamp"]),
                     price_rel=pl.col("price") / pl.col("price").shift(H).rolling_mean(56, min_samples=1).over("id"),
                     dow=pl.col("timestamp").dt.weekday(), dom=pl.col("timestamp").dt.day(),
                     month=pl.col("timestamp").dt.month(), doy=pl.col("timestamp").dt.ordinal_day(),
                     xmas=((pl.col("timestamp").dt.month() == 12) & (pl.col("timestamp").dt.day() == 25)).cast(pl.Int8))
CATS = ["warehouse", "L1_category_name_en", "L2_category_name_en", "L3_category_name_en"]
for c in CATS:
    df = df.with_columns(pl.col(c).cast(pl.Categorical).to_physical().alias(c + "_c"))

BASE = ([f"lag{k}" for k in [14, 21, 28, 35, 42, 49, 56, 364]] + [f"rm{w_}" for w_ in [7, 28, 56, 182]] +
        ["rs28", "zero28", "dow_mean", "days_since_sale", "age", "grp_rm28", "price_rel",
         "avail_lag14", "orders_lag14", "avail_rm28", "orders_rm28", "price", "disc_max", "disc_n",
         "dow", "dom", "month", "doy"] + [c + "_c" for c in CATS])
FLAGS = ["holiday", "shops_closed", "school", "wschool", "xmas"]
DIST = ["to_holiday", "since_holiday", "to_shops_closed", "since_shops_closed"]
VARIANTS = {"V0 no-holiday": BASE, "V1 flags": BASE + FLAGS, "V2 flags+dist": BASE + FLAGS + DIST}
CAT_FEATS = [c + "_c" for c in CATS] + ["dow"]
print(f"features ready in {time.time()-t0:.0f}s", flush=True)

P = dict(objective="tweedie", tweedie_variance_power=1.2, learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
         feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=8)
def wape(y, p): return float(np.abs(y - p).sum() / y.sum())
def bias(y, p): return float((p - y).sum() / y.sum())

rows = []
for fold, vstart in FOLDS.items():
    vend = vstart + dt.timedelta(days=NT)
    tr = df.filter((pl.col("timestamp") >= vstart - dt.timedelta(days=TRAIN_DAYS)) & (pl.col("timestamp") < vstart)
                   & pl.col("y").is_not_null() & pl.col("lag14").is_not_null())
    has_hist = df.filter((pl.col("timestamp") < vstart) & pl.col("y").is_not_null())["id"].unique()
    va = df.filter((pl.col("timestamp") >= vstart) & (pl.col("timestamp") < vend) & pl.col("y").is_not_null()
                   & pl.col("id").is_in(has_hist.implode()))
    y = va["y"].to_numpy().astype(np.float64)
    hol = va["holiday"].to_numpy() == 1
    clo = va["shops_closed"].to_numpy() == 1
    pre = (va["to_holiday"].to_numpy() >= 1) & (va["to_holiday"].to_numpy() <= 3) & ~hol
    post = (va["since_holiday"].to_numpy() >= 1) & (va["since_holiday"].to_numpy() <= 2) & ~hol & ~pre
    normal = ~hol & ~pre & ~post
    segs = {"all": np.ones(len(y), bool), "holiday days": hol, "shops_closed days": clo,
            "1-3 days before holiday": pre, "1-2 days after holiday": post, "normal days": normal}
    hd = sorted(set(va.filter(pl.col("holiday") == 1)["timestamp"].dt.strftime("%m-%d").to_list()))
    print(f"\n=== fold={fold} {vstart.date()}..{(vend-dt.timedelta(days=1)).date()} train {len(tr):,} val {len(va):,}"
          f"  holiday dates in fold: {hd}", flush=True)
    ytr = tr["y"].to_numpy()
    for vname, F in VARIANTS.items():
        dtr = lgb.Dataset(tr.select(F).to_pandas(), ytr, categorical_feature=CAT_FEATS, free_raw_data=False)
        Xva = va.select(F).to_pandas()
        for seed in (7, 8):
            t1 = time.time()
            m = lgb.train({**P, "seed": seed}, dtr, num_boost_round=600)
            p = np.clip(m.predict(Xva), 0, None)
            for sg, mk in segs.items():
                if mk.sum():
                    rows.append(dict(fold=fold, variant=vname, seed=seed, segment=sg, rows=int(mk.sum()),
                                     WAPE=wape(y[mk], p[mk]), bias=bias(y[mk], p[mk])))
            print(f"  {vname:14s} seed {seed}  WAPE all={wape(y,p):.4f}  holiday={wape(y[hol],p[hol]):.4f}  "
                  f"pre={wape(y[pre],p[pre]):.4f}  ({time.time()-t1:.0f}s)", flush=True)
        del dtr, Xva

R = pl.DataFrame(rows)
R.write_csv("out/ablation_holiday.csv")
pl.Config.set_tbl_rows(200); pl.Config.set_tbl_formatting("ASCII_MARKDOWN"); pl.Config.set_tbl_width_chars(250)
S = (R.group_by(["fold", "segment", "variant"])
      .agg(rows=pl.col("rows").first(), WAPE=pl.col("WAPE").mean(), WAPE_seed_gap=(pl.col("WAPE").max() - pl.col("WAPE").min()),
           bias=pl.col("bias").mean())
      .sort(["fold", "segment", "variant"]).with_columns(pl.selectors.float().round(4)))
print(S)
print(f"total {time.time()-t0:.0f}s")
