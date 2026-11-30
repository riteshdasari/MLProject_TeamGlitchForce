"""Candidate-model simulation on DEVELOPMENT data only (the real test window is never loaded).

For each dataset and each validation fold we train every candidate on data before the fold
and score it on the fold, obeying the 14-day rule (every outcome-based feature is lagged >= 14).

Usage: python sim.py m5|rohlik_sales [n_series_sample]
"""
import json, sys, time, datetime as dt
import numpy as np
import polars as pl
import pyarrow.parquet as pq
import lightgbm as lgb

name = sys.argv[1]
N_SAMPLE = int(sys.argv[2]) if len(sys.argv) > 2 else 0
SEED = 7
meta = json.load(open(f"out/{name}_meta.json"))
TEST_START = dt.datetime.fromisoformat(meta["test_start"])
NT = meta["n_test"]
H = 14
TRAIN_DAYS = 730          # train on the 2 years before each fold
HIST_DAYS = TRAIN_DAYS + 400  # extra history so lag-364 features exist

# validation folds: (a) same season one year before test, (b) last n_test dev days
FOLDS = {
    "seasonal": TEST_START - dt.timedelta(days=364),
    "recent": TEST_START - dt.timedelta(days=NT),
}

# ------------------------------------------------------------------ load
def load():
    pf = pq.ParquetFile(f"data/{name}.parquet")
    ids = pl.read_parquet(f"data/{name}.parquet", columns=["id"])["id"]
    if N_SAMPLE:
        S = pl.read_parquet(f"out/{name}_series.parquet").select("id", "demand_class")
        # stratified by demand class so every class is represented
        keep = (S.with_columns(r=pl.int_range(pl.len()).shuffle(SEED).over("demand_class"),
                               n=pl.len().over("demand_class"))
                 .filter(pl.col("r") < (pl.col("n") * N_SAMPLE / len(S)).ceil())["id"])
        keep = set(keep.to_list())
    else:
        keep = None
    parts = []
    lo = min(FOLDS.values()) - dt.timedelta(days=HIST_DAYS)
    for rb in pf.iter_batches(batch_size=2000):
        w = pl.from_arrow(rb)
        if keep is not None:
            w = w.filter(pl.col("id").is_in(keep))
        if len(w) == 0:
            continue
        lc = [c for c in w.columns if w.schema[c] == pl.List(w.schema[c].inner) ] if False else \
             [c for c, t in w.schema.items() if isinstance(t, pl.List)]
        L = w.explode(lc).filter((pl.col("timestamp") >= lo) & (pl.col("timestamp") < TEST_START))
        parts.append(L)
    df = pl.concat(parts)
    return df

t0 = time.time()
df = load()
print(f"loaded {df['id'].n_unique()} series, {len(df):,} rows in {time.time()-t0:.0f}s", flush=True)

# ------------------------------------------------------------------ dataset-specific prep
if name == "m5":
    df = df.with_columns(
        y=pl.col("target").cast(pl.Float32),
        snap=pl.when(pl.col("state_id") == "CA").then(pl.col("snap_CA"))
               .when(pl.col("state_id") == "TX").then(pl.col("snap_TX")).otherwise(pl.col("snap_WI")).cast(pl.Int8),
        price=pl.col("sell_price"),
        ev_cult=pl.col("event_Cultural").cast(pl.Int8), ev_nat=pl.col("event_National").cast(pl.Int8),
        ev_rel=pl.col("event_Religious").cast(pl.Int8), ev_sport=pl.col("event_Sporting").cast(pl.Int8),
    )
    CATS = ["store_id", "dept_id", "cat_id", "state_id"]
    KNOWN = ["snap", "price", "ev_cult", "ev_nat", "ev_rel", "ev_sport"]
    EXTRA_OUTCOME = []
    GROUP = ["dept_id", "store_id"]
else:  # rohlik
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
    # calendar flags are NaN on unlisted days -> rebuild them per warehouse-date so they're always known
    cal = (df.group_by(["warehouse", "timestamp"])
             .agg(pl.col("holiday").max(), pl.col("shops_closed").max(), pl.col("school").max(), pl.col("wschool").max(),
                  pl.col("orders").max()))
    df = df.drop(["holiday", "shops_closed", "school", "wschool", "orders"]).join(cal, on=["warehouse", "timestamp"], how="left")
    CATS = ["warehouse", "L1_category_name_en", "L2_category_name_en", "L3_category_name_en"]
    KNOWN = ["price", "disc_max", "disc_n", "holiday", "shops_closed", "school", "wschool"]
    EXTRA_OUTCOME = ["avail", "orders"]   # outcome-like -> lagged only
    GROUP = ["L3_category_name_en", "warehouse"]

df = df.sort(["id", "timestamp"])

# ------------------------------------------------------------------ features (all outcome info lagged >= 14)
def s(e, k):  # shift within series
    return e.shift(k).over("id")

y14 = s(pl.col("y"), H)
feats = []
exprs = {}
for k in [14, 21, 28, 35, 42, 49, 56, 364]:
    exprs[f"lag{k}"] = s(pl.col("y"), k)
for w in [7, 28, 56, 182]:
    exprs[f"rm{w}"] = pl.col("y").shift(H).rolling_mean(w, min_samples=1).over("id")
exprs["rs28"] = pl.col("y").shift(H).rolling_std(28, min_samples=2).over("id")
exprs["zero28"] = (pl.col("y") == 0).cast(pl.Float32).shift(H).rolling_mean(28, min_samples=1).over("id")
exprs["dow_mean"] = (s(pl.col("y"), 14) + s(pl.col("y"), 21) + s(pl.col("y"), 28) + s(pl.col("y"), 35)) / 4
df = df.with_columns(**exprs)
# days since last sale / first sale, as known at t-14
df = df.with_columns(_ls=pl.when(pl.col("y") > 0).then(pl.col("timestamp")).otherwise(None).forward_fill().over("id"),
                     _fs=pl.col("timestamp").filter(pl.col("y").is_not_null()).min().over("id"))
df = df.with_columns(
    days_since_sale=(pl.col("timestamp") - s(pl.col("_ls"), H)).dt.total_days(),
    age=(pl.col("timestamp") - pl.col("_fs")).dt.total_days(),
).drop(["_ls", "_fs"])
for c in EXTRA_OUTCOME:
    df = df.with_columns(**{f"{c}_lag14": s(pl.col(c), H),
                            f"{c}_rm28": pl.col(c).shift(H).rolling_mean(28, min_samples=1).over("id")})
# hierarchy level (helps short / new series): group mean of rm28 at each date
df = df.with_columns(grp_rm28=pl.col("rm28").mean().over(GROUP + ["timestamp"]))
# price relative to its own past
df = df.with_columns(price_rel=pl.col("price") / pl.col("price").shift(H).rolling_mean(56, min_samples=1).over("id"))
# calendar
df = df.with_columns(dow=pl.col("timestamp").dt.weekday(), dom=pl.col("timestamp").dt.day(),
                     month=pl.col("timestamp").dt.month(), doy=pl.col("timestamp").dt.ordinal_day(),
                     xmas=((pl.col("timestamp").dt.month() == 12) & (pl.col("timestamp").dt.day() == 25)).cast(pl.Int8))
for c in CATS:
    df = df.with_columns(pl.col(c).cast(pl.Categorical).to_physical().alias(c + "_c"))

FEATS = ([f"lag{k}" for k in [14, 21, 28, 35, 42, 49, 56, 364]] + [f"rm{w}" for w in [7, 28, 56, 182]] +
         ["rs28", "zero28", "dow_mean", "days_since_sale", "age", "grp_rm28", "price_rel"] +
         [f"{c}_lag14" for c in EXTRA_OUTCOME] + [f"{c}_rm28" for c in EXTRA_OUTCOME] +
         KNOWN + ["dow", "dom", "month", "doy", "xmas"] + [c + "_c" for c in CATS])
CAT_FEATS = [c + "_c" for c in CATS] + ["dow"]
print(f"features ready ({len(FEATS)}) in {time.time()-t0:.0f}s", flush=True)

# segment labels (computed from dev data before fold - uses profile of full dev, fine for labelling only)
prof = pl.read_parquet(f"out/{name}_series.parquet").select("id", "demand_class")
df = df.join(prof, on="id", how="left")

# ------------------------------------------------------------------ candidates
def wape(y, p): return float(np.abs(y - p).sum() / y.sum())
def bias(y, p): return float((p - y).sum() / y.sum())
def cost(y, q, cu=2.0, co=1.0):  # ASSUMED proxy for NSC (formula not given): short=2, over=1 per unit
    return float((cu * np.clip(y - q, 0, None) + co * np.clip(q - y, 0, None)).sum() / y.sum())

LGB_BASE = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
                bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=8, seed=SEED)
MODELS = {
    "LGB-L2":        dict(objective="regression"),
    "LGB-Poisson":   dict(objective="poisson"),
    "LGB-Tweedie1.2": dict(objective="tweedie", tweedie_variance_power=1.2),
    "LGB-Tweedie1.5": dict(objective="tweedie", tweedie_variance_power=1.5),
    "LGB-L1":        dict(objective="l1"),
}
ROUNDS = 600

results, seg_rows = [], []
for fold, vstart in FOLDS.items():
    vend = vstart + dt.timedelta(days=NT)
    tr = df.filter((pl.col("timestamp") >= vstart - dt.timedelta(days=TRAIN_DAYS)) & (pl.col("timestamp") < vstart)
                   & pl.col("y").is_not_null() & pl.col("lag14").is_not_null())
    # evaluated rows: valid y in fold, series has >=1 valid obs before fold
    has_hist = df.filter((pl.col("timestamp") < vstart) & pl.col("y").is_not_null())["id"].unique()
    va = df.filter((pl.col("timestamp") >= vstart) & (pl.col("timestamp") < vend) & pl.col("y").is_not_null()
                   & pl.col("id").is_in(has_hist.implode()))
    print(f"\n=== {name} fold={fold} val {vstart.date()}..{(vend-dt.timedelta(days=1)).date()}  "
          f"train rows {len(tr):,}  val rows {len(va):,}  val series {va['id'].n_unique()}", flush=True)
    y = va["y"].to_numpy().astype(np.float64)
    preds = {}
    # --- baselines
    preds["Naive-lag14"] = va["lag14"].fill_null(0).to_numpy()
    preds["SameDOW-mean4"] = va["dow_mean"].fill_null(va["rm28"]).fill_null(0).to_numpy()
    preds["MA28@t-14"] = va["rm28"].fill_null(0).to_numpy()
    # --- LightGBM family
    Xtr = tr.select(FEATS).to_pandas(); ytr = tr["y"].to_numpy()
    Xva = va.select(FEATS).to_pandas()
    dtr = lgb.Dataset(Xtr, ytr, categorical_feature=CAT_FEATS, free_raw_data=False)
    for mname, params in MODELS.items():
        t1 = time.time()
        m = lgb.train({**LGB_BASE, **params}, dtr, num_boost_round=ROUNDS)
        p = np.clip(m.predict(Xva), 0, None)
        preds[mname] = p
        if mname == "LGB-Tweedie1.2":
            imp = sorted(zip(FEATS, m.feature_importance("gain")), key=lambda x: -x[1])[:12]
            print("  top features (Tweedie1.2):", [f for f, _ in imp], flush=True)
        print(f"  {mname:15s} trained in {time.time()-t1:5.0f}s  WAPE={wape(y,p):.4f}", flush=True)
    preds["Ens(Poisson+Tw1.2)"] = (preds["LGB-Poisson"] + preds["LGB-Tweedie1.2"]) / 2
    # --- quantile model for the stocking decision q (cu/(cu+co) = 2/3 under the assumed costs)
    t1 = time.time()
    mq = lgb.train({**LGB_BASE, "objective": "quantile", "alpha": 2 / 3}, dtr, num_boost_round=ROUNDS)
    q_quant = np.clip(mq.predict(Xva), 0, None)
    print(f"  quantile-0.67 trained in {time.time()-t1:.0f}s", flush=True)

    # Christmas closure rule (M5): stores closed on Dec 25 -> forecast & stock 0
    xm = va["xmas"].to_numpy() == 1
    for k in preds:
        preds[k] = preds[k].copy(); preds[k][xm] = 0 if name == "m5" else preds[k][xm]
    q_quant[xm] = 0 if name == "m5" else q_quant[xm]

    for k, p in preds.items():
        results.append(dict(dataset=name, fold=fold, model=k, WAPE=wape(y, p), bias=bias(y, p),
                            cost_q_eq_yhat=cost(y, p)))
    best = min([k for k in preds if k.startswith("LGB") or k.startswith("Ens")], key=lambda k: wape(y, preds[k]))
    results.append(dict(dataset=name, fold=fold, model="q=Quantile0.67 (stock policy)", WAPE=float("nan"),
                        bias=bias(y, q_quant), cost_q_eq_yhat=cost(y, q_quant)))
    # --- segment breakdown for a few models
    seg = va.select("id", "demand_class", "xmas", "age", "days_since_sale", "dow").with_columns(
        short=pl.col("age") < 56, dead=pl.col("days_since_sale") >= 90)
    for k in ["Naive-lag14", "MA28@t-14", "LGB-L2", "LGB-Tweedie1.2", best]:
        p = preds[k]
        for segname, mask in [("all", np.ones(len(y), bool))] + \
                [(f"class={c}", (seg["demand_class"] == c).to_numpy()) for c in seg["demand_class"].unique().to_list() if c] + \
                [("history<56d", seg["short"].fill_null(True).to_numpy()), ("no sale >=90d", seg["dead"].fill_null(False).to_numpy())] + \
                ([("Christmas day", xm)] if xm.any() else []):
            if mask.sum() == 0: continue
            ys, ps = y[mask], p[mask]
            seg_rows.append(dict(dataset=name, fold=fold, model=k, segment=segname, rows=int(mask.sum()),
                                 WAPE=wape(ys, ps) if ys.sum() > 0 else float("nan"),
                                 MAE=float(np.abs(ys - ps).mean()), actual_sum=float(ys.sum()), pred_sum=float(ps.sum())))
    del Xtr, Xva, dtr

R = pl.DataFrame(results); G = pl.DataFrame(seg_rows)
R.write_csv(f"out/sim_{name}_results.csv"); G.write_csv(f"out/sim_{name}_segments.csv")
pl.Config.set_tbl_rows(100); pl.Config.set_tbl_formatting("ASCII_MARKDOWN"); pl.Config.set_tbl_width_chars(200)
print(R.pivot(on="fold", index="model", values=["WAPE", "bias", "cost_q_eq_yhat"]).with_columns(pl.selectors.numeric().round(4)))
print(f"total {time.time()-t0:.0f}s")
