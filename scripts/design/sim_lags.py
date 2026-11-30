"""Lag sweep (Rohlik, 14-day rule). Step 1: autocorrelation of daily sales at lags 14..371, per product, on data
before the first validation fold only (2023-01-16), median across products. Step 2: keep every other feature of the
best set (BASE + W2 + W3b + W4) fixed and swap only the explicit lag columns; compare WAPE on both folds.
Run: python sim_lags.py
"""
import time, datetime as dt
import numpy as np
import polars as pl
import lightgbm as lgb

t0 = time.time()
H, TRAIN_DAYS, NT = 14, 730, 140
TEST_START = dt.datetime(2024, 1, 15)
FOLDS = {"seasonal": TEST_START - dt.timedelta(days=364), "recent": TEST_START - dt.timedelta(days=NT)}

df = pl.read_parquet("data/kaggle/rohlik_combined.parquet").filter(pl.col("date") < TEST_START)
df = df.with_columns(pl.col("date").cast(pl.Datetime("us"))).sort(["unique_id", "date"])
disc = [f"type_{i}_discount" for i in range(7)]
df = df.with_columns(y=pl.col("sales").cast(pl.Float32), family=pl.col("name").str.split("_").list.first(),
                     **{c: pl.col(c).clip(0, 1) for c in disc}).with_columns(
    max_disc05=pl.max_horizontal([pl.col(f"type_{i}_discount") for i in range(6)]),
    max_disc06=pl.max_horizontal([pl.col(f"type_{i}_discount") for i in range(7)]),
    n_promo05=pl.sum_horizontal([(pl.col(f"type_{i}_discount") > 0).cast(pl.Int8) for i in range(6)]))

def s(e, k=H): return e.shift(k).over("unique_id")
y14 = pl.col("y").shift(H)
# ---------------- BASE = F1..F4 (identical to sim_features.py)
ALL_LAGS = list(range(14, 64)) + [70, 77, 84, 91, 182, 357, 364, 371]
ex = {f"lag{k}": s(pl.col("y"), k) for k in ALL_LAGS}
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
F1 = [c for c in ex if not c.startswith("lag")] + ["days_since_sale", "age"]
LAGC = [f"lag{k}" for k in ALL_LAGS]

# ---------------- Step 1: autocorrelation (development data before the first validation fold)
CUT = min(FOLDS.values())
dev = df.filter((pl.col("date") < CUT) & pl.col("y").is_not_null())
def corr_k(c):
    m = pl.col(c).is_not_null()
    return pl.corr(pl.col("y").filter(m), pl.col(c).filter(m)).alias(c)
acf_raw = dev.group_by("unique_id").agg([corr_k(c) for c in LAGC] + [pl.len().alias("n")]).filter(pl.col("n") >= 400)
acf_tab = pl.DataFrame({"lag": ALL_LAGS,
                        "median_acf": [acf_raw[c].drop_nans().median() for c in LAGC],
                        "mean_acf": [acf_raw[c].drop_nans().mean() for c in LAGC]})
# same after removing the slow level (sales / 28-day mean ending t-14), so the weekly / yearly shape shows clearly
dev2 = dev.with_columns(_r=pl.col("y") / pl.col("rm28"))
for c in LAGC:
    dev2 = dev2.with_columns((pl.col(c) / pl.col("rm28").shift(int(c[3:])).over("unique_id")).alias(c))
acf_det = dev2.group_by("unique_id").agg([pl.corr(pl.col("_r").filter(pl.col(c).is_not_null() & pl.col("_r").is_finite() & pl.col(c).is_finite()),
                                                   pl.col(c).filter(pl.col(c).is_not_null() & pl.col("_r").is_finite() & pl.col(c).is_finite())).alias(c)
                                           for c in LAGC] + [pl.len().alias("n")]).filter(pl.col("n") >= 400)
acf_tab = acf_tab.with_columns(pl.Series("median_acf_detrended", [acf_det[c].drop_nans().median() for c in LAGC]))
acf_tab = acf_tab.with_columns(pl.selectors.float().round(3))
acf_tab.write_csv("out/lag_acf.csv")
pl.Config.set_tbl_rows(100); pl.Config.set_tbl_formatting("ASCII_MARKDOWN")
print(f"ACF over {len(acf_raw):,} products with >= 400 days before {CUT.date()}"); print(acf_tab)
del dev, dev2
TOP_ACF = acf_tab.filter(pl.col("lag") <= 63).sort("median_acf_detrended", descending=True)["lag"].head(8).sort().to_list()
print("top-8 lags by detrended ACF (14..63):", TOP_ACF, flush=True)
df = df.with_columns(trend=(pl.col("date") - dt.datetime(2020, 1, 1)).dt.total_days(),
                     sin_doy=(2 * np.pi * pl.col("doy") / 365.25).sin(), cos_doy=(2 * np.pi * pl.col("doy") / 365.25).cos())
F2 = ["holiday", "shops_closed", "winter_school_holidays", "school_holidays", "is_event", "days_to_holiday",
      "days_since_holiday", "days_to_closed", "days_since_closed", "dow", "dom", "month", "doy", "trend", "sin_doy", "cos_doy"]
df = df.with_columns(
    price_rel=pl.col("sell_price_main") / pl.col("sell_price_main").shift(H).rolling_mean(56, min_samples=1).over("unique_id"),
    log_price=pl.col("sell_price_main").log(), disc6_lag14=s(pl.col("type_6_discount")))
F3 = ["price_rel", "log_price", "max_disc05", "n_promo05"] + [f"type_{i}_discount" for i in range(6)] + ["disc6_lag14"]
for c, nm in [("availability", "avail"), ("total_orders", "orders")]:
    df = df.with_columns(**{f"{nm}_lag14": s(pl.col(c)),
                            f"{nm}_rm28": pl.col(c).shift(H).rolling_mean(28, min_samples=1).over("unique_id")})
F4 = ["avail_lag14", "avail_rm28", "orders_lag14", "orders_rm28"]

# ---------------- W1 price vs category (day t, known in advance)
cat_key = ["L4_category_name_en", "warehouse", "date"]
df = df.with_columns(final_price=pl.col("sell_price_main") * (1 - pl.col("max_disc05")),
                     log_fp=(pl.col("sell_price_main") * (1 - pl.col("max_disc05"))).log())
df = df.with_columns(
    fp_vs_cat=pl.col("log_fp") - pl.col("log_fp").mean().over(cat_key),
    price_vs_cat=pl.col("log_price") - pl.col("log_price").mean().over(cat_key),
    disc_vs_cat=pl.col("max_disc05") - pl.col("max_disc05").mean().over(cat_key),
    fp_rank_cat=pl.col("final_price").rank("average").over(cat_key) / pl.len().over(cat_key),
    cat_n_promo=(pl.col("max_disc05") > 0).cast(pl.Float32).mean().over(cat_key),
)
W1 = ["log_fp", "fp_vs_cat", "price_vs_cat", "disc_vs_cat", "fp_rank_cat", "cat_n_promo"]

# ---------------- W2 price-adjusted sales estimate (2nd place base value, lags 14..27 only)
fp_past = pl.col("sell_price_main") * (1 - pl.col("max_disc06"))       # real price paid back then (type 6 known by now)
df = df.with_columns(price_est=pl.mean_horizontal(
    [s(pl.col("y"), n) * s(fp_past, n) / pl.col("final_price") for n in range(14, 28)]))
df = df.with_columns(price_est_dow=pl.mean_horizontal(
    [s(pl.col("y"), n) * s(fp_past, n) / pl.col("final_price") for n in (14, 21)]))
W2 = ["price_est", "price_est_dow"]

# ---------------- W4 competing availability (outcome-like -> t-14)
ckey = ["L4_category_name_en", "warehouse", "date"]
cav = (df.filter(pl.col("on_offer")).group_by(ckey)
         .agg(_cav=pl.col("availability").mean(), _cso=(pl.col("availability") < 0.9).cast(pl.Float32).mean())
         .sort(["L4_category_name_en", "warehouse", "date"])
         .with_columns(_cav7=pl.col("_cav").rolling_mean(7, min_samples=1).over(["L4_category_name_en", "warehouse"]))
         .with_columns(pl.col("date") + pl.duration(days=H))
         .rename({"_cav": "cat_avail_lag14", "_cso": "cat_stockout_lag14", "_cav7": "cat_avail_rm7"}))
df = df.join(cav, on=ckey, how="left").with_columns(own_vs_cat_avail=pl.col("avail_lag14") - pl.col("cat_avail_lag14"))
W4 = ["cat_avail_lag14", "cat_stockout_lag14", "cat_avail_rm7", "own_vs_cat_avail"]


# ---------------- W3b past-only target encoding (each value uses data up to t-14 only; no fitting on training rows)
# within (unique_id, dow) rows are 7 days apart on the full grid -> shift(2) = 14 days
df = df.with_columns(te_prod_dow=pl.col("y").shift(2).rolling_mean(52, min_samples=1).over(["unique_id", "dow"]),
                     _prod_lvl=y14.rolling_mean(364, min_samples=1).over("unique_id"),
                     te_share=(pl.col("y") / pl.col("total_orders")).shift(H).rolling_mean(56, min_samples=1).over("unique_id"))
l3d = (df.filter(pl.col("on_offer")).group_by(["L3_category_name_en", "warehouse", "date"]).agg(_l3y=pl.col("y").mean())
         .with_columns(dow=pl.col("date").dt.weekday()).sort("date")
         .with_columns(te_l3_wh_dow=pl.col("_l3y").shift(2).rolling_mean(52, min_samples=1).over(["L3_category_name_en", "warehouse", "dow"]))
         .select("L3_category_name_en", "warehouse", "date", "te_l3_wh_dow"))
df = df.join(l3d, on=["L3_category_name_en", "warehouse", "date"], how="left").with_columns(
    te_prod_dowfactor=pl.col("te_prod_dow") / pl.col("_prod_lvl")).drop("_prod_lvl")

# warehouse orders level at t-14 (needed by W3 orders encoding)
wo = (df.filter(pl.col("on_offer")).group_by(["warehouse", "date"]).agg(_wo=pl.col("total_orders").median())
        .sort(["warehouse", "date"]).with_columns(wh_orders_rm7=pl.col("_wo").rolling_mean(7, min_samples=1).over("warehouse"))
        .with_columns(pl.col("date") + pl.duration(days=H)).select("warehouse", "date", "wh_orders_rm7"))
df = df.join(wo, on=["warehouse", "date"], how="left")

W3 = ["te_prod_dow", "te_prod_dowfactor", "te_l3_wh_dow", "te_orders_est"]

CATS = ["warehouse", "L1_category_name_en", "L2_category_name_en", "L3_category_name_en", "L4_category_name_en", "family"]
for c in CATS:
    df = df.with_columns(pl.col(c).cast(pl.Categorical).to_physical().alias(c + "_c"))
CATC = [c + "_c" for c in CATS]
BASE = F1 + F2 + F3 + F4 + CATC
df = df.with_columns(te_orders_est=pl.col("te_share") * pl.col("wh_orders_rm7"))
pre = [c for c in sorted(set(BASE + W1 + W2 + W3 + W4 + LAGC)) if c not in CATC]
df = df.with_columns([pl.col(c).cast(pl.Float32) for c in pre]).select(
    ["unique_id", "date", "y", "on_offer", "total_orders", "L3_category_name_en", "warehouse", "type_6_discount", "wh_orders_rm7"]
    + sorted(set(BASE + W1 + W2 + W3 + W4 + LAGC)))
print(f"features ready in {time.time()-t0:.0f}s, {len(df):,} rows", flush=True)

def add_te(d, tr):
    """target encodings fitted on the training window only"""
    pm = tr.group_by("unique_id").agg(_pm=pl.col("y").mean(), _ps=(pl.col("y") / pl.col("total_orders")).mean(),
                                      _ph=pl.col("y").filter(pl.col("holiday") == 1).mean() / pl.col("y").filter(pl.col("holiday") == 0).mean())
    pd_ = tr.group_by(["unique_id", "dow"]).agg(te_prod_dow=pl.col("y").mean())
    l3 = tr.group_by(["L3_category_name_en", "warehouse", "dow"]).agg(te_l3_wh_dow=pl.col("y").mean())
    d = (d.join(pm, on="unique_id", how="left").join(pd_, on=["unique_id", "dow"], how="left")
           .join(l3, on=["L3_category_name_en", "warehouse", "dow"], how="left"))
    return d.with_columns(te_prod_dowfactor=pl.col("te_prod_dow") / pl.col("_pm"),
                          te_orders_est=pl.col("_ps") * pl.col("wh_orders_rm7"),
                          te_prod_holfactor=pl.col("_ph")).drop(["_pm", "_ps", "_ph"])

CORE = BASE + W2 + W3 + W4          # best set without its explicit lag columns
def L(ks): return [f"lag{k}" for k in ks]
LAGSETS = {
    "no explicit lags": [],
    "14": [14],
    "14,21,28": [14, 21, 28],
    "weekly 14-56 (current, no yearly)": [14, 21, 28, 35, 42, 49, 56],
    "weekly 14-56 + 364 (current)": [14, 21, 28, 35, 42, 49, 56, 364],
    "weekly 14-84 + 364": [14, 21, 28, 35, 42, 49, 56, 63, 70, 77, 84, 364],
    "weekly 14-56 + 357,364,371": [14, 21, 28, 35, 42, 49, 56, 357, 364, 371],
    "daily 14-28 + weekly 35-56 + 364": list(range(14, 29)) + [35, 42, 49, 56, 364],
    "daily 14-63 + 364": list(range(14, 64)) + [364],
    "top-8 by ACF + 364": TOP_ACF + [364],
}
VARIANTS = {k: (CORE + L(v), "tweedie") for k, v in LAGSETS.items()}
P = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.7,
         bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=8, seed=7)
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
    y = va["y"].to_numpy().astype(np.float64); ytr = tr["y"].to_numpy().astype(np.float64)
    segs = {"all": np.ones(len(y), bool), "holiday days": va["holiday"].to_numpy() == 1,
            "1-3 days before holiday": ((va["days_to_holiday"] >= 1) & (va["days_to_holiday"] <= 3)).to_numpy(),
            "promo day (types 0-5)": va["max_disc05"].fill_null(0).to_numpy() > 0,
            "type-6 promo day": va["type_6_discount"].fill_null(0).to_numpy() > 0,
            "history < 56 days": va["age"].to_numpy() < 56}
    print(f"\n=== {fold}: train {len(tr):,} | val {len(va):,}", flush=True)
    est_tr = np.sqrt(np.clip(tr["price_est"].fill_null(tr["rm28"]).fill_null(0).to_numpy(), 0, None))
    est_va = np.sqrt(np.clip(va["price_est"].fill_null(va["rm28"]).fill_null(0).to_numpy(), 0, None))
    pe = va["price_est"].fill_null(va["rm28"]).fill_null(0).to_numpy()
    for sg, mk in segs.items():
        rows.append(dict(fold=fold, variant="2nd-place estimate alone", segment=sg, rows=int(mk.sum()), WAPE=wape(y[mk], pe[mk]), bias=bias(y[mk], pe[mk])))
    print(f"  {'2nd-place estimate alone':34s} WAPE={wape(y,pe):.4f}", flush=True)
    for vname, (F, mode) in VARIANTS.items():
        t1 = time.time()
        cat = [c for c in F if c in CATC] + ["dow"]
        if mode == "tweedie": prm, tgt = dict(P, objective="tweedie", tweedie_variance_power=1.2), ytr
        elif mode == "sqrt":  prm, tgt = dict(P, objective="regression"), np.sqrt(ytr)
        else:                 prm, tgt = dict(P, objective="regression"), np.sqrt(ytr) - est_tr
        m = lgb.train(prm, lgb.Dataset(tr.select(F).to_pandas(), tgt, categorical_feature=cat), num_boost_round=600)
        raw = m.predict(va.select(F).to_pandas())
        p = raw if mode == "tweedie" else (np.clip(raw, 0, None) ** 2 if mode == "sqrt" else np.clip(raw + est_va, 0, None) ** 2)
        p = np.clip(p, 0, None)
        for sg, mk in segs.items():
            rows.append(dict(fold=fold, variant=vname, segment=sg, rows=int(mk.sum()), WAPE=wape(y[mk], p[mk]), bias=bias(y[mk], p[mk])))
        if vname == "weekly 14-56 + 364 (current)":
            g = m.feature_importance("gain"); imps[fold] = sorted(zip(F, g / g.sum()), key=lambda x: -x[1])
        print(f"  {vname:34s} WAPE={wape(y,p):.4f} bias={bias(y,p):+.3f} ({time.time()-t1:.0f}s)", flush=True)
        del m

R = pl.DataFrame(rows); R.write_csv("out/sim_lags.csv")
pl.Config.set_tbl_rows(200); pl.Config.set_tbl_formatting("ASCII_MARKDOWN"); pl.Config.set_tbl_width_chars(250)
piv = R.pivot(on="fold", index=["segment", "variant"], values="WAPE").with_columns(pl.selectors.float().round(4))
for sg in R["segment"].unique(maintain_order=True):
    print(f"\n--- {sg}"); print(piv.filter(pl.col("segment") == sg).drop("segment"))
for f, imp in imps.items():
    print(f"\nTop 25 features by gain, current lag set ({f}):", ", ".join(f"{a} {b:.3f}" for a, b in imp[:25]))
    pl.DataFrame(imp, schema=["feature", "gain_share"], orient="row").write_csv(f"out/sim_lags_importance_{f}.csv")
print(f"total {time.time()-t0:.0f}s")
