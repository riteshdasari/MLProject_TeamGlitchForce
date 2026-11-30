"""Grouped permutation importance for every model, with and without PCA (final feature set, seasonal fold, 300k train / 100k val sample)."""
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
pre = [c for c in sorted(set(BASE + W1 + W2 + W3 + W4)) if c not in CATC]
df = df.with_columns([pl.col(c).cast(pl.Float32) for c in pre]).select(
    ["unique_id", "date", "y", "on_offer", "total_orders", "L3_category_name_en", "warehouse", "type_6_discount", "wh_orders_rm7"]
    + sorted(set(BASE + W1 + W2 + W3 + W4)))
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

VARIANTS = {
    "BASE (F1-F4)": (BASE, "tweedie"),
    "BASE + W3b past-only target enc.": (BASE + W3, "tweedie"),
    "BASE + W2 + W4": (BASE + W2 + W4, "tweedie"),
    "BASE + W2 + W3b + W4": (BASE + W2 + W3 + W4, "tweedie"),
    "ALL W1-W4 (W3b)": (BASE + W1 + W2 + W3 + W4, "tweedie"),
}
P = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.7,
         bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=8, seed=7)
def wape(y, p): return float(np.abs(y - p).sum() / y.sum())
def bias(y, p): return float((p - y).sum() / y.sum())


import warnings; warnings.filterwarnings("ignore")
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.decomposition import PCA
import xgboost as xgb
from catboost import CatBoostRegressor

FINAL = BASE + W2 + W3 + W4
GROUPS = {
    "sales lags (14..56, 364)": [c for c in FINAL if c.startswith("lag")],
    "rolling sales stats": ["rm7", "rm28", "rm56", "rm182", "rs28", "zero28", "dow_mean", "days_since_sale", "age"],
    "calendar": F2,
    "price & promo (day t)": F3[:-1],
    "type-6 discount lag14": ["disc6_lag14"],
    "lagged availability/orders": F4,
    "price-based estimate (2nd)": W2,
    "target encoding (past-only)": W3,
    "competing availability": W4,
    "categories (warehouse, L1-L4, family)": CATC,
}
assert sorted(sum(GROUPS.values(), [])) == sorted(FINAL), set(FINAL) ^ set(sum(GROUPS.values(), []))
NUMF = [c for c in FINAL if c not in CATC]
CATF = CATC

vstart = FOLDS["seasonal"]; vend = vstart + dt.timedelta(days=NT)
pool = df.filter((pl.col("date") < vstart) & (pl.col("date") >= vstart - dt.timedelta(days=TRAIN_DAYS))
                 & pl.col("on_offer") & pl.col("lag14").is_not_null())
hist = df.filter((pl.col("date") < vstart) & pl.col("on_offer"))["unique_id"].unique()
va = df.filter((pl.col("date") >= vstart) & (pl.col("date") < vend) & pl.col("on_offer") & pl.col("unique_id").is_in(hist.implode()))
tr = pool.sample(n=300_000, seed=0); va = va.sample(n=100_000, seed=0)
Xtr_df = tr.select(NUMF + CATF).to_pandas(); Xva_df = va.select(NUMF + CATF).to_pandas()
for c in CATF:
    Xtr_df[c] = Xtr_df[c].astype("int32"); Xva_df[c] = Xva_df[c].astype("int32")
ytr = tr["y"].to_numpy().astype(np.float64); yva = va["y"].to_numpy().astype(np.float64)
NN, NC = len(NUMF), len(CATF)
print(f"train sample {len(tr):,} | val sample {len(va):,} | {NN} numeric + {NC} categorical features", flush=True)


class Prep:
    """Fitted on training rows only. raw = NaN kept; impute = median + missing flags; pca = impute, scale, PCA (95% variance)."""
    def __init__(self, mode): self.mode = mode

    def fit(self, X):
        A = X[NUMF].to_numpy(np.float64)
        self.miss_cols = np.where(np.isnan(A).any(0))[0]
        self.med = np.nanmedian(A, 0); self.med[np.isnan(self.med)] = 0
        if self.mode == "pca":
            B = self._imp(A); self.mu, self.sd = B.mean(0), B.std(0); self.sd[self.sd == 0] = 1
            self.pca = PCA(n_components=0.95, svd_solver="full", random_state=0).fit((B - self.mu) / self.sd)
        return self

    def _imp(self, A):
        A = A.copy(); r, c = np.where(np.isnan(A)); A[r, c] = self.med[c]; return A

    def transform(self, X):
        A = X[NUMF].to_numpy(np.float64); C = X[CATF].to_numpy(np.float64)
        if self.mode == "raw":
            return np.hstack([A, C])
        flags = np.isnan(A[:, self.miss_cols]).astype(np.float64)
        B = self._imp(A)
        if self.mode == "impute":
            return np.hstack([B, flags, C])
        return np.hstack([self.pca.transform((B - self.mu) / self.sd), flags, C])


MODE = {"Decision Tree": "raw", "Random Forest": "raw", "AdaBoost": "impute", "Gradient Boosting (sklearn)": "impute",
        "HistGradientBoosting": "raw", "LightGBM": "raw", "XGBoost": "raw", "CatBoost": "raw"}


def make(name, ci):
    if name == "Decision Tree": return DecisionTreeRegressor(max_depth=14, min_samples_leaf=50, random_state=0)
    if name == "Random Forest": return RandomForestRegressor(n_estimators=200, min_samples_leaf=20, max_features=0.33, max_samples=0.5, n_jobs=8, random_state=0)
    if name == "AdaBoost": return AdaBoostRegressor(DecisionTreeRegressor(max_depth=6, min_samples_leaf=50), n_estimators=100, learning_rate=0.1, loss="square", random_state=0)
    if name == "Gradient Boosting (sklearn)": return GradientBoostingRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.5, random_state=0)
    if name == "HistGradientBoosting": return HistGradientBoostingRegressor(loss="poisson", max_iter=600, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=100, categorical_features=ci, random_state=0)
    if name == "XGBoost": return xgb.XGBRegressor(objective="reg:tweedie", tweedie_variance_power=1.2, n_estimators=600, learning_rate=0.05, max_depth=8, min_child_weight=50, subsample=0.7, colsample_bytree=0.8, tree_method="hist", n_jobs=8, random_state=0)
    if name == "CatBoost": return CatBoostRegressor(loss_function="Tweedie:variance_power=1.2", iterations=600, learning_rate=0.08, depth=8, thread_count=8, verbose=0, random_seed=0, cat_features=ci)
    return None  # LightGBM handled separately


rng = np.random.default_rng(0)
PERMS = {g: [rng.permutation(len(Xva_df)) for _ in range(2)] for g in GROUPS}
rows, perf = [], []
for use_pca in (False, True):
    for name in MODE:
        label = f"{name} + PCA" if use_pca else name
        prep = Prep("pca" if use_pca else MODE[name]).fit(Xtr_df)
        Xt = prep.transform(Xtr_df); ci = list(range(Xt.shape[1] - NC, Xt.shape[1]))
        if name == "CatBoost":
            def tf(X, ci=ci):
                D = pd.DataFrame(X); D[ci] = D[ci].astype("int64"); return D
        else:
            def tf(X): return X
        t1 = time.time()
        if name == "LightGBM":
            mdl = lgb.train(dict(P, objective="tweedie", tweedie_variance_power=1.2), lgb.Dataset(Xt, ytr, categorical_feature=ci), num_boost_round=600)
        else:
            mdl = make(name, ci); mdl.fit(tf(Xt), ytr)
        fit_s = time.time() - t1

        def pred(Xdf, mdl=mdl, prep=prep, tf=tf):
            return np.clip(mdl.predict(tf(prep.transform(Xdf))), 0, None)
        p_base = pred(Xva_df); base = wape(yva, p_base)
        extra = f" | PCA keeps {prep.pca.n_components_} of {NN} numeric columns" if use_pca else ""
        perf.append(dict(model=label, WAPE=base, bias=bias(yva, p_base), fit_seconds=round(fit_s, 1)))
        print(f"\n{label:38s} WAPE={base:.4f} fit {fit_s:.0f}s{extra}", flush=True)
        for g, cols in GROUPS.items():
            d = []
            for perm in PERMS[g]:
                Xp = Xva_df.copy(); Xp[cols] = Xva_df[cols].to_numpy()[perm]
                d.append(wape(yva, pred(Xp)) - base)
            rows.append(dict(model=label, group=g, wape_increase=float(np.mean(d))))
            print(f"    {g:40s} {np.mean(d):+.4f}", flush=True)
        del mdl
        pl.DataFrame(rows).write_csv("out/perm_models.csv"); pl.DataFrame(perf).write_csv("out/perm_models_perf.csv")

R = pl.DataFrame(rows)
pl.Config.set_tbl_rows(50); pl.Config.set_tbl_cols(30); pl.Config.set_tbl_formatting("ASCII_MARKDOWN"); pl.Config.set_tbl_width_chars(400)
print("\nModel WAPE on the samples (untuned):"); print(pl.DataFrame(perf).with_columns(pl.col("WAPE", "bias").round(4)))
print("\nWAPE increase when the group is shuffled (bigger = model relies on it more; <= 0 = not used / not helpful):")
print(R.pivot(on="model", index="group", values="wape_increase").with_columns(pl.selectors.float().round(4)))
print(f"total {time.time()-t0:.0f}s")
