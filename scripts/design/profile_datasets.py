"""Profile the four fev daily retail datasets for the stock-planning project.

Streams each parquet in batches of series (so M5 fits in RAM), explodes to long
format, and computes per-series and per-date statistics. Target statistics are
computed on DEVELOPMENT data only; for the test window we only count valid rows
and check covariate availability (no peeking at test targets).

Usage: python profile_datasets.py  -> writes out/<dataset>_series.parquet,
       out/<dataset>_dates.parquet, out/<dataset>_summary.json
"""
import json, math, os, sys
import numpy as np
import polars as pl
import pyarrow.parquet as pq

DATA = "data"
OUT = "out"
os.makedirs(OUT, exist_ok=True)

CFG = {
    "m5": dict(target="target", static=["item_id", "dept_id", "cat_id", "store_id", "state_id"]),
    "favorita_stores": dict(target="sales", static=["store_nbr", "family", "city", "state", "type", "cluster"]),
    "rohlik_sales": dict(target="sales", static=["product_unique_id", "name", "L1_category_name_en", "L2_category_name_en",
                                                  "L3_category_name_en", "L4_category_name_en", "warehouse"]),
    "rossmann": dict(target="Sales", static=["Store", "StoreType", "Assortment", "CompetitionDistance",
                                             "CompetitionOpenSinceMonth", "CompetitionOpenSinceYear", "Promo2",
                                             "Promo2SinceWeek", "Promo2SinceYear", "PromoInterval"]),
}
BATCH = {"m5": 2500, "favorita_stores": 2000, "rohlik_sales": 2000, "rossmann": 2000}


def global_timeline(path):
    t = pl.read_parquet(path, columns=["timestamp"])
    lo = t.select(pl.col("timestamp").list.min().min()).item()
    hi = t.select(pl.col("timestamp").list.max().max()).item()
    return lo, hi


def profile(name):
    cfg = CFG[name]
    path = f"{DATA}/{name}.parquet"
    tgt = cfg["target"]
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    list_cols = [n for n, t in zip(schema.names, schema.types) if str(t).startswith("list") and n != "timestamp"]
    cov_cols = [c for c in list_cols if c != tgt]

    lo, hi = global_timeline(path)
    D = (hi - lo).days + 1
    n_test = round(0.10 * D)
    test_start = hi - pl.duration(days=0)  # placeholder
    import datetime as dt
    test_start = hi - dt.timedelta(days=n_test - 1)

    series_parts, date_parts, cov_parts, cat_vals = [], [], [], {}
    static_rows = []
    for rb in pf.iter_batches(batch_size=BATCH[name]):
        w = pl.from_arrow(rb)
        static_rows.append(w.select(["id"] + cfg["static"]))
        L = w.select(["id", "timestamp"] + list_cols).explode(["timestamp"] + list_cols)
        L = L.with_columns(
            is_test=pl.col("timestamp") >= test_start,
            y=pl.col(tgt).cast(pl.Float64),
        ).with_columns(valid=pl.col("y").is_not_null() & pl.col("y").is_not_nan())
        L = L.sort(["id", "timestamp"])

        # --- per-date aggregates (dev target only; test only counts) ---
        date_parts.append(L.group_by("timestamp").agg(
            n_rows=pl.len(),
            n_valid=pl.col("valid").sum(),
            y_sum=pl.when(~pl.col("is_test")).then(pl.col("y")).otherwise(None).sum(),
            n_nonzero=pl.when(~pl.col("is_test")).then(pl.col("y") > 0).otherwise(None).sum(),
        ))

        # --- covariate null / value checks split by dev/test ---
        for c in cov_cols:
            dt_ = L.schema[c]
            isnum = dt_.is_numeric()
            agg = [
                pl.col(c).is_null().sum().alias("n_null"),
                (pl.col(c).is_nan().sum() if dt_.is_float() else pl.lit(0)).alias("n_nan"),
                pl.len().alias("n"),
            ]
            if isnum:
                agg += [pl.col(c).cast(pl.Float64).min().alias("min"), pl.col(c).cast(pl.Float64).max().alias("max"),
                        (pl.col(c).cast(pl.Float64) != 0).sum().alias("n_nonzero")]
            elif dt_ == pl.Boolean:
                agg += [pl.col(c).sum().cast(pl.Float64).alias("n_nonzero")]
            cov_parts.append(L.group_by("is_test").agg(agg).with_columns(col=pl.lit(c)))
            if dt_ in (pl.String, pl.Boolean) or (isnum and L[c].n_unique() < 40):
                vc = L.group_by(["is_test", c]).len()
                cat_vals.setdefault(c, []).append(vc.rename({c: "value"}).with_columns(pl.col("value").cast(pl.String)))

        # --- per-series stats ---
        dev = L.filter(~pl.col("is_test"))
        s_all = L.group_by("id").agg(
            n_obs=pl.len(),
            first_ts=pl.col("timestamp").min(),
            last_ts=pl.col("timestamp").max(),
            n_valid_dev=(pl.col("valid") & ~pl.col("is_test")).sum(),
            n_valid_test=(pl.col("valid") & pl.col("is_test")).sum(),
            n_rows_test=pl.col("is_test").sum(),
            n_nan_target=(~pl.col("valid")).sum(),
            gap_days=(pl.col("timestamp").diff().dt.total_days() > 1).sum(),
            max_gap=pl.col("timestamp").diff().dt.total_days().max(),
            n_dup_ts=pl.len() - pl.col("timestamp").n_unique(),
        )
        dv = dev.filter(pl.col("valid"))
        s_dev = dv.group_by("id").agg(
            y_mean=pl.col("y").mean(),
            y_std=pl.col("y").std(),
            y_max=pl.col("y").max(),
            y_p99=pl.col("y").quantile(0.99),
            n_neg=(pl.col("y") < 0).sum(),
            n_zero=(pl.col("y") == 0).sum(),
            n_nonint=((pl.col("y") - pl.col("y").round(0)).abs() > 1e-6).sum(),
            n_dev=pl.len(),
            first_nonzero=pl.col("timestamp").filter(pl.col("y") > 0).min(),
            last_nonzero=pl.col("timestamp").filter(pl.col("y") > 0).max(),
            nz_mean=pl.col("y").filter(pl.col("y") > 0).mean(),
            nz_std=pl.col("y").filter(pl.col("y") > 0).std(),
            n_nz=(pl.col("y") > 0).sum(),
            last90_mean=pl.col("y").tail(90).mean(),
        )
        # longest zero run in dev
        zr = (dv.with_columns(z=pl.col("y") == 0)
                .with_columns(run=pl.col("z").rle_id().over("id"))
                .filter(pl.col("z")).group_by(["id", "run"]).len()
                .group_by("id").agg(longest_zero_run=pl.col("len").max()))
        s = s_all.join(s_dev, on="id", how="left").join(zr, on="id", how="left")
        series_parts.append(s)
        del L, dev, dv
        print(f"  {name}: processed {sum(len(p) for p in series_parts)} series", file=sys.stderr, flush=True)

    S = pl.concat(series_parts).join(pl.concat(static_rows), on="id", how="left")
    S = S.with_columns(
        trailing_zero_days=(pl.lit(test_start) - pl.col("last_nonzero")).dt.total_days() - 1,
        leading_days_before_first_sale=(pl.col("first_nonzero") - pl.col("first_ts")).dt.total_days(),
        ADI=pl.col("n_dev") / pl.col("n_nz"),
        CV2=(pl.col("nz_std") / pl.col("nz_mean")) ** 2,
    ).with_columns(
        demand_class=pl.when(pl.col("n_nz").fill_null(0) == 0).then(pl.lit("all-zero"))
        .when((pl.col("ADI") < 1.32) & (pl.col("CV2").fill_null(0) < 0.49)).then(pl.lit("smooth"))
        .when((pl.col("ADI") < 1.32)).then(pl.lit("erratic"))
        .when(pl.col("CV2").fill_null(0) < 0.49).then(pl.lit("intermittent"))
        .otherwise(pl.lit("lumpy"))
    )
    Dd = pl.concat(date_parts).group_by("timestamp").agg(pl.all().sum()).sort("timestamp")
    C = pl.concat(cov_parts, how="diagonal_relaxed").group_by(["col", "is_test"]).agg(
        pl.col("n_null").sum(), pl.col("n_nan").sum(), pl.col("n").sum(),
        *( [pl.col("min").min(), pl.col("max").max()] ), pl.col("n_nonzero").sum()).sort(["col", "is_test"])
    V = {c: pl.concat(v).group_by(["is_test", "value"]).agg(pl.col("len").sum()).sort(["value", "is_test"])
         for c, v in cat_vals.items()}

    S.write_parquet(f"{OUT}/{name}_series.parquet")
    Dd.write_parquet(f"{OUT}/{name}_dates.parquet")
    C.write_parquet(f"{OUT}/{name}_covs.parquet")
    for c, v in V.items():
        v.write_parquet(f"{OUT}/{name}_vals_{c}.parquet")
    meta = dict(name=name, start=str(lo), end=str(hi), D=D, n_test=n_test, test_start=str(test_start),
                n_series=len(S), list_cols=list_cols, static=cfg["static"], target=tgt)
    json.dump(meta, open(f"{OUT}/{name}_meta.json", "w"), indent=1)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    for n in (sys.argv[1:] or list(CFG)):
        profile(n)
