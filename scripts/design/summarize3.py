import polars as pl, json
pl.Config.set_tbl_rows(80); pl.Config.set_tbl_width_chars(250); pl.Config.set_tbl_formatting("ASCII_MARKDOWN")
for n in ["m5","favorita_stores","rohlik_sales","rossmann"]:
    m=json.load(open(f"out/{n}_meta.json"))
    D=pl.read_parquet(f"out/{n}_dates.parquet").sort("timestamp")
    D=D.with_columns(med=pl.col("y_sum").rolling_median(29,center=True,min_samples=10),
                     act=pl.col("n_valid"))
    dev=D.filter(pl.col("timestamp")<pl.lit(m["test_start"]).str.to_datetime())
    anom=dev.filter(pl.col("y_sum")<0.25*pl.col("med"))
    print(f"\n### {n}: low-sales days in dev (<25% of rolling median): {len(anom)}")
    print([(str(t)[:10], round(r,3)) for t,r in anom.select("timestamp",(pl.col("y_sum")/pl.col("med"))).rows()][:40])
    spike=dev.filter(pl.col("y_sum")>2.0*pl.col("med"))
    print(f"   spike days (>2x): {len(spike)}", [str(t)[:10] for t in spike["timestamp"]][:20])
    # active series per date (valid rows) start / end / test
    print("   valid series on first day / dev end / last day:", D["n_valid"][0], dev["n_valid"][-1], D["n_valid"][-1])
