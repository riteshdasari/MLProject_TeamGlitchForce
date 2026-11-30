import polars as pl, json, glob, os
pl.Config.set_tbl_rows(80); pl.Config.set_tbl_cols(20); pl.Config.set_fmt_str_lengths(40); pl.Config.set_tbl_width_chars(250)
pl.Config.set_tbl_formatting("ASCII_MARKDOWN")
for n in ["m5","favorita_stores","rohlik_sales","rossmann"]:
    print("\n#########",n)
    C=pl.read_parquet(f"out/{n}_covs.parquet").with_columns(null_pct=(100*(pl.col("n_null")+pl.col("n_nan"))/pl.col("n")).round(2), nz_pct=(100*pl.col("n_nonzero")/pl.col("n")).round(2))
    print(C.select("col","is_test","n","null_pct","min","max","nz_pct"))
    for f in sorted(glob.glob(f"out/{n}_vals_*.parquet")):
        c=os.path.basename(f)[len(n)+6:-8]
        V=pl.read_parquet(f).pivot(on="is_test",index="value",values="len").sort("value")
        if len(V)<=40: print(" values of",c, V.rows())
        else: print(" values of",c, len(V),"distinct")
