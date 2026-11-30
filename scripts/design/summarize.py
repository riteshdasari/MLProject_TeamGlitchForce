import polars as pl, json, sys
pl.Config.set_tbl_rows(60); pl.Config.set_tbl_cols(20); pl.Config.set_fmt_str_lengths(40); pl.Config.set_tbl_width_chars(250)
pl.Config.set_tbl_formatting("ASCII_MARKDOWN")
for n in ["m5","favorita_stores","rohlik_sales","rossmann"]:
    m=json.load(open(f"out/{n}_meta.json")); S=pl.read_parquet(f"out/{n}_series.parquet")
    print("\n#########",n, m["start"][:10], m["end"][:10], "D",m["D"],"n_test",m["n_test"],"test_start",m["test_start"][:10])
    print(S.select(
        pl.len().alias("series"),
        (pl.col("n_valid_dev")==0).sum().alias("excluded_no_dev"),
        (pl.col("n_valid_test")==0).sum().alias("no_valid_test"),
        pl.col("n_valid_test").sum().alias("eval_rows_all"),
        pl.col("n_valid_test").filter(pl.col("n_valid_dev")>0).sum().alias("eval_rows"),
        (pl.col("n_rows_test")-pl.col("n_valid_test")).sum().alias("test_nan_rows"),
        pl.col("n_nan_target").sum().alias("nan_target_total"),
        (pl.col("gap_days")>0).sum().alias("series_w_gaps"),
        pl.col("max_gap").max().alias("max_gap"),
        pl.col("n_dup_ts").sum().alias("dup_ts"),
        pl.col("n_neg").sum().alias("neg_vals"),
        (pl.col("n_nonint")>0).sum().alias("series_nonint"),
    ).transpose(include_header=True))
    print(S.select(
        pl.col("n_obs").min().alias("len_min"), pl.col("n_obs").median().alias("len_med"), pl.col("n_obs").max().alias("len_max"),
        (pl.col("first_ts")>pl.col("first_ts").min()).sum().alias("late_start"),
        (pl.col("last_ts")<pl.col("last_ts").max()).sum().alias("early_end"),
        (pl.col("n_valid_dev").is_between(1,27)).sum().alias("dev<28"),
        (pl.col("n_valid_dev").is_between(28,179)).sum().alias("dev28-179"),
        (pl.col("n_valid_dev").is_between(180,364)).sum().alias("dev180-364"),
        (pl.col("n_valid_dev")>=365).sum().alias("dev>=365"),
        (pl.col("n_zero")/pl.col("n_dev")).mean().alias("zero_share_mean_series"),
        (pl.col("n_zero").sum()/pl.col("n_dev").sum()).alias("zero_share_rows"),
        (pl.col("trailing_zero_days")>=90).sum().alias("dead90_at_dev_end"),
        (pl.col("trailing_zero_days")>=28).sum().alias("dead28_at_dev_end"),
        (pl.col("leading_days_before_first_sale")>=28).sum().alias("leading_zeros>=28"),
        (pl.col("longest_zero_run")>=28).sum().alias("zero_run>=28"),
        (pl.col("n_nz").fill_null(0)==0).sum().alias("all_zero_dev"),
    ).transpose(include_header=True))
    print(S.group_by("demand_class").len().sort("len",descending=True))
    print(S.select([pl.col("y_mean").quantile(q).alias(f"mean_q{q}") for q in [0,0.1,0.5,0.9,0.99,1]]+[pl.col("y_max").max().alias("ymax")]))
    print("first_ts top:", [(str(a)[:10],b) for a,b in S.group_by("first_ts").len().sort("len",descending=True).head(6).rows()])
    print("last_ts top:", [(str(a)[:10],b) for a,b in S.group_by("last_ts").len().sort("len",descending=True).head(6).rows()])
