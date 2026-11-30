"""Live forecasts with the saved final LightGBM (the RS-10 setting, saved as a file) - builds the 64 model features for any product and day.

Three cases, decided by the day T:
  * T in the test window (<= 2 Jun 2024): the exact features the model saw (saved by notebook 03); price, discount and
    holiday can be changed for a what-if.
  * 3-16 Jun 2024: a REAL 14-days-ahead forecast. Sales features are rebuilt from the sales history up to T-14 with the same
    formulas as notebook 03; calendar from calendar.csv; price and discounts from the competition's planned test file.
  * 17 Jun - 31 Dec 2024: RECURSIVE forecast (the standard multi-step strategy). The model forecasts day by day from 3 June;
    when a day needs sales that do not exist (after 2 June), the model's own earlier forecasts are used in their place.
    Errors can build up with every step, so the further away the day, the less reliable the number.
    Next to it a DIRECT forecast (train_direct.py: one model per distance whose sales inputs are all real, at least h days
    old) and the AVERAGE of the two are shown.
Features that need other products' data (availability, orders, category stock-outs) are taken from the product's last day."""
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = os.path.join(HERE, "data", "live")
MODEL = os.path.join(HERE, "model")
H = 14
DATA_END = pd.Timestamp("2024-06-02")            # newest day with sales
REAL_END = DATA_END + pd.Timedelta(days=H)        # furthest day a real forecast can be made for
CAL_END = pd.Timestamp("2024-12-31")              # calendar.csv ends here
TEST_START = pd.Timestamp("2024-01-15")
DISC = [f"type_{i}_discount" for i in range(6)]
CALF = ["holiday", "shops_closed", "winter_school_holidays", "school_holidays", "is_event", "days_to_holiday", "days_since_holiday",
        "days_to_closed", "days_since_closed", "dow", "dom", "month", "doy", "trend", "sin_doy", "cos_doy"]


class Live:
    def __init__(self, history):
        self.card = json.load(open(os.path.join(MODEL, "lightgbm_model_card.json")))
        self.feats = self.card["features_in_order"]
        self.booster = lgb.Booster(model_file=os.path.join(MODEL, "lightgbm_final.txt"))
        self.rounds = int(self.card["rounds"])
        self.cal = pd.read_parquet(os.path.join(LIVE, "calendar_features.parquet")).set_index(["warehouse", "date"]).sort_index()
        self.latest = pd.read_parquet(os.path.join(LIVE, "latest_features.parquet")).set_index("unique_id")
        self.test = pd.read_parquet(os.path.join(LIVE, "test_features.parquet")).set_index(["unique_id", "date"]).sort_index()
        st = pd.read_parquet(os.path.join(LIVE, "sales_test.parquet"))
        self.planned = st.set_index(["unique_id", "date"]).sort_index()
        self.june_ids = set(st.unique_id.unique())
        self.hist = {u: g.set_index("date")["y"].sort_index() for u, g in history.groupby("unique_id")}
        self._paths, self._rows, self._dpaths = {}, {}, {}
        dj = os.path.join(MODEL, "direct_models.json")
        self.direct_card = json.load(open(dj)) if os.path.exists(dj) else {"models": {}}
        self.direct = {int(h): lgb.Booster(model_file=os.path.join(MODEL, m["file"])) for h, m in self.direct_card["models"].items()
                       if h != "14" and os.path.exists(os.path.join(MODEL, m["file"]))}
        ck = os.path.join(LIVE, "live_check.json")
        self.check = json.load(open(ck)) if os.path.exists(ck) else {"ok": False}

    # ---------------------------------------------------------------- helpers
    def predict(self, rows):
        X = rows[self.feats].to_numpy(np.float64).astype(np.float32)
        return np.clip(self.booster.predict(X, num_iteration=self.rounds), 0, None)

    def case(self, T):
        if T <= DATA_END: return "test"
        if T <= REAL_END: return "real"
        return "recursive"

    @staticmethod
    def _window(y, end, w):
        return y.loc[end - pd.Timedelta(days=w - 1): end]

    def history_features(self, uid, T, y):
        """Sales-history features of notebook 03 for day T from the daily series y (only values up to T - 14 are used)."""
        e = T - pd.Timedelta(days=H)
        first = self.hist[uid].index[0] if uid in self.hist and len(self.hist[uid]) else T
        y = y.loc[:e]                                                           # 14-day rule: nothing newer than T - 14
        f = {f"lag{k}": y.get(T - pd.Timedelta(days=k), np.nan) for k in (14, 21, 28, 35, 42, 49, 56, 364)}
        for w in (7, 28, 56, 182):
            v = self._window(y, e, w); f[f"rm{w}"] = v.mean() if len(v) else np.nan
        v = self._window(y, e, 28)
        f["rs28"] = v.std(ddof=1) if len(v) >= 2 else np.nan
        f["zero28"] = (v == 0).mean() if len(v) else np.nan
        four = np.array([f["lag14"], f["lag21"], f["lag28"], f["lag35"]], dtype=float)
        f["dow_mean"] = float(np.nanmean(four)) if np.isfinite(four).any() else np.nan
        sold = y[y > 0]
        f["days_since_sale"] = (T - sold.index[-1]).days if len(sold) else np.nan
        f["age"] = (T - first).days
        same = np.array([y.get(e - pd.Timedelta(days=7 * k), np.nan) for k in range(52)], dtype=float)
        f["te_prod_dow"] = float(np.nanmean(same)) if np.isfinite(same).any() else np.nan
        lvl = self._window(y, e, 364)
        f["te_prod_dowfactor"] = f["te_prod_dow"] / lvl.mean() if len(lvl) and lvl.mean() > 0 else np.nan
        f["_ybar14_27"] = self._window(y, e, 14).mean()
        two = np.array([y.get(e, np.nan), y.get(e - pd.Timedelta(days=7), np.nan)], dtype=float)
        f["_ybar14_21"] = float(np.nanmean(two)) if np.isfinite(two).any() else np.nan
        return f

    def calendar(self, wh, T):
        return self.cal.loc[(wh, T), CALF].to_dict()

    def holiday_name(self, wh, T):
        try:
            n = self.cal.loc[(wh, T), "holiday_name"]; return None if pd.isna(n) else n
        except KeyError:
            return None

    # ---------------------------------------------------------------- days after the data: recursive forecasting
    def _future_row(self, uid, wh, T, y, last, hl):
        """Model inputs for a day after the data from the daily series y (real sales, then the model's own forecasts)."""
        row = last.drop("date").astype(np.float64)
        hf = self.history_features(uid, T, y)
        for k, v in hf.items():
            if not k.startswith("_"): row[k] = v
        # price-based estimate (W2): scales with recent sales and with 1 / final price, relative to the product's last day
        for c, k in (("price_est", "_ybar14_27"), ("price_est_dow", "_ybar14_21")):
            r = hf[k] / hl[k] if hl[k] and np.isfinite(hl[k]) and np.isfinite(hf[k]) else 1.0
            row[c] = last[c] * r
        for k, v in self.calendar(wh, T).items(): row[k] = v
        price, disc, planned = float(np.exp(last["log_price"])), {d: 0.0 for d in DISC}, False
        if (uid, T) in self.planned.index:                                      # Rohlik's planned price / discounts, 3-16 June
            p = self.planned.loc[(uid, T)]
            if np.isfinite(p["sell_price_main"]): price = float(p["sell_price_main"])
            disc, planned = {d: float(p[d]) for d in DISC}, True
        return row, {"price": price, "disc": disc, "planned": planned}

    def path(self, uid, wh):
        """Recursive daily forecasts from 3 Jun to 31 Dec 2024. Each day only needs sales up to 14 days earlier, so 14 days are
        forecast at once; their forecasts then stand in for the missing sales of the next 14 days (standard recursive strategy).
        Uses the default inputs: Rohlik's planned prices for 3-16 June, after that the last known price and no discount."""
        key = (uid, wh)
        if key in self._paths: return self._paths[key]
        last = self.latest.loc[uid]
        y = self.hist[uid].astype(np.float64)
        hl = self.history_features(uid, pd.Timestamp(last["date"]), y)
        d = DATA_END + pd.Timedelta(days=1)
        allrows = []
        while d <= CAL_END:
            days = pd.date_range(d, min(d + pd.Timedelta(days=H - 1), CAL_END))
            rows = []
            for t in days:
                r, i = self._future_row(uid, wh, t, y, last, hl)
                rows.append(self.apply(r, last, i["price"], i["disc"]))
            y = pd.concat([y, pd.Series(self.predict(pd.DataFrame(rows)), index=days)])
            allrows.append(pd.DataFrame(rows, index=days))
            d = days[-1] + pd.Timedelta(days=1)
        X = pd.concat(allrows)
        self._paths[key] = (y.loc[DATA_END + pd.Timedelta(days=1):], last, hl)
        self._rows[key] = X
        return self._paths[key]

    # ---------------------------------------------------------------- days after the data: direct forecasting
    def horizon_model(self, T):
        """Which direct model serves day T: the one whose newest sales input is just old enough (h >= days after the data)."""
        dist = (T - DATA_END).days
        if dist <= H: return 14
        for h in sorted(self.direct):
            if dist <= h: return h
        return None

    def direct_predict(self, uid, X):
        """Direct forecasts for rows X (model inputs of the main model, index = dates after the data): each day goes to the
        model trained for its distance; its sales inputs are REAL sales at least h days old (never a forecast)."""
        y = self.hist[uid].astype(np.float64)
        out = np.full(len(X), np.nan)
        hs = np.array([self.horizon_model(t) or -1 for t in X.index])
        for h in set(hs):
            mask = hs == h
            if h == 14:
                out[mask] = self.predict(X[mask]); continue
            if h not in self.direct: continue
            m = self.direct_card["models"][str(h)]
            Z = X[mask].copy()
            for k in m["lags"]:
                Z[f"lag{k}"] = [y.get(t - pd.Timedelta(days=k), np.nan) for t in Z.index]
            weekly = [f"lag{k}" for k in m["lags"] if k < 357]
            Z["lagmean"] = Z[weekly].mean(axis=1) if weekly else np.nan
            Z["lastyear"] = Z[["lag357", "lag364", "lag371"]].mean(axis=1)
            out[mask] = np.clip(self.direct[h].predict(Z[m["features"]].to_numpy(np.float64).astype(np.float32)), 0, None)
        return out

    def direct_path(self, uid, wh):
        """Direct forecasts for every day 3 Jun - 31 Dec 2024 with the default inputs."""
        key = (uid, wh)
        if key not in self._dpaths:
            self.path(uid, wh)
            X = self._rows[key]
            self._dpaths[key] = pd.Series(self.direct_predict(uid, X), index=X.index)
        return self._dpaths[key]

    # ---------------------------------------------------------------- the row the model sees
    def base(self, uid, wh, T):
        """Features for (product, day) before price/discount are set. Returns (row, ref, info); then apply(row, ref, price, disc)."""
        c = self.case(T)
        info = {"case": c}
        if c == "test":
            if (uid, T) not in self.test.index:
                return None, None, dict(info, why="the product had no offer on this day (no row in the data)")
            row = self.test.loc[(uid, T)].astype(np.float64)
            info["price"], info["disc"] = float(np.exp(row["log_price"])), {d: float(row[d]) for d in DISC}
            return row, row, info
        if uid not in self.latest.index or uid not in self.hist:
            return None, None, dict(info, why="the product never appears in the data")
        fc, last, hl = self.path(uid, wh)
        y = pd.concat([self.hist[uid].astype(np.float64), fc])
        row, i = self._future_row(uid, wh, T, y, last, hl)
        info.update(i)
        info["last_day"] = pd.Timestamp(last["date"])
        info["path"] = fc
        lag_days = [T - pd.Timedelta(days=k) for k in (14, 21, 28, 35, 42, 49, 56)]
        info["n_forecast_lags"] = sum(dd > DATA_END for dd in lag_days)     # how many of the 7 recent-sales inputs are forecasts
        return row, last, info          # row still carries the last day's price features: call apply() with ref = last

    def apply(self, row, ref, price, disc, holiday=None):
        """Set price, discounts (types 0-5) and optionally a holiday on a feature row; ref = row the price features came from."""
        row = row.astype(np.float64)
        p0 = float(np.exp(ref["log_price"])); fp0 = p0 * (1 - float(ref["max_disc05"]))
        d = {k: float(disc.get(k, 0.0)) for k in DISC}
        mx = max(d.values()); fp = price * (1 - mx)
        row["log_price"] = np.log(price)
        row["price_rel"] = float(ref["price_rel"]) * price / p0 if np.isfinite(ref["price_rel"]) else np.nan
        for k, v in d.items(): row[k] = v
        row["max_disc05"], row["n_promo05"] = mx, sum(v > 0 for v in d.values())
        row["price_est"] = row["price_est"] * fp0 / fp
        row["price_est_dow"] = row["price_est_dow"] * fp0 / fp
        if holiday is not None:
            row["holiday"] = float(holiday)
            if holiday: row["days_to_holiday"], row["days_since_holiday"] = 0.0, 0.0
        return row
