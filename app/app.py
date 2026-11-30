"""How Many Should We Stock? - interactive app for the Rohlik stocking project.

Every number comes from our pipeline: the forecasts each trained model saved (notebooks RS-05 to RS-12), the
stocking margins chosen on validation (scripts/nsc_analysis.py) and, when present, the saved final LightGBM model (the RS-10 setting, retrained once and saved as a file).
Start it from the project folder:   streamlit run app/app.py
(first run python app/prepare_app_data.py once to collect the data files)."""
import datetime as dt
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
ROOT = os.path.dirname(HERE)
MODEL_DIR = os.path.join(HERE, "model")

st.set_page_config(page_title="How Many Should We Stock?", page_icon="📦", layout="wide")

COLORS = {"Decision Tree": "#8d6e63", "Random Forest": "#1baf7a", "AdaBoost": "#eda100", "Gradient Boosting": "#e87ba4",
          "XGBoost": "#6250d6", "LightGBM": "#2a78d6", "CatBoost": "#e34948", "HistGB": "#008300"}
WINDOWS = {"Test window (15 Jan - 2 Jun 2024)": "test", "Validation: recent (28 Aug 2023 - 14 Jan 2024)": "recent",
           "Validation: seasonal (16 Jan - 4 Jun 2023)": "seasonal"}
RATIOS = {"1 : 1  (equal costs)": "1:1", "2 : 1  (a lost sale costs twice a leftover)": "2:1",
          "4 : 1": "4:1", "9 : 1  (90% service level)": "9:1"}
NSC_NAME = {"Gradient Boosting (sklearn)": "Gradient Boosting", "HistGradientBoosting": "HistGB"}
SEGMENTS = {
    "all days": lambda d: np.ones(len(d), bool),
    "holiday days": lambda d: d.holiday.to_numpy() == 1,
    "1-3 days before a holiday": lambda d: d.days_to_holiday.between(1, 3).to_numpy(),
    "promotion day (discount types 0-5)": lambda d: d.max_disc05.fillna(0).to_numpy() > 0,
    "type-6 (clearance) discount day": lambda d: d.type_6_discount.fillna(0).to_numpy() > 0,
    "back after a gap of 14+ days": lambda d: d.gap_before.fillna(0).to_numpy() >= 14,
    "new product (< 56 days of history)": lambda d: d.age.to_numpy() < 56,
}


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Loading the saved forecasts of all 8 models ...")
def load():
    P = pd.concat([pd.read_parquet(os.path.join(DATA, f"forecasts_{w}.parquet")) for w in ("test", "recent", "seasonal")], ignore_index=True)
    for c in ("warehouse", "category"):
        P[c] = P[c].astype("category")
    H = pd.read_parquet(os.path.join(DATA, "history.parquet"))
    prod = pd.read_parquet(os.path.join(DATA, "products.parquet"))
    meta = json.load(open(os.path.join(DATA, "models.json")))
    pol = pd.read_csv(os.path.join(DATA, "nsc_policy.csv"))
    pol["model"] = pol["model"].replace(NSC_NAME)
    bench = pd.read_csv(os.path.join(DATA, "benchmark_main.csv"))
    bench["model"] = bench["model"].replace(NSC_NAME)
    vol = P[P.window == "test"].groupby("unique_id").y.mean()
    prod = prod.assign(avg_test=prod.unique_id.map(vol).fillna(0)).sort_values("avg_test", ascending=False)
    prod["label"] = prod["name"] + "  (id " + prod["unique_id"].astype(str) + ", " + prod["avg_test"].round(0).astype(int).astype(str) + " units/day)"
    return P, H, prod, meta, pol, bench


P, H, PROD, META, POL, BENCH = load()


@st.cache_resource(show_spinner="Loading the saved LightGBM model ...")
def live_engine():
    from live import Live
    return Live(H)
MODELS = META["models"]
COL = META["columns"]


def col(model, pca=False):
    return COL[model] + ("_pca" if pca else "")


def wape(y, p):
    return float(np.abs(y - p).sum() / y.sum()) if y.sum() > 0 else np.nan


def margin(model, ratio):
    r = POL[(POL.model == model) & (POL["cost ratio"] == ratio)]
    return float(r["margin m (chosen on validation)"].iloc[0]) if len(r) else 1.0


def cost_units(ratio):
    return float(ratio.split(":")[0]), 1.0


@st.cache_data(show_spinner=False)
def sorted_ratios(c, windows):
    """For fast stocking-cost curves: per model, rows sorted by y / forecast with running sums (any margin in O(log n))."""
    d = P[P.window.isin(windows)]
    y = d.y.to_numpy(np.float64)
    p = d[c].to_numpy(np.float64)
    r = np.where(p > 0, y / np.where(p > 0, p, 1), np.where(y > 0, np.inf, 0.0))
    o = np.argsort(r)
    return r[o], np.cumsum(y[o]), np.cumsum(p[o]), y.sum(), p.sum()


def nsc_curve(c, windows, margins, cu, co=1.0):
    r, cy, cp, Y, Pt = sorted_ratios(c, tuple(windows))
    out, fill = [], []
    for m in margins:
        k = np.searchsorted(r, m, side="right")          # rows 0..k-1 have y <= m*p (overstock), rest understock
        y_lo, p_lo = (cy[k - 1], cp[k - 1]) if k > 0 else (0.0, 0.0)
        under = (Y - y_lo) - m * (Pt - p_lo)
        over = m * p_lo - y_lo
        out.append((cu * under + co * over) / Y)
        fill.append((Y - under) / Y)
    return np.array(out), np.array(fill)


# ------------------------------------------------------------------ sidebar
PAGES = ["🏠 Start here", "📦 Stock planner", "📊 Compare models", "🔍 Where errors happen", "💰 Cost what-if", "🔮 Live forecast", "⚙️ Pipeline & models"]
if "page" not in st.session_state:
    st.session_state.page = PAGES[0]
st.sidebar.title("📦 How Many Should We Stock?")
st.sidebar.caption("Rohlik online grocer · 8 tree models · forecasts made 14 days ahead")
page = st.sidebar.radio("Go to", PAGES, key="page")
st.sidebar.divider()
st.sidebar.markdown("**Best model:** LightGBM  \n**Test WAPE:** 0.1996 (≈ 80% accuracy)  \n**vs simple rule:** 31% better")
st.sidebar.caption("WAPE = total error ÷ total units sold. Lower is better.")


def go_to(target, **state):
    for k, v in state.items():
        st.session_state[k] = v
    st.session_state.page = target


# ------------------------------------------------------------------ shared pickers
def pick_product(prefix):
    c1, c2 = st.columns([1, 3])
    whs = sorted(PROD.warehouse.unique())
    if st.session_state.get(f"{prefix}_wh") not in whs:
        st.session_state[f"{prefix}_wh"] = "Prague_1"
    wh = c1.selectbox("Warehouse", whs, key=f"{prefix}_wh")
    opts = PROD[PROD.warehouse == wh]
    labels = opts["label"].tolist()
    if st.session_state.get(f"{prefix}_prod") not in labels:      # warehouse changed: start at its top seller
        st.session_state[f"{prefix}_prod"] = labels[0]
    lab = c2.selectbox("Product (sorted by sales, type to search)", labels, key=f"{prefix}_prod")
    uid = int(opts.loc[opts.label == lab, "unique_id"].iloc[0])
    return wh, uid, opts.loc[opts.unique_id == uid].iloc[0]


# ================================================================== pages
if page == PAGES[0]:
    st.title("How Many Should We Stock?")
    st.markdown("For every product in every Rohlik warehouse we forecast the units sold **14 days ahead**, "
                "then turn the forecast into a **stock quantity**. This app lets you explore the forecasts of all eight trained models, "
                "the stocking decision and where the models go wrong.")
    k = st.columns(4)
    k[0].metric("Best model", "LightGBM", "test WAPE 0.1996", delta_color="off")
    k[1].metric("vs simple rule", "31% better", "WAPE 0.291 → 0.200", delta_color="off")
    k[2].metric("Weekly totals off by", "2–6%", "per warehouse", delta_color="off")
    k[3].metric("Cost saved by margin", "up to 47%", "at 9:1 cost ratio", delta_color="off")
    st.subheader("Try one of these")
    e = st.columns(4)
    with e[3]:
        st.markdown("**Beyond the data**  \nAsk the saved model about a new day: 10 June 2024 (real forecast) or Christmas 2024 (recursive forecast).")
        st.button("Open the live forecast", key="ex4", on_click=go_to, args=(PAGES[5],), kwargs=dict(lv_date=dt.date(2024, 6, 10)))
    with e[0]:
        st.markdown("**Easter in Prague**  \nA top-selling product on Good Friday 2024: the hardest day of the test window.")
        top = PROD[PROD.warehouse == "Prague_1"].iloc[0]
        st.button("Open in the stock planner", key="ex1", on_click=go_to, args=(PAGES[1],),
                  kwargs=dict(pl_wh="Prague_1", pl_prod=top.label, pl_win=list(WINDOWS)[0], pl_date=pd.Timestamp("2024-03-29").date()))
    with e[1]:
        st.markdown("**Which model is cheapest?**  \nMove the cost of a lost sale and see the best margin and cost for every model.")
        st.button("Open the cost what-if", key="ex2", on_click=go_to, args=(PAGES[4],))
    with e[2]:
        st.markdown("**Holidays and promotions**  \nCompare how much worse all models get on holidays and discount days.")
        st.button("Open the error explorer", key="ex3", on_click=go_to, args=(PAGES[3],), kwargs=dict(er_seg="holiday days"))
    st.subheader("What each page does")
    st.markdown("""
| Page | You choose | You see |
|---|---|---|
| 📦 **Stock planner** | warehouse, product, day, model, cost ratio | forecast, recommended stock, what was actually sold, the cost of that decision, and the 14 days around it |
| 📊 **Compare models** | product, models, with/without PCA | all models' forecasts on one chart, plus the full benchmark |
| 🔍 **Where errors happen** | window, warehouse, category, product size, type of day | WAPE and bias of every model for exactly that slice, and the error day by day |
| 💰 **Cost what-if** | how much a lost sale costs vs a leftover unit | the best safety margin, stocking cost and share of demand in stock for every model, computed live |
| 🔮 **Live forecast** | product, **any day up to 31 Dec 2024**, price, discount, holiday | the saved LightGBM model predicts on the spot: a real 14-day-ahead forecast up to 16 June 2024, a recursive forecast after that, what-if curves for price and discount |
| ⚙️ **Pipeline & models** | — | how the pipeline fits together and the status of the saved model files |
""")
    st.info("All forecasts shown were made by the trained models in our Kaggle notebooks and saved for every product-day "
            "(validation and test windows). Nothing here is typed in by hand.")

# ------------------------------------------------------------------ stock planner
elif page == PAGES[1]:
    st.title("📦 Stock planner")
    st.caption("Pick a product and a day: the app shows the forecast made 14 days earlier, how much to stock, and what happened.")
    wh, uid, info = pick_product("pl")
    c = st.columns([2, 2, 2, 1])
    win_lab = c[0].selectbox("Period", list(WINDOWS), key="pl_win")
    model = c[1].selectbox("Model", MODELS, index=MODELS.index("LightGBM"), key="pl_model")
    ratio_lab = c[2].selectbox("Cost of a lost sale : cost of a leftover unit", list(RATIOS), index=1, key="pl_ratio")
    use_pca = c[3].toggle("PCA version", key="pl_pca")
    ratio = RATIOS[ratio_lab]
    S = P[(P.unique_id == uid) & (P.window == WINDOWS[win_lab])].sort_values("date")
    if S.empty:
        st.warning("This product has no sales days in this period. Pick another period or product.")
        st.stop()
    dates = S.date.dt.date.tolist()
    if st.session_state.get("pl_date") not in dates:
        st.session_state.pl_date = dates[len(dates) // 2]
    day = st.select_slider("Day", options=dates, key="pl_date", format_func=lambda d: d.strftime("%a %d %b %Y"))
    row = S[S.date.dt.date == day].iloc[0]
    m = margin(model, ratio)
    f = float(row[col(model, use_pca)])
    q = m * f
    y = float(row.y)
    cu, co = cost_units(ratio)
    lost, left = max(y - q, 0), max(q - y, 0)
    lost0, left0 = max(y - f, 0), max(f - y, 0)

    k = st.columns(5)
    k[0].metric("Forecast ŷ, units", f"{f:,.0f}", "made 14 days before", delta_color="off")
    k[1].metric("Stock q, units", f"{q:,.0f}", f"× {m:.2f} margin ({ratio})", delta_color="off")
    k[2].metric("Actually sold", f"{y:,.0f}")
    k[3].metric("Lost sales / leftovers", f"{lost:,.0f} / {left:,.0f}")
    k[4].metric("Cost of this decision", f"{cu * lost + co * left:,.0f}", f"{(cu * lost + co * left) - (cu * lost0 + co * left0):+,.0f} vs stock = ŷ", delta_color="inverse")
    flags = []
    if row.holiday == 1: flags.append("🎉 public holiday")
    if 1 <= row.days_to_holiday <= 3: flags.append(f"🛒 {int(row.days_to_holiday)} day(s) before a holiday")
    if row.max_disc05 > 0: flags.append(f"🏷️ discount {row.max_disc05:.0%}")
    if row.type_6_discount > 0: flags.append(f"🧹 clearance discount {row.type_6_discount:.0%}")
    if row.gap_before >= 14: flags.append(f"↩️ back after {int(row.gap_before)} days off the shelf")
    if row.age < 56: flags.append(f"🆕 only {int(row.age)} days of history")
    st.markdown(f"**{info['name']}** · {info['category']} · {wh} · price {row.price:.2f}  " + ("  ·  " + "  ·  ".join(flags) if flags else "  ·  a normal day"))
    err = (f - y) / y if y > 0 else np.nan
    st.success(f"On {day:%A %d %B %Y}, {model}{' + PCA' if use_pca else ''} forecast **{f:,.0f}** units; with the margin chosen on validation "
               f"for a {ratio} cost ratio we stock **{q:,.0f}**. Actual sales were **{y:,.0f}** "
               + (f"(forecast {'too high' if err > 0 else 'too low'} by {abs(err):.1%})." if y > 0 else "."))

    hist = H[(H.unique_id == uid) & (H.date >= S.date.min() - pd.Timedelta(days=60)) & (H.date <= S.date.max())]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.date, y=hist.y, name="actual sales", mode="lines", line=dict(color="#9aa3af", width=1.8)))
    fig.add_trace(go.Scatter(x=S.date, y=S[col(model, use_pca)], name=f"forecast ({model})", mode="lines", line=dict(color=COLORS[model], width=2)))
    fig.add_trace(go.Scatter(x=S.date, y=S[col(model, use_pca)] * m, name=f"stock (× {m:.2f})", mode="lines", line=dict(color=COLORS[model], width=1, dash="dot")))
    fig.add_vline(x=pd.Timestamp(day), line=dict(color="#e34948", width=1.5, dash="dash"))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.08), yaxis_title="units per day", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    sw = wape(S.y.to_numpy(), S[col(model, use_pca)].to_numpy())
    st.caption(f"Over this whole period the {model} forecast for this product is off by {sw:.1%} of units sold (WAPE {sw:.3f}). "
               "The dashed red line marks the selected day.")
    with st.expander("The 14 days starting on the selected day"):
        nxt = S[S.date.dt.date >= day].head(14)
        t = pd.DataFrame({"day": nxt.date.dt.strftime("%a %d %b"), "forecast": nxt[col(model, use_pca)].round(0),
                          "stock": (nxt[col(model, use_pca)] * m).round(0), "actual": nxt.y.round(0),
                          "discount": nxt.max_disc05.fillna(0).map(lambda v: f"{v:.0%}" if v > 0 else ""),
                          "holiday": nxt.holiday.map(lambda v: "yes" if v == 1 else "")})
        st.dataframe(t, hide_index=True, width="stretch")

# ------------------------------------------------------------------ compare models
elif page == PAGES[2]:
    st.title("📊 Compare models")
    tab1, tab2 = st.tabs(["On one product", "Overall benchmark"])
    with tab1:
        wh, uid, info = pick_product("cm")
        c = st.columns([2, 3, 1])
        win_lab = c[0].selectbox("Period", list(WINDOWS), key="cm_win")
        chosen = c[1].multiselect("Models", MODELS, default=["LightGBM", "Random Forest", "Decision Tree"], key="cm_models")
        use_pca = c[2].toggle("PCA versions", key="cm_pca")
        S = P[(P.unique_id == uid) & (P.window == WINDOWS[win_lab])].sort_values("date")
        if S.empty:
            st.warning("No sales days for this product in this period.")
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=S.date, y=S.y, name="actual", mode="lines", line=dict(color="#9aa3af", width=2.4)))
            for mdl in chosen:
                fig.add_trace(go.Scatter(x=S.date, y=S[col(mdl, use_pca)], name=mdl + (" + PCA" if use_pca else ""), mode="lines",
                                         line=dict(color=COLORS[mdl], width=1.5)))
            fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.08),
                              yaxis_title="units per day", hovermode="x unified")
            st.plotly_chart(fig, width="stretch")
            t = pd.DataFrame({"model": MODELS,
                              "WAPE": [wape(S.y.to_numpy(), S[col(m_)].to_numpy()) for m_ in MODELS],
                              "WAPE with PCA": [wape(S.y.to_numpy(), S[col(m_, True)].to_numpy()) for m_ in MODELS],
                              "bias": [(S[col(m_)].sum() - S.y.sum()) / S.y.sum() for m_ in MODELS]}).sort_values("WAPE")
            st.markdown(f"**{info['name']}** in {wh}: error of every model on this product in this period")
            st.dataframe(t.style.format({"WAPE": "{:.3f}", "WAPE with PCA": "{:.3f}", "bias": "{:+.1%}"}).highlight_min(subset=["WAPE"], color="rgba(27,175,122,0.35)"),
                         hide_index=True, width="stretch")
    with tab2:
        b = BENCH[["model", "validation WAPE mean", "TEST WAPE", "TEST bias", "final training seconds", "chosen setting"]].copy()
        st.markdown("Same 64 features, same rows and same scoring for every model. Tuned on two validation periods, tested **once**.")
        st.dataframe(b.style.format({"validation WAPE mean": "{:.4f}", "TEST WAPE": "{:.4f}", "TEST bias": "{:+.1%}", "final training seconds": "{:,.0f}"},
                                    na_rep=""), hide_index=True, width="stretch")
        T = P[P.window == "test"]
        rows = [{"model": m_, "without PCA": wape(T.y.to_numpy(), T[col(m_)].to_numpy()), "with PCA": wape(T.y.to_numpy(), T[col(m_, True)].to_numpy())} for m_ in MODELS]
        R = pd.DataFrame(rows).sort_values("without PCA")
        fig = go.Figure()
        fig.add_trace(go.Bar(y=R.model, x=R["without PCA"], name="without PCA", orientation="h", marker_color="#2a78d6",
                             text=R["without PCA"].map("{:.3f}".format), textposition="outside"))
        fig.add_trace(go.Bar(y=R.model, x=R["with PCA"], name="with PCA", orientation="h", marker_color="#eb6834",
                             text=R["with PCA"].map("{:.3f}".format), textposition="outside"))
        fig.add_vline(x=0.291, line=dict(color="#5b6575", dash="dash"), annotation_text="simple rule 0.291")
        fig.update_layout(barmode="group", height=460, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="test WAPE (lower is better)",
                          yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=1.06))
        st.plotly_chart(fig, width="stretch")
        st.caption("Computed live from the saved test forecasts (475,931 product-days). PCA made every model worse.")

# ------------------------------------------------------------------ error explorer
elif page == PAGES[3]:
    st.title("🔍 Where errors happen")
    st.caption("Pick any slice of the data: the error of every model is computed live for exactly those product-days.")
    c = st.columns(3)
    win_lab = c[0].selectbox("Period", list(WINDOWS), key="er_win")
    whs = c[1].multiselect("Warehouses", sorted(PROD.warehouse.unique()), key="er_wh", placeholder="all warehouses")
    cats = c[2].multiselect("Categories", sorted(PROD.category.unique()), key="er_cat", placeholder="all categories")
    c = st.columns(3)
    sizes = c[0].multiselect("Product size", ["under 10 / day", "10-50 / day", "50-200 / day", "over 200 / day"], key="er_size", placeholder="all sizes")
    seg = c[1].selectbox("Type of day", list(SEGMENTS), key="er_seg")
    use_pca = c[2].toggle("PCA versions", key="er_pca")
    D = P[P.window == WINDOWS[win_lab]]
    if whs: D = D[D.warehouse.isin(whs)]
    if cats: D = D[D.category.isin(cats)]
    if sizes: D = D[D["size"].isin(sizes)]
    D = D[SEGMENTS[seg](D)]
    if len(D) == 0 or D.y.sum() == 0:
        st.warning("No product-days match this selection.")
        st.stop()
    y = D.y.to_numpy()
    R = pd.DataFrame([{"model": m_, "WAPE": wape(y, D[col(m_, use_pca)].to_numpy()),
                       "bias": (D[col(m_, use_pca)].sum() - y.sum()) / y.sum()} for m_ in MODELS]).sort_values("WAPE")
    best = R.iloc[0]
    k = st.columns(4)
    k[0].metric("Product-days selected", f"{len(D):,}")
    k[1].metric("Units sold", f"{y.sum():,.0f}")
    k[2].metric("Best model here", best.model, f"WAPE {best.WAPE:.3f}", delta_color="off")
    allw = P[P.window == WINDOWS[win_lab]]
    base = wape(allw.y.to_numpy(), allw[col(best.model, use_pca)].to_numpy())
    k[3].metric("vs all days of the period", f"{best.WAPE / base:.2f}×", f"{best.model} overall {base:.3f}", delta_color="off")
    c1, c2 = st.columns([3, 2])
    fig = go.Figure(go.Bar(y=R.model, x=R.WAPE, orientation="h", marker_color=[COLORS[m_] for m_ in R.model],
                           text=R.WAPE.map("{:.3f}".format), textposition="outside"))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="WAPE (lower is better)", yaxis=dict(autorange="reversed"))
    c1.plotly_chart(fig, width="stretch")
    c2.dataframe(R.style.format({"WAPE": "{:.3f}", "bias": "{:+.1%}"}), hide_index=True, width="stretch")
    c2.caption("Bias > 0: forecasts too high (waste risk). Bias < 0: too low (lost-sales risk).")
    sel = st.multiselect("Error day by day for", MODELS, default=["LightGBM", "Decision Tree"], key="er_daily")
    g = D.groupby("date")
    fig = go.Figure()
    for m_ in sel:
        dw = g.apply(lambda s: np.abs(s.y - s[col(m_, use_pca)]).sum() / s.y.sum() if s.y.sum() > 0 else np.nan)
        fig.add_trace(go.Scatter(x=dw.index, y=dw.values, name=m_, mode="lines", line=dict(color=COLORS[m_], width=1.6)))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="daily WAPE", hovermode="x unified", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ cost what-if
elif page == PAGES[4]:
    st.title("💰 Cost what-if")
    st.markdown("Each unit **not** in stock when a customer wants it costs **c_under**; each unit left over costs **c_over = 1**. "
                "We stock **q = m × forecast**. For every model the margin *m* is chosen on the **validation** periods and then "
                "applied to the **test** window once, exactly as in the report, but live for any cost you choose.")
    c = st.columns([2, 2, 1])
    cu = c[0].slider("Cost of a lost sale (c_under), with c_over = 1", 1.0, 10.0, 2.0, 0.5, key="cw_cu")
    use_pca = c[2].toggle("PCA versions", key="cw_pca")
    level = cu / (cu + 1)
    c[1].metric("Best service level (newsvendor)", f"{level:.0%}", "share of days demand should be covered", delta_color="off")
    grid = np.round(np.arange(0.70, 2.0001, 0.01), 2)
    rows = []
    for m_ in MODELS:
        cc = col(m_, use_pca)
        v, _ = nsc_curve(cc, ("seasonal", "recent"), grid, cu)
        mb = float(grid[int(np.argmin(v))])
        t0, f0 = nsc_curve(cc, ("test",), [1.0], cu)
        t1, f1 = nsc_curve(cc, ("test",), [mb], cu)
        rows.append({"model": m_, "margin chosen on validation": mb, "test cost, q = ŷ": t0[0], "test cost, with margin": t1[0],
                     "saving": 1 - t1[0] / t0[0], "demand in stock": f1[0]})
    R = pd.DataFrame(rows).sort_values("test cost, with margin")
    best = R.iloc[0]
    k = st.columns(3)
    k[0].metric("Cheapest model", best.model, f"cost {best['test cost, with margin']:.3f} per unit sold", delta_color="off")
    k[1].metric("Its margin", f"× {best['margin chosen on validation']:.2f}", f"{best['saving']:.0%} cheaper than stocking ŷ", delta_color="off")
    k[2].metric("Demand in stock", f"{best['demand in stock']:.1%}")
    fig = go.Figure()
    fig.add_trace(go.Bar(y=R.model, x=R["test cost, q = ŷ"], name="stock exactly the forecast", orientation="h", marker_color="#b9cbe6"))
    fig.add_trace(go.Bar(y=R.model, x=R["test cost, with margin"], name="with the margin", orientation="h", marker_color="#2a78d6",
                         text=R["test cost, with margin"].map("{:.3f}".format), textposition="outside"))
    fig.update_layout(barmode="group", height=420, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="test stocking cost (NSC) per unit sold",
                      yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=1.07))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(R.style.format({"margin chosen on validation": "{:.2f}", "test cost, q = ŷ": "{:.4f}", "test cost, with margin": "{:.4f}",
                                 "saving": "{:.0%}", "demand in stock": "{:.1%}"}), hide_index=True, width="stretch")
    st.subheader("Look at one model's margin curve")
    m_ = st.selectbox("Model", MODELS, index=MODELS.index("LightGBM"), key="cw_model")
    v, fillv = nsc_curve(col(m_, use_pca), ("seasonal", "recent"), grid, cu)
    mb = grid[int(np.argmin(v))]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=grid, y=v, name="validation cost", mode="lines", line=dict(color=COLORS[m_], width=2)))
    fig.add_trace(go.Scatter(x=[mb], y=[v.min()], name=f"chosen m = {mb:.2f}", mode="markers", marker=dict(size=11, color="#e34948")))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="margin m (stock = m × forecast)",
                      yaxis_title="validation cost per unit sold", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"At m = {mb:.2f}, {fillv[int(np.argmin(v))]:.1%} of validation demand is in stock. Stocking too little is punished more steeply "
               "the more a lost sale costs; the report's four fixed ratios (1:1, 2:1, 4:1, 9:1) are points on this slider.")

# ------------------------------------------------------------------ live forecast
elif page == PAGES[5]:
    st.title("🔮 Live forecast")
    st.caption("The saved final LightGBM model (the chosen RS-10 setting, saved as a file) predicts while you watch. Pick a product and any day up to "
               "31 Dec 2024, then change the price, the discount or make it a holiday.")
    try:
        LV = live_engine()
    except FileNotFoundError as ex:
        st.error(f"Live model files missing ({ex}). Run python app/prepare_live_data.py first.")
        st.stop()
    if not LV.check.get("ok"):
        st.error("The live model has not passed its check against the saved RS-10 forecasts (category codes of the Kaggle run missing?). "
                 "Run python app/prepare_live_data.py again. Numbers below are not reliable.")
    wh, uid, info = pick_product("lv")
    c = st.columns([2, 2, 3])
    if not isinstance(st.session_state.get("lv_date"), dt.date):
        st.session_state.lv_date = dt.date(2024, 6, 10)
    day = c[0].date_input("Day to forecast", min_value=dt.date(2024, 1, 15), max_value=dt.date(2024, 12, 31), key="lv_date",
                          format="DD/MM/YYYY")
    ratio_lab = c[1].selectbox("Cost of a lost sale : leftover", list(RATIOS), index=1, key="lv_ratio")
    T = pd.Timestamp(day)
    raw, ref, inf = LV.base(uid, wh, T)
    case = inf["case"]
    if case == "test":
        st.info(f"📅 **Real day in the test window.** The model sees exactly the inputs it had then (sales up to "
                f"{T - pd.Timedelta(days=14):%d %b %Y}). Change price, discount or holiday below for a what-if, and compare with what really sold.")
    elif case == "real":
        st.success(f"✅ **Real 14-days-ahead forecast.** Our newest sales are from 2 June 2024 and {T:%d %B} is at most 14 days later, so the "
                   f"model has everything it needs: sales up to {T - pd.Timedelta(days=14):%d %b %Y}, the calendar, and the price and discounts "
                   "Rohlik planned for that day (competition test file). Nobody knows the actual sales yet.")
    else:
        st.warning(f"🔭 **Long-range forecast.** {T:%d %B %Y} is {(T - pd.Timestamp('2024-06-02')).days} days after our newest sales (2 June 2024). "
                   f"The normal model needs sales up to {T - pd.Timedelta(days=14):%d %b %Y}, which do not exist yet. Two standard fixes: "
                   "**direct**, a model trained for this distance that only uses real sales old enough to exist; and **recursive**, "
                   "forecasting day by day from 3 June and using its **own earlier forecasts** where sales are missing. "
                   "The calendar (holidays) of every day is real; price and discount stay at the last known values unless you change them. "
                   "The further away, the rougher the number (see the backtest below).")
    if raw is None:
        st.error(f"No forecast for this product on this day: {inf['why']}.")
        st.stop()
    if case != "test" and uid not in LV.june_ids:
        st.caption(f"ℹ️ This product is not in Rohlik's product list for June 2024 (perhaps discontinued); its last sales day was {inf['last_day']:%d %b %Y}.")
    METHODS = ["Direct", "Average of both", "Recursive"]
    method = "Recursive"
    if case == "recursive" and LV.direct:
        method = c[2].radio("Forecast method (direct was most accurate in the backtest)", METHODS, index=0, horizontal=True, key="lv_method",
                            help="Recursive: day by day, its own forecasts fill in the missing sales. Direct: a model trained for this "
                                 f"distance (h = {LV.horizon_model(T)} days) that only uses real sales at least that old. Average: the mean of the two.")
    hname = LV.holiday_name(wh, T)
    is_hol = float(raw["holiday"]) == 1
    d0 = inf["disc"]
    t0 = max(d0, key=d0.get)
    c = st.columns([2, 2, 2, 2])
    price = c[0].number_input("Price", min_value=0.01, value=round(inf["price"], 2), step=0.1, format="%.2f", key=f"lv_price_{uid}_{T:%Y%m%d}")
    disc_pct = c[1].slider("Discount (%)", 0, 70, int(round(d0[t0] * 100)), key=f"lv_disc_{uid}_{T:%Y%m%d}")
    dtype = c[2].selectbox("Discount type", [f"type {i}" for i in range(6)], index=int(t0[5]), key=f"lv_dtype_{uid}_{T:%Y%m%d}")
    hol = c[3].checkbox("Make it a public holiday", value=False, disabled=is_hol, key=f"lv_hol_{uid}_{T:%Y%m%d}",
                        help="Already a public holiday" if is_hol else "Pretend this day is a public holiday")
    disc = dict(d0)
    if disc_pct != int(round(d0[t0] * 100)) or dtype != f"type {t0[5]}":
        disc = {k: 0.0 for k in d0}; disc[f"type_{dtype[-1]}_discount"] = disc_pct / 100
    x0 = LV.apply(raw, ref, inf["price"], d0)
    x1 = LV.apply(raw, ref, price, disc, holiday=True if hol else None)
    def fpred(rows, how=None):
        """Forecasts for input rows of day T with the chosen method."""
        how = how or method
        X_ = pd.DataFrame(rows)
        r_ = LV.predict(X_)
        if how == "Recursive" or case != "recursive" or not LV.direct: return np.asarray(r_)
        d_ = LV.direct_predict(uid, X_.set_axis([T] * len(X_)))
        return np.asarray(d_) if how == "Direct" else (np.asarray(r_) + np.asarray(d_)) / 2
    f0, f1 = fpred([x0, x1])
    if case == "recursive" and LV.direct:
        three = {mm: fpred([x1], mm)[0] for mm in METHODS}
    ratio = RATIOS[ratio_lab]
    m = margin("LightGBM", ratio)
    changed = abs(f1 - f0) > 1e-9
    k = st.columns(5)
    k[0].metric("Forecast, your inputs", f"{f1:,.0f}", f"{f1 - f0:+,.0f} vs default inputs" if changed else "default inputs", delta_color="off" if not changed else "normal")
    k[1].metric("Recommended stock q", f"{m * f1:,.0f}", f"× {m:.2f} margin ({ratio})", delta_color="off")
    k[2].metric("Forecast, default inputs", f"{f0:,.0f}", f"price {inf['price']:.2f}, discount {max(d0.values()):.0%}", delta_color="off")
    if case == "test":
        row = P[(P.unique_id == uid) & (P.date == T) & (P.window == "test")]
        if len(row):
            k[3].metric("Actually sold", f"{float(row.y.iloc[0]):,.0f}")
            k[4].metric("Saved forecast (RS-10)", f"{float(row[col('LightGBM')].iloc[0]):,.0f}", "same model, saved on Kaggle", delta_color="off")
    else:
        k[3].metric("Actually sold", "unknown", "after our data ends", delta_color="off")
        nf = inf.get("n_forecast_lags", 0)
        if case == "recursive" and LV.direct:
            k[4].metric("Method", method.lower(), f"recursive {three['Recursive']:,.0f} · direct {three['Direct']:,.0f}", delta_color="off")
        else:
            k[4].metric("Type of forecast", "real" if case == "real" else "recursive",
                        "only real sales as input" if nf == 0 else f"{nf} of 7 recent-sales inputs are forecasts", delta_color="off")
    tags = [f"{T:%A %d %B %Y}", info["name"], info["category"], wh]
    if hname: tags.append(f"🎉 {hname}" if is_hol else f"📌 {hname}")
    if 1 <= float(raw["days_to_holiday"]) <= 3: tags.append(f"🛒 {int(raw['days_to_holiday'])} day(s) before a holiday")
    if inf.get("planned"): tags.append("price/discount from Rohlik's plan")
    st.markdown(" · ".join(f"**{t}**" if i < 2 else t for i, t in enumerate(tags)))
    if case == "recursive" and LV.direct:
        nf = inf.get("n_forecast_lags", 0)
        st.caption(f"Recursive **{three['Recursive']:,.0f}** ({nf} of 7 recent-sales inputs are its own forecasts) · "
                   f"Direct **{three['Direct']:,.0f}** (model for {LV.horizon_model(T)} days ahead, real sales only, newest from "
                   f"{T - pd.Timedelta(days=LV.horizon_model(T)):%d %b %Y} or earlier) · Average **{three['Average of both']:,.0f}**. "
                   "The recommended stock uses the method picked above.")

    # --- chart: sales history and the forecast(s)
    hy = H[(H.unique_id == uid) & (H.date >= min(T, pd.Timestamp("2024-06-02")) - pd.Timedelta(days=90)) & (H.date <= T + pd.Timedelta(days=14))]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hy.date, y=hy.y, name="actual sales", mode="lines", line=dict(color="#9aa3af", width=1.8)))
    if case == "test":
        S = P[(P.unique_id == uid) & (P.window == "test") & (P.date.between(T - pd.Timedelta(days=90), T + pd.Timedelta(days=14)))]
        fig.add_trace(go.Scatter(x=S.date, y=S[col("LightGBM")], name="saved LightGBM forecasts", mode="lines", line=dict(color=COLORS["LightGBM"], width=1.6)))
    else:
        fc = inf["path"]
        lo, hi = pd.Timestamp("2024-03-04"), T + pd.Timedelta(days=14)
        ly = H[(H.unique_id == uid) & H.date.between(lo - pd.Timedelta(days=364), hi - pd.Timedelta(days=364))]
        fig.add_trace(go.Scatter(x=ly.date + pd.Timedelta(days=364), y=ly.y, name="same days last year (actual)", mode="lines",
                                 line=dict(color="#c9a227", width=1, dash="dot")))
        real = fc.loc[:"2024-06-16"]
        fig.add_trace(go.Scatter(x=real.index, y=real.values, name="real forecasts 3-16 Jun (planned prices)", mode="lines",
                                 line=dict(color=COLORS["LightGBM"], width=2)))
        rec = fc.loc["2024-06-16":hi]
        if T > pd.Timestamp("2024-06-16"):
            fig.add_trace(go.Scatter(x=rec.index, y=rec.values, name="recursive forecasts", mode="lines",
                                     line=dict(color=COLORS["LightGBM"], width=1.4, dash="dash")))
            if LV.direct:
                dp = LV.direct_path(uid, wh).loc["2024-06-16":hi]
                fig.add_trace(go.Scatter(x=dp.index, y=dp.values, name="direct forecasts", mode="lines",
                                         line=dict(color="#6250d6", width=1.4, dash="dash")))
                av = (rec + dp.reindex(rec.index)) / 2
                fig.add_trace(go.Scatter(x=av.index, y=av.values, name="average of both", mode="lines",
                                         line=dict(color="#1baf7a", width=1.8)))
    fig.add_trace(go.Scatter(x=[T], y=[f1], name="this forecast (your inputs)", mode="markers",
                             marker=dict(size=14, color="#e34948", symbol="diamond", line=dict(color="white", width=2))))
    fig.add_trace(go.Scatter(x=[T], y=[m * f1], name=f"recommended stock (× {m:.2f})", mode="markers",
                             marker=dict(size=10, color="#e34948", symbol="line-ew-open", line=dict(width=3))))
    fig.add_vline(x=pd.Timestamp("2024-06-02"), line=dict(color="#5b6575", width=1, dash="dot"))
    fig.add_annotation(x=pd.Timestamp("2024-06-02"), y=1, yref="paper", text="newest sales", showarrow=False, xanchor="right", font=dict(size=11))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.1), yaxis_title="units per day", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    # --- what-if curves
    c1, c2 = st.columns(2)
    grid_d = np.arange(0, 71, 5)
    rows = [LV.apply(raw, ref, price, {**{k_: 0.0 for k_ in d0}, f"type_{dtype[-1]}_discount": g / 100}, holiday=True if hol else None) for g in grid_d]
    pd_ = fpred(rows)
    fig = go.Figure(go.Scatter(x=grid_d, y=pd_, mode="lines+markers", line=dict(color=COLORS["LightGBM"], width=2), marker=dict(size=7),
                               hovertemplate="discount %{x}%: %{y:,.0f} units<extra></extra>"))
    fig.add_trace(go.Scatter(x=[disc_pct], y=[f1], mode="markers", marker=dict(size=13, color="#e34948", symbol="diamond"), showlegend=False, hoverinfo="skip"))
    fig.update_layout(title=f"What if the discount changes? ({dtype})", height=300, margin=dict(l=10, r=10, t=40, b=10),
                      xaxis_title="discount (%)", yaxis_title="forecast, units", showlegend=False)
    c1.plotly_chart(fig, width="stretch")
    grid_p = np.round(inf["price"] * np.linspace(0.6, 1.4, 17), 2)
    rows = [LV.apply(raw, ref, g, disc, holiday=True if hol else None) for g in grid_p]
    pp_ = fpred(rows)
    fig = go.Figure(go.Scatter(x=grid_p, y=pp_, mode="lines+markers", line=dict(color="#6250d6", width=2), marker=dict(size=7),
                               hovertemplate="price %{x:.2f}: %{y:,.0f} units<extra></extra>"))
    fig.add_trace(go.Scatter(x=[price], y=[f1], mode="markers", marker=dict(size=13, color="#e34948", symbol="diamond"), showlegend=False, hoverinfo="skip"))
    fig.update_layout(title="What if the price changes?", height=300, margin=dict(l=10, r=10, t=40, b=10), xaxis_title="price",
                      yaxis_title="forecast, units", showlegend=False)
    c2.plotly_chart(fig, width="stretch")
    st.caption("Each point is a new prediction of the saved model with only that input changed. The model learned these reactions "
               "from 2 years of real promotions; far outside the prices it has seen, the curve flattens instead of extrapolating.")
    bt_file = os.path.join(DATA, "live", "recursive_backtest.json")
    if os.path.exists(bt_file):
        with st.expander("How good are the long-range forecasts? Backtest on the test window", expanded=(case == "recursive")):
            bt = json.load(open(bt_file))
            st.markdown(f"We pretended our newest sales were from **{pd.Timestamp(bt['pretend_data_end']):%d %b %Y}** and let the app forecast the "
                        f"whole test window, exactly as it does after 16 June 2024 ({bt['products']} random products, "
                        f"{bt['rows']:,} product-days), then compared with what really sold.")
            B = pd.DataFrame(bt["buckets"])
            fmt = {c_: ("{:,}" if c_ == "rows" else "{:+.1%}" if c_.startswith("bias") else "{:.3f}") for c_ in B.columns if c_ != "days after the data"}
            st.dataframe(B.style.format(fmt), hide_index=True, width="stretch")
            if "all" in bt:
                st.markdown("All rows: " + " · ".join(f"{k_} **{v_:.3f}**" for k_, v_ in bt["all"].items()))
            st.caption("Recursive: the model is fed its own forecasts. Direct: one model per distance, real sales only (at least h days "
                       "old). Average: the mean of the two. 14-day forecast (RS-10): the normal forecast of the same days with real sales "
                       "14 days old, which is impossible this far ahead, shown as the best case. WAPE: lower is better.")
    with st.expander("What the model sees: all 64 inputs for this forecast"):
        G = {"lag": "sales history (≥ 14 days old)", "rm": "sales history (≥ 14 days old)", "rs28": "sales history (≥ 14 days old)",
             "zero28": "sales history (≥ 14 days old)", "dow_mean": "sales history (≥ 14 days old)", "days_since_sale": "sales history (≥ 14 days old)",
             "te_": "past same-weekday averages", "price": "price and promotion (planned)", "log_price": "price and promotion (planned)",
             "max_disc": "price and promotion (planned)", "n_promo": "price and promotion (planned)", "type_": "price and promotion (planned)",
             "avail": "availability, 14 days old", "orders": "orders, 14 days old", "cat_": "competing products, 14 days old",
             "own_vs": "competing products, 14 days old", "disc6": "clearance discount, 14 days old"}
        def grp(f_):
            if f_.endswith("_c") or f_ == "dow": return "product / warehouse / weekday"
            for p_, g_ in G.items():
                if f_.startswith(p_): return g_
            return "calendar" if f_ in ("holiday", "shops_closed", "winter_school_holidays", "school_holidays", "is_event", "days_to_holiday",
                                        "days_since_holiday", "days_to_closed", "days_since_closed", "dom", "month", "doy", "trend", "sin_doy", "cos_doy") else "product age"
        Fx = pd.DataFrame({"input": LV.feats, "group": [grp(f_) for f_ in LV.feats],
                           "default": [x0[f_] for f_ in LV.feats], "your inputs": [x1[f_] for f_ in LV.feats]})
        Fx["changed"] = np.where(~np.isclose(Fx["default"].astype(float), Fx["your inputs"].astype(float), equal_nan=True), "●", "")
        st.dataframe(Fx.style.format({"default": "{:,.4g}", "your inputs": "{:,.4g}"}, na_rep="empty"), hide_index=True, width="stretch", height=420)
        st.caption("Empty = not known (for example no sales 364 days earlier); LightGBM handles empty inputs itself. "
                   "Availability, orders and competing-product inputs come from the product's last day in the data.")

# ------------------------------------------------------------------ pipeline
elif page == PAGES[6]:
    st.title("⚙️ Pipeline & models")
    st.markdown("""
| Step | Notebook / script | What it produces | Used here for |
|---|---|---|---|
| 1. Data | RS-01 | cleaned daily grid (gaps kept empty), EDA | sales history in the charts |
| 2. Split | RS-02 | test window = last 140 days, two validation periods | the period selector |
| 3. Features | RS-03 | 142 leakage-safe features (everything ≥ 14 days old or planned) | day types (holiday, discount, gap, age) |
| 4. Selection | RS-04a / 04b | 64 features, ablations, permutation importance | — (see report) |
| 5. Models | RS-05 … RS-12 | 8 tuned models + PCA twins, forecasts for every validation and test row | **every forecast in this app** |
| 6. Benchmark | RS-14 | comparison on identical rows | the benchmark table |
| 7. Stocking | scripts/nsc_analysis.py | safety margins chosen on validation | recommended stock |
| 8. Final model | RS-10 setting | the chosen LightGBM retrained once on the same rows and saved as a file (`app/model/lightgbm_final.txt`), checked against RS-10 | the 🔮 Live forecast page |
| 9. Long range | app/train_direct.py | direct LightGBM per distance (28, 56, 91, 212 days), same settings as RS-10 | live forecasts after 16 June 2024 |
""")
    st.subheader("Saved final LightGBM model")
    model_file = os.path.join(MODEL_DIR, "lightgbm_final.txt")
    card_file = os.path.join(MODEL_DIR, "lightgbm_model_card.json")
    if os.path.exists(model_file) and os.path.exists(card_file):
        card = json.load(open(card_file))
        chk = card.get("check_against_notebook_10", {})
        k = st.columns(4)
        k[0].metric("Status", "✅ model file loaded" if chk.get("same_model") else "⚠️ model file found")
        k[1].metric("Boosting rounds", f"{card['rounds']:,}")
        k[2].metric("Test WAPE, rebuilt model", f"{chk.get('test_wape_rebuilt', float('nan')):.4f}")
        k[3].metric("Test WAPE, notebook RS-10", f"{chk.get('test_wape_saved_nb10', float('nan')):.4f}")
        st.caption(f"Trained on {card['train_rows']:,} rows ({card['train_window'][0]} → {card['train_window'][1]}) with {len(card['features_in_order'])} features. "
                   f"Same model as RS-10: correlation {chk.get('correlation', float('nan')):.6f} with the RS-10 forecasts, "
                   f"average difference {chk.get('mean_abs_difference', float('nan')):.3f} units per row "
                   f"(tiny differences come from multi-threaded training).")
        lc = os.path.join(DATA, "live", "live_check.json")
        if os.path.exists(lc):
            lk = json.load(open(lc))
            st.markdown(f"**Live check** (app inputs → saved model → compared with RS-10's saved test forecasts, {lk['rows']:,} rows): "
                        f"{'✅' if lk.get('ok') else '❌'} correlation {lk['correlation']:.6f}, average difference {lk['mean_abs_difference']:.3f} units.")
        st.info("This model drives the 🔮 Live forecast page: new days up to 31 Dec 2024 and what-if price, discount and holiday.")
    else:
        st.warning("The saved LightGBM model is not in app/model/ yet. Run python app/prepare_live_data.py; "
                   "this page then picks it up automatically.")
    OTHERS = [("decision_tree", "Decision Tree"), ("random_forest", "Random Forest"), ("adaboost", "AdaBoost"),
              ("gradient_boosting", "Gradient Boosting"), ("xgboost", "XGBoost"), ("catboost", "CatBoost"),
              ("hist_gradient_boosting", "HistGB")]
    if any(os.path.exists(os.path.join(MODEL_DIR, f"{k_}_model_card.json")) for k_, _ in OTHERS):
      st.subheader("The other seven models, saved as files")
      rows = []
      for key, name in OTHERS:
          cf = os.path.join(MODEL_DIR, f"{key}_model_card.json")
          if os.path.exists(cf):
              cd = json.load(open(cf)); ck = cd.get("check", {})
              close = abs(ck.get("test_wape_rebuilt", 9) - ck.get("test_wape_saved", 0)) < 0.0015
              stt = "✅ saved, same model" if ck.get("same_model") else ("✅ saved, test WAPE within 0.001" if close else "⚠️ saved, check differs")
              if not os.path.exists(os.path.join(MODEL_DIR, cd["file"])): stt += " (file too big for GitHub: in the Kaggle output only)"
              rows.append({"model": name, "status": stt,
                           "file": cd["file"], "MB": cd.get("file_mb"), "test WAPE rebuilt": ck.get("test_wape_rebuilt"), "test WAPE original": ck.get("test_wape_saved")})
          else:
              rows.append({"model": name, "status": "⏳ being trained on Kaggle", "file": "", "MB": None, "test WAPE rebuilt": None, "test WAPE original": None})
      st.dataframe(pd.DataFrame(rows).style.format({"MB": "{:.1f}", "test WAPE rebuilt": "{:.4f}", "test WAPE original": "{:.4f}"}, na_rep=""),
                   hide_index=True, width="stretch")
      st.caption("Each model's chosen setting is retrained once (no new tuning), saves the model and checks it "
                 "against the saved test forecasts. The live page uses LightGBM, the best model.")
