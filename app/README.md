# How Many Should We Stock? · interactive app

A Streamlit app on top of our ML pipeline:

- every **saved forecast** of the eight trained models (Kaggle notebooks RS-05 to RS-12) for every validation and test product-day;
- the **stocking margins** chosen on validation (`scripts/nsc_analysis.py`);
- **live forecasts** with the saved final LightGBM model (the chosen RS-10 setting, saved as a file) for any product and any day up to 31 Dec 2024,
  with what-if price, discount and holiday.

## Run it on your computer

From the project folder (`rohlik-stock-project/`), with Python 3.12:

```
pip install -r app/requirements.txt
streamlit run app/app.py            # opens http://localhost:8501 in the browser
```

The data files in `app/data/` and the model in `app/model/` are in the repository, so nothing else is needed.

## Opening it on other laptops

`http://localhost:8501` only works on the computer that runs the app. To show it to someone else:

- **Same Wi-Fi:** when the app starts, Streamlit also prints a *Network URL* such as `http://192.168.x.x:8501`.
  Others on the same network can open that link while the app runs (Windows may ask once to allow Python through the firewall).
- **Anywhere else:** clone this repository and run the two commands above on that laptop; everything the app needs is in the repo.

## How the live forecast works (and its limits)

The model needs, for a day *T*, the product's sales up to *T − 14* (the 14-day rule), the calendar and the planned price/discount.

| Day picked | What the app does |
|---|---|
| a test-window day (15 Jan – 2 Jun 2024) | uses exactly the features the model saw; change price / discount / holiday for a what-if and compare with actual sales |
| 3 – 16 Jun 2024 | **real forecast**: sales features rebuilt from history up to *T − 14* with the formulas of notebook 03, calendar from `calendar.csv`, price and discounts from the competition's test file |
| 17 Jun – 31 Dec 2024 (e.g. Christmas) | three methods, you pick one (default: average). **Recursive**: the model forecasts day by day from 3 June, and wherever a day needs sales after 2 June (which do not exist) its own earlier forecasts are used instead; errors can build up with every step. **Direct**: a separate LightGBM trained for that distance (`train_direct.py`: h = 28, 56, 91, 212 days) that only uses real sales at least h days old, so no forecast is ever fed back in, but its newest information is older. **Average** of the two. The calendar of every day is real; price and discount stay at the last known values unless you change them |

**Is the test score affected by this?** No. In the test window every day is forecast on its own with *real* sales from 14 days earlier (they exist: the test window is held-back past data), like a planner forecasting 14 days ahead every day. Only dates after 2 June 2024 lack those sales. `backtest_recursive.py` measures the long-range case honestly: it pretends the data ended on 14 Jan 2024, forecasts the whole 140-day test window without seeing any of its sales (recursive, direct and average) and compares with what really sold; the table is shown on the live page.

`prepare_live_data.py` checks the whole chain: the app's features fed to the saved model must reproduce the test
forecasts RS-10 saved on Kaggle (result in `data/live/live_check.json`, shown on the Pipeline page).
A brand-new product (no sales history) cannot be forecast; the app only lists products in the data.

## Pages

| Page | You choose | You see |
|---|---|---|
| Start here | — | key results and one-click examples |
| Stock planner | warehouse, product, day, model, cost ratio, PCA on/off | forecast made 14 days earlier, recommended stock, actual sales, cost of the decision |
| Compare models | product, models, PCA on/off | all forecasts on one chart, per-model error, full benchmark |
| Where errors happen | period, warehouse, category, product size, type of day | WAPE and bias of every model for that slice, daily error |
| Cost what-if | cost of a lost sale (1–10, leftover = 1) | margin chosen on validation, test stocking cost and demand in stock for every model |
| **Live forecast** | product, any day up to 31 Dec 2024, price, discount, holiday | the saved LightGBM predicts on the spot (direct, recursive or average after 16 June); what-if curves for discount and price; backtest; all 64 inputs |
| Pipeline & models | — | how the notebooks feed the app; status and checks of the saved models |

## Files

| File | What it is |
|---|---|
| `app.py` | the app |
| `live.py` | builds the 64 model inputs for any product and day (recursively after the data), runs the saved LightGBM and the direct models |
| `train_direct.py` | trains the four direct long-range models (same settings and rounds as RS-10, no tuning) → `model/direct_h*.txt`, `model/direct_models.json` |
| `backtest_recursive.py` | measures the error of recursive, direct and average forecasts by horizon → `data/live/recursive_backtest.json` |
| `prepare_app_data.py` | builds `data/` from the saved pipeline outputs (needs `kaggle_results/` forecasts and `out/nb/rohlik_features.parquet`) |
| `prepare_live_data.py` | builds `data/live/` and `model/` from the Kaggle outputs (not in the repo; the results are), then checks the live model against RS-10 |
| `data/forecasts_*.parquet` | 1.4 M rows: actual, forecast of all 8 models with and without PCA, day types (one file per window) |
| `data/history.parquet` | daily sales history |
| `data/live/` | calendar features to 31 Dec 2024, latest and test-window model inputs, planned prices for 3–16 June, the live check |
| `model/` | the saved final LightGBM (`lightgbm_final.txt` + model card) and the four direct long-range models (`direct_h*.txt`, `direct_models.json`) |
