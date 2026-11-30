# How Many Should We Stock? — Rohlik sales forecasting

**Team Glitch Force** · Machine Learning course project

| Name | Roll number |
|---|---|
| Ritesh Dasari | IMT2024080 |
| Yatharth Soni | IMT2024076 |
| Namish Singla | IMT2024089 |
| Dev Vora | IMT2024087 |
| Manvith | BT2024261 |

We forecast how many units of each product every Rohlik warehouse will sell **14 days ahead**, compare 8 tree models
(with and without PCA), and turn the forecast into a stock quantity. Best model: **LightGBM, test WAPE 0.1996**
(31% better than the best simple rule).

- **Reports:** [`reports/PID3_GlitchForce.pdf`](reports/PID3_GlitchForce.pdf) (the submitted report) and
  [`reports/Detailed_Report.pdf`](reports/Detailed_Report.pdf) (the detailed report, 47 pages: every step and experiment).
- **Interactive app:** [`app/`](app/) (Streamlit). It runs the saved final model live. See [app/README.md](app/README.md).

```
pip install -r app/requirements.txt
streamlit run app/app.py        # opens http://localhost:8501
```

The app runs locally (localhost). To open it on another laptop, see [app/README.md](app/README.md#opening-it-on-other-laptops).

## Repository layout

```
notebooks/        the 15 pipeline notebooks RS-01 ... RS-15 (code, as pushed to Kaggle)
  ML_NOTEBOOKS/   the same notebooks RS-01 ... RS-14 downloaded after their Kaggle runs, with all printed outputs
                  (RS-15 draws the plots: its outputs are the images in figures/visual_report/)
kaggle_results/   what each Kaggle run produced: result tables, results_*.json, logs
scripts/          local analyses on the saved outputs: stocking cost, error analysis, figures
  design/         design experiments run before the notebooks (features, lags, training window)
figures/          every plot used in the reports
reports/          PID3_GlitchForce.pdf (submitted), Detailed_Report.pdf, and their HTML sources
app/              the Streamlit app, its data and the saved LightGBM models
docs/             dataset evaluation and design-experiment results
```

## Pipeline

| Step | Notebook | What it does |
|---|---|---|
| 1 | 01 data construction | load the Kaggle files, cleaning, daily grid, EDA |
| 2 | 02 hold-out split | test window (last 140 days) and two validation folds |
| 3 | 03 feature engineering | 142 leakage-safe candidate features (everything known 14 days before the day) |
| 4 | 04a / 04b feature selection | screens, ablations, permutation importance, SHAP → 64 features |
| 5 | 05–12 one notebook per model | Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost, HistGB, each with and without PCA |
| 6 | 13 PCA analysis, 14 benchmark, 15 visual report | comparisons on the same test rows, figures |
| 7 | `scripts/nsc_analysis.py` | stocking cost and the safety margin chosen on validation |
| 8 | final model | the chosen LightGBM (RS-10 setting) retrained once on the same rows and saved as `app/model/lightgbm_final.txt`; it reproduces the RS-10 test forecasts |
| 9 | `app/` | the UI: saved forecasts, stocking decisions, live forecasts up to 31 Dec 2024 (direct per-distance models for days far after the data) |

Not in git (large, can be rebuilt): the raw Kaggle CSVs (`data/`, from the *Rohlik Sales Forecasting Challenge v2*
competition), the ~1 GB data files made by notebooks 01 and 03 (`out/`), the saved forecast parquet files in
`kaggle_results/` (download them with `kaggle kernels output`).
