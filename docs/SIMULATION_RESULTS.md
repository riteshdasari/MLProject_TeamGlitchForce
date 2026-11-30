# Candidate-model simulation — results (development data only)

Scripts are in `scripts/design/`. Script: `sim.py` (run `python scripts/design/sim.py m5 3000` and `python sim.py rohlik_sales`). Raw outputs: `out/sim_*_results.csv`, `out/sim_*_segments.csv`, logs in `out/log_*.txt`.

## Setup
- **Real test window never loaded.** Two validation folds inside development data, each n_test long:
  - *seasonal* = same calendar span one year before test (M5 2014-12-07 → 2015-06-21, Rohlik 2023-01-16 → 2023-06-04) — contains Christmas/Easter like the test.
  - *recent* = last n_test dev days (M5 2015-05-23 → 2015-12-05, Rohlik 2023-08-28 → 2024-01-14).
- Train on the 730 days before each fold. 14-day rule: every sales-based feature is lagged ≥ 14 (lags 14…56, 364; rolling means/std ending at t−14; days since last sale at t−14; Rohlik availability & total_orders lagged 14).
- M5: 3,000-series stratified sample (~10 %, all demand classes), 1.8–2.0 M training rows per fold. Rohlik: all 5,284 series with dev data, 1.8–2.1 M training rows.
- LightGBM: 600 rounds, lr 0.05, 63 leaves, no tuning yet (same settings for every objective → fair comparison).
- Christmas rule on M5: forecast and stock = 0 on Dec 25.
- **Stocking cost is a proxy**: the spec doesn't give the NSC formula, so we assumed a lost sale costs 2 and a leftover unit costs 1 per unit, normalised by total actual sales. Rankings may change once the real formula is known.

## Headline results

### M5 (sample of 3,000 item×store series)
| Model | WAPE seasonal | WAPE recent | Bias seasonal | Bias recent | Cost (q = ŷ) seasonal | Cost recent |
|---|---|---|---|---|---|---|
| Naive lag-14 | 0.942 | 0.892 | −1.5 % | −0.2 % | 1.421 | 1.339 |
| Same-weekday mean (4) | 0.834 | 0.785 | −1.7 % | −0.3 % | 1.259 | 1.179 |
| MA28 ending t−14 | 0.813 | 0.764 | −1.9 % | −0.4 % | 1.229 | 1.148 |
| LGB-L2 | 0.797 | 0.750 | −2.2 % | −2.7 % | 1.207 | 1.139 |
| LGB-Poisson | 0.790 | 0.743 | −4.8 % | −2.9 % | 1.209 | 1.129 |
| LGB-Tweedie 1.2 | 0.787 | 0.740 | −6.9 % | −6.2 % | 1.215 | 1.141 |
| **LGB-Tweedie 1.5** | **0.781** | **0.730** | −6.4 % | −5.5 % | **1.203** | **1.122** |
| LGB-L1 | 0.714 | 0.671 | **−34 %** | **−32 %** | 1.243 | 1.165 |
| Ensemble Poisson+Tw1.2 | 0.788 | 0.739 | −5.8 % | −4.6 % | 1.210 | 1.132 |
| **q from Quantile-0.67 model** | — | — | +6.6 % | +8.2 % | **1.142** | **1.071** |

### Rohlik (all series)
| Model | WAPE seasonal | WAPE recent | Bias seasonal | Bias recent | Cost seasonal | Cost recent |
|---|---|---|---|---|---|---|
| Naive lag-14 | 0.352 | 0.382 | −2.7 % | −6.7 % | 0.541 | 0.606 |
| Same-weekday mean (4) | 0.302 | 0.314 | −0.7 % | −6.4 % | 0.456 | 0.503 |
| MA28 ending t−14 | 0.311 | 0.325 | −1.3 % | −7.2 % | 0.474 | 0.523 |
| LGB-L2 | 0.238 | 0.243 | +3.7 % | +0.4 % | 0.338 | 0.363 |
| LGB-Poisson | 0.232 | 0.246 | +1.4 % | −0.6 % | 0.341 | 0.372 |
| **LGB-Tweedie 1.2** | **0.220** | **0.232** | −0.2 % | −1.7 % | **0.331** | 0.357 |
| LGB-Tweedie 1.5 | 0.220 | 0.232 | −1.2 % | −3.1 % | 0.337 | 0.364 |
| LGB-L1 | 0.228 | 0.255 | −4.5 % | −5.5 % | 0.364 | — |
| Ensemble Poisson+Tw1.2 | 0.224 | 0.236 | +0.6 % | −1.2 % | 0.333 | 0.360 |
| q from Quantile-0.67 model | — | — | +7.3 % | +6.0 % | 0.330 | **0.357** |

## What we learned
1. **Tweedie LightGBM is the winner on both datasets** among models with honest bias. M5: −4 % WAPE vs the best baseline (MA28). Rohlik: −27 % vs the best baseline (same-weekday mean). Rankings are identical on both folds → the result is stable, not luck.
2. **M5 is hard and baselines are close.** 73 % of series are intermittent; most of the signal is already in the 28-day average. Gains will come from better features (price changes, events, hierarchy), not from a fancier model type.
3. **Don't pick LGB-L1 even though its M5 WAPE is lowest.** It forecasts a third fewer units than were actually sold (it learns "predict ~0" on intermittent items). WAPE rewards that, but stocking cost punishes it — exactly the trap the spec warns about by asking for q separately.
4. **Separate q from ŷ.** On M5, stocking from the 0.67-quantile model cuts the (assumed) stocking cost by ~5 % vs q = ŷ. On Rohlik the gain is tiny because the forecast is already accurate. The right quantile depends on the real NSC formula → ask the instructor.
5. **Christmas rule works.** M5 Dec 25 cost ≈ 0 after the rule. Rohlik has no closure on Dec 25 but sells less; Tweedie over-forecasts by 9 %, baselines by ~80 % → keep holiday features.
6. **Weak spot found: products coming back after a long gap.** Rows where the last sale was ≥ 90 days ago (M5 ~32 k rows = restocks; Rohlik ~5–6 k rows = relisted products after an unlisted NaN period). Baselines predict 0; LightGBM predicts about half of actual sales, Rohlik WAPE ≈ 0.75–0.95 there. Fix: add "sales level before the gap" and "days since relisted" features.
7. **Short-history series (< 56 days)** are handled acceptably by LightGBM (Rohlik WAPE ≈ same as average) thanks to the category-level feature; baselines under-forecast by 20–30 %.
8. **Top features**: 28/56/182-day rolling means, same-weekday mean, days since last sale, price relative to its past; on Rohlik also max discount and L3 category.
9. **Compute**: one LightGBM fit on ~2 M rows ≈ 40–130 s on this laptop. Full M5 (≈ 10× rows) → ≈ 7–20 min per fit, consistent with the earlier estimate.

## Recommended next steps
1. Main model: **LightGBM Tweedie** (tune variance power 1.1–1.6, leaves, rounds with early stopping on the seasonal fold).
2. Add features: pre-gap level / days since relisted, hierarchy lags (dept×store, item across stores), price-change and promo-start indicators, event-name and days-to-event.
3. Stocking: quantile model (or ŷ × safety factor) once the NSC formula is known; always also report q = ŷ.
4. Scale M5 from the 10 % sample to all 30,490 series for final runs.

## Holiday-feature ablation (Rohlik, LGB-Tweedie 1.2, 2 seeds each)
Script `ablation_holiday.py`, raw `out/ablation_holiday.csv`. V0 = no holiday columns (date features kept), V1 = 4 flags + xmas, V2 = V1 + days to/since holiday and shops_closed (computed from the flags, known in advance). Seed-to-seed WAPE gap: ≤ 0.001 overall, ≤ 0.006 on holiday days.

| WAPE | Seasonal fold (Easter 2023) V0 / V1 / V2 | Recent fold (Christmas) V0 / V1 / V2 |
|---|---|---|
| All rows | 0.2237 / 0.2203 / **0.2192** | 0.2338 / 0.2329 / **0.2324** |
| Holiday days | 0.333 / 0.290 / **0.286** | 0.344 / **0.331** / 0.336 |
| shops_closed days | 0.358 / **0.309** / **0.309** | 0.333 / **0.321** / 0.329 |
| 1–3 days before holiday | 0.252 / 0.252 / **0.237** | 0.272 / **0.268** / 0.274 |
| 1–2 days after holiday | 0.222 / 0.223 / **0.212** | 0.240 / 0.239 / **0.231** |
| Normal days | 0.216 / 0.214 / 0.215 | 0.223 / 0.223 / 0.222 |

Findings: the flags clearly help on holiday and closure days (−13 % holiday WAPE in the seasonal fold; without them the model over-forecasts holidays by +12 %). The distance features help around the **moving** holiday (Easter fold: −6 % before, −5 % after) but not around the **fixed** ones (Christmas fold: within noise), because day-of-year already covers fixed dates. Keep both (the 2024 test window contains Easter and the May moving holidays). Remaining issue: the model still under-forecasts the stock-up days before holidays (bias −3 % to −9 %).

## Feature simulation (Rohlik, 14-day rule, LightGBM Tweedie 1.2, 600 rounds, seed 7)

Folds: seasonal = val 2023-01-16..2023-06-04, recent = val 2023-08-28..2024-01-14, each trained on the 730 days before.
Metric WAPE (lower is better). Scripts: `sim_features.py`, `sim_3rdplace.py`, `sim_winners.py`, `sim_winners2.py`; tables in `out/`.

| Version | Seasonal | Recent |
|---|---|---|
| SameDOW-mean4 baseline | 0.3018 | 0.3142 |
| MA28 at t-14 baseline | 0.3113 | 0.3249 |
| 3rd-place features, adapted to t-14 | 0.2878 | 0.2617 |
| 3rd-place features as published (breaks rule, reference only) | 0.2288 | 0.2387 |
| F1 sales history | 0.3488 | 0.3088 |
| F2 + calendar | 0.3096 | 0.2891 |
| F3 + price/promo | 0.2147 | 0.2257 |
| F4 + lagged availability/orders (BASE) | 0.2114 | 0.2226 |
| F5 + family/hierarchy | 0.2138 | 0.2211 |
| F6 + smoothed level (EWM) | 0.2231 | 0.2314 |
| BASE + W1 price vs category (1st place) | 0.2142 | 0.2224 |
| BASE + W2 price-based estimate (2nd place) | 0.2126 | 0.2224 |
| BASE + W3 target encoding fitted on training rows (leaky) | 0.2248 | 0.2327 |
| BASE + W3b past-only target encoding | 0.2119 | 0.2209 |
| BASE + W4 competing availability at t-14 | 0.2151 | 0.2218 |
| **BASE + W2 + W3b + W4** | **0.2103** | **0.2205** |
| ALL W1-W4 (W3b) | 0.2110 | 0.2209 |
| ALL + sqrt target, L2 loss (2nd place) | 0.2196 | 0.2304 |

Findings
- Price/promo (F3) is by far the biggest gain; calendar roughly halves holiday-day error.
- EWM levels (F6, and the 3rd-place `last_sales_ema005`) take most of the gain importance but make predictions worse, worst for products returning after a >=14-day gap (0.64 -> 0.80): high importance does not mean useful.
- Target encoding must be past-only; fitted on the training rows it leaks each row's own sales (new-product error 0.40 -> 0.66).
- Winner ideas give at most ~0.001-0.002 WAPE under the 14-day rule; their gains came from recent data we may not use. Tweedie beats sqrt + L2 here.
- Past-only weekday target encoding helps 1-3 days before holidays (0.234 -> 0.227 seasonal, 0.264 -> 0.255 recent).

## Lag sweep (`sim_lags.py`, tables `out/lag_acf.csv`, `out/sim_lags.csv`)

Autocorrelation, median over 2,583 products with >= 400 days before 2023-01-16 (development data only).
"Detrended" = sales divided by the product's 28-day level, so weekly / yearly shape shows.

| Lag | 14 | 15 | 16 | 21 | 28 | 35 | 42 | 49 | 56 | 63 | 91 | 182 | 357 | 364 | 371 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 0.30 | 0.25 | 0.21 | 0.27 | 0.25 | 0.23 | 0.21 | 0.19 | 0.17 | 0.16 | 0.08 | -0.03 | 0.14 | 0.18 | 0.13 |
| detrended | 0.10 | 0.05 | 0.01 | 0.04 | 0.00 | -0.01 | 0.02 | 0.03 | 0.04 | 0.04 | 0.03 | 0.01 | 0.10 | **0.14** | 0.10 |

Weekly peaks (every 7 days) and a strong yearly lag (364, same weekday one year ago); 182 is useless.

Model sweep: all other features of BASE + W2 + W3b + W4 fixed, only explicit lag columns change.

| Lag set | Seasonal | Recent |
|---|---|---|
| no explicit lags | 0.2156 | 0.2236 |
| 14 | 0.2147 | 0.2231 |
| 14, 21, 28 | 0.2117 | 0.2221 |
| weekly 14-56 | 0.2117 | 0.2227 |
| **weekly 14-56 + 364 (chosen)** | **0.2100** | **0.2200** |
| weekly 14-84 + 364 | 0.2117 | 0.2211 |
| weekly 14-56 + 357, 364, 371 | 0.2113 | 0.2210 |
| daily 14-28 + weekly 35-56 + 364 | 0.2095 | 0.2217 |
| daily 14-63 + 364 (51 lags) | 0.2101 | 0.2201 |
| top-8 by ACF + 364 | 0.2117 | 0.2211 |

Decision: weekly 14-56 + 364 (8 lags) - best or tied on both folds with the fewest columns; 50 daily lags give the same
score at twice the training time. Lag 364 is the single most useful addition. Explicit lags matter less than expected
(-0.004 to -0.006) because rolling means, same-weekday mean, price-based estimate and weekday encoding already carry them.

**Final feature set:** F1-F4 (lags 14, 21, 28, 35, 42, 49, 56, 364) + W2 price-based estimate + W3b past-only target
encoding + W4 competing availability. Validation WAPE 0.2100 seasonal / 0.2200 recent (baselines 0.302 / 0.314).

## Training-data ablation (`sim_train_ablation.py`, final feature set)

| Training data | Seasonal | Recent |
|---|---|---|
| **730 days before the fold (current)** | 0.2090 | **0.2197** |
| 365 days | 0.2149 | 0.2266 |
| all history from 2020-08 (incl. COVID era) | 0.2095 | 0.2207 |
| 730 days, outlier rows removed (> product's 99.9th pct and > 10x its 28-day level) | **0.2080** | 0.2202 |
| 730 days, first 90 days of each warehouse removed | 0.2099 | 0.2209 |
| from 2022-01-01 only | 0.2103 | 0.2223 |

Decision: keep 730 days, no outlier removal. Outlier removal helps one fold and hurts the other (noise level);
1 year of data is clearly too little (yearly lag 364 and seasonality need 2 years); older / COVID-era data adds nothing.
Agrees with the 1st-place note that removing outliers or early periods did not help.
