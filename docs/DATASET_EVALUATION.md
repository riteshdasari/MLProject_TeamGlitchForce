# Dataset Evaluation — "How Many Should We Stock?"

Source: `autogluon/fev_datasets`, `1D` configs, downloaded 2026-11-28.
All numbers below were computed from the actual files (`scripts/design/profile_datasets.py`, `summarize*.py`, `checks.py`).
**Target statistics use development data only.** For the test window we counted valid rows and checked
known-in-advance covariates, but never looked at test sales — so this evaluation does not break protocol rule 5.

---

## 1. Hold-out protocol numbers (spec Section 4)

D = days from earliest to latest timestamp in the whole dataset; n_test = round(0.10 × D).

| Dataset | Timeline | D | n_test | **Test start** | Test end | Dev rows (valid) | Evaluated series | Excluded series | Evaluated test rows |
|---|---|---|---|---|---|---|---|---|---|
| m5 | 2011-01-29 → 2016-06-19 | 1,969 | **197** | **2015-12-06** | 2016-06-19 | 41.6 M | 30,463 | **27** (start inside test) | 6,001,211 |
| favorita_stores | 2013-01-01 → 2017-08-15 | 1,688 | **169** | **2017-02-28** | 2017-08-15 | 2.40 M | 1,579 | 0 | 266,851 |
| rohlik_sales | 2020-08-01 → 2024-06-02 | 1,402 | **140** | **2024-01-15** | 2024-06-02 | 3.53 M | 4,096 | **106** (no dev history) + 1,188 with no test rows | 475,931 |
| rossmann | 2013-01-01 → 2015-07-31 | 942 | **94** | **2015-04-29** | 2015-07-31 | 0.91 M | 1,115 | 0 | 104,810 |

Notes
- The earlier "≈ n_test" guesses (181/169/105/94) were based on median length. Correct values are above (M5 = 197, Rohlik = 140).
- Rohlik: 1,188 series were discontinued before the test window → they have no evaluated rows (report them, they're not "excluded" by the rule, they're just absent).
- Rohlik test window contains 64,525 NaN-target rows (product not listed that day) → not valid, not evaluated.

---

## 2. Dataset overview

| | m5 | favorita_stores | rohlik_sales | rossmann |
|---|---|---|---|---|
| Series | 30,490 | 1,579 | 5,390 | 1,115 |
| Series unit | item × store | product **family** × store | product × warehouse | **store** (total) |
| Hierarchy | 3,049 items, 7 depts, 3 cats, 10 stores, 3 states | 32 families, 51 stores, 21 cities, 17 clusters | 2,653 products, 3 L1 cats (Fruit&Veg, Bakery, Meat&Fish), 7 warehouses | 4 store types, 3 assortments |
| Series length (min / median / max) | 124 / 1,810 / 1,969 | 1,688 all | 7 / 1,046 / 1,402 | 942 all |
| Target type | integer units | units, **fractional** in 9 fresh families (kg) | **fractional** (kg/units) | integer revenue (€), not units |
| Zero share (dev rows) | **59.7 %** | 26.2 % | 1.3 % | 17.0 % (closed days) |
| Mean daily sales per series (median) | 0.60 | 31 | 46 | 5,440 |
| Scale range of series means | 0.001 → 135 | 0.01 → 9,592 | 0 → 11,888 | 2,241 → 20,608 |
| Missing (NaN) target | none | none | **953,562 rows** (internal gaps) | **33,121 rows** (180 stores × Jul–Dec 2014 + 1 store-day) |
| Calendar gaps / duplicate dates | none | none (Dec 25 filled with 0) | none | none |
| Negative sales | none | none | none | none |
| Known-in-advance features | price, SNAP ×3, 4 event types | promo count, holiday name | price, 7 discount types, 4 calendar flags | Open, Promo, State/School holiday, DoW |
| Leakage-trap columns | — | `oil_price` | `total_orders`, `availability` | `Customers` |

### Demand pattern (Syntetos–Boylan classes, dev data)

| Class | m5 | favorita | rohlik | rossmann |
|---|---|---|---|---|
| smooth | 1,912 (6 %) | 631 (40 %) | 3,641 (68 %) | 1,111 |
| erratic | 870 | 231 | 1,601 | 0 |
| intermittent | **22,154 (73 %)** | 428 | 27 | 4 |
| lumpy | 5,527 | 289 | 14 | 0 |
| all-zero in dev | 27 | 0 | 107 | 0 |

M5 is mostly intermittent; this changes the model choice (Tweedie/Poisson loss, not MSE) and makes WAPE much harder.

---

## 3. Every "case" the model will meet — per dataset

This is the checklist. If each case has an explicit handling rule, the model will never meet a situation it
was not designed for. (It will still make forecast *errors* — demand is random — but no *systematic* failures.)

| # | Case | m5 | favorita | rohlik | rossmann | How to handle |
|---|---|---|---|---|---|---|
| 1 | **Whole-chain closure day** | Dec 25 every year → 0 sales; **2015-12-25 is in the test window** | Dec 25 = 0, Jan 1 ≈ 1–2 % of normal (test has neither) | `shops_closed` flag (2.4 % of valid test rows; 10 dates) — online shop still sells | `Open = 0`: 17 % of rows (Sundays, holidays) | Calendar feature + hard rule: predict 0 / stock 0 when closed. Exclude closed days from rolling stats so lags aren't dragged down. |
| 2 | **Long store closure (refurbishment)** | — | store openings only | — | 85 real closures ≥ 7 days in 82 stores, up to 185 days (excluding the missing block, see #9) | Use `Open`; after reopening, lags of 14–28 days are zeros → add "days since reopen" and lags that skip closed days. |
| 3 | **Brand-new series, no history** | 27 start inside test (excluded from eval) | none | 106 (excluded) | none | Not evaluated, but pipeline must not crash: cold-start fallback = dept/category × store mean. |
| 4 | **Very short history** (< 56 dev days) | 34 evaluated series | 0 | 122 evaluated series | 0 | Lags/rolling windows will be NaN → LightGBM handles NaN natively; also add hierarchy-level lags (dept×store mean) so the model has something. |
| 5 | **Late launch** (series starts after dataset start) | 23,511 series (fev trimmed leading zeros) | — | 3,479 | — | Feature "days since first sale"; never pad before launch with zeros. |
| 6 | **Data-recording leading zeros** (not real zero demand) | — | **656 series**: whole families (PRODUCE, CELEBRATION, PET SUPPLIES, MAGAZINES, HOME & KITCHEN …) recorded 0 until 2014–15; 5 stores opened late (20, 21, 29, 36, 53) | 28 | 3 | Treat leading zero blocks as missing, drop from training. Otherwise the model learns "produce sells 0". |
| 7 | **Dead / discontinued at end of dev** | 3,426 series with ≥ 28 zero days before test, 1,164 with ≥ 90 (all evaluated) | 32 (e.g. store 12 LADIESWEAR: 789 days of zeros) | 2,064 end before data end; 285 evaluated with ≥ 90 zero days | 0 | Feature "days since last sale"; the model will learn ~0. Don't drop them — they are in the evaluated rows. |
| 8 | **Stock-outs / censored demand** (zero because shelf empty, not because no demand) | Very common: 23,847 series have a zero run ≥ 28 days, median longest run 85 days | some | **`availability` < 1 on 24 % of rows** (explicit signal!) | n/a | Can't see stock in M5 → zero runs are ambiguous. In Rohlik, use lagged availability as a feature. Mention as a limitation: sales ≠ demand. |
| 9 | **Internal missing blocks** | none | none | 953 k NaN rows inside 5,238 series (median run 1 day, p99 290 days) | 180 stores missing 2014-07-01 → 2014-12-31 — ⚠ these rows have `Open = 0` filled in, so they look like closures but are missing data | Keep NaN (don't fill with 0); lags computed on NaN stay NaN. Don't count as valid rows. |
| 10 | **Fractional targets** | — | 9 fresh families | 98 % of series | — | Fine for LightGBM; just don't round predictions for these. |
| 11 | **Huge scale differences** | 0.001 → 135 | 0.01 → 9,592 (one series peak 124,717) | 0 → 11,888 | narrow | WAPE is scale-weighted → big series dominate. Use Tweedie loss on raw target or scale features by series level (computed from data ≤ t−14 only). |
| 12 | **Regime shift in a known-in-advance feature** | — | `onpromotion` = 0 everywhere before **2014-04-01**; non-zero on 19 % of dev rows vs 48 % of test rows | `type_3_discount` never used in test | — | Train from 2014-04 onward for Favorita, or add "promo data available" flag. |
| 13 | **Holidays / events in test** | 21 event days in test (Christmas, New Year, Super Bowl, Valentine's, Easter, Mother's Day, NBA finals …) — all also occur in dev | 7 holidays in test (Carnaval, Viernes Santo, Día del Trabajo, Día de la Madre …) — **all seen in dev** | holiday / school flags, all seen | only StateHoliday `a` in test (`b` Easter, `c` Christmas not in test) | Good: no unseen event in any test window. |
| 14 | **Data errors** | none found | — | 32 rows with negative discounts (min −20.9) | 54 rows Open=1 & Sales=0 | Clip discounts to [0, 1]; treat Open=1 & Sales=0 as invalid/outlier. |
| 15 | **Static nulls** | none | none | none | CompetitionDistance 3, CompetitionOpenSince* 354, Promo2Since*/Interval 544 (= Promo2 = 0) | Fill with "none" category / large distance; Promo2 nulls are structural. |
| 16 | **Validation window misses test events** | default val (last 197 dev days = 2015-05-23 → 12-05) **has no Christmas** | default val has no Carnaval/Easter | — | default val overlaps the 180-store gap | Use a **season-aligned backtest**: validate on the same calendar span one year before test (see §5). |

---

## 4. Column audit tables (spec Section 5)

Rule: outcome-like → only allowed as lags ≥ 14 days. Ambiguous → treated as outcome-like.

### m5
| Column | Type | Justification |
|---|---|---|
| target | outcome | Units sold — the thing we forecast; lag ≥ 14 only. |
| sell_price | known-in-advance | Weekly shelf price set by the retailer in advance (was provided for the Kaggle test period). |
| snap_CA / snap_TX / snap_WI | known-in-advance | SNAP benefit days are published calendar dates. |
| event_Cultural / National / Religious / Sporting | known-in-advance | Calendar events known years ahead. |
| item_id, dept_id, cat_id, store_id, state_id | static | Product / location identity. |

### favorita_stores
| Column | Type | Justification |
|---|---|---|
| sales | outcome | Target. Per Kaggle docs: already adjusted by Rohlik to full potential sales when availability < 1 (i.e. approx. unconstrained demand). |
| onpromotion | known-in-advance | Number of items in the family that are on **planned** promotion (given for Kaggle test). |
| oil_price | **outcome-like** | Daily market price on day t is not known 14 days earlier → lag ≥ 14 only. |
| holiday | known-in-advance | Public holiday calendar. |
| store_nbr, family, city, state, type, cluster | static | Location / product-family identity. |

### rohlik_sales
| Column | Type | Justification |
|---|---|---|
| sales | outcome | Target. Per Kaggle docs: already adjusted by Rohlik to full potential sales when availability < 1 (i.e. approx. unconstrained demand). |
| total_orders | **outcome-like** | Warehouse orders that day — realised, only known after the day (Kaggle supplied it for its test set, but a real 14-day-ahead plan would not have it) → lag ≥ 14. |
| availability | **outcome-like** (ambiguous) | Share of the day the product was in stock; measured during day t, depends on demand → lag ≥ 14. |
| sell_price_main | known-in-advance | Planned list price. |
| type_0 … type_6_discount | known-in-advance | Planned promotional discounts (negative value = no discount, per Kaggle docs → clipped to 0). |
| holiday, shops_closed, school_holidays, winter_school_holidays | known-in-advance | Calendar flags. |
| product_unique_id, name, L1–L4 category, warehouse | static | Product / location identity. |

### rossmann
| Column | Type | Justification |
|---|---|---|
| Sales | outcome | Target (revenue, not units). |
| Customers | **outcome-like** | Footfall on day t, only known after the day. |
| Open | known-in-advance | Opening schedule is planned (given for Kaggle test). Long refurbishment closures are also planned. ⚠ `Open = 0` is fake on the 33,121 missing-sales rows — mask them first. |
| Promo | known-in-advance | Planned promotion calendar. |
| StateHoliday, SchoolHoliday, DayOfWeek | known-in-advance | Calendar. |
| Store, StoreType, Assortment, CompetitionDistance, CompetitionOpenSince*, Promo2, Promo2Since*, PromoInterval | static | Store attributes; "competition open as of t" can be derived from the dates. |

---

## 5. Validation design that covers the test cases

Validation must look like the test window, otherwise tuning ignores the hardest days.

| Dataset | Test window | Recommended season-aligned validation (train only on data before it) | Why |
|---|---|---|---|
| m5 | 2015-12-06 → 2016-06-19 | 2014-12-06 → 2015-06-19 | contains Christmas, New Year, Super Bowl, Easter like the test |
| favorita | 2017-02-28 → 2017-08-15 | 2016-02-28 → 2016-08-15 | same holidays; ⚠ contains the 2016-04-16 earthquake — flag or down-weight those weeks |
| rohlik | 2024-01-15 → 2024-06-02 | 2023-01-15 → 2023-06-02 | same season (Easter, spring) |
| rossmann | 2015-04-29 → 2015-07-31 | 2014-04-29 → 2014-06-30 (stop before the 180-store gap) | same May holidays; avoids missing block |

Plus a second fold = the last n_test days of dev (most recent behaviour). Choose hyper-parameters on the average of both folds, then refit on all dev data for the single final test run.

---

## 6. Verdict — which datasets to use

| | m5 | favorita | rohlik | rossmann |
|---|---|---|---|---|
| Matches "product at location" | ✅ exact | ⚠ family, not SKU | ✅ exact | ❌ store total |
| Target = units | ✅ | ✅ (some kg) | ✅ (some kg) | ❌ revenue |
| Size / "sufficiently large" | ✅✅ 30 k series | ✅ | ✅ | ⚠ small |
| Known-in-advance features | ✅ price, SNAP, events | ⚠ promo only (+ holidays) | ✅✅ price, 7 discounts, calendar | ✅ open, promo |
| Edge-case coverage | ✅✅ closures, new/dead items, intermittency, stock-outs | ✅ recording zeros, closures | ✅✅ gaps, discontinuation, explicit availability | ✅ closures, missing block |
| Data quality issues | low | medium (leading zeros, promo regime) | medium (NaN gaps, negative discounts) | medium (missing block) |
| Compute on your laptop | heavy (needs recent-window training) | light | light | trivial |

**Recommendation: M5 + Rohlik** (optionally + Favorita for fast iteration).
- **M5** — largest, exactly the task, every edge case except explicit availability.
- **Rohlik** — the only one with stock **availability** and rich discounts, product × warehouse, different domain (fresh food, fractional units) → shows the pipeline generalises.
- **Favorita** — good for building/debugging the pipeline fast, but family-level and has the recording-zero artefact.
- **Rossmann** — weakest fit (store revenue, not product units). Skip.

Together M5 + Rohlik cover all 16 cases in §3.

---

## 7. Open questions for the instructor
1. **NSC formula** — the spec names "Normalised Stocking Cost" but gives no under-/over-stock costs. We need the cost ratio (or the formula) before building the `q` policy.
2. Rossmann target is revenue, not units — is it acceptable at all?
3. Should Rossmann `Open = 0` rows and Rohlik NaN rows count as "valid"? (We assumed: closed-day zeros are valid; NaN is not.)

---

## 8. Rohlik: switch to the original Kaggle files (data/kaggle/)
Files: `sales_train.csv` (4,007,419 rows), `inventory.csv` (5,432 ids, 42 never appear in sales), `calendar.csv` (7 warehouses, 2016-01-01 → 2024-12-31). Kaggle's `sales_test.csv` has no sales and is not used for evaluation.

**Check against the Hugging Face copy:** identical. Every Kaggle row is in the HF file; sales / price / availability / total_orders agree to float32 rounding (max diff 0.001); calendar flags agree on every warehouse-date. The HF file's extra 953,510 rows are empty gap-filler (NaN sales). 52 Kaggle rows have missing sales and total_orders → dropped. So D = 1402, n_test = 140, test start 2024-01-15 are unchanged, and earlier results stay valid.

**What the original adds:**
- `holiday_name`: 37 names (e.g. Good Friday, Easter Monday, Whit monday, Corpus Christi, Peace Festival in Augsburg, Hungarian bridge days such as "All Saints' Day Holiday" 2022-10-31).
- Calendar covers the future (to 2024-12-31), so holiday features are known for the test window and beyond.

**Calendar quirks:**
- Easter Saturday/Sunday have holiday = 1 but no name (166 rows).
- 8 names have holiday = 0 (International women's day, Hungarian memorial days): named but not days off → treat as "event", not holiday.
- One overlap: Budapest 2022-04-16 (Easter Saturday) carries a Holocaust memorial name.
- Days with no sales rows at all inside a warehouse's active period: Frankfurt 53, Munich 8 (spread over all weekdays, not just Sundays/holidays) → treat as missing, not zero.
- Warehouse start dates: Munich 2021-05-20, Frankfurt 2021-12-08; the other five 2020-08-01.

## 9. Rohlik ambiguous columns: evidence from the data (Kaggle files, valid rows)
| Column | What the data shows | Decision |
|---|---|---|
| sell_price_main | Price changes on 7.6 % of consecutive days; 61 % of changes are < 1 % (the price column is deliberately altered for confidentiality → noise). No reaction to demand: a > 3 % price drop follows a weak day (sales < 70 % of recent average) 1.2 % of the time vs 1.0 % after a normal day. | Known in advance (planned, not reactive). Also supplied in Kaggle's 14-day test file. |
| type_0…6_discount | 14.6 % of rows on promotion; promo runs start most often on **Monday** (26.7 k vs 12–18 k other days) → weekly campaign schedule; 17 % of runs last ≥ 7 days, but 31 % last only 1 day. | Known in advance (scheduled campaigns; supplied for the whole Kaggle test horizon). The 1-day runs are the weak point — mention as a limitation. |
| availability | Stock-outs follow strong demand: on the day before availability < 1, sales are 102 % of the recent average vs 94 % before normal days. | Outcome-like (lag ≥ 14). Demand-driven; withheld from Kaggle's test file. |
| listing (product on offer) | 84.6 k gaps; 52 % last 1 day, 3 % last ≥ 90 days. On the last day before a gap of ≥ 3 days, median availability is 0.45 → products often drop off after selling out. | Outcome-like: listing-history features end at t − 14. |
| total_orders | — (host confirmed on the forum: not known at prediction time) | Outcome-like (lag ≥ 14). |

**Discount follow-up checks (are promotions planned?):**
- Same product, same start date in other warehouses (products sold in 2+ warehouses): 58 % of 1-day promos, 64 % of 2–6 day promos, 82 % of 7+ day promos → mostly centrally planned campaigns.
- Reaction to sales: a promo starts the next day 4.3 % of the time after a weak day (< 70 % of average) vs 2.9 % after a normal day and 3.1 % after a strong day → a small reactive part (likely clearance) exists.
- Decision: known in advance (justified: coordinated across warehouses + supplied in Kaggle's 14-day test), with the reactive part stated as a limitation. Optional check: ablation with discounts replaced by their 14-day lag, to measure how much the model relies on same-day discounts.
- Price (sell_price_main) shows no such reaction: > 3 % change the next day ≈ 1.1–1.3 % after weak, normal and strong days alike.

**Discounts by type (valid rows; "coordinated" = same product starts the same day in another warehouse):**
| Type | Rows on promo | Typical length | 1-day runs | Monday starts | Coordinated | Typical depth | Start after weak / normal day |
|---|---|---|---|---|---|---|---|
| 0 | 3.6 % | 6 days | 8 % | 47 % | 84 % | 20 % | 0.86 % / 0.52 % |
| 1 | 0.06 % | 12 days | 3 % | 39 % | 69 % | 20 % | ≈ 0 |
| 2 | 0.5 % | 6 days | 5 % | 46 % | 85 % | 24 % | 0.09 % / 0.05 % |
| 3 | 8 runs only | — | — | — | — | 13 % | — |
| 4 | 3.8 % | 51 days | 1 % | 30 % | 91 % | 15 % | ≈ 0 |
| 5 | 0.2 % | 15 days | 3 % | 38 % | 83 % | 17 % | ≈ 0 |
| **6** | **7.0 %** | **2 days** | **38 %** | **16 %** | **61 %** | **8 %** | **3.3 % / 2.3 %** |

Types 0–5 behave like scheduled campaigns (multi-day, Monday-heavy, coordinated across warehouses) → known in advance. **Type 6 is different**: short, shallow, often 1 day, less coordinated, and more likely after weak sales → likely short-notice / clearance discounts → genuinely ambiguous. Forum: the 3rd-place solution's `max_discount` uses types 0–5 only (type 6 kept as its own column). Plan: types 0–5 as known in advance; type 6 tested both ways (same-day vs lagged 14) in the ablation, and treated as outcome-like if same-day use matters.

Forum on price/discount (thread "Why the feature like 'price', 'discount' exists in test data?", no host answer): one participant argues both are retailer decisions (so plannable); another notes sudden sell_price_main drops of ~50 %. Data: 3,806 day-to-day drops > 30 % (≈ 0.1 % of rows), 22 % revert next day, only 15 % coordinated across warehouses, slightly more frequent after weak days (0.13 % vs 0.07 %) → rare flash-price events; price stays known in advance, with this as a stated limitation.
