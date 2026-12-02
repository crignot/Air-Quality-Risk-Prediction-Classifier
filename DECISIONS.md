# Project Decisions

Design decisions and their rationale for the "Cross-Regional Air Quality
Forecasting" project. Each phase appends its own section.

---

## Phase 2 — Features, targets, splits, and baselines

### Forecasting framing
The task is **next-day (t+1)** air-quality risk. For every row dated `t`, the
label is the realized AQI/PM2.5 of day `t+1`, and features may use only
information available by the end of day `t` (plus explicitly-labelled forecast
weather). This is a genuine forecasting setup, unlike the original same-day KNN
whose features deterministically fixed the same-day label.

### Time-split boundaries (and why)
All splits are strictly time-ordered — **never random** — because shuffling days
would leak near-duplicate adjacent days across train/test and destroy the
forecasting premise.

| Region | Train | Validation (end-of-train) | Test (held out) |
|---|---|---|---|
| Beijing | 2013-03-01 .. 2016-02-29 | 2015-09-01 .. 2016-02-29 | 2016-03-01 .. 2017-02-28 |
| San Francisco | 2018-01-01 .. 2022-12-31 | 2022-07-01 .. 2022-12-31 | **2023-01-01 .. 2024-12-31** |

* **Beijing** has 4 full years; we train on the first 3 and test on the final
  12 months. A full year of test keeps all seasons represented.
* **San Francisco**: the **2023-01-01 .. 2024-12-31** window is the single fixed
  forward-in-time held-out test reused by every later cross-regional-transfer
  phase, so all comparisons are apples-to-apples. Train is the first 5 years.
* The **validation slice is carved from the END of train** (last ~6 months),
  never from the test period, so later calibration/threshold tuning never sees
  the future test window.
* Hyper-parameter tuning uses `TimeSeriesSplit` **within the training portion
  only** (`splits.timeseries_cv`). Rolling-origin folds
  (`splits.rolling_origin_folds`) are available for out-of-sample backtesting.

> **Honest caveat on the SF test window.** SF "unhealthy" days are extremely
> rare and concentrated in the 2018 Camp Fire and the 2020–2021 wildfire
> seasons, all of which fall in the SF *training* span. The chosen 2023–2024
> held-out test therefore contains almost **no** high-risk days
> (1 USG+ day in the whole 2-year test target, 0 Unhealthy+). This is reported
> plainly rather than hidden: in-region SF alert metrics on this window are
> near-degenerate, which is exactly why later phases lean on **cross-regional
> transfer (train Beijing → test SF)** and on event-level analysis rather than
> on this sparse in-region alert signal.

### Feature engineering (leakage-safe)
* **Lags** 1, 2, 3, 7 of PM2.5, PM10, NO2, O3, CO, SO2 (all-NaN columns skipped),
  plus `aqi` and `aqi_ord`. A lag-`L` feature at day `t` is the raw value at
  `t-L`.
* **Rolling** mean & max over 3 and 7 days, computed on `.shift(1)` **before**
  rolling, so a rolling feature at `t` summarises days `t-1 .. t-w` and never
  includes day `t`. (Stricter than strictly necessary; makes leakage trivially
  testable.)
* **Calendar**: integer `dayofweek` and `month`, plus cyclical
  `month_sin/cos` and `dayofyear_sin/cos`.
* **Current-day weather** (`t`): TEMP, PRES, DEWP, RAIN, WSPM, RH; wind
  direction as `wdir_sin/wdir_cos` (never raw degrees).
* **Mean-vs-max aggregation** of the sub-daily inputs was already fixed upstream
  (Phase 1): daily **means** are the primary pollutant/weather fields. We build
  rolling **max** on top of the daily means here to capacitate spike detection;
  we do not re-aggregate from sub-daily data in Phase 2.

### Forecast-weather decision (and its inference-time caveat)
We include **next-day weather** features (`fc_<var>`, via `.shift(-1)`), gated
behind `include_forecast_weather=True`. These use day `t+1` weather, which is
**legitimate only because a weather forecast is available at inference time**
(Open-Meteo publishes next-day forecasts). They are clearly prefixed `fc_` and
can be toggled off for a strict no-future ablation. At deployment these columns
must be filled from a *forecast*, not from realized weather.

### Missing co-pollutants / PM10 / SO2
* No imputation/scaling happens in feature engineering; NaNs are preserved for
  the modeling pipeline to impute on the **training split only**.
* All-NaN columns are **skipped** entirely (no lag/rolling columns generated).
  Consequently **SO2 is dropped for San Francisco** (never measured there), and
  the feature count differs by region: Beijing = 78 columns, SF = 70 (the
  8-column gap is exactly SO2's 4 lags + 4 rolling stats).
* **PM10** is very sparse for SF (~177 days) and **NO2/O3/CO** end ~2024-02;
  their lag/rolling columns exist but carry many NaNs, left for pipeline
  imputation. Rows are **not** dropped for NaN features; a row is dropped only
  when its **target** (next-day category/PM2.5) or base-day PM2.5 is missing.

### Fire features
Fire columns (`fire_count_*`, `frp_sum_*`, `nearest_fire_km`,
`upwind_fire_250km`) are San-Francisco-only and are added as current-day + lag1,
**but only if present and not all-NaN**. At Phase-2 build time the FIRMS fetch
had not populated them (`sf_meta.json: fire_available=false`), so **fire columns
were all-NaN and therefore skipped**. As a result the `"all"` and `"no_fire"`
feature sets are **identical** right now; once FIRMS data lands, `"all"` will
gain the fire columns with no code change.

### Baselines
* **persistence** — tomorrow = today (category and PM2.5).
* **naive_breakpoint** — map today's PM2.5 through the AQI breakpoints. Because
  `aqi_ord` is itself a deterministic breakpoint map of PM2.5, this produces the
  **same category prediction as persistence** (confirmed in the metrics table);
  it is kept as a named baseline for clarity and PM2.5 reporting.
* **seasonal_climatology** — training-period day-of-year average PM2.5 (±15-day
  circular smoothing), fit on **train only**, mapped through breakpoints.

### Parquet / CSV fallback
Neither `pyarrow` nor `fastparquet` is installed in the project venv, so
`to_parquet` fails. The build runner tests parquet and **falls back to CSV**,
writing `data/processed/{beijing,sf}_features.csv`. Swap to `.parquet`
automatically once a parquet engine is installed (no code change needed).

---

## Phase 3 — Modeling & evaluation

### Metrics & honesty
* The primary alert metric is **USG+ alert F1** with **recall** and **precision**,
  always with **percentile bootstrap CIs** (`evaluate.bootstrap_ci`, resampling
  days) because the positive class is rare. **PR-AUC** is reported as a
  threshold-free summary. Plain accuracy is deliberately not headlined (a
  "never-alert" model scores ~99.8% on SF).
* Imputation / scaling / SMOTE live **inside** the sklearn `Pipeline`, so they
  are fit on the training fold only — never on validation/test.
* Gradient boosting (XGBoost) is the headline model; it is the best-balanced
  Beijing alerter (holdout alert F1 **0.900 [0.874, 0.927]**, PR-AUC 0.969) and
  beats persistence (0.793) and climatology (0.818). These Beijing numbers are
  the stable reference point and are unchanged by the Phase-5b fixes below.

## Phase 4 — Cross-regional transfer

* Transfer arms (zero-shot Beijing-only; few-shot Beijing + up-weighted SF;
  local-only; full-local) are all scored on the **same fixed SF 2023-24
  holdout** using the `no_fire` columns common to both regions, so arms are
  comparable.
* **Honest negative:** because the 2023-24 holdout has 1 USG+ day, the transfer
  table is **degenerate** (alert F1 ≈ 0 for every arm; the only non-zero recall
  is zero-shot trivially over-alerting at precision 0.003). We keep and report it
  as-is, and point to the SF OOF event analysis for genuine SF skill. The
  distribution-shift diagnostics (`figures/dist_shift.png`) document the
  covariate gap that makes naive zero-shot transfer over-alert.

## Phase 5 — Events, cost-sensitive alerting, calibration

### OOF backtest is the PRIMARY San-Francisco evaluation (key decision)
The SF 2023-24 holdout is too sparse to measure rare-event skill (1 USG+ day).
We therefore make the **rolling-origin out-of-sample (OOF) backtest over the
whole SF timeline** the primary SF evaluation: starting 2018-09-01, each fold
trains a GB next-day model on all prior days and predicts the next 60-day block
(`run_events._oof_backtest`, min-train 180 d). This produces **2,217 OOF days
with 21 USG+ positives** — genuinely out-of-sample and non-degenerate. The
single shared `_oof_backtest(rd, cols)` is reused by `run_events`,
`run_fire_impact`, and the SF ablation so **feature logic is never duplicated**.

### Events & cost
* Smoke episodes are **auto-detected from realized data** (contiguous runs ≥
  Unhealthy), not hard-coded: 2018-11-09→20 and 2020-09-10→14.
* Decision threshold minimises expected cost `c·FN + FP`; per-stakeholder ratios
  individual 10 : school 5 : public-health 3. Isotonic calibration is fit on the
  validation period only (Brier ≈ 0.002 on the sparse test slice).
* `run_events` now reports event hit rates for **both** the `no_fire` and the
  `+fire` (`all`) feature sets, writing `event_scores.csv` and
  `event_scores_fire.csv`, so the wildfire effect is visible side-by-side.

## Phase 5b — Fire-feature impact & the corrected ablation ladder

### The bug that was fixed
The old `run_modeling.run_ablation` (a) checked `rd.groups.get("fire")` on the
**meta dict** (always `None`), so the fire rung was never added, and (b) used
feature-set names `lags` and `copollutants` that both resolve to the same base
columns, so two rungs were identical. Net effect: **FIRMS features were never
tested** and the SF ablation ran on the degenerate holdout (all F1 = 0).

### The fix (`src/run_fire_impact.py` + rewritten `run_ablation`)
* A strictly **nested ladder** built from `meta["groups"]`, separating PM2.5
  autoregressive columns from co-pollutant ones by the `PM2.5*` name prefix:
  `pm25_only` → `+copollutants` → `+weather` → `+fire` (SF only).
* Each rung is evaluated on the **shared OOF backtest** with bootstrap CIs on
  F1/recall and threshold-free PR-AUC, plus 2018 & 2020 event hit rates.
  F1/recall/precision are read at each rung's **F1-optimal OOF operating point**,
  applied identically to every rung so the marginal comparison is fair.
* The SF `run_ablation` now **delegates to `fire_impact_table`** (no duplicated
  feature code) and documents that the 2023-24 holdout is degenerate, pointing to
  `fire_impact.csv`. Beijing (non-degenerate holdout) keeps a proper nested
  holdout ladder (`pollutants_only` → `pollutants_weather` → `no_fire`).

### What the fire features actually do (honest, two-sided)
* **Clear win on the Sept-2020 event:** OOF hit rate **0.60 → 1.00** when fire is
  added — a true score-level effect (mean alert score on 2020 positives
  0.065 → 0.092; max 0.461 → 0.608), not a threshold artifact.
* **No aggregate gain:** aggregate OOF alert F1/PR-AUC do **not** improve with
  fire (F1 0.37 → 0.28, PR-AUC 0.179 → 0.159); with only 21 positives the 16
  extra fire columns add variance faster than signal. Best aggregate rung is
  `+copollutants` (F1 0.426, PR-AUC 0.196).
* **2018 Camp Fire is nearly undetectable OOF** (≈2 months of SF history precede
  it); fire features do not rescue it. Reported, not hidden.

## Phase 6 — Interpretability & live pipeline

* SHAP top drivers: Beijing = ventilation/wind (`wdir_cos`, `WSPM`, `fc_RH`);
  SF = seasonality + recent PM2.5 (`dayofyear_sin`, `PM2.5_rollmean3`,
  `PM2.5_lag1`). Regimes (k-means, k=4 by silhouette) isolate a *Stagnant/high-PM*
  regime holding most positives (recall 0.71, precision 0.83).
* **Live pipeline (`pipeline/live_inference.py`)** rebuilds features via
  `src.features` (shared with training). Two prior references to an **older
  features API** (`feat["PM2.5_t"]` and a `date` column) were fixed to use the
  current DatetimeIndex-based `X`, anchoring the feature day on the most recent
  day with a finalized PM2.5 reading. Added `tests/fixtures_live.py` so the
  offline `--selftest` runs with no network/key.
* **Security:** the OpenAQ key hard-coded in the old `Risk.ipynb` is exposed and
  must be **rotated**, then supplied only via `OPENAQ_API_KEY` in `.env` (never
  committed; `.env.example` is the template).
