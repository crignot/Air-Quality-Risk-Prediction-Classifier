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
  the future test window. *(Superseded — see Review fixes, fix 7: the SF
  validation slice has 0 USG+ days, so SF calibration/thresholds now use the
  pre-2023 OOF backtest instead.)*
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
*(Superseded — see Review fixes, fix 2: in training and every backtest the
`fc_*` columns are the realized next-day weather, not an archived forecast, so
backtest scores that use them are optimistic.)*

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
  "never-alert" model scores ~99.8% on SF). *(Superseded for Beijing — see
  Review fixes, fix 6: ~68% of Beijing test days are USG+, so the positive
  class is only rare in SF.)*
* Imputation / scaling / SMOTE live **inside** the sklearn `Pipeline`, so they
  are fit on the training fold only — never on validation/test.
* Gradient boosting (XGBoost) is the headline model; it is the best-balanced
  Beijing alerter (holdout alert F1 **0.900 [0.874, 0.927]**, PR-AUC 0.969) and
  beats persistence (0.793) and climatology (0.818). These Beijing numbers are
  the stable reference point and are unchanged by the Phase-5b fixes below.
  *(Superseded — see Review fixes, fix 2: these numbers use realized next-day
  weather; without the `fc_*` columns GB drops to F1 0.866 [0.832, 0.898],
  PR-AUC 0.919.)*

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
  *(Superseded — see Review fixes, fix 5: part of that gap was a wind-speed
  unit bug, SF km/h vs Beijing m/s; the transfer table was rerun in m/s and is
  still degenerate.)*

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
  *(Superseded — see Review fixes, fixes 4 and 7: the coarse threshold grid
  gave every stakeholder the same threshold, the validation period has 0 USG+
  days so the calibrator output 0 everywhere, and the 0.002 Brier came from a
  slice with 1 positive day.)*
* `run_events` now reports event hit rates for **both** the `no_fire` and the
  `+fire` (`all`) feature sets, writing `event_scores.csv` and
  `event_scores_fire.csv`, so the wildfire effect is visible side-by-side.
  *(Superseded — see Review fixes, fix 3: the event threshold was tuned on
  pre-2023 OOF days that include the events themselves; it is now picked only
  from OOF days known before each event.)*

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
  *(Superseded — see Review fixes, fix 3: that threshold is tuned on the same
  OOF data it is scored on, so F1/recall/precision are now labelled best-case
  and PR-AUC is the headline; event hit rates use a forward threshold.)*
* The SF `run_ablation` now **delegates to `fire_impact_table`** (no duplicated
  feature code) and documents that the 2023-24 holdout is degenerate, pointing to
  `fire_impact.csv`. Beijing (non-degenerate holdout) keeps a proper nested
  holdout ladder (`pollutants_only` → `pollutants_weather` → `no_fire`).

### What the fire features actually do (honest, two-sided)
* **Clear win on the Sept-2020 event:** OOF hit rate **0.60 → 1.00** when fire is
  added — a true score-level effect (mean alert score on 2020 positives
  0.065 → 0.092; max 0.461 → 0.608), not a threshold artifact.
  *(Superseded in part — see Review fixes, fix 3: with the forward threshold
  the hit rate is still 0.60 → 1.00 (3/5 → 5/5), but the max figures do not
  match the OOF tables; `event_scores*.csv` give max 0.194 → 0.213 on the 5
  event days.)*
* **No aggregate gain:** aggregate OOF alert F1/PR-AUC do **not** improve with
  fire (F1 0.37 → 0.28, PR-AUC 0.179 → 0.159); with only 21 positives the 16
  extra fire columns add variance faster than signal. Best aggregate rung is
  `+copollutants` (F1 0.426, PR-AUC 0.196). *(Superseded — see Review fixes,
  fixes 3 and 4: on the finer threshold grid the best-case F1 is 0.41 → 0.33
  and `+copollutants` is 0.448; PR-AUC is unchanged.)*
* **2018 Camp Fire is nearly undetectable OOF** (≈2 months of SF history precede
  it); fire features do not rescue it. Reported, not hidden.
  *(See Review fixes, fix 3: there are no USG+ OOF days before it, so no
  forward threshold exists and its hit rate is now NaN.)*

## Phase 6 — Interpretability & live pipeline

* SHAP top drivers: Beijing = ventilation/wind (`wdir_cos`, `WSPM`, `fc_RH`);
  SF = seasonality + recent PM2.5 (`dayofyear_sin`, `PM2.5_rollmean3`,
  `PM2.5_lag1`) *(`fc_RH` is realized next-day weather — see Review fixes,
  fix 2)*. Regimes (k-means, k=4 by silhouette) isolate a *Stagnant/high-PM*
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

## Review fixes

A review pass over the code and result tables turned up seven problems. The
code changes are in `src/run_modeling.py`, `src/run_events.py`,
`src/run_fire_impact.py`, `src/alerting.py`, `src/weather.py` and
`pipeline/live_inference.py`, plus a new `src/run_forecast_check.py`. "Before"
numbers are from the last commit's `results/tables/`; "after" numbers are from
the rerun tables. The earlier sections above are kept as written, with short
*(Superseded — see Review fixes)* notes where a claim no longer holds, so the
full process stays visible.

| # | Problem | Where | Effect |
|---|---|---|---|
| 1 | Persistence regression misaligned by date | `run_modeling.run_regression` | persistence MAE was inflated |
| 2 | `fc_*` "forecast" weather is realized next-day weather | `features.py` | backtests optimistic (measured, not rebuilt) |
| 3 | Event / fire-impact thresholds tuned in-sample | `run_events.run`, `run_fire_impact` | 2018 hit rate was in-sample |
| 4 | Coarse threshold grid → identical stakeholder thresholds | `alerting.sweep_thresholds` | cost ratio had no effect |
| 5 | Wind speed km/h (SF) vs m/s (Beijing) | `weather.py`, `live_inference.py` | transfer inputs on different scales |
| 6 | Beijing called "rare-event" | docs | ~68% of Beijing test days are USG+ |
| 7 | Calibration measured / fit on windows with 0–1 positives | `run_events`, `run_modeling.save_best_sf` | live calibrator always output 0 |

### Fix 1 — Persistence regression was misaligned (`run_modeling.run_regression`)
* **What was wrong.** The persistence baseline ("tomorrow's PM2.5 = today's")
  took `rd.daily["PM2.5"]` (one row per calendar day) and indexed it with
  `np.where(te)[0]`, i.e. positions from the feature rows. But the feature rows
  have already dropped days with a missing target or base-day PM2.5 — 34 rows
  before 2023 — so position *i* in the feature rows is not day *i* in the daily
  table. On the first test day the "today" value came from 34 days earlier, and
  the offset kept growing inside the test window (104 days by the last test
  row). Persistence was also scored on a different set of days from GB (n = 602
  vs 660).
* **How we found it.** `regression.csv` had different `n` for the two models
  in the same table (660 vs 602), which should not happen for a
  same-window comparison; lining up the dates exposed the offset.
* **What we changed.** Today's PM2.5 is now looked up **by date** for each
  feature row (`reindex` on the feature dates), and both models are scored on
  the same days (where persistence is defined).

| SF 2023-24 | MAE before | MAE after | RMSE before | RMSE after | n before | n after |
|---|---|---|---|---|---|---|
| GB | 3.397 | 3.388 | 5.489 | 5.503 | 660 | 647 |
| persistence | 4.205 | 2.524 | 5.945 | 3.619 | 602 | 647 |

* **Persistence beats GB for SF PM2.5 levels** on the 2023-24 holdout (MAE
  2.524 vs 3.388, RMSE 3.619 vs 5.503, same 647 days). The old table had GB
  ahead only because persistence was compared against the wrong days. GB's own
  numbers barely moved (it lost 13 days to the shared mask).

### Fix 2 — `fc_*` columns are realized weather, not a forecast (`features.py`)
* **What was wrong.** `fc_<var>` is built with `.shift(-1)` on the Open-Meteo
  **archive** (observed) weather, so every backtest sees tomorrow's *actual*
  weather. A real forecast issued on day `t` would be noisier. The live
  pipeline does fill these columns from the Open-Meteo forecast endpoint, so
  the offline scores are optimistic and the live model gets noisier `fc_*`
  inputs than it was trained on.
* **How we found it.** Re-reading the forecast-weather decision above against
  the code: there is no archived-forecast source anywhere in the data build,
  only realized weather.
* **What we changed.** We did **not** rebuild the features with archived
  forecasts. Instead `src/run_forecast_check.py` reruns the main setups
  with and without the `fc_*` columns to measure how much of the score they carry
  (`results/tables/forecast_weather_check.csv`). All other tables still include
  `fc_*`, so read them as an upper bound.

| Setup | Model | with `fc_*` | without `fc_*` |
|---|---|---|---|
| Beijing holdout, alert F1 [95% CI] | GB | 0.900 [0.874, 0.927] | 0.866 [0.832, 0.898] |
| Beijing holdout, PR-AUC | GB | 0.969 | 0.919 |
| Beijing holdout, alert F1 | logreg | 0.895 | 0.847 |
| Beijing holdout, PR-AUC | logreg | 0.965 | 0.873 |
| Beijing holdout, alert F1 | persistence | 0.793 | 0.793 |
| SF rolling OOF (`+weather` rung), PR-AUC | GB | 0.179 | 0.192 |

* Beijing loses ~0.03 F1 and ~0.05 PR-AUC (GB) without tomorrow's realized
  weather but still beats persistence. For SF, dropping `fc_*` does not hurt
  (PR-AUC 0.179 → 0.192, 21 positives, so within noise).

### Fix 3 — Event and fire-impact thresholds were tuned in-sample (`run_events.run`, `run_fire_impact`)
* **What was wrong.** `run_events.run` picked the cost-ratio-5 threshold from
  **all** pre-2023 OOF days, which include the 2018 and 2020 smoke events it
  then scored. `run_fire_impact` used the F1-optimal threshold on the same OOF
  scores it reported F1 on, and used that same threshold for the event hit
  rates. Both are in-sample.
* **How we found it.** Checking which rows feed `best_threshold_for_cost` in
  `run_events.run`: the filter was `date < SF_TEST_START`, which covers both
  events.
* **What we changed.**
  * New `run_events.forward_threshold(oof, before, cost_ratio=5)`: the
    threshold for an event is chosen only from OOF rows whose label was known
    when the first forecast for that event was made (feature-day
    `< start − 1 day`). If that history has no positive days it returns
    `None` and the hit rate is NaN.
  * `score_events` takes a per-event threshold and now also writes
    `threshold`, `hits`, `mean_score` and `max_score`.
  * **2018 Camp Fire:** the OOF starts 2018-09-01 and has no USG+ days before
    the event, so there is **no forward threshold** and no hit rate.
  * `fire_impact` keeps the F1-optimal threshold but labels F1/recall/precision
    **best-case (tuned on same OOF data)**; **PR-AUC is the headline**. Event
    columns use the forward threshold.

Event hit rates (`event_scores.csv` = `no_fire`, `event_scores_fire.csv` = `+fire`):

| Event | Feature set | Hit rate before (in-sample) | Hit rate after (forward) | Threshold after | Lead days before → after |
|---|---|---|---|---|---|
| 2018-11-09 → 20 | `no_fire` | 0.75 | NaN (no threshold) | — | −2 → — |
| 2018-11-09 → 20 | `+fire` | 0.00 | NaN (no threshold) | — | — |
| 2020-09-10 → 14 | `no_fire` | 0.60 | 0.60 (3/5) | 0.018 | 0 → 0 |
| 2020-09-10 → 14 | `+fire` | 1.00 | 1.00 (5/5) | 0.0164 | 0 → 0 |

Mean / max alert score on the event days, no threshold involved: 2018 =
0.0243 / 0.038 (`no_fire`) and 0.0185 / 0.0294 (`+fire`); 2020 = 0.0646 /
0.1938 and 0.0924 / 0.213.

`fire_impact.csv` (PR-AUC unchanged; F1 also moved because of the finer grid
from fix 4):

| Rung | PR-AUC | F1 before | F1 after (best-case) | 2018 hit before → after | 2020 hit before → after |
|---|---|---|---|---|---|
| `pm25_only` | 0.193 | 0.337 | 0.354 | 0.833 → NaN | 0.80 → 0.80 (4/5) |
| `+copollutants` | 0.196 | 0.426 | 0.448 | 0.833 → NaN | 0.60 → 0.60 (3/5) |
| `+weather` | 0.179 | 0.367 | 0.413 | 0.667 → NaN | 0.60 → 0.60 (3/5) |
| `+fire` | 0.159 | 0.282 | 0.326 | 0.500 → NaN | 1.00 → 1.00 (5/5) |

* The SF `ablation.csv` delegates to `fire_impact_table`, so it shows the
  same F1 changes (e.g. `+copollutants` 0.426 → 0.448, `+fire` 0.282 → 0.326).
* The Sept-2020 fire-feature gain (0.60 → 1.00) **survives** the forward
  threshold. The old 2018 hit rates (0.50–0.83) were in-sample and are gone.

### Fix 4 — Coarse threshold grid made every stakeholder threshold the same (`alerting.sweep_thresholds`)
* **What was wrong.** The default grid was `np.linspace(0.01, 0.99, 99)`. OOF
  alert scores are tiny (pre-2023 median 0.0019; 18 of the 20 positive days
  score below 0.05), so almost all the useful operating points fall between
  two grid steps. The cost-optimal threshold snapped to the same grid point
  for every cost ratio.
* **How we found it.** `stakeholder_thresholds.csv` had 0.02 for cost ratios
  10, 5 and 3, `cost_sensitivity.csv` had 0.02 for every ratio from 3 to 20,
  and `models/feature_cols.json` had 0.01 for all three stakeholders — the cost
  ratio was having no effect.
* **What we changed.** The grid is now `linspace(0.001, 0.999, 999)` plus every
  observed score (`np.union1d`), so thresholds can sit exactly between scores.

| Stakeholder (cost ratio) | `stakeholder_thresholds.csv` before | after | design recall before → after | design precision before → after | `feature_cols.json` before | after |
|---|---|---|---|---|---|---|
| Individual (10) | 0.02 | 0.014 | 0.60 → 0.70 | 0.261 → 0.237 | 0.01 | 0.014 |
| School district (5) | 0.02 | 0.021 | 0.60 → 0.60 | 0.261 → 0.286 | 0.01 | 0.014 |
| Public health (3) | 0.02 | 0.021 | 0.60 → 0.60 | 0.261 → 0.286 | 0.01 | 0.201 |

* `cost_sensitivity.csv` now moves with the ratio: 0.021 (ratios 3–5), 0.018
  (7), 0.014 (10–20).
* Two stakeholders still share a threshold in each file: ratios 3 and 5 in
  `stakeholder_thresholds.csv` (0.021), ratios 10 and 5 in `feature_cols.json`
  (0.014). With only 20 pre-2023 positives there are few distinct operating
  points, so this is a property of the data, not the grid.
* The `feature_cols.json` thresholds are on the **calibrated** OOF scale (fix
  7), so they are not directly comparable to the raw-score thresholds in
  `stakeholder_thresholds.csv`.
* The `design_*` columns are tuned and scored on the same pre-2023 OOF
  (in-sample); the forward 2023-24 columns have 1 positive.

### Fix 5 — Wind speed units (`src/weather.py`, `pipeline/live_inference.py`)
* **What was wrong.** Open-Meteo returns wind speed in **km/h** by default; the
  Beijing UCI `WSPM` is in **m/s**. SF `WSPM` was in km/h, so transfer models
  trained on Beijing saw SF wind on a 3.6× larger scale.
* **How we found it.** The `WSPM` medians in the processed daily tables were
  15.1 (SF) vs 0.71 (Beijing), a gap too large to be just climate.
* **What we changed.**
  * `wind_speed_unit=ms` is now requested in `weather.fetch_hourly` and in the
    live pipeline's `get_weather`.
  * The existing `data/processed/sf_daily.csv` `WSPM` was divided by 3.6
    instead of re-downloading. This is exact: daily `WSPM` is the magnitude of
    the mean wind vector, which is linear in the hourly speeds. SF median
    `WSPM` 15.12 → 4.20 m/s (Beijing 0.71 m/s, so a real gap remains).
  * `best_sf.joblib` / `calibrator_sf.joblib` were refit on the m/s data, so
    the saved model and the live pipeline now agree on m/s. (Before, both
    were in km/h, so the in-region SF model was consistent; the mismatch hit
    the Beijing → SF transfer.)
  * `data/processed/sf_features.csv` is a CSV export that no code reads; it
    was not regenerated and still has km/h `WSPM`.

`transfer.csv` (SF 2023-24 holdout, 1 positive day):

| Arm | Months SF | Alert F1 | Precision | False-alarm rate | PR-AUC |
|---|---|---|---|---|---|
| zero_shot | 0 | 0.0067 → 0.0061 | 0.0034 → 0.0031 | 0.451 → 0.495 | 0.0037 → 0.0034 |
| few_shot | 6 | 0 → 0 | 0 → 0 | 0.091 → 0.205 | 0.0025 → 0.0021 |
| few_shot | 12 | 0 → 0 | 0 → 0 | 0.009 → 0.015 | 0.0021 → 0.0022 |
| few_shot | 18 | 0 → 0 | 0 → 0 | 0.012 → 0.015 | 0.0023 → 0.0024 |
| few_shot | 24 | 0 → 0 | 0 → 0 | 0.0015 → 0.0061 | 0.0019 → 0.0019 |
| few_shot | 31 | 0 → 0 | 0 → 0 | 0.0046 → 0.0091 | 0.0018 → 0.0019 |

* `local_only` and `full_local` rows are identical before and after (they are
  trained on SF only, so a constant rescale of one column does not change
  their predictions). The arms that mix in Beijing changed, but the table is still
  degenerate (1 positive day), so we don't read anything into the direction.
* SF regime centres (`regime_centers_SanFrancisco.csv`) now show `WSPM` in m/s;
  the k-means selection and per-regime recall/precision of the
  *Stagnant/high-PM* regime (0.714 / 0.833) are unchanged.

### Fix 6 — Beijing is not a rare-event problem (docs)
* **What was wrong.** The docs described the whole task as rare-event alerting.
  That is true for SF but not Beijing.
* **How we found it.** `class_counts.csv`: 248 of 363 Beijing test days
  (68%) and 787 of 1,095 train days (72%) are USG+, versus 1 of 660 SF test
  days.
* **What we changed.** Wording only (no code). Beijing F1 should be read
  against a high base rate: in `baselines.csv` the climatology rule alerts
  almost every day (false-alarm rate 0.957) and still gets alert F1 0.818;
  persistence gets 0.793.

### Fix 7 — Calibration was measured and fit on windows with almost no positives (`run_events`, `run_modeling.save_best_sf`)
* **What was wrong.**
  * The reported "Brier ≈ 0.002" was measured on the 2023-24 OOF slice: 660
    days with 1 USG+ day. A forecast of always 0 scores 1/660 ≈ 0.0015 there,
    so the number says nothing about calibration.
  * The live calibrator (`save_best_sf`) was fit on the 2022-07..12 validation
    window, which has 180 days and **0** USG+ days in `oof_sf.csv`. Isotonic
    regression on all-negative labels maps every score to 0, so the deployed
    calibrated probability was always 0, and the thresholds tuned on it were
    meaningless.
* **How we found it.** The old log line "Brier before/after calibration: 0.002
  -> 0.002" (no change at all), then loading the old `calibrator_sf.joblib`
  and feeding it scores 0.0–1.0: every output was 0.
* **What we changed.**
  * New `run_events.calibration_check`: leave-one-year-out isotonic on the
    pre-2023 OOF (for each year, fit on the other years, apply to that year),
    compared against a constant base-rate forecast →
    `results/tables/calibration_check.csv`.
  * `save_best_sf` now calibrates on rolling-origin OOF scores
    2018-09..2022-12 (same fold settings as `run_events`), picks the
    stakeholder thresholds on those calibrated scores, and refits the final
    model on everything before 2023. `feature_cols.json` records the
    calibration window and the number of calibration positives (20).

`calibration_check.csv` (pre-2023 OOF, 2018-09-01 to 2022-12-31, 1,557 days,
20 positives, base rate 0.01285):

| Forecast | Brier | Brier skill vs base rate |
|---|---|---|
| raw OOF score | 0.01274 | −0.005 |
| isotonic, leave-one-year-out | 0.01442 | −0.137 |
| constant base rate | 0.01268 | 0 |

* Before: Brier 0.002 → 0.002 on 1 positive day (not informative). After: the
  raw scores are about as good as the base rate and cross-fitted isotonic is
  **worse** (skill −0.137). All 20 positives fall in two years (12 in 2018,
  8 in 2020 in `oof_sf.csv`), so each positive year is calibrated by a fit
  that has only seen the other event. The SF alert score is useful as a
  **ranking** (PR-AUC) but should not be read as a probability.

### Practical note — PyTorch MLP deadlock on macOS
Rerunning `src/run_modeling.py` hung at the PyTorch MLP. XGBoost and PyTorch
each load their own OpenMP runtime, and the two deadlocked. Running with
`OMP_NUM_THREADS=1` fixed it (this only limits threading; no code was
changed for it).
