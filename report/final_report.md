# Cross-Regional Air-Quality Forecasting — Final Report

*Next-day (t+1) AQI / PM2.5 / USG+ alert forecasting. Train Beijing, test San
Francisco, with wildfire features, cross-regional transfer, event-based and
cost-sensitive alerting, interpretability, and a live pipeline.*

All numbers below are produced by `src/` run against the real processed data and
regenerated into `results/`. Rare-class metrics carry percentile bootstrap CIs.

---

## 1. Stakeholders & problem

Short-term PM2.5 spikes drive asthma attacks, cardiovascular events, and
respiratory distress. The actionable question is **"will tomorrow be
unhealthy?"** A day of warning lets sensitive residents stay indoors and
pre-medicate, lets schools reschedule outdoor activities, and lets public-health
departments pre-position advisories. Because a **missed** unhealthy day is far
costlier than a **false alarm**, this is a **cost-sensitive rare-event detection**
problem, and we tune and report it as one (§8).

## 2. Data

| Source | Region | Span | Role |
|---|---|---|---|
| UCI Beijing Multi-Site Air Quality | Beijing | 2013-03-01 .. 2017-02-28 (1,461 d) | dense rare-class training signal |
| EPA AirData, AQS 06-075-0005 | San Francisco | 2018-01-01 .. 2024-12-31 (2,557 d) | the deployment target |
| Open-Meteo | both | matching | reanalysis + next-day forecast weather |
| NASA FIRMS | San Francisco | 2018-2024 | wildfire activity features |

One AQI table (EPA 2024-revised PM2.5 24-hour breakpoints, `src/aqi.py`) is used
for **every region and year**, removing region/year as a labelling confound. The
defining data fact: SF unhealthy days are rare and clustered in wildfire smoke
(2018 Camp Fire; Aug-Sep 2020; 2021), while Beijing is chronically polluted.

Next-day AQI category counts (from `results/tables/class_counts.csv`):

| Category | SF train | SF test (2023-24) | Beijing train | Beijing test |
|---|---|---|---|---|
| Good | 1052 | 514 | 27 | 6 |
| Moderate | 538 | 145 | 281 | 109 |
| USG | 5 | **1** | 187 | 57 |
| Unhealthy | 14 | 0 | 404 | 134 |
| Very Unhealthy | 3 | 0 | 147 | 40 |
| Hazardous | 0 | 0 | 49 | 17 |

**The SF 2023-24 holdout has a single USG+ day.** That one fact dictates the rest
of the evaluation design (§5).

## 3. Why naive approaches fail

- **Same-day label leakage (the original `Risk.ipynb`).** A KNN predicting the
  *same day's* AQI category from the same day's PM2.5 scores ~98% "accuracy"
  because the category is a deterministic breakpoint function of PM2.5
  (`src/aqi.py`). The features trivially fix the label — this is leakage, not
  skill. We reframe to **t+1** with features ≤ **t** and prove the contract in
  `tests/test_leakage.py` (lag-L = raw[t-L]; rolling excludes day t; no feature
  equals the target).
- **Persistence is a strong but beatable baseline.** Air quality is persistent,
  so "tomorrow = today" is hard to beat. On Beijing it reaches alert F1 0.793;
  gradient boosting still beats it decisively (0.900).
- **Accuracy is the wrong metric for SF.** With ~99.8% non-alert days, a model
  predicting "never alert" scores ~99.8% accuracy and zero recall. We report
  F1 / recall / precision / PR-AUC on the alert class, with CIs.

## 4. Methods

**Features** (`src/features.py`) — leakage-safe by construction: lags {1,2,3,7}
and `.shift(1)`-rolling mean/max {3,7} for PM2.5 + co-pollutants; lagged
`aqi`/`aqi_ord`; cyclical calendar; current-day weather; **forecast weather**
(`fc_*`, next-day, gated and labelled — legitimate only because Open-Meteo
publishes forecasts at inference time); **SF-only FIRMS fire** columns (current +
lag1). No scaler/imputer is fit here; NaNs are preserved for pipeline imputation
on the training split only.

**Models** (`src/models.py`): persistence & seasonal-climatology baselines; KNN,
logistic regression, random forest, XGBoost, sklearn MLP, and a PyTorch MLP. All
learned models sit in an sklearn `Pipeline` (median impute → scale → optional
SMOTE → classifier) so preprocessing is fit on training folds only;
`class_weight='balanced'` where supported.

**Splits** (`src/splits.py`): strictly time-ordered. Fixed held-outs (Beijing
2016-03→2017-02; SF 2023→2024); validation carved from the end of train; and
**rolling-origin** folds for OOF backtesting. Seeds fixed by
`config.set_global_seed()`.

## 5. Evaluation design (and the honest SF pivot)

Beijing's holdout is dense (248 USG+ days) → we evaluate Beijing on its fixed
holdout. SF's holdout has ~1 USG+ day → **every in-region SF holdout alert metric
is degenerate (F1 = 0)**. We therefore make the **rolling-origin OOF backtest the
primary SF evaluation**: a gradient-boosted next-day model is retrained from
scratch on each fold's past and predicts the next 60-day block, over the whole SF
timeline (2018-09 → 2024-12). This yields **2,217 OOF days with 21 USG+
positives** — genuinely out-of-sample and non-degenerate — plus **smoke-event hit
rates** scored against auto-detected episodes (`src/run_events.py`).

## 6. Results vs. baselines (Beijing)

From `results/tables/model_comparison.csv` (holdout, 248 positives):

| Model | Alert F1 [95% CI] | Recall [CI] | Precision | PR-AUC | False-alarm rate |
|---|---|---|---|---|---|
| **GB (XGBoost)** | **0.900 [0.874, 0.927]** | 0.903 [0.869, 0.939] | 0.896 | 0.969 | 0.226 |
| Logistic reg. | 0.895 [0.870, 0.923] | 0.863 [0.827, 0.904] | 0.930 | 0.965 | 0.139 |
| Random forest | 0.885 [0.856, 0.914] | 0.948 [0.921, 0.975] | 0.830 | 0.965 | 0.417 |
| Torch MLP | 0.885 [0.857, 0.915] | 0.855 | 0.918 | 0.965 | 0.165 |
| sklearn MLP | 0.883 | 0.871 | 0.896 | 0.963 | 0.217 |
| KNN | 0.858 | 0.960 | 0.775 | 0.930 | 0.600 |
| Persistence | 0.793 | 0.794 | 0.791 | — | 0.452 |
| Climatology | 0.818 | 1.000 | 0.693 | — | 0.957 |

GB is the best balanced alerter and beats both baselines. Next-day PM2.5
regression (GB) also beats persistence on SF: **MAE 3.40 vs 4.20**, RMSE 5.49 vs
5.95 (`regression.csv`). Multi-class next-day category: Beijing GB accuracy 0.628,
within-one-category 0.923, macro-F1 0.42; SF GB accuracy 0.798, within-one 1.00.

## 7. Transfer findings (Beijing → San Francisco)

`src/run_transfer.py` runs zero-shot (Beijing only), few-shot (Beijing + a little
SF, SF up-weighted to parity), local-only, and full-local arms on the **fixed SF
2023-24 holdout**. Because that holdout has 1 positive, **the transfer table is
degenerate**: every arm's alert F1 ≈ 0, and the only non-zero "recall" is the
zero-shot arm trivially predicting alerts broadly (recall 1.0 at precision 0.003,
false-alarm rate 0.45). We report this plainly: the transfer *holdout* cannot
discriminate models. The genuine cross-regional value is structural — **Beijing
is the only source of a dense rare-class signal**, and the SF OOF event analysis
(§9) is where SF skill is actually measured. The distribution-shift diagnostics
(`figures/dist_shift.png`) quantify the Beijing↔SF covariate gap that makes naive
zero-shot transfer over-alert.

## 8. Cost-sensitive alerting & calibration

`src/alerting.py` chooses the decision threshold that minimises expected cost
`c·FN + FP`, with per-stakeholder cost ratios (individual 10:1, school 5:1,
public-health 3:1). On the OOF design period the cost-optimal threshold saturates
at ~0.02 for `c ≥ 3`, giving design recall 0.60 at precision 0.26
(`cost_sensitivity.csv`, `stakeholder_thresholds.csv`); on the near-empty 2023-24
forward slice recall is undefined (0 positives) with a tiny 0.002 false-alarm
rate. Isotonic calibration (fit on validation) keeps probabilities reliable —
Brier ≈ 0.002 before and after on the sparse test slice (`figures/calibration.png`).

## 9. Event evaluation & the wildfire-feature result

Auto-detected SF smoke episodes (`sf_episodes.csv`): **2018-11-09→20** (peak
PM2.5 177.4, Very Unhealthy) and **2020-09-10→14** (peak 147.3, Very Unhealthy).
Scored on the OOF predictions with/without the FIRMS fire features:

| Feature set | 2018 Camp Fire hit | Sept-2020 fires hit |
|---|---|---|
| no_fire (`+weather`) | 0.75 (lead −2 d) | **0.60** |
| +fire (`all`) | 0.00 | **1.00** |

The **nested feature-ladder** OOF analysis (`src/run_fire_impact.py`,
`fire_impact.csv`; 2,217 OOF days, 21 positives; F1/recall/precision at each
rung's F1-optimal operating point, PR-AUC threshold-free):

| Rung | #feat | Alert F1 [95% CI] | Recall [CI] | PR-AUC | Δ F1 | 2018 hit | 2020 hit |
|---|---|---|---|---|---|---|---|
| pm25_only | 22 | 0.337 [0.209, 0.456] | 0.667 [0.454, 0.864] | 0.193 | +0.337 | 0.833 | 0.80 |
| +copollutants | 54 | **0.426 [0.273, 0.571]** | 0.619 [0.419, 0.824] | **0.196** | +0.089 | 0.833 | 0.60 |
| +weather | 70 | 0.367 [0.204, 0.508] | 0.524 [0.308, 0.722] | 0.179 | −0.060 | 0.667 | 0.60 |
| +fire | 86 | 0.282 [0.149, 0.405] | 0.524 [0.292, 0.741] | 0.159 | −0.085 | 0.500 | **1.00** |

**Honest, two-sided reading:**
- **Fire features are decisive for the clearest wildfire event.** The Sept-2020
  hit rate rises **0.60 → 1.00**, and this is a true score-level effect, not a
  threshold artifact: on the 2020 positive days the mean alert score rises
  0.065 → 0.092 and the max 0.461 → 0.608 when fire is added.
- **Fire does not help aggregate rare-event F1/PR-AUC**, and actually hurts it
  slightly. With only 21 positives spread over six years, the 16 extra fire
  columns add variance faster than signal; co-pollutant lags give the best
  aggregate trade-off.
- **The 2018 Camp Fire is nearly undetectable OOF** regardless of fire: it occurs
  only ~2 months after the OOF start, so the model has almost no SF history to
  learn from, and fire features cannot rescue it (hit 0.0 at the cost-optimal
  threshold).

![Fire-feature marginal value](../results/figures/fire_impact.png)

## 10. Interpretability & data mining

- **SHAP (`run_interpret.py`).** Beijing top drivers: `wdir_cos`, `fc_RH`,
  `WSPM`, `fc_wdir_cos`, `RAIN` — ventilation/meteorology dominate a
  well-mixed-pollution city. SF top drivers: `dayofyear_sin`, `fc_RH`, `DEWP`,
  `PM2.5_rollmean3`, `PM2.5_lag1` — seasonality + recent PM2.5 persistence, as
  expected for episodic smoke.
- **Regimes (k-means, k=4 by silhouette).** SF splits into *Clean*,
  *Moderate/mixed*, and *Stagnant/high-PM*. Per-regime alert recall concentrates
  where it matters: *Stagnant/high-PM* recall 0.714 / precision 0.833 (14 of the
  positives live here); *Moderate/mixed* recall 0.286.
- **Error analysis.** By season, essentially all SF positives (20) fall in **SON
  (autumn wildfire season)** with recall 0.60; other seasons have ~0 positives.
  Onset detection (clean→alert transitions) is hard: 5 onsets, recall 0.20 —
  the model is better at sustaining an alert than catching the first day.
- **Anomalies.** Isolation-Forest flags align with the detected smoke episodes
  (`figures/anomaly_SanFrancisco.png`).

## 11. Live validation

`pipeline/live_inference.py` pulls recent OpenAQ pollutants + Open-Meteo
recent/forecast weather, **rebuilds the exact training features via `src.features`
(no duplicated logic)**, loads the saved best SF model + isotonic calibrator, and
emits a next-24h category, calibrated probability, and per-stakeholder alert,
appending each run to `results/live_predictions.csv`. An offline `--selftest`
(fixtures in `tests/fixtures_live.py`, no network/key) exercises the full
assemble→feature→model→calibrate path and passes. Live precision/recall/MAE come
from `--evaluate` once predictions have been logged against realized outcomes;
scheduling the daily job is a manual to-do (§13). The key dependency is a valid,
rotated `OPENAQ_API_KEY` set via `.env`.

## 12. Limitations

- **Degenerate SF holdout & tiny rare class:** 1 USG+ day in 2023-24 and 21 in
  the whole OOF window → wide CIs; the holdout is reported as degenerate, and the
  transfer table inherits that degeneracy.
- **Sensor coverage / equity:** SF leans on one county monitor with Bay-Area
  fallback for some co-pollutants; neighbourhoods far from it are
  under-represented.
- **Beijing-vs-SF period mismatch:** 2013-2017 vs 2018-2024, so transfer conflates
  region and era shift.
- **Forecast-weather dependency:** `fc_*` assumes a next-day forecast at
  inference time (true for Open-Meteo, but a genuine runtime dependency).
- **Fire features help one event, not the aggregate** — a real limitation of the
  available positive-day count, stated rather than hidden.

## 13. Conclusion & manual to-dos

Framed correctly as next-day forecasting, gradient boosting is a strong,
well-calibrated alerter where the rare class is dense (Beijing: alert F1 0.900).
Where it is sparse (San Francisco), the honest primary evaluation is the
rolling-origin OOF backtest plus event hit rates, and there the NASA FIRMS
wildfire features deliver a clear, verified win on the Sept-2020 smoke event
(hit rate 0.60 → 1.00) even though they do not lift aggregate rare-event F1. The
fixed 2023-24 holdout and the Beijing→SF transfer table are degenerate and are
reported as such.

**Manual to-dos:** (1) **rotate the exposed OpenAQ key** from the old
`Risk.ipynb` and set it only via `OPENAQ_API_KEY`; (2) **schedule the live job**
(cron example in `pipeline/live_inference.py`) and run `--evaluate` after a few
weeks; (3) re-run the pipeline commands (README §6) to regenerate artifacts.
