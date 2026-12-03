# Cross-Regional Air-Quality Forecasting

**Forecast *next-day* (t+1) air-quality risk — AQI category, USG+ alert, and PM2.5 —
from lagged pollution, weather, and wildfire features. Train where unhealthy days
are common (Beijing), test where they are rare but dangerous (San Francisco).**

Data 144 project. Every number in this README is produced by code in `src/` run
against the real processed data; nothing is hand-entered or fabricated.

---

## 1. Motivation & stakeholders

Short-term exposure to fine particulate matter (PM2.5) triggers asthma attacks,
cardiovascular events, and respiratory distress. A **next-day** forecast — "will
tomorrow be unhealthy?" — is what actually lets people act: a sensitive
individual can stay indoors, a school can move recess or cancel sports, and a
public-health department can issue an advisory the evening before.

| Stakeholder | What a good next-day alert buys them | Cost of a miss vs. a false alarm |
|---|---|---|
| Asthma / cardiovascular / respiratory residents | Time to pre-medicate, stay indoors, fit N95s | A missed unhealthy day is far costlier than staying in unnecessarily → high cost ratio (~10:1) |
| School districts | Reschedule outdoor activities a day ahead | Moderate disruption cost → ~5:1 |
| Public-health departments | Pre-position advisories; protect credibility | Advisories carry a credibility cost → ~3:1 |

Because a **missed** unhealthy day is much worse than a **false alarm**, this is a
cost-sensitive detection problem (rare-event in SF, but not in Beijing) — not a
plain accuracy problem.

## 2. Why the original same-day KNN (`Risk.ipynb`) was flawed

The original notebook trained a KNN to predict the AQI **category of the same
day** from that same day's PM2.5. But the AQI category is, by EPA definition, a
**deterministic piecewise function of PM2.5** (see `src/aqi.py`). So the model's
input trivially determined its label, yielding ~98% "accuracy" that measured
nothing but the breakpoint table — a textbook target-leakage artifact, not a
forecast. It also hard-coded an API key in the notebook (see §9).

**This project fixes the framing:** the label is always for day **t+1**, and
every feature uses only information available by the end of day **t** (with one
clearly-labelled exception, the `fc_*` next-day weather, which is the observed
weather of day t+1 — see §4). That makes it a genuine
forecasting task. Leakage is enforced in code and proven by `tests/test_leakage.py`.

## 3. Data

| Source | Region | Span | What we use |
|---|---|---|---|
| **UCI Beijing Multi-Site Air Quality** | Beijing | 2013-03-01 .. 2017-02-28 (1,461 days) | PM2.5/PM10/SO2/NO2/CO/O3 + on-site weather, 12-site daily means |
| **EPA AirData (AQS site 06-075-0005)** | San Francisco | 2018-01-01 .. 2024-12-31 (2,557 days) | PM2.5 + co-pollutants (Bay-Area fallback where SF County lacks a monitor) |
| **Open-Meteo** | both | matching spans | reanalysis + observed next-day weather (SF has no in-file meteorology); wind speed in m/s for both regions |
| **NASA FIRMS** | San Francisco only | 2018-2024 | `fire_count_{100,250,500}km`, `frp_sum_{...}`, `nearest_fire_km`, `upwind_fire_250km` |

One AQI definition is used everywhere: the **EPA 2024-revised PM2.5 24-hour
breakpoint table** (`src/aqi.py`), applied identically to both regions and all
years so region/year is never a labelling confound.

**The central data fact (motivates everything downstream):** unhealthy SF days
are extremely rare and clustered in wildfire smoke events, while Beijing is
chronically polluted.

![AQI category balance](results/figures/eda_class_balance.png)

## 4. Methods

- **Leakage-safe features** (`src/features.py`): lags {1,2,3,7} and shifted
  rolling mean/max {3,7} of PM2.5 and co-pollutants; lagged `aqi`/`aqi_ord`;
  cyclical calendar; current-day weather; **forecast weather** (`fc_*`, next-day,
  gated — these are the *observed* day-t+1 weather, not an archived forecast, so
  scores that use them are an upper bound; `src/run_forecast_check.py` reruns
  without them); and **SF-only FIRMS fire** columns (current + lag1).
- **Targets** (`src/targets.py`): next-day category (`y_cat`), USG+ alert
  (`y_usg`), Unhealthy+ alert, and next-day PM2.5 (`y_pm25`).
- **Time-based splits only** (`src/splits.py`) — never random. Fixed held-out
  tests (Beijing 2016-03→2017-02; SF 2023→2024) plus **rolling-origin** folds for
  out-of-sample backtesting.
- **Models** (`src/models.py`): persistence & seasonal-climatology baselines;
  KNN, logistic regression, random forest, gradient boosting (XGBoost), sklearn
  MLP, and a small PyTorch MLP. Imputation/scaling/SMOTE live **inside** the
  pipeline so they are fit on training folds only; `class_weight='balanced'`.
- **Cost-sensitive alerting & calibration** (`src/alerting.py`): threshold chosen
  to minimise expected cost `c·FN + FP` per stakeholder on a fine grid; event
  hit rates use a **forward** threshold (cost ratio 5, chosen only from OOF days
  before each event); isotonic calibration fit on rolling-origin OOF scores
  2018-09..2022-12.
- **Reproducibility:** `src.config.set_global_seed()` fixes Python/NumPy/Torch
  seeds; rare-class F1/recall always reported with **bootstrap CIs**
  (`evaluate.bootstrap_ci`).

> **Honest note on the SF 2023-24 holdout (read this before the SF numbers).**
> The fixed SF held-out test window contains only **~1 USG+ day**, so every
> in-region SF holdout alert metric is **degenerate (F1 = 0)** — this is a
> property of the data, not the models. SF rare-event performance is therefore
> measured by a **rolling-origin out-of-sample (OOF) backtest over the whole SF
> timeline** (2,217 OOF days, **21 USG+ positives**) plus **smoke-event hit
> rates**, which is the primary SF evaluation in this project.

## 5. Results summary

### Beijing — a genuinely hard, non-degenerate task the models win
Gradient boosting is the best next-day USG+ alerter and clearly beats the
baselines (248 positive days in the 1-year holdout, ~68% of test days — USG+ is
the *common* class in Beijing, so the climatology baseline alerts on almost every
day). The `fc_*` columns are observed next-day weather, so the rows that use them
are an upper bound; without them GB still beats persistence
(`forecast_weather_check.csv`):

| Model | Alert F1 [95% CI] | Recall | Precision | PR-AUC |
|---|---|---|---|---|
| **GB (XGBoost)** | **0.900 [0.874, 0.927]** | 0.903 | 0.896 | 0.969 |
| Logistic reg. | 0.895 [0.870, 0.923] | 0.863 | 0.930 | 0.965 |
| Random forest | 0.885 [0.856, 0.914] | 0.948 | 0.830 | 0.965 |
| GB without `fc_*` | 0.866 [0.832, 0.898] | 0.887 | 0.846 | 0.919 |
| Persistence (baseline) | 0.793 | 0.794 | 0.791 | — |
| Climatology (baseline) | 0.818 | 1.000 | 0.693 | — |

![Model comparison](results/figures/model_bars.png)

### San Francisco — fire features, measured honestly on the OOF backtest
On the SF OOF backtest (21 rare USG+ positives), the **FIRMS wildfire features
sharply improve detection of the clearest smoke event (Sept-2020)** but do *not*
improve aggregate rare-event PR-AUC — an honest, nuanced result (details in §1 of the
report and `results/tables/fire_impact.csv`):

- **Sept-2020 event hit rate: 3/5 days without fire → 5/5 with fire** (forward
  threshold, cost ratio 5, chosen only from OOF days before the event).
- The 2018 Camp Fire has no earlier USG+ days in the OOF window, so no forward
  threshold exists and its hit rate is left blank.
- Aggregate OOF PR-AUC (the headline metric) is 0.196 at `+copollutants` and
  drops when the 16 fire columns are added (0.159), because 21 positives over
  6 years can't support 16 extra features without added variance. Best-case
  alert F1 (threshold tuned on the same OOF data) follows the same pattern:
  0.45 → 0.33.

![Fire-feature marginal value](results/figures/fire_impact.png)

### Calibration & regression
Next-day PM2.5 regression on SF: persistence ("tomorrow = today") beats GB —
**MAE 2.52 vs 3.39**, RMSE 3.62 vs 5.50. SF PM2.5 is very persistent day to day,
so persistence is hard to beat for levels; the model's value is in flagging the
rare unhealthy days.

The SF alert scores rank risky days well above chance (OOF PR-AUC 0.16–0.20 vs.
a base rate of ~0.01), but the probabilities are **not well calibrated**. On
pre-2023 OOF days (1,557 days, 20 USG+), the raw scores' Brier skill vs. the base
rate is about 0 (−0.005), and leave-one-year-out isotonic calibration makes it
worse (−0.137) (`calibration_check.csv`). Stakeholder thresholds
(`stakeholder_thresholds.csv`) are 0.014 / 0.021 / 0.021 for the individual /
school / public-health cost ratios (10 / 5 / 3); the live model's thresholds on
calibrated scores (`models/feature_cols.json`) are 0.014 / 0.014 / 0.201. Two
stakeholders still share a threshold in each case because with only ~20
positives there are few distinct cut points, so neighbouring cost ratios land
on the same one.

![Alert reliability](results/figures/calibration.png)

Full tables are in `results/tables/`; all figures in `results/figures/`.

### What we found and fixed
A review round turned up seven problems (details in `DECISIONS.md`, section "Review fixes"):

- **Regression baseline:** persistence was misaligned by ~1 month; aligned, it beats GB on SF (MAE 3.40 vs 4.20 → 3.39 vs 2.52).
- **Forecast weather:** `fc_*` is observed next-day weather, not a forecast; Beijing GB F1 0.900 → 0.866 without it (persistence 0.793); no gain in SF.
- **Event thresholds:** were tuned in-sample; now forward (cost ratio 5) — Sept-2020 3/5 → 5/5 with fire; Camp Fire gets no forward threshold.
- **Stakeholder thresholds:** were all identical (coarse grid); fine grid gives 0.014 / 0.021 / 0.021.
- **Wind units:** SF wind was km/h vs. m/s in Beijing; now m/s everywhere, and transfer/SHAP/regime tables were rerun.
- **Beijing class balance:** not a rare-event task — ~68% of Beijing test days are USG+.
- **Calibration:** "reliable" claim came from a 1-positive slice; Brier skill is −0.005 raw, −0.137 isotonic; live calibrator (fit on 0 positives) now uses 20 OOF positives.

## 6. Reproduction

```bash
# 1. Interpreter (project venv — NOT system python)
PY="$HOME/.venvs/airquality-data144/bin/python"

# 2. Secrets (never printed/committed); needed only for the live pipeline
set -a && source .env && set +a

# 3. libomp for XGBoost on macOS
export DYLD_LIBRARY_PATH=/opt/homebrew/opt/libomp/lib
# On macOS, run_modeling can hang: PyTorch and XGBoost each load their own
# OpenMP runtime and can deadlock. If it stalls, run it single-threaded:
#   OMP_NUM_THREADS=1 $PY -m src.run_modeling

# 4. Tests (pytest is NOT installed — run the files directly)
$PY tests/test_smoke.py
$PY tests/test_leakage.py

# 5. Pipeline (run order)
$PY -m src.run_eda          # EDA figures
$PY -m src.run_modeling     # baselines, models, nested-ladder ablation, best SF model
$PY -m src.run_events       # rolling-origin OOF, events (no_fire AND +fire), cost/calibration
$PY -m src.run_fire_impact  # fire-feature marginal value (OOF ladder + CIs + event hits)
$PY -m src.run_forecast_check  # same setups with vs. without the fc_* next-day weather columns
$PY -m src.run_transfer     # Beijing -> SF transfer ladder
$PY -m src.run_interpret    # SHAP, regimes, anomaly, error analysis

# 6. Live forecaster (offline self-test needs no network/key)
$PY pipeline/live_inference.py --selftest
```

The `src/run_*.py` scripts are the executable pipeline; `notebooks/02_features_and_baselines.ipynb`
is a narrative companion for the feature/target/split/baseline layer.

## 7. Limitations

- **Sparse SF rare class:** ~1 USG+ day in the 2023-24 holdout and only 21 in the
  whole OOF window; SF alert numbers carry wide CIs and the fixed holdout is
  reported as degenerate rather than hidden.
- **Sensor coverage & equity:** SF rests on a single county monitor (06-075-0005)
  with Bay-Area fallback for some co-pollutants; neighbourhoods far from the
  monitor are under-represented.
- **Period/region mismatch:** Beijing (2013-2017) and SF (2018-2024) don't
  overlap in time; transfer mixes a region and an era shift.
- **Forecast-weather dependency:** `fc_*` features are the *observed* next-day
  weather, not an archived forecast, so scores using them are an upper bound.
  Without them Beijing GB alert F1 drops 0.900 → 0.866 (still above persistence,
  0.793); in SF they add nothing (`forecast_weather_check.csv`).
- **2018 Camp Fire is undetectable OOF** because only ~2 months of SF history
  precede it, with no USG+ days, so no forward threshold exists — reported
  honestly, not smoothed over.
- **Calibration:** SF alert scores rank risky days well above chance, but the
  probabilities are not well calibrated (§5).

## 8. Repository layout

```
src/            leakage-safe library + run_*.py pipeline
pipeline/       live_inference.py (OpenAQ + Open-Meteo -> saved model)
tests/          test_smoke.py, test_leakage.py, fixtures_live.py
results/        tables/ (CSV+MD) and figures/ (PNG)
report/         final_report.md, summary.md
DECISIONS.md    design decisions + rationale, per phase
```

## 9. Manual to-dos

1. **Rotate the exposed OpenAQ key** that was hard-coded in the old `Risk.ipynb`,
   then set it only via `OPENAQ_API_KEY` in `.env` (already the pattern used by
   `pipeline/live_inference.py`).
2. **Schedule the live job** (example cron in `pipeline/live_inference.py`) to log
   daily predictions, then run `--evaluate` after a few weeks for live metrics.
3. Re-run the pipeline commands in §6 to regenerate all tables/figures.
