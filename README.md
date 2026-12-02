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
cost-sensitive, rare-event detection problem — not a plain accuracy problem.

## 2. Why the original same-day KNN (`Risk.ipynb`) was flawed

The original notebook trained a KNN to predict the AQI **category of the same
day** from that same day's PM2.5. But the AQI category is, by EPA definition, a
**deterministic piecewise function of PM2.5** (see `src/aqi.py`). So the model's
input trivially determined its label, yielding ~98% "accuracy" that measured
nothing but the breakpoint table — a textbook target-leakage artifact, not a
forecast. It also hard-coded an API key in the notebook (see §9).

**This project fixes the framing:** the label is always for day **t+1**, and
every feature uses only information available by the end of day **t** (with one
clearly-labelled exception, forecast weather — see §4). That makes it a genuine
forecasting task. Leakage is enforced in code and proven by `tests/test_leakage.py`.

## 3. Data

| Source | Region | Span | What we use |
|---|---|---|---|
| **UCI Beijing Multi-Site Air Quality** | Beijing | 2013-03-01 .. 2017-02-28 (1,461 days) | PM2.5/PM10/SO2/NO2/CO/O3 + on-site weather, 12-site daily means |
| **EPA AirData (AQS site 06-075-0005)** | San Francisco | 2018-01-01 .. 2024-12-31 (2,557 days) | PM2.5 + co-pollutants (Bay-Area fallback where SF County lacks a monitor) |
| **Open-Meteo** | both | matching spans | reanalysis + next-day forecast weather (SF has no in-file meteorology) |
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
  gated — legitimate only because Open-Meteo publishes forecasts at inference
  time); and **SF-only FIRMS fire** columns (current + lag1).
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
  to minimise expected cost `c·FN + FP` per stakeholder; isotonic calibration fit
  on validation.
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
baselines (248 positive days in the 1-year holdout):

| Model | Alert F1 [95% CI] | Recall | Precision | PR-AUC |
|---|---|---|---|---|
| **GB (XGBoost)** | **0.900 [0.874, 0.927]** | 0.903 | 0.896 | 0.969 |
| Logistic reg. | 0.895 [0.870, 0.923] | 0.863 | 0.930 | 0.965 |
| Random forest | 0.885 [0.856, 0.914] | 0.948 | 0.830 | 0.965 |
| Persistence (baseline) | 0.793 | 0.794 | 0.791 | — |
| Climatology (baseline) | 0.818 | 1.000 | 0.693 | — |

![Model comparison](results/figures/model_bars.png)

### San Francisco — fire features, measured honestly on the OOF backtest
On the SF OOF backtest (21 rare USG+ positives), the **FIRMS wildfire features
sharply improve detection of the clearest smoke event (Sept-2020)** but do *not*
improve aggregate rare-event F1 — an honest, nuanced result (details in §1 of the
report and `results/tables/fire_impact.csv`):

- **Sept-2020 event hit rate: 0.60 without fire → 1.00 with fire.**
- Aggregate OOF alert F1 peaks at `+copollutants` (0.43) and dips when the 16
  fire columns are added (0.28), because 21 positives over 6 years can't support
  16 extra features without added variance.

![Fire-feature marginal value](results/figures/fire_impact.png)

### Calibration & regression
Next-day PM2.5 regression (GB) beats persistence on SF: **MAE 3.40 vs 4.20**,
RMSE 5.49 vs 5.95. Isotonic calibration keeps the alert probabilities reliable.

![Alert reliability](results/figures/calibration.png)

Full tables are in `results/tables/`; all figures in `results/figures/`.

## 6. Reproduction

```bash
# 1. Interpreter (project venv — NOT system python)
PY="$HOME/.venvs/airquality-data144/bin/python"

# 2. Secrets (never printed/committed); needed only for the live pipeline
set -a && source .env && set +a

# 3. libomp for XGBoost on macOS
export DYLD_LIBRARY_PATH=/opt/homebrew/opt/libomp/lib

# 4. Tests (pytest is NOT installed — run the files directly)
$PY tests/test_smoke.py
$PY tests/test_leakage.py

# 5. Pipeline (run order)
$PY -m src.run_eda          # EDA figures
$PY -m src.run_modeling     # baselines, models, nested-ladder ablation, best SF model
$PY -m src.run_events       # rolling-origin OOF, events (no_fire AND +fire), cost/calibration
$PY -m src.run_fire_impact  # fire-feature marginal value (OOF ladder + CIs + event hits)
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
- **Forecast-weather dependency:** `fc_*` features assume a next-day weather
  forecast is available at inference (true for Open-Meteo, but a real dependency).
- **2018 Camp Fire is nearly undetectable OOF** because only ~2 months of SF
  history precede it — reported honestly, not smoothed over.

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
