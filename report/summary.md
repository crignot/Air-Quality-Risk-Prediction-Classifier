# Cross-Regional Air-Quality Forecasting — Slide Summary

*One slide per major result. All numbers from `results/`, regenerated from `src/`.*

---

## Slide 1 — Problem & stakeholders
- **Forecast tomorrow's air-quality risk** (next-day t+1 AQI / USG+ alert / PM2.5).
- Stakeholders: asthma / cardiovascular / respiratory residents, school
  districts, public-health departments.
- A **missed** unhealthy day ≫ costlier than a false alarm → **cost-sensitive
  rare-event detection**, not accuracy.

---

## Slide 2 — The flaw we fixed
- Original `Risk.ipynb`: KNN predicting the **same-day** category from same-day
  PM2.5 → ~98% "accuracy" that is pure **target leakage** (AQI = deterministic
  function of PM2.5).
- Our fix: label = **t+1**, features ≤ **t**; leakage proven in
  `tests/test_leakage.py`.

---

## Slide 3 — Data
- **Beijing** (UCI, 2013-2017, 1,461 d): chronically polluted → dense rare class.
- **San Francisco** (EPA AirData, 2018-2024, 2,557 d): clean except wildfire smoke.
- **Open-Meteo** weather (+ next-day forecast); **NASA FIRMS** fire (SF only).
- One AQI table (EPA 2024 PM2.5) everywhere. → `eda_class_balance.png`

---

## Slide 4 — The central obstacle
- **SF 2023-24 holdout = 1 USG+ day** → in-region SF alert F1 is **degenerate (0)**.
- Pivot: **rolling-origin OOF backtest** over the whole SF timeline
  (**2,217 days, 21 positives**) + **event hit rates** = the honest SF evaluation.

---

## Slide 5 — Beijing: models beat baselines
| Model | Alert F1 [95% CI] | PR-AUC |
|---|---|---|
| **GB (XGBoost)** | **0.900 [0.874, 0.927]** | 0.969 |
| Logistic reg. | 0.895 | 0.965 |
| Persistence (baseline) | 0.793 | — |
→ `model_bars.png`

---

## Slide 6 — Wildfire-feature result (SF, OOF)
- **Sept-2020 smoke event hit rate: 0.60 → 1.00 with FIRMS fire features.**
- Score-level proof: mean alert score on 2020 positives 0.065 → 0.092 (max 0.461 → 0.608).
- **But** fire does **not** lift aggregate OOF F1 (0.37 → 0.28) — only 21
  positives can't support 16 fire columns. Honest, two-sided. → `fire_impact.png`

---

## Slide 7 — Feature ladder (SF OOF, 21 positives)
| Rung | Alert F1 [CI] | PR-AUC | Δ F1 |
|---|---|---|---|
| pm25_only | 0.337 [0.21, 0.46] | 0.193 | — |
| +copollutants | **0.426 [0.27, 0.57]** | **0.196** | +0.089 |
| +weather | 0.367 | 0.179 | −0.060 |
| +fire | 0.282 | 0.159 | −0.085 |
Best aggregate trade-off: **co-pollutant lags**. Fire = event-specific win.

---

## Slide 8 — Transfer (honest negative)
- Beijing→SF arms (zero/few-shot, local, full) all scored on the **degenerate
  2023-24 holdout** → alert F1 ≈ 0 for every arm.
- Real cross-regional value is structural: **Beijing is the only dense rare-class
  signal**; SF skill is measured on the OOF events. → `transfer_curve.png`, `dist_shift.png`

---

## Slide 9 — Cost-sensitive alerting & calibration
- Threshold minimises `c·FN + FP`; per-stakeholder ratios 10 / 5 / 3.
- OOF design recall 0.60 @ precision 0.26 for c ≥ 3.
- Isotonic calibration: Brier ≈ 0.002 (reliable). → `cost_curve.png`, `calibration.png`

---

## Slide 10 — Interpretability & regimes
- **SHAP:** Beijing = ventilation/wind (`wdir_cos`, `WSPM`, `fc_RH`);
  SF = seasonality + recent PM2.5 (`dayofyear_sin`, `PM2.5_rollmean3`).
- **Regimes (k=4):** *Stagnant/high-PM* holds most positives (recall 0.71, prec 0.83).
- **Seasonal:** all SF positives in autumn (SON), recall 0.60. → `shap_*.png`, `regimes_SanFrancisco.png`

---

## Slide 11 — Live pipeline
- `pipeline/live_inference.py`: OpenAQ + Open-Meteo → **same `src.features`** →
  saved model + isotonic calibrator → next-24h alert, logged daily.
- Offline `--selftest` passes (fixtures, no network). Live metrics via `--evaluate`.

---

## Slide 12 — Takeaways & to-dos
- Correct framing + cost-sensitive, CI-backed, OOF-primary evaluation.
- GB wins where the rare class is dense (Beijing F1 0.900); FIRMS fire wins the
  Sept-2020 event (0.60 → 1.00); negatives reported honestly.
- **To-dos:** rotate exposed OpenAQ key; schedule live job + `--evaluate`;
  re-run pipeline to regenerate artifacts.
