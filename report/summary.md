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
- **Beijing** (UCI, 2013-2017, 1,461 d): chronically polluted → dense alert class (~68% of test days USG+).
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
- Upper bound: `fc_*` is observed next-day weather; without it GB F1 = 0.866, still > persistence.
- SF PM2.5 levels: persistence beats GB (MAE 2.52 vs 3.39) — the model's value is flagging rare unhealthy days.
→ `model_bars.png`

---

## Slide 6 — Wildfire-feature result (SF, OOF)
- **Sept-2020 smoke event hit rate: 3/5 → 5/5 with FIRMS fire features**
  (forward-only threshold, cost ratio 5).
- Score-level proof: mean alert score on 2020 positives 0.065 → 0.092 (max 0.194 → 0.213).
- **But** fire does **not** lift aggregate OOF PR-AUC (0.179 → 0.159) — only 21
  positives can't support 16 fire columns. Honest, two-sided. → `fire_impact.png`
- 2018 Camp Fire: no earlier positives → no forward threshold (max score 0.038).

---

## Slide 7 — Feature ladder (SF OOF, 21 positives)
| Rung | Alert F1 [CI] (best-case) | PR-AUC | Δ F1 |
|---|---|---|---|
| pm25_only | 0.354 [0.22, 0.48] | 0.193 | — |
| +copollutants | **0.448 [0.29, 0.60]** | **0.196** | +0.094 |
| +weather | 0.413 | 0.179 | −0.036 |
| +fire | 0.326 | 0.159 | −0.087 |
PR-AUC is the headline; F1 uses a threshold tuned on the same OOF data (best-case).
Best aggregate trade-off: **co-pollutant lags**. Fire = event-specific win.

---

## Slide 8 — Transfer (honest negative)
- Beijing→SF arms (zero/few-shot, local, full) all scored on the **degenerate
  2023-24 holdout** → alert F1 ≈ 0 for every arm.
- Real cross-regional value is structural: **Beijing is the only dense alert-class
  signal**; SF skill is measured on the OOF events. → `transfer_curve.png`, `dist_shift.png`
- Rerun with SF wind in m/s (was km/h): same result.

---

## Slide 9 — Cost-sensitive alerting & calibration
- Threshold minimises `c·FN + FP`; per-stakeholder ratios 10 / 5 / 3.
- Fine threshold grid: school & public health share 0.021 (recall 0.60 @ precision 0.29);
  individual 0.014 (recall 0.70 @ precision 0.24). Few positives → cost moves in steps.
- Calibration (pre-2023 OOF, 20 positives): Brier skill vs base rate ≈ 0 (−0.005),
  isotonic worse (−0.137). Ranks risky days well, probabilities not well calibrated.
  → `cost_curve.png`, `calibration.png`

---

## Slide 10 — Interpretability & regimes
- **SHAP:** Beijing = ventilation/wind (`wdir_cos`, `WSPM`, `fc_RH`);
  SF = seasonality + recent PM2.5 (`dayofyear_sin`, `PM2.5_rollmean3`).
- **Regimes (k=4):** *Stagnant/high-PM* holds most positives (recall 0.71, prec 0.83).
- **Seasonal:** all SF positives in autumn (SON), recall 0.60. → `shap_*.png`, `regimes_SanFrancisco.png`
- Rerun with SF wind in m/s (was km/h): same rankings and regime recall.

---

## Slide 11 — Live pipeline
- `pipeline/live_inference.py`: OpenAQ + Open-Meteo → **same `src.features`** →
  saved model + isotonic calibrator (now fit on OOF 2018-09..2022-12, 20 positives) →
  next-24h alert, logged daily.
- Offline `--selftest` passes (fixtures, no network). Live metrics via `--evaluate`.

---

## Slide 12 — What we found and fixed
- Regression persistence was ~1 month misaligned → aligned, persistence beats GB on SF PM2.5 levels.
- `fc_*` "forecast" weather is observed next-day weather → with-`fc_` numbers are an upper bound (Beijing 0.900 → 0.866 without).
- Event hit rates now use a forward-only threshold; 2018 Camp Fire has none (scores reported instead).
- Stakeholder thresholds on a fine grid; SF wind converted km/h → m/s and tables rerun.
- Beijing is not rare-event (~68% of test days USG+).
- Old "Brier ≈ 0.002, reliable" used 1 positive → re-checked: not well calibrated; live calibrator refit on OOF.
- Details: `DECISIONS.md`.

---

## Slide 13 — Takeaways & to-dos
- Correct framing + cost-sensitive, CI-backed, OOF-primary evaluation.
- GB wins where the alert class is dense (Beijing F1 0.900); FIRMS fire wins the
  Sept-2020 event (3/5 → 5/5); negatives reported honestly.
- **To-dos:** rotate exposed OpenAQ key; schedule live job + `--evaluate`;
  re-run pipeline to regenerate artifacts.
