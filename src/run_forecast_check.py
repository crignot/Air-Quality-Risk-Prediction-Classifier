"""Forecast-weather check: how much do the fc_* columns help?

The fc_* "forecast weather" columns are built in features.py with .shift(-1),
so they are the real observed weather of the target day (t+1), not a forecast
that would exist when we make the prediction. That means every backtest gets
to see tomorrow's actual weather. Here we rerun the main setups with and
without the fc_* columns to see how much of the score comes from them.

  * Beijing: fixed holdout (test from splits.BEIJING_TEST_START), gb + logreg,
    with all no_fire columns vs. no_fire minus fc_*, plus persistence.
  * San Francisco: rolling-origin OOF backtest (run_events._oof_backtest) on
    the "+weather" rung from run_fire_impact, with vs. without fc_*.

Outputs: results/tables/forecast_weather_check.csv / .md

Run:  python -m src.run_forecast_check
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from . import aqi, config, datasets, evaluate, models, splits  # noqa: E402
from . import run_events, run_fire_impact  # noqa: E402

TARGET = "y_usg"
N_BOOT = 500


def _drop_fc(cols):
    return [c for c in cols if not c.startswith("fc_")]


def _p1(clf, X):
    # probability of class 1 (alert)
    classes = list(clf.classes_)
    return clf.predict_proba(X)[:, classes.index(1)]


def _row(region, model, cols_name, n_feat, y_true, y_pred, score=None):
    met = evaluate.alert_metrics(y_true, y_pred, score)
    _, flo, fhi = evaluate.bootstrap_ci(y_true, y_pred, "alert_f1", n_boot=N_BOOT)
    return {"region": region, "eval": "holdout", "model": model,
            "features": cols_name, "n_features": n_feat,
            "alert_f1": met["alert_f1"], "f1_lo": flo, "f1_hi": fhi,
            "alert_recall": met["alert_recall"],
            "alert_precision": met["alert_precision"],
            "pr_auc": met.get("pr_auc", np.nan), "n_pos": met["n_pos"]}


def beijing_rows():
    rd = datasets.load_region("Beijing")
    # same split as run_modeling.run_models
    sp = datasets.region_split(rd, target=TARGET, feature_set="no_fire")
    X, y = sp["X"], sp["y"].astype(int)
    tr, te = sp["train"], sp["test"]
    _, _, _, all_cols = rd.Xy(feature_set="no_fire", target=TARGET)
    col_sets = {"no_fire (all)": all_cols, "no_fire minus fc_": _drop_fc(all_cols)}

    rows = []
    for name in ["gb", "logreg"]:
        for set_name, cols in col_sets.items():
            clf = models.make_classifier(name)
            clf.fit(X.loc[tr, cols], y[tr])
            yp = clf.predict(X.loc[te, cols]).astype(int)
            score = _p1(clf, X.loc[te, cols])
            rows.append(_row("Beijing", name, set_name, len(cols),
                             y[te].values, yp, score))

    # persistence baseline, computed the same way as run_modeling.run_baselines
    daily = rd.daily
    _, te_d = splits.time_masks(daily["date"], splits.BEIJING_TEST_START)
    y_next = rd.tgt[TARGET].to_numpy()
    valid = ~np.isnan(y_next)
    pers = (daily["aqi_ord"].to_numpy() >= aqi.ALERT_USG).astype(int)
    m = te_d & valid
    rows.append(_row("Beijing", "persistence", "today's alert", 0,
                     y_next[m].astype(int), pers[m]))
    return rows


def sf_rows():
    rd = datasets.load_region("SanFrancisco")
    weather_cols = run_fire_impact.ladder_cols(rd)["+weather"]
    col_sets = {"+weather (all)": weather_cols,
                "+weather minus fc_": _drop_fc(weather_cols)}
    rows = []
    for set_name, cols in col_sets.items():
        print(f"  SF OOF backtest: {set_name} ({len(cols)} cols) ...")
        oof = run_events._oof_backtest(rd, cols)
        met = evaluate.alert_metrics(oof["y_usg"], np.zeros(len(oof), dtype=int),
                                     oof["alert_score"])
        # only PR-AUC here (threshold-free), F1 etc. would need a threshold
        rows.append({"region": "SanFrancisco", "eval": "rolling OOF", "model": "gb",
                     "features": set_name, "n_features": len(cols),
                     "pr_auc": met.get("pr_auc", np.nan), "n_pos": met["n_pos"]})
    return rows


def run() -> pd.DataFrame:
    config.set_global_seed()
    print("Beijing holdout ...")
    rows = beijing_rows()
    print("San Francisco OOF ...")
    rows += sf_rows()
    df = pd.DataFrame(rows)
    df.to_csv(config.TABLES / "forecast_weather_check.csv", index=False)
    (config.TABLES / "forecast_weather_check.md").write_text(
        df.round(3).to_markdown(index=False))
    print(df.round(3).to_string(index=False))
    return df


if __name__ == "__main__":
    run()
