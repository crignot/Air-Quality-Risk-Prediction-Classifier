"""Phase 2-3 runner: baselines, models, tuning-free comparison, ablation,
regression, and saving the best SF model + calibrator.

Produces (results/tables/, results/figures/, models/):
  * baselines.csv / .md
  * model_comparison.csv / .md        (model x metric x region, bootstrap CIs)
  * class_counts.csv
  * ablation.csv / .md + ablation.png
  * regression.csv
  * confusion_<region>_<model>.png, pr_curves_<region>.png, model_bars.png
  * models/best_sf.joblib, models/calibrator_sf.joblib, models/feature_cols.json

Run:  python -m src.run_modeling
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt  # noqa: E402

from . import (aqi, alerting, config, datasets, evaluate, features,  # noqa: E402
               models, splits, viz)
import joblib  # noqa: E402

PRIMARY_TARGET = "y_usg"
MODEL_NAMES = ["knn", "logreg", "rf", "gb", "mlp", "torchmlp"]
N_BOOT = 500


# ---------------------------------------------------------------------------
def _alert_from_proba(clf, X):
    classes = list(clf.classes_)
    if 1 in classes:
        return clf.predict_proba(X)[:, classes.index(1)]
    return clf.predict(X).astype(float)


def run_baselines(regions=("SanFrancisco", "Beijing")) -> pd.DataFrame:
    rows = []
    for region in regions:
        rd = datasets.load_region(region)
        daily = rd.daily
        if region == "SanFrancisco":
            tr, _, te = splits.time_masks(daily["date"], splits.SF_TEST_START, splits.SF_VAL_START)
        else:
            tr, te = splits.time_masks(daily["date"], splits.BEIJING_TEST_START)
        ord_today = daily["aqi_ord"].to_numpy()
        y_next = rd.tgt["y_usg"].to_numpy()
        valid = ~np.isnan(y_next)

        # Persistence: tomorrow's alert = today's alert.
        alert_today = (ord_today >= aqi.ALERT_USG).astype(float)
        pers_pred = alert_today
        # Climatology: modal next-day alert by day-of-year from TRAIN.
        doy = daily["date"].dt.dayofyear.to_numpy()
        clim = models.SeasonalClimatology(window=10)
        m_tr = tr & valid
        clim.fit(doy[m_tr], y_next[m_tr])
        clim_pred = clim.predict(doy)
        # Naive PM2.5: yesterday's PM2.5 -> category -> alert (same as persistence here).
        for bname, pred in [("Persistence", pers_pred), ("Climatology", clim_pred)]:
            m = te & valid
            met = evaluate.alert_metrics(y_next[m].astype(int), pred[m].astype(int))
            pt, lo, hi = evaluate.bootstrap_ci(y_next[m].astype(int), pred[m].astype(int),
                                               "alert_recall", n_boot=N_BOOT)
            rows.append({"region": region, "model": bname,
                         "alert_f1": met["alert_f1"], "alert_recall": met["alert_recall"],
                         "recall_lo": lo, "recall_hi": hi,
                         "alert_precision": met["alert_precision"],
                         "false_alarm_rate": met["false_alarm_rate"], "n_pos": met["n_pos"]})
    df = pd.DataFrame(rows)
    df.to_csv(config.TABLES / "baselines.csv", index=False)
    (config.TABLES / "baselines.md").write_text(df.round(3).to_markdown(index=False))
    return df


def run_models(regions=("SanFrancisco", "Beijing"), feature_set="no_fire") -> pd.DataFrame:
    rows = []
    cc_rows = []
    for region in regions:
        rd = datasets.load_region(region)
        sp = datasets.region_split(rd, target=PRIMARY_TARGET, feature_set=feature_set)
        X, y = sp["X"], sp["y"].astype(int)
        tr, te = sp["train"], sp["test"]
        # class counts (multi-class next-day category) per split, aligned to the
        # same post-dropna rows as the primary target (identical NaN pattern).
        valid = rd.tgt[PRIMARY_TARGET].notna().to_numpy()
        yc = rd.tgt["y_cat"][valid].reset_index(drop=True)
        for split_name, mask in [("train", tr), ("test", te)]:
            m = mask & yc.notna().to_numpy()
            cc = evaluate.class_counts(yc[m].astype(int), f"{region}_{split_name}")
            cc_rows.append(cc)

        pr_curves = {}
        for name in MODEL_NAMES:
            clf = models.make_classifier(name)
            clf.fit(X[tr], y[tr])
            yp = clf.predict(X[te]).astype(int)
            score = _alert_from_proba(clf, X[te])
            met = evaluate.alert_metrics(y[te].values, yp, score)
            rp, rlo, rhi = evaluate.bootstrap_ci(y[te].values, yp, "alert_recall", n_boot=N_BOOT)
            fp_, flo, fhi = evaluate.bootstrap_ci(y[te].values, yp, "alert_f1", n_boot=N_BOOT)
            rows.append({
                "region": region, "model": name,
                "alert_f1": met["alert_f1"], "f1_lo": flo, "f1_hi": fhi,
                "alert_recall": met["alert_recall"], "recall_lo": rlo, "recall_hi": rhi,
                "alert_precision": met["alert_precision"],
                "pr_auc": met.get("pr_auc", np.nan),
                "false_alarm_rate": met["false_alarm_rate"], "n_pos": met["n_pos"],
            })
            pr_curves[name] = (y[te].values, score)
        _plot_pr_curves(pr_curves, region)
    df = pd.DataFrame(rows)
    df.to_csv(config.TABLES / "model_comparison.csv", index=False)
    (config.TABLES / "model_comparison.md").write_text(df.round(3).to_markdown(index=False))
    pd.concat(cc_rows, axis=1).to_csv(config.TABLES / "class_counts.csv")
    _plot_model_bars(df)
    return df


def run_multiclass_and_confusion(region="SanFrancisco", feature_set="no_fire",
                                 model_name="gb"):
    rd = datasets.load_region(region)
    X, y, d, cols = rd.Xy(feature_set=feature_set, target="y_cat")
    if region == "SanFrancisco":
        tr, va, te = splits.time_masks(d, splits.SF_TEST_START, splits.SF_VAL_START)
    else:
        tr, te = splits.time_masks(d, splits.BEIJING_TEST_START)
    y = y.astype(int)
    clf = models.make_classifier(model_name)
    clf.fit(X[tr], y[tr])
    yp = clf.predict(X[te]).astype(int)
    met = evaluate.multiclass_metrics(y[te].values, yp)
    cm = evaluate.confusion(y[te].values, yp)
    _plot_confusion(cm, region, model_name)
    pd.Series(met).to_csv(config.TABLES / f"multiclass_{region}_{model_name}.csv")
    return met


def run_regression(region="SanFrancisco", feature_set="no_fire") -> pd.DataFrame:
    rows = []
    rd = datasets.load_region(region)
    X, y, d, cols = rd.Xy(feature_set=feature_set, target="y_pm25")
    if region == "SanFrancisco":
        tr, va, te = splits.time_masks(d, splits.SF_TEST_START, splits.SF_VAL_START)
    else:
        tr, te = splits.time_masks(d, splits.BEIJING_TEST_START)
    reg = models.make_regressor("gb")
    reg.fit(X[tr], y[tr])
    yp = reg.predict(X[te])
    # Persistence regression: tomorrow PM2.5 = today PM2.5. Look today's PM2.5 up
    # BY DATE for each feature row. (The earlier version indexed the full daily
    # array with positions from the NaN-filtered rows, which shifted persistence
    # ~1 month out of line and made it look worse than it is: MAE 4.20 -> 2.52.)
    pers = rd.daily.set_index("date")["PM2.5"].reindex(pd.DatetimeIndex(d)).to_numpy()
    pers_pred = pers[te]
    # Score both models on the SAME days (where persistence is defined).
    both = ~np.isnan(pers_pred)
    m = evaluate.regression_metrics(y[te].values[both], yp[both])
    mp = evaluate.regression_metrics(y[te].values[both], pers_pred[both])
    rows.append({"region": region, "model": "gb", **m})
    rows.append({"region": region, "model": "persistence", **mp})
    df = pd.DataFrame(rows)
    df.to_csv(config.TABLES / "regression.csv", index=False)
    return df


def run_ablation(region="SanFrancisco", model_name="gb") -> pd.DataFrame:
    """Nested feature-ladder ablation.

    For **San Francisco** the fixed 2023-24 holdout has only ~1 USG+ day
    (degenerate; every holdout alert F1 is 0), and the old ladder was buggy
    (``lags`` and ``copollutants`` resolved to identical columns and the fire
    rung was never added). So the SF ablation is evaluated on the rolling-origin
    OOF backtest and uses the correct nested ladder INCLUDING the FIRMS fire
    rung, sharing :func:`src.run_fire_impact.fire_impact_table` (no duplicated
    feature code). See ``fire_impact.csv`` for CIs and event hit rates.

    For **Beijing** the 2016-17 holdout is NOT degenerate (248 USG+ days), so the
    holdout-based nested ladder is kept.
    """
    if region == "SanFrancisco":
        from . import run_fire_impact
        fi, _ = run_fire_impact.fire_impact_table(save=False)
        df = fi[["rung", "n_features", "alert_f1", "alert_recall",
                 "pr_auc", "marginal_f1"]].rename(columns={"rung": "feature_set"})
        df.to_csv(config.TABLES / "ablation.csv", index=False)
        note = (
            "<!-- SF ablation is evaluated on the rolling-origin OOF backtest "
            "because the 2023-24 holdout has only ~1 USG+ day (degenerate). "
            "Metrics (with bootstrap CIs) and event hit rates live in "
            "fire_impact.csv / fire_impact.md. -->\n\n"
        )
        (config.TABLES / "ablation.md").write_text(note + df.round(3).to_markdown(index=False))
        _plot_ablation(df, region)
        return df

    # Beijing: holdout is not degenerate -> correct nested ladder on the holdout.
    rd = datasets.load_region(region)
    order = ["pollutants_only", "pollutants_weather", "no_fire"]
    rows = []
    for fs in order:
        X, y, d, cols = rd.Xy(feature_set=fs, target=PRIMARY_TARGET)
        y = y.astype(int)
        tr, te = splits.time_masks(d, splits.BEIJING_TEST_START)
        clf = models.make_classifier(model_name)
        clf.fit(X[tr], y[tr])
        yp = clf.predict(X[te]).astype(int)
        met = evaluate.alert_metrics(y[te].values, yp, _alert_from_proba(clf, X[te]))
        rows.append({"feature_set": fs, "n_features": len(cols),
                     "alert_f1": met["alert_f1"], "alert_recall": met["alert_recall"],
                     "pr_auc": met.get("pr_auc", np.nan)})
    df = pd.DataFrame(rows)
    df["marginal_f1"] = df["alert_f1"].diff().fillna(df["alert_f1"])
    df.to_csv(config.TABLES / "ablation.csv", index=False)
    (config.TABLES / "ablation.md").write_text(df.round(3).to_markdown(index=False))
    _plot_ablation(df, region)
    return df


def save_best_sf(feature_set="no_fire", model_name="gb"):
    """Fit best model on all SF data before the test year, calibrate it on
    rolling-origin out-of-fold scores, pick stakeholder thresholds, save."""
    from .run_events import MIN_TRAIN, OOF_START, STEP_DAYS  # only the constants

    rd = datasets.load_region("SanFrancisco")
    X, y, d, cols = rd.Xy(feature_set=feature_set, target=PRIMARY_TARGET)
    y = y.astype(int)
    dates = pd.to_datetime(pd.Series(np.asarray(d)))
    before_test = (dates < splits.SF_TEST_START).to_numpy()

    # The SF val window (2022-07..12) has no USG+ days, so an isotonic fit on it
    # maps everything to 0. Instead, backtest the same binary model with a
    # rolling origin and calibrate on those out-of-fold scores (pre-2023 only).
    oof_idx, oof_score = [], []
    for tr_idx, te_idx in splits.rolling_origin(d, OOF_START, STEP_DAYS, MIN_TRAIN):
        te_idx = te_idx[before_test[te_idx]]
        if len(te_idx) == 0:
            continue
        fold_clf = models.make_classifier(model_name)
        fold_clf.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof_idx.append(te_idx)
        oof_score.append(_alert_from_proba(fold_clf, X.iloc[te_idx]))
    oof_idx = np.concatenate(oof_idx)
    oof_score = np.concatenate(oof_score)
    oof_y = y.iloc[oof_idx].values
    n_pos = int(oof_y.sum())

    cal = alerting.Calibrator("isotonic").fit(oof_score, oof_y)
    cal_oof = cal.transform(oof_score)
    # Cost-optimal operating thresholds per stakeholder, on calibrated OOF scores.
    thresholds = {}
    for who, c in alerting.STAKEHOLDER_COST.items():
        t, _ = alerting.best_threshold_for_cost(oof_y, cal_oof, c)
        thresholds[who] = {"cost_ratio": c, "threshold": round(float(t), 4)}

    # final model: train + val (everything before the test year)
    clf = models.make_classifier(model_name)
    clf.fit(X[before_test], y[before_test])
    joblib.dump(clf, config.MODELS_DIR / "best_sf.joblib")
    joblib.dump(cal, config.MODELS_DIR / "calibrator_sf.joblib")
    (config.MODELS_DIR / "feature_cols.json").write_text(json.dumps({
        "feature_set": feature_set, "model": model_name, "columns": cols,
        "target": PRIMARY_TARGET, "thresholds": thresholds,
        "default_stakeholder": "School district",
        "calibration": "isotonic on rolling-origin OOF scores 2018-09..2022-12",
        "n_calibration_positives": n_pos,
    }, indent=2))
    print(f"Saved best SF model ({model_name}, {feature_set}, {len(cols)} features)")
    print(f"Calibration: {len(oof_y)} OOF days, {n_pos} positive (USG+) days")
    for who, v in thresholds.items():
        print(f"  {who:<24s} cost ratio {v['cost_ratio']:>2}  threshold {v['threshold']}")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _plot_pr_curves(pr_curves, region):
    from sklearn.metrics import precision_recall_curve
    viz.set_style()
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (yt, sc) in pr_curves.items():
        if len(np.unique(yt)) < 2:
            continue
        p, r, _ = precision_recall_curve(yt, sc)
        ax.plot(r, p, label=name)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(f"Alert PR curves — {region}")
    ax.legend()
    viz.save(fig, f"pr_curves_{region}")


def _plot_model_bars(df):
    viz.set_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    piv = df.pivot(index="model", columns="region", values="alert_f1")
    piv.plot(kind="bar", ax=ax)
    ax.set_ylabel("Alert F1 (USG+)"); ax.set_title("Model comparison — next-day alert F1")
    ax.set_ylim(0, 1)
    viz.save(fig, "model_bars")


def _plot_confusion(cm, region, model):
    import seaborn as sns
    viz.set_style()
    fig, ax = plt.subplots(figsize=(7, 6))
    labels = [c.replace(" for Sensitive Groups", "\n(USG)") for c in aqi.CATEGORIES]
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=labels, yticklabels=labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Next-day AQI confusion — {region} ({model})")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
    viz.save(fig, f"confusion_{region}_{model}")


def _plot_ablation(df, region):
    viz.set_style()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(df["feature_set"], df["alert_f1"], color="#2980b9")
    for i, v in enumerate(df["alert_f1"]):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center")
    ax.set_ylabel("Alert F1"); ax.set_ylim(0, 1)
    ax.set_title(f"Feature ablation (marginal gain) — {region}")
    viz.save(fig, f"ablation_{region}")


def main():
    config.set_global_seed()
    print("Baselines ..."); print(run_baselines().round(3).to_string(index=False))
    print("\nModels ..."); print(run_models().round(3).to_string(index=False))
    print("\nMulti-class confusion (SF, Beijing) ...")
    run_multiclass_and_confusion("SanFrancisco", model_name="gb")
    run_multiclass_and_confusion("Beijing", model_name="gb")
    print("\nRegression ..."); print(run_regression().round(2).to_string(index=False))
    print("\nAblation ..."); print(run_ablation().round(3).to_string(index=False))
    save_best_sf()


if __name__ == "__main__":
    main()
