"""Runner: event-based evaluation, cost-sensitive alerting, calibration.

We generate genuine out-of-sample predictions for the whole SF timeline with a
rolling-origin backtest (each fold trains only on prior days), so every smoke
episode is a forward forecast. From these OOF predictions we:
  * auto-detect smoke episodes from the data (contiguous runs of >= Unhealthy),
  * score named events (hit rate, hits, lead time) using a threshold picked
    only from OOF data that was known before each event started,
  * sweep the decision threshold with an explicit cost ratio and recommend a
    threshold per stakeholder,
  * check calibration (isotonic) on the pre-2023 OOF with leave-one-year-out
    cross-fitting and report reliability + Brier / Brier skill score.

Run:  python -m src.run_events
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt  # noqa: E402

from . import (aqi, alerting, config, datasets, evaluate, features,  # noqa: E402
               models, splits, viz)

FEATURE_SET = "no_fire"
OOF_START = pd.Timestamp("2018-09-01")
STEP_DAYS = 60
MIN_TRAIN = 180


def _oof_backtest(rd, cols, model_name: str = "gb") -> pd.DataFrame:
    """Rolling-origin out-of-sample backtest over the whole SF timeline for an
    arbitrary column list.

    Each fold trains a gradient-boosted multi-class next-day AQI model on all
    prior days and predicts the next ``STEP_DAYS`` block, so every prediction is
    a genuine forward forecast. The alert score is ``P(next-day category >=
    USG)``. Returns the OOF frame (date, y_cat, y_usg, alert_score, pred_cat +
    realized PM2.5/aqi_ord for context). This is the single shared backtest used
    by :func:`oof_predictions`, :mod:`src.run_fire_impact`, and the SF ablation
    so feature-engineering logic is never duplicated.
    """
    Xall, y, d, allcols = rd.Xy(feature_set="all", target="y_cat")
    cols = [c for c in cols if c in Xall.columns]
    X = Xall[cols]
    y = y.astype(int)
    y_usg = (y >= aqi.ALERT_USG).astype(int)

    oof = pd.DataFrame({"date": d.values, "y_cat": y.values, "y_usg": y_usg.values})
    oof["alert_score"] = np.nan
    oof["pred_cat"] = np.nan

    for tr_idx, te_idx in splits.rolling_origin(d, OOF_START, STEP_DAYS, MIN_TRAIN):
        clf = models.make_classifier(model_name)
        clf.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        proba = clf.predict_proba(X.iloc[te_idx])
        classes = np.array(clf.classes_)
        # alert prob = P(category >= USG)
        usg_cols = classes >= aqi.ALERT_USG
        score = proba[:, usg_cols].sum(axis=1) if usg_cols.any() else np.zeros(len(te_idx))
        pred_cat = classes[np.argmax(proba, axis=1)]
        oof.loc[te_idx, "alert_score"] = score
        oof.loc[te_idx, "pred_cat"] = pred_cat
    oof = oof.dropna(subset=["alert_score"]).reset_index(drop=True)
    # attach today's realized PM2.5/category for plotting context
    oof = oof.merge(rd.daily[["date", "PM2.5", "aqi_ord"]], on="date", how="left")
    return oof


def oof_predictions(rd=None, feature_set: str = FEATURE_SET,
                    save: bool = True) -> pd.DataFrame:
    """Shared SF OOF backtest for a named feature set (default ``no_fire``)."""
    if rd is None:
        rd = datasets.load_region("SanFrancisco")
    cols = features.feature_set(rd.groups, feature_set)
    oof = _oof_backtest(rd, cols)
    if save:
        oof.to_csv(config.TABLES / "oof_sf.csv", index=False)
    return oof


def detect_episodes(rd, min_ord=aqi.ALERT_UNHEALTHY, max_gap=2, min_len=2) -> pd.DataFrame:
    """Contiguous runs of days with realized category >= Unhealthy."""
    daily = rd.daily.dropna(subset=["aqi_ord"]).reset_index(drop=True)
    hot = daily["aqi_ord"] >= min_ord
    episodes = []
    i = 0
    dates = daily["date"].to_numpy()
    while i < len(daily):
        if hot.iloc[i]:
            j = i
            gap = 0
            end = i
            k = i
            while k < len(daily):
                if hot.iloc[k]:
                    end = k
                    gap = 0
                else:
                    gap += 1
                    if gap > max_gap:
                        break
                k += 1
            seg = daily.iloc[i:end + 1]
            if (seg["aqi_ord"] >= min_ord).sum() >= min_len:
                episodes.append({
                    "start": pd.Timestamp(dates[i]).date(),
                    "end": pd.Timestamp(dates[end]).date(),
                    "n_days": int(end - i + 1),
                    "peak_pm25": float(seg["PM2.5"].max()),
                    "peak_cat": aqi.ORD_TO_CAT[int(seg["aqi_ord"].max())],
                })
            i = end + 1
        else:
            i += 1
    df = pd.DataFrame(episodes)
    df.to_csv(config.TABLES / "sf_episodes.csv", index=False)
    return df


def forward_threshold(oof, before, cost_ratio=5):
    """Cost-optimal threshold using only OOF rows known before ``before``.

    The label for feature-day t is the category on t+1, so on the day the
    first forecast for ``before`` is made (before - 1) we only know labels for
    feature-days up to before - 2. So we keep rows with date < before - 1 day.
    Returns None if that history has no positive days (can't tune anything).
    """
    before = pd.Timestamp(before)
    hist = oof[oof["date"] < before - pd.Timedelta(days=1)]
    if hist["y_usg"].sum() == 0:
        return None
    t, _ = alerting.best_threshold_for_cost(
        hist["y_usg"].values, hist["alert_score"].values, cost_ratio=cost_ratio)
    return t


def score_events(oof, episodes, threshold, out_name: str = "event_scores",
                 save: bool = True) -> pd.DataFrame:
    """Score each episode. ``threshold`` is a float, or a function
    f(event_start) -> float/None so each event can get its own threshold
    (e.g. one chosen only from data before the event). None -> hit_rate NaN."""
    rows = []
    oof = oof.set_index("date")
    for _, ep in episodes.iterrows():
        start = pd.Timestamp(ep["start"])
        end = pd.Timestamp(ep["end"])
        # next-day alert truth is indexed by the *feature* day (t), event is t+1.
        window = oof.loc[(oof.index >= start - pd.Timedelta(days=1)) &
                         (oof.index <= end)]
        if window.empty:
            continue
        thr = threshold(start) if callable(threshold) else threshold
        pos = window[window["y_usg"] == 1]
        hits, hit, lead = None, np.nan, None
        if thr is not None and len(pos):
            hits = int((pos["alert_score"] >= thr).sum())
            hit = hits / len(pos)
            # lead time: first feature-day in the window whose score crossed
            alerted = window[window["alert_score"] >= thr]
            if len(alerted):
                first_alert = alerted.index.min()
                first_event = pos.index.min() + pd.Timedelta(days=1)  # realized event day
                lead = int((first_event - (first_alert + pd.Timedelta(days=1))).days)
        rows.append({
            "start": ep["start"], "end": ep["end"], "peak_cat": ep["peak_cat"],
            "peak_pm25": round(ep["peak_pm25"], 1),
            "event_days": int(len(pos)),
            "threshold": round(thr, 4) if thr is not None else None,
            "hits": hits,
            "hit_rate": round(hit, 3) if hit == hit else None,
            "lead_days": lead,
            # score summary on the positive days (useful even with no threshold)
            "mean_score": round(float(pos["alert_score"].mean()), 4) if len(pos) else None,
            "max_score": round(float(pos["alert_score"].max()), 4) if len(pos) else None,
        })
    df = pd.DataFrame(rows)
    if len(df):
        # keep counts as whole numbers (blank when there was no threshold)
        df["hits"] = df["hits"].astype("Int64")
        df["lead_days"] = df["lead_days"].astype("Int64")
    if save:
        df.to_csv(config.TABLES / f"{out_name}.csv", index=False)
    return df


def cost_and_calibration(oof):
    val = oof[oof["date"] < splits.SF_TEST_START]
    test = oof[oof["date"] >= splits.SF_TEST_START]

    # Cost sensitivity + per-stakeholder thresholds (chosen on val).
    sens = alerting.cost_sensitivity(val["y_usg"].values, val["alert_score"].values)
    sens.to_csv(config.TABLES / "cost_sensitivity.csv", index=False)
    rec = []
    for who, c in alerting.STAKEHOLDER_COST.items():
        t, _ = alerting.best_threshold_for_cost(val["y_usg"].values, val["alert_score"].values, c)
        # design_* = threshold tuned AND scored on the same pre-2023 OOF, so
        # these are in-sample numbers. fwd_test_* = the 2023-24 slice that was
        # not used to pick t (but it only has 1 positive day).
        yv = (val["alert_score"].values >= t).astype(int)
        mv = evaluate.alert_metrics(val["y_usg"].values.astype(int), yv, val["alert_score"].values)
        yp = (test["alert_score"].values >= t).astype(int)
        mt = evaluate.alert_metrics(test["y_usg"].values.astype(int), yp, test["alert_score"].values)
        rec.append({"stakeholder": who, "cost_ratio": c, "threshold": round(t, 3),
                    "design_recall": round(mv["alert_recall"], 3),
                    "design_precision": round(mv["alert_precision"], 3),
                    "design_far": round(mv["false_alarm_rate"], 3),
                    "fwd_test_recall": round(mt["alert_recall"], 3),
                    "fwd_test_far": round(mt["false_alarm_rate"], 3)})
    rec_df = pd.DataFrame(rec)
    rec_df.to_csv(config.TABLES / "stakeholder_thresholds.csv", index=False)

    cal_df, before, after = calibration_check(val)
    _plot_calibration(before, after, cal_df)
    _plot_cost_curve(sens)
    return rec_df, cal_df


def calibration_check(val):
    """Calibration check on the pre-2023 OOF (the 2023-24 slice has 1 positive
    day, too few to say anything). Leave-one-year-out cross-fitting: for each
    year, fit isotonic on the other pre-2023 years and apply it to that year,
    so no day is calibrated by a model that saw its own label."""
    y = val["y_usg"].values.astype(int)
    raw = val["alert_score"].values.astype(float)
    years = val["date"].dt.year.values
    cal = np.full(len(val), np.nan)
    for yr in np.unique(years):
        tr = years != yr
        c = alerting.Calibrator("isotonic").fit(raw[tr], y[tr])
        cal[~tr] = c.transform(raw[~tr])

    # reference forecast: always predict the pre-2023 base rate (pooled over
    # all years, so if anything this baseline is a bit too easy to match)
    base = np.full(len(y), y.mean())
    b_base = float(np.mean((base - y) ** 2))
    before = alerting.reliability(y, raw)
    after = alerting.reliability(y, cal)
    rows = []
    for name, b in [("raw OOF score", before[2]),
                    ("isotonic, leave-one-year-out", after[2]),
                    ("constant base rate", b_base)]:
        rows.append({"forecast": name,
                     "eval_period": f"{val['date'].min().date()} to {val['date'].max().date()}",
                     "n_days": int(len(y)), "n_pos": int(y.sum()),
                     "base_rate": round(float(y.mean()), 5),
                     "brier": round(b, 5),
                     "brier_skill": round(1 - b / b_base, 4) if b_base > 0 else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(config.TABLES / "calibration_check.csv", index=False)
    return df, before, after


# ---------------------------------------------------------------------------
def _plot_calibration(before, after, cal_df):
    viz.set_style()
    b_base = cal_df["brier"].iloc[2]
    n_pos = int(cal_df["n_pos"].iloc[0])
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="perfect")
    ax.plot(before[0], before[1], "o-", label=f"raw (Brier={before[2]:.4f})")
    ax.plot(after[0], after[1], "s-",
            label=f"isotonic, leave-one-year-out (Brier={after[2]:.4f})")
    ax.plot([], [], " ", label=f"base rate only (Brier={b_base:.4f})")
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency")
    ax.set_title(f"Alert reliability — SF pre-2023 OOF ({n_pos} positive days)")
    ax.legend(fontsize=8)
    viz.save(fig, "calibration")


def _plot_cost_curve(sens):
    viz.set_style()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(sens["cost_ratio"], sens["recall"], "o-", label="recall at cost-opt threshold")
    ax.plot(sens["cost_ratio"], sens["precision"], "s-", label="precision")
    ax.set_xlabel("Cost ratio (missed day : false alarm)")
    ax.set_ylabel("Metric at optimal threshold")
    ax.set_title("Cost-sensitivity of the alert decision"); ax.legend()
    viz.save(fig, "cost_curve")


def _plot_event(oof, start, end, name):
    viz.set_style()
    sub = oof[(oof["date"] >= pd.Timestamp(start) - pd.Timedelta(days=5)) &
              (oof["date"] <= pd.Timestamp(end) + pd.Timedelta(days=5))]
    if sub.empty:
        return
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(sub["date"], sub["aqi_ord"], "o-", color="black", label="actual category (t)")
    ax1.plot(sub["date"], sub["pred_cat"], "x--", color="#e67e22", label="predicted next-day cat")
    ax1.axhline(aqi.ALERT_USG - 0.5, color="red", ls=":", alpha=0.5)
    ax1.set_ylabel("AQI category (ordinal)")
    ax2 = ax1.twinx()
    ax2.plot(sub["date"], sub["alert_score"], color="#2980b9", alpha=0.6, label="alert prob")
    ax2.set_ylabel("P(next-day >= USG)")
    ax1.set_title(f"Event: {name}")
    ax1.legend(loc="upper left", fontsize=8)
    fig.autofmt_xdate()
    viz.save(fig, f"event_{name.replace(' ', '_').replace('/', '-')}")


def run():
    config.set_global_seed()
    rd = datasets.load_region("SanFrancisco")
    print("Generating rolling-origin OOF predictions ...")
    oof = oof_predictions()
    print(f"  OOF days: {len(oof)}, positives: {int(oof['y_usg'].sum())}")
    episodes = detect_episodes(rd)
    print(f"  Detected {len(episodes)} smoke episodes (>= Unhealthy).")
    # Event hit rates at the cost ratio 5 ("School district") threshold, picked
    # only from OOF days known before each event starts (not from the events).
    ev = score_events(oof, episodes, lambda s: forward_threshold(oof, s, cost_ratio=5))
    print("Event hit rates (no_fire feature set):")
    print(ev.to_string(index=False))

    # --- Same events, now WITH the SF-only wildfire (FIRMS) features --------
    # This makes the wildfire signal visible: the Sept-2020 smoke event is the
    # clearest beneficiary. We keep the no_fire run above for a clean comparison.
    print("\nGenerating OOF predictions WITH fire features ...")
    oof_fire = oof_predictions(rd=rd, feature_set="all", save=False)
    oof_fire.to_csv(config.TABLES / "oof_sf_fire.csv", index=False)
    ev_fire = score_events(oof_fire, episodes,
                           lambda s: forward_threshold(oof_fire, s, cost_ratio=5),
                           out_name="event_scores_fire")
    print("Event hit rates (+fire feature set):")
    print(ev_fire.to_string(index=False))

    rec_df, cal_df = cost_and_calibration(oof)
    print("\nStakeholder thresholds:\n", rec_df.to_string(index=False))
    print("\nCalibration check (pre-2023 OOF, leave-one-year-out):")
    print(cal_df.to_string(index=False))
    # Plot the biggest episodes as named events.
    for _, ep in episodes.sort_values("peak_pm25", ascending=False).head(4).iterrows():
        _plot_event(oof, ep["start"], ep["end"], f"{ep['start']}_to_{ep['end']}")
    return oof, episodes, ev


if __name__ == "__main__":
    run()
