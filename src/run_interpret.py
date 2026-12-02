"""Phase 6 runner: interpretability and data mining.

  * SHAP on the best tree model (XGBoost) for Beijing vs San Francisco; compare
    top drivers.
  * Regime discovery with k-means and GMM (k chosen by silhouette / BIC), PCA
    visualization, heuristic regime labels, and per-regime alert error.
  * Isolation-Forest anomaly view of extreme days vs detected smoke episodes.
  * Error analysis by season and by category transition (onset detection).

Run:  python -m src.run_interpret   (requires results/tables/oof_sf.csv from run_events)
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt  # noqa: E402

from . import (aqi, alerting, cluster, config, datasets, evaluate,  # noqa: E402
               models, splits, viz)

FEATURE_SET = "no_fire"


def _operating_threshold(oof, cost_ratio=5):
    """Cost-optimal alert threshold chosen on the OOF validation period."""
    val = oof[oof["date"] < splits.SF_TEST_START]
    t, _ = alerting.best_threshold_for_cost(val["y_usg"].values,
                                            val["alert_score"].values, cost_ratio)
    return t


def _season(dt):
    m = pd.to_datetime(dt).month
    return {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
            6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}[m]


def run_shap(region, n_sample=400):
    import shap
    rd = datasets.load_region(region)
    X, y, d, cols = rd.Xy(feature_set=FEATURE_SET, target="y_usg")
    y = y.astype(int)
    if region == "SanFrancisco":
        tr, va, te = splits.time_masks(d, splits.SF_TEST_START, splits.SF_VAL_START)
    else:
        tr, te = splits.time_masks(d, splits.BEIJING_TEST_START)
    clf = models.make_classifier("gb")
    clf.fit(X[tr], y[tr])
    # Extract fitted estimator + imputed matrix.
    imp = clf.named_steps["impute"]
    est = clf.named_steps["clf"]
    Xt = pd.DataFrame(imp.transform(X[te]), columns=cols)
    samp = Xt.sample(min(n_sample, len(Xt)), random_state=config.RANDOM_SEED)
    try:
        expl = shap.TreeExplainer(est)
        sv = expl.shap_values(samp)
        if isinstance(sv, list):
            sv = sv[-1]
        imp_vals = np.abs(sv).mean(axis=0)
    except Exception as e:
        print(f"SHAP failed ({e!r}); falling back to model feature_importances_")
        imp_vals = getattr(est, "feature_importances_", np.zeros(len(cols)))
    ser = pd.Series(imp_vals, index=cols).sort_values(ascending=False)
    ser.to_csv(config.TABLES / f"shap_importance_{region}.csv")
    _plot_shap_bar(ser.head(15), region)
    return ser


def _plot_shap_bar(ser, region):
    viz.set_style()
    fig, ax = plt.subplots(figsize=(7, 6))
    ser.sort_values().plot(kind="barh", ax=ax, color=viz.REGION_COLORS.get(
        region.replace("SanFrancisco", "SanFrancisco"), "#2980b9"))
    ax.set_xlabel("mean |SHAP| (impact on alert odds)")
    ax.set_title(f"Top next-day-alert drivers — {region}")
    viz.save(fig, f"shap_{region}")


def run_clustering(region="SanFrancisco", k=4):
    rd = datasets.load_region(region)
    daily = rd.daily
    kk = cluster.choose_k_kmeans(cluster._prep(daily)[0])
    gg = cluster.choose_k_gmm(cluster._prep(daily)[0])
    kk.to_csv(config.TABLES / f"cluster_select_kmeans_{region}.csv", index=False)
    gg.to_csv(config.TABLES / f"cluster_select_gmm_{region}.csv", index=False)
    best_k = int(kk.sort_values("silhouette", ascending=False).iloc[0]["k"])
    res = cluster.fit_kmeans(daily, best_k)
    names = cluster.label_regimes(res["centers"])
    labeled = daily[["date"]].copy()
    labeled["regime"] = [names[l] for l in res["labels"]]
    labeled["cluster"] = res["labels"]
    labeled.to_csv(config.TABLES / f"regimes_{region}.csv", index=False)
    res["centers"].round(1).to_csv(config.TABLES / f"regime_centers_{region}.csv")
    _plot_clusters(res, names, daily, region)
    return labeled, res, names, best_k


def per_regime_error(region="SanFrancisco", threshold=0.5):
    oof_path = config.TABLES / "oof_sf.csv"
    reg_path = config.TABLES / f"regimes_{region}.csv"
    if not oof_path.exists() or not reg_path.exists():
        return pd.DataFrame()
    oof = pd.read_csv(oof_path, parse_dates=["date"])
    reg = pd.read_csv(reg_path, parse_dates=["date"])
    m = oof.merge(reg[["date", "regime"]], on="date", how="left")
    m["pred"] = (m["alert_score"] >= threshold).astype(int)
    rows = []
    for regime, g in m.groupby("regime"):
        met = evaluate.alert_metrics(g["y_usg"].astype(int).values, g["pred"].values)
        rows.append({"regime": regime, "n": len(g), "n_pos": met["n_pos"],
                     "recall": round(met["alert_recall"], 3),
                     "precision": round(met["alert_precision"], 3),
                     "false_alarm_rate": round(met["false_alarm_rate"], 3)})
    df = pd.DataFrame(rows)
    df.to_csv(config.TABLES / "per_regime_error.csv", index=False)
    return df


def run_anomaly(region="SanFrancisco"):
    rd = datasets.load_region(region)
    scores, flags = cluster.isolation_forest(rd.daily)
    df = rd.daily[["date", "PM2.5", "aqi_ord"]].copy()
    df["anomaly_score"] = scores
    df["anomaly"] = flags
    df.to_csv(config.TABLES / f"anomaly_{region}.csv", index=False)
    _plot_anomaly(df, region)
    return df


def error_analysis(region="SanFrancisco", threshold=0.5):
    oof_path = config.TABLES / "oof_sf.csv"
    if not oof_path.exists():
        return pd.DataFrame(), pd.DataFrame()
    oof = pd.read_csv(oof_path, parse_dates=["date"])
    oof["pred"] = (oof["alert_score"] >= threshold).astype(int)
    oof["season"] = oof["date"].map(_season)
    by_season = []
    for s, g in oof.groupby("season"):
        met = evaluate.alert_metrics(g["y_usg"].astype(int).values, g["pred"].values)
        by_season.append({"season": s, "n_pos": met["n_pos"],
                          "recall": round(met["alert_recall"], 3),
                          "false_alarm_rate": round(met["false_alarm_rate"], 3)})
    bs = pd.DataFrame(by_season)
    bs.to_csv(config.TABLES / "error_by_season.csv", index=False)

    # Onset detection: days where truth transitions 0 -> 1 (clean -> alert).
    oof_sorted = oof.sort_values("date").reset_index(drop=True)
    prev = oof_sorted["y_usg"].shift(1).fillna(0)
    onsets = oof_sorted[(oof_sorted["y_usg"] == 1) & (prev == 0)]
    onset_recall = (onsets["pred"] == 1).mean() if len(onsets) else np.nan
    trans = pd.DataFrame([{"n_onsets": len(onsets),
                           "onset_detection_recall": round(float(onset_recall), 3)}])
    trans.to_csv(config.TABLES / "onset_detection.csv", index=False)
    return bs, trans


# ---------------------------------------------------------------------------
def _plot_clusters(res, names, daily, region):
    viz.set_style()
    fig, ax = plt.subplots(figsize=(8, 6))
    coords = res["coords"]
    labels = res["labels"]
    for c in np.unique(labels):
        m = labels == c
        ax.scatter(coords[m, 0], coords[m, 1], s=10, alpha=0.5, label=names[c])
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title(f"Air-quality regimes (k-means, PCA) — {region}")
    ax.legend(fontsize=8)
    viz.save(fig, f"regimes_{region}")


def _plot_anomaly(df, region):
    viz.set_style()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(df["date"], df["PM2.5"], color="grey", lw=0.6)
    an = df[df["anomaly"]]
    ax.scatter(an["date"], an["PM2.5"], color="red", s=14, label="Isolation-Forest anomaly")
    ax.set_ylabel("PM2.5 (ug/m3)"); ax.set_title(f"Anomalous days vs PM2.5 — {region}")
    ax.legend()
    viz.save(fig, f"anomaly_{region}")


def run():
    config.set_global_seed()
    print("SHAP (Beijing, SF) ...")
    sb = run_shap("Beijing"); ss = run_shap("SanFrancisco")
    print("  Beijing top5:", list(sb.head(5).index))
    print("  SF top5     :", list(ss.head(5).index))
    print("Clustering ...")
    labeled, res, names, k = run_clustering("SanFrancisco")
    print(f"  chose k={k}; regimes: {sorted(set(names.values()))}")
    oof = pd.read_csv(config.TABLES / "oof_sf.csv", parse_dates=["date"]) \
        if (config.TABLES / "oof_sf.csv").exists() else None
    thr = _operating_threshold(oof) if oof is not None else 0.5
    print(f"Per-regime error (operating threshold={thr:.3f}) ...")
    print(per_regime_error(threshold=thr).to_string(index=False))
    print("Anomaly ..."); run_anomaly()
    print("Error analysis ..."); bs, tr = error_analysis(threshold=thr)
    print(bs.to_string(index=False)); print(tr.to_string(index=False))


if __name__ == "__main__":
    run()
