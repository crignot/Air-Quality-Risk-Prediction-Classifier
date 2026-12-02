"""Phase 5b runner: quantifying the marginal value of each feature family for
San-Francisco next-day wildfire-smoke alerting, with the NASA FIRMS wildfire
features as the top rung of the ladder.

Why this runner exists
-----------------------
SF "unhealthy" days are extremely rare and all fall in the 2018 Camp Fire and
the 2020-2021 wildfire seasons, which lie in the SF *training* span. The fixed
2023-2024 held-out test therefore has only ~1 USG+ day, so the in-region holdout
alert metrics in ``model_comparison`` / ``ablation`` / ``transfer`` are
DEGENERATE (F1 = 0). The honest, non-degenerate SF evaluation is the
**rolling-origin out-of-sample (OOF) backtest** over the whole SF timeline
(``src.run_events._oof_backtest``): every smoke episode is scored as a genuine
forward forecast by a model trained only on prior days.

What it does
------------
Runs that shared OOF backtest for a strictly NESTED feature ladder and reports
non-degenerate OOF alert metrics with bootstrap CIs plus event hit rates:

    a. pm25_only      = PM2.5 lags/rolling + aqi lags + calendar
    b. +copollutants  = a + PM10/NO2/O3/CO/SO2 lags/rolling
    c. +weather       = b + current-day weather + forecast weather
    d. +fire          = c + FIRMS wildfire columns            (SF only)

For every rung we compute OOF ``alert_f1`` / ``recall`` / ``precision`` /
``PR-AUC`` (PR-AUC is threshold-free; F1/recall/precision are reported at the
F1-optimal operating point on the OOF scores, applied identically to every rung
so the marginal comparison is fair), each with a percentile bootstrap CI, plus
the 2018 Camp Fire and Sept-2020 event hit rates. The Sept-2020 hit rate WITHOUT
fire (``+weather`` rung) vs WITH fire (``+fire`` rung) is reported explicitly.

Outputs: results/tables/fire_impact.csv/.md, results/figures/fire_impact.png.

Run:  python -m src.run_fire_impact
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt  # noqa: E402

from . import (alerting, config, datasets, evaluate, viz)  # noqa: E402
from . import run_events  # noqa: E402

MODEL = "gb"
N_BOOT = 1000
RUNG_ORDER = ["pm25_only", "+copollutants", "+weather", "+fire"]


def ladder_cols(rd) -> dict:
    """Build the strictly nested feature ladder from ``meta['groups']``.

    PM2.5 autoregressive features are separated from the co-pollutant ones by
    column-name prefix (``PM2.5*`` vs the rest of the pollutant group).
    """
    g = rd.groups["groups"]
    pollutant = list(g["pollutant"])
    pm25 = [c for c in pollutant if c.startswith("PM2.5")]
    copoll = [c for c in pollutant if not c.startswith("PM2.5")]
    aqi_cols = list(g["aqi"])
    calendar = list(g["calendar"])
    weather = list(g["weather"]) + list(g["forecast_weather"])
    fire = list(g["fire"])

    rungs = {}
    rungs["pm25_only"] = pm25 + aqi_cols + calendar
    rungs["+copollutants"] = rungs["pm25_only"] + copoll
    rungs["+weather"] = rungs["+copollutants"] + weather
    if fire:  # SF only
        rungs["+fire"] = rungs["+weather"] + fire
    return rungs


def _f1_opt_threshold(y_true, y_score) -> float:
    """Threshold maximising F1 on the OOF scores (applied equally to all rungs)."""
    sweep = alerting.sweep_thresholds(y_true, y_score)
    p = sweep["precision"].to_numpy()
    r = sweep["recall"].to_numpy()
    denom = p + r
    f1 = np.where(denom > 0, 2 * p * r / np.where(denom > 0, denom, 1.0), 0.0)
    return float(sweep["threshold"].iloc[int(np.argmax(f1))])


def _event_hit(ev: pd.DataFrame, year: int):
    sub = ev[ev["start"].astype(str).str.startswith(str(year))]
    if not len(sub):
        return np.nan
    v = sub["hit_rate"].iloc[0]
    return float(v) if v is not None and v == v else np.nan


def fire_impact_table(rd=None, n_boot: int = N_BOOT, save: bool = True):
    if rd is None:
        rd = datasets.load_region("SanFrancisco")
    rungs = ladder_cols(rd)
    episodes = run_events.detect_episodes(rd)

    rows, oofs = [], {}
    for name in RUNG_ORDER:
        if name not in rungs:
            continue
        cols = rungs[name]
        oof = run_events._oof_backtest(rd, cols, model_name=MODEL)
        oofs[name] = oof

        yt = oof["y_usg"].astype(int).to_numpy()
        sc = oof["alert_score"].to_numpy()
        thr = _f1_opt_threshold(yt, sc)
        yp = (sc >= thr).astype(int)
        met = evaluate.alert_metrics(yt, yp, sc)
        f1, f1lo, f1hi = evaluate.bootstrap_ci(yt, yp, "alert_f1", n_boot=n_boot)
        rc, rclo, rchi = evaluate.bootstrap_ci(yt, yp, "alert_recall", n_boot=n_boot)

        ev = run_events.score_events(oof, episodes, thr, save=False)
        rows.append({
            "rung": name,
            "n_features": len(cols),
            "n_oof_days": int(len(oof)),
            "n_pos": int(met["n_pos"]),
            "threshold": round(thr, 3),
            "alert_f1": met["alert_f1"], "f1_lo": f1lo, "f1_hi": f1hi,
            "alert_recall": met["alert_recall"], "recall_lo": rclo, "recall_hi": rchi,
            "alert_precision": met["alert_precision"],
            "pr_auc": met.get("pr_auc", np.nan),
            "event2018_hit": _event_hit(ev, 2018),
            "event2020_hit": _event_hit(ev, 2020),
        })

    df = pd.DataFrame(rows)
    df["marginal_f1"] = df["alert_f1"].diff().fillna(df["alert_f1"])
    df["marginal_pr_auc"] = df["pr_auc"].diff().fillna(df["pr_auc"])

    if save:
        df.to_csv(config.TABLES / "fire_impact.csv", index=False)
        hdr = (
            "<!-- SF rare-event performance is measured on the rolling-origin OOF "
            "backtest (whole SF timeline), NOT the 2023-24 holdout, which has only "
            "~1 USG+ day and is degenerate. PR-AUC is threshold-free; F1/recall/"
            "precision are at the F1-optimal OOF operating point, applied identically "
            "to every rung. -->\n\n"
        )
        (config.TABLES / "fire_impact.md").write_text(hdr + df.round(3).to_markdown(index=False))
        _plot(df)

        # Explicit Sept-2020 with vs without fire.
        if {"+weather", "+fire"}.issubset(set(df["rung"])):
            nofire = df[df.rung == "+weather"]["event2020_hit"].iloc[0]
            withfire = df[df.rung == "+fire"]["event2020_hit"].iloc[0]
            print(f"Sept-2020 event hit rate — without fire (+weather): {nofire:.3f} "
                  f"| with fire (+fire): {withfire:.3f}")

    return df, oofs


def _plot(df: pd.DataFrame):
    viz.set_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: F1 (with bootstrap CI) and PR-AUC across the ladder.
    ax = axes[0]
    x = np.arange(len(df))
    w = 0.38
    f1 = df["alert_f1"].to_numpy()
    f1_err = np.vstack([f1 - df["f1_lo"].to_numpy(), df["f1_hi"].to_numpy() - f1])
    f1_err = np.clip(f1_err, 0, None)
    ax.bar(x - w / 2, f1, w, yerr=f1_err, capsize=4, color="#e67e22",
           label="alert F1 (95% CI)")
    ax.bar(x + w / 2, df["pr_auc"], w, color="#2980b9", label="PR-AUC")
    ax.set_xticks(x)
    ax.set_xticklabels(df["rung"], rotation=20, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_title("SF OOF alert performance along the feature ladder")
    ax.legend()
    for xi, (a, b) in enumerate(zip(f1, df["pr_auc"])):
        ax.text(xi - w / 2, a + 0.02, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(xi + w / 2, b + 0.02, f"{b:.2f}", ha="center", fontsize=8)

    # Right: event hit rates across the ladder (highlights the fire gain).
    ax2 = axes[1]
    ax2.plot(df["rung"], df["event2018_hit"], "o-", color="#8e44ad",
             label="2018 Camp Fire")
    ax2.plot(df["rung"], df["event2020_hit"], "s-", color="#e74c3c",
             label="Sept-2020 fires")
    ax2.set_ylabel("Event hit rate (OOF)")
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Smoke-event hit rate — fire features help Sept-2020")
    ax2.tick_params(axis="x", rotation=20)
    ax2.legend()
    fig.suptitle("Marginal value of each feature family (San Francisco)",
                 fontweight="bold")
    viz.save(fig, "fire_impact")


def run():
    config.set_global_seed()
    rd = datasets.load_region("SanFrancisco")
    df, _ = fire_impact_table(rd)
    print(df.round(3).to_string(index=False))
    return df


if __name__ == "__main__":
    run()
