"""Phase 4 runner: cross-regional transfer ladder.

Identical SF held-out test (2023-2024, ``no_fire`` feature set, so Beijing and
SF share the same columns) across all arms:
  1. Zero-shot   : train Beijing only -> test SF.
  2. Few-shot    : Beijing + last {1,3,6,12} months of SF, with SF samples
                   up-weighted to parity with Beijing (sample_weight). This is
                   the tree/linear analogue of fine-tuning; documented as such.
  3. Local-only  : train on only the last {1,3,6,12} months of SF.
  4. Full local  : train on all SF training data.

Outputs: results/tables/transfer.csv/.md, results/figures/transfer_curve.png,
plus distribution-shift diagnostics (figures/dist_shift.png).

Run:  python -m src.run_transfer
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt  # noqa: E402

from . import config, datasets, evaluate, models, splits, viz  # noqa: E402

FEATURE_SET = "no_fire"
# Local-data amounts are measured in months *from the start of the SF record*
# (2018-01), so increasing amounts progressively include the Nov-2018 Camp Fire
# smoke event. (Measuring the most-recent months before the 2020 test instead
# gives windows with zero smoke days, since SF smoke is so rare.)
MONTHS = [6, 12, 18, 24, 31]
MODEL = "gb"
N_BOOT = 400


def _common_cols(rd_sf, rd_bj):
    from .features import feature_set
    sf_cols = [c for c in feature_set(rd_sf.groups, FEATURE_SET) if c in rd_sf.feat.columns]
    bj_cols = [c for c in feature_set(rd_bj.groups, FEATURE_SET) if c in rd_bj.feat.columns]
    common = [c for c in sf_cols if c in bj_cols]
    return common


def _frame(rd, cols, target="y_usg"):
    X = rd.feat[cols].copy()
    y = rd.tgt[target].copy()
    d = rd.dates
    mask = y.notna().to_numpy()
    return X[mask].reset_index(drop=True), y[mask].astype(int).reset_index(drop=True), d[mask].reset_index(drop=True)


def _fit_eval(Xtr, ytr, Xte, yte, sample_weight=None):
    clf = models.make_classifier(MODEL)
    if sample_weight is not None:
        clf.fit(Xtr, ytr, clf__sample_weight=sample_weight)
    else:
        clf.fit(Xtr, ytr)
    yp = clf.predict(Xte).astype(int)
    classes = list(clf.classes_)
    score = clf.predict_proba(Xte)[:, classes.index(1)] if 1 in classes else yp.astype(float)
    met = evaluate.alert_metrics(yte.values, yp, score)
    rp, rlo, rhi = evaluate.bootstrap_ci(yte.values, yp, "alert_recall", n_boot=N_BOOT)
    return met, (rlo, rhi)


def run():
    config.set_global_seed()
    rd_sf = datasets.load_region("SanFrancisco")
    rd_bj = datasets.load_region("Beijing")
    cols = _common_cols(rd_sf, rd_bj)
    print(f"Transfer common feature columns: {len(cols)}")

    Xsf, ysf, dsf = _frame(rd_sf, cols)
    Xbj, ybj, dbj = _frame(rd_bj, cols)

    test_mask = (dsf >= splits.SF_TEST_START).to_numpy()
    sf_trainable = (dsf < splits.SF_TEST_START).to_numpy()
    Xte, yte = Xsf[test_mask].reset_index(drop=True), ysf[test_mask].reset_index(drop=True)
    print(f"SF test days: {test_mask.sum()}, positives: {int(yte.sum())}")

    rows = []

    # Arm 1: zero-shot (Beijing only).
    met, ci = _fit_eval(Xbj, ybj, Xte, yte)
    rows.append({"arm": "zero_shot", "months_sf": 0, **_m(met, ci)})

    # Arm 4: full local.
    Xfull = Xsf[sf_trainable].reset_index(drop=True)
    yfull = ysf[sf_trainable].reset_index(drop=True)
    met, ci = _fit_eval(Xfull, yfull, Xte, yte)
    rows.append({"arm": "full_local", "months_sf": 999, **_m(met, ci)})

    # Arms 2 & 3: vary the amount of local SF data, measured forward from the
    # start of the SF record (so larger amounts include the Nov-2018 Camp Fire).
    sf_start = dsf.min()
    cutoff = splits.SF_TEST_START
    for months in MONTHS:
        end = min(sf_start + pd.DateOffset(months=months), cutoff)
        sel = ((dsf >= sf_start) & (dsf < end)).to_numpy()
        Xsf_small, ysf_small = Xsf[sel].reset_index(drop=True), ysf[sel].reset_index(drop=True)
        if len(ysf_small) < 20:
            continue

        # Local-only.
        met, ci = _fit_eval(Xsf_small, ysf_small, Xte, yte)
        rows.append({"arm": "local_only", "months_sf": months, **_m(met, ci)})

        # Few-shot: Beijing + SF-small, SF upweighted to parity with Beijing.
        Xcat = pd.concat([Xbj, Xsf_small], ignore_index=True)
        ycat = pd.concat([ybj, ysf_small], ignore_index=True)
        w_sf = len(Xbj) / max(len(Xsf_small), 1)
        sw = np.concatenate([np.ones(len(Xbj)), np.full(len(Xsf_small), w_sf)])
        met, ci = _fit_eval(Xcat, ycat, Xte, yte, sample_weight=sw)
        rows.append({"arm": "few_shot", "months_sf": months, **_m(met, ci)})

    df = pd.DataFrame(rows)
    df.to_csv(config.TABLES / "transfer.csv", index=False)
    (config.TABLES / "transfer.md").write_text(df.round(3).to_markdown(index=False))
    _plot_curve(df)
    _dist_shift(rd_sf, rd_bj)
    return df


def _m(met, ci):
    return {"alert_f1": met["alert_f1"], "alert_recall": met["alert_recall"],
            "recall_lo": ci[0], "recall_hi": ci[1],
            "alert_precision": met["alert_precision"],
            "false_alarm_rate": met["false_alarm_rate"], "pr_auc": met.get("pr_auc", np.nan)}


def _plot_curve(df):
    viz.set_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, title in [(axes[0], "alert_recall", "Alert recall"),
                              (axes[1], "alert_f1", "Alert F1")]:
        for arm, sub in df[df["arm"].isin(["few_shot", "local_only"])].groupby("arm"):
            sub = sub.sort_values("months_sf")
            ax.plot(sub["months_sf"], sub[metric], marker="o", label=arm)
        zs = df[df["arm"] == "zero_shot"][metric].iloc[0]
        fl = df[df["arm"] == "full_local"][metric].iloc[0]
        ax.axhline(zs, ls="--", color="grey", label="zero-shot (Beijing)")
        ax.axhline(fl, ls=":", color="black", label="full local SF")
        ax.set_xlabel("Months of local SF training data")
        ax.set_ylabel(metric); ax.set_title(title); ax.set_ylim(0, 1)
    axes[0].legend(fontsize=8)
    viz.save(fig, "transfer_curve")


def _dist_shift(rd_sf, rd_bj):
    viz.set_style()
    vars = ["PM2.5", "RH", "WSPM", "TEMP"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, v in zip(axes.ravel(), vars):
        if v in rd_bj.daily:
            ax.hist(rd_bj.daily[v].dropna(), bins=40, alpha=0.5, density=True,
                    label="Beijing", color=viz.REGION_COLORS["Beijing"])
        if v in rd_sf.daily:
            ax.hist(rd_sf.daily[v].dropna(), bins=40, alpha=0.5, density=True,
                    label="San Francisco", color=viz.REGION_COLORS["SanFrancisco"])
        ax.set_title(v); ax.legend(fontsize=8)
    fig.suptitle("Distribution shift: Beijing vs San Francisco", fontweight="bold")
    viz.save(fig, "dist_shift")


if __name__ == "__main__":
    print(run().round(3).to_string(index=False))
