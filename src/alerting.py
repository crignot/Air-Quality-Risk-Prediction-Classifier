"""Cost-sensitive thresholding and probability calibration for the alert task.

A missed unhealthy day is far costlier than a false alarm. We define an
explicit cost ratio ``c = cost(FN)/cost(FP)`` and choose the decision threshold
that minimises expected cost on a *validation* split, then report a sensitivity
analysis over ``c`` and per-stakeholder recommendations.

Calibration (isotonic or Platt/sigmoid) is always fit on a validation split and
evaluated on test -- never fit on test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_recall_curve


def sweep_thresholds(y_true, y_score, grid=None):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    if grid is None:
        # fine grid plus every observed score, so rare-event scores (which are
        # often tiny) don't all snap to the bottom of a coarse grid
        grid = np.union1d(np.linspace(0.001, 0.999, 999), np.unique(y_score))
    rows = []
    for t in grid:
        yp = (y_score >= t).astype(int)
        tp = int(((y_true == 1) & (yp == 1)).sum())
        fp = int(((y_true == 0) & (yp == 1)).sum())
        fn = int(((y_true == 1) & (yp == 0)).sum())
        tn = int(((y_true == 0) & (yp == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        rows.append({"threshold": t, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "precision": prec, "recall": rec})
    return pd.DataFrame(rows)


def best_threshold_for_cost(y_true, y_score, cost_ratio: float, grid=None):
    """Threshold minimising expected cost = cost_ratio*FN + 1*FP."""
    sweep = sweep_thresholds(y_true, y_score, grid)
    sweep["cost"] = cost_ratio * sweep["fn"] + sweep["fp"]
    best = sweep.sort_values(["cost", "threshold"]).iloc[0]
    return float(best["threshold"]), sweep


def cost_sensitivity(y_true, y_score, ratios=(1, 2, 3, 5, 7, 10, 15, 20)):
    rows = []
    for c in ratios:
        t, sweep = best_threshold_for_cost(y_true, y_score, c)
        at = sweep[np.isclose(sweep["threshold"], t)].iloc[0]
        rows.append({"cost_ratio": c, "threshold": t,
                     "recall": at["recall"], "precision": at["precision"],
                     "fn": int(at["fn"]), "fp": int(at["fp"])})
    return pd.DataFrame(rows)


# Stakeholder-specific cost ratios (missed unhealthy day : false alarm).
STAKEHOLDER_COST = {
    "Individual (sensitive)": 10,       # very cheap to stay indoors
    "School district": 5,               # moderate disruption cost
    "Public health dept": 3,            # advisories carry credibility cost
}


class Calibrator:
    """Isotonic or Platt calibration fit on validation scores."""

    def __init__(self, method: str = "isotonic"):
        self.method = method

    def fit(self, scores, y):
        scores = np.asarray(scores, dtype=float)
        y = np.asarray(y, dtype=int)
        if self.method == "isotonic":
            self.model_ = IsotonicRegression(out_of_bounds="clip")
            self.model_.fit(scores, y)
        else:  # platt / sigmoid
            self.model_ = LogisticRegression()
            self.model_.fit(scores.reshape(-1, 1), y)
        return self

    def transform(self, scores):
        scores = np.asarray(scores, dtype=float)
        if self.method == "isotonic":
            return self.model_.predict(scores)
        return self.model_.predict_proba(scores.reshape(-1, 1))[:, 1]


def reliability(y_true, y_score, n_bins: int = 10):
    frac_pos, mean_pred = calibration_curve(y_true, y_score, n_bins=n_bins,
                                            strategy="quantile")
    brier = brier_score_loss(y_true, y_score)
    return mean_pred, frac_pos, float(brier)
