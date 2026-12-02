"""Evaluation metrics and bootstrap confidence intervals.

Covers the multi-class AQI task, the binary alert task, the regression target,
and ordinal-aware error (off-by-one category rate). Bootstrap CIs are provided
for F1/recall so the honesty requirement on rare classes is met.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, mean_absolute_error,
                             mean_squared_error, precision_recall_fscore_support,
                             recall_score)

from . import aqi

RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# Point metrics
# ---------------------------------------------------------------------------
def multiclass_metrics(y_true, y_pred, labels=None) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if labels is None:
        labels = list(range(len(aqi.CATEGORIES)))
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    out = {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels,
                                   average="macro", zero_division=0)),
        "off_by_one_rate": float(np.mean(np.abs(y_true - y_pred) >= 2)),  # >1 cat off
        "within_one_rate": float(np.mean(np.abs(y_true - y_pred) <= 1)),
        "mae_ordinal": float(np.mean(np.abs(y_true - y_pred))),
    }
    for i, lab in enumerate(labels):
        out[f"precision_{lab}"] = float(p[i])
        out[f"recall_{lab}"] = float(r[i])
        out[f"f1_{lab}"] = float(f[i])
        out[f"support_{lab}"] = int(s[i])
    return out


def alert_metrics(y_true, y_pred, y_score=None) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    out = {
        "alert_precision": float(p[1]),
        "alert_recall": float(r[1]),
        "alert_f1": float(f[1]),
        "false_alarm_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n_pos": int(y_true.sum()),
    }
    if y_score is not None and len(np.unique(y_true)) > 1:
        out["pr_auc"] = float(average_precision_score(y_true, y_score))
    return out


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    m = ~(np.isnan(y_true) | np.isnan(y_pred))
    return {
        "mae": float(mean_absolute_error(y_true[m], y_pred[m])),
        "rmse": float(np.sqrt(mean_squared_error(y_true[m], y_pred[m]))),
        "n": int(m.sum()),
    }


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------
def bootstrap_ci(y_true, y_pred, metric: str = "alert_recall",
                 n_boot: int = 1000, alpha: float = 0.05, seed: int = 42):
    """Percentile bootstrap CI for a scalar metric over resampled days."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_pred[idx]
        vals.append(_scalar_metric(yt, yp, metric))
    vals = np.array([v for v in vals if not np.isnan(v)])
    if len(vals) == 0:
        return (np.nan, np.nan, np.nan)
    point = _scalar_metric(y_true, y_pred, metric)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


def _scalar_metric(y_true, y_pred, metric):
    if metric == "alert_recall":
        return recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    if metric == "alert_f1":
        return f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    if metric == "macro_f1":
        return f1_score(y_true, y_pred, average="macro", zero_division=0)
    if metric == "accuracy":
        return float((y_true == y_pred).mean())
    raise ValueError(metric)


def confusion(y_true, y_pred, labels=None):
    if labels is None:
        labels = list(range(len(aqi.CATEGORIES)))
    return confusion_matrix(y_true, y_pred, labels=labels)


def class_counts(y, name="") -> pd.Series:
    s = pd.Series(np.asarray(y, dtype=int)).value_counts().sort_index()
    s.index = [aqi.ORD_TO_CAT.get(i, i) for i in s.index]
    s.name = name or "count"
    return s
