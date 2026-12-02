"""Canonical **time-based** splits for the cross-regional forecasting project.

We NEVER split randomly: the task is next-day forecasting, so every split is a
calendar cut where the test period lies strictly in the future of the training
period.

Canonical boundaries (Phase 2; documented in DECISIONS.md)
----------------------------------------------------------
Beijing (4 full years, 2013-03-01 .. 2017-02-28):
    train = 2013-03-01 .. 2016-02-29   (first 3 years)
    test  = 2016-03-01 .. 2017-02-28   (final 12 months)

San Francisco (2018-01-01 .. 2024-12-31):
    train = 2018-01-01 .. 2022-12-31   (first 5 years)
    test  = 2023-01-01 .. 2024-12-31   (final 2 years, held out)

The SF test window (2023-2024) is the single, fixed, forward-in-time held-out
period reused by every later cross-regional-transfer phase. It contains almost
no unhealthy days (verified: 1 USG+ day), so in-region alert F1 on this slice
is degenerate. The project's real San Francisco evaluation is the rolling-origin
out-of-sample backtest in ``src/run_events.py`` and ``src/run_fire_impact.py``,
which scores the 2018 and 2020 smoke events without leaking future data.
A validation slice is carved from the END of the training span (never from the
test period) for later calibration / threshold tuning.

For hyper-parameter tuning we only ever use ``TimeSeriesSplit`` *within the
training portion*. Rolling-origin folds produce genuinely out-of-sample
predictions (each fold trains on the past, predicts the next block).
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

# ---------------------------------------------------------------------------
# Canonical cut points
# ---------------------------------------------------------------------------
BEIJING_TRAIN_START = pd.Timestamp("2013-03-01")
BEIJING_TEST_START = pd.Timestamp("2016-03-01")
BEIJING_TEST_END = pd.Timestamp("2017-02-28")

SF_TRAIN_START = pd.Timestamp("2018-01-01")
SF_TEST_START = pd.Timestamp("2023-01-01")
SF_TEST_END = pd.Timestamp("2024-12-31")

# Validation slice carved from the END of the training span (for later
# calibration / threshold tuning). Last 6 months of each region's train span.
# These never overlap the test period.
SF_VAL_START = pd.Timestamp("2022-07-01")
BEIJING_VAL_START = pd.Timestamp("2015-09-01")

SPLIT_SPEC = {
    "Beijing": {
        "train_start": BEIJING_TRAIN_START,
        "test_start": BEIJING_TEST_START,
        "test_end": BEIJING_TEST_END,
        "val_start": BEIJING_VAL_START,
    },
    "SanFrancisco": {
        "train_start": SF_TRAIN_START,
        "test_start": SF_TEST_START,
        "test_end": SF_TEST_END,
        "val_start": SF_VAL_START,
    },
}


def _normalize_region(region: str) -> str:
    r = region.strip().lower().replace(" ", "").replace("_", "")
    if r in ("beijing", "bj"):
        return "Beijing"
    if r in ("sanfrancisco", "sf"):
        return "SanFrancisco"
    raise ValueError(f"unknown region {region!r}")


def _dates_of(df) -> pd.Series:
    """Extract a datetime Series from a frame (date column or DatetimeIndex)."""
    if isinstance(df, (pd.Series, pd.Index, np.ndarray, list)):
        return pd.to_datetime(pd.Series(np.asarray(df)))
    if "date" in df.columns:
        return pd.to_datetime(df["date"])
    if isinstance(df.index, pd.DatetimeIndex):
        return pd.Series(df.index, index=df.index)
    raise ValueError("frame has neither a 'date' column nor a DatetimeIndex")


# ---------------------------------------------------------------------------
# Primary API
# ---------------------------------------------------------------------------
def time_split(df, region: str) -> dict:
    """Return the canonical train/val/test split for ``region``.

    The result is a dict with boolean masks (aligned to the row order of
    ``df``), the date-bounded sub-frames, and the resolved boundary timestamps::

        {
          "region", "train_mask", "val_mask", "test_mask",
          "train", "val", "test",            # sub-frames
          "bounds": {train_start, val_start, test_start, test_end},
        }

    ``train`` includes the validation slice (val is a *subset* carved from the
    end of train, for convenience); ``train_mask`` and ``val_mask`` are disjoint
    so callers that want a pure train (excluding val) can use
    ``train_mask & ~val_mask``.
    """
    region = _normalize_region(region)
    spec = SPLIT_SPEC[region]
    d = _dates_of(df).reset_index(drop=True)

    train_mask = (d >= spec["train_start"]) & (d < spec["test_start"])
    test_mask = (d >= spec["test_start"]) & (d <= spec["test_end"])
    val_mask = (d >= spec["val_start"]) & (d < spec["test_start"])

    train_mask = train_mask.to_numpy()
    val_mask = val_mask.to_numpy()
    test_mask = test_mask.to_numpy()

    def _sub(mask):
        if isinstance(df, (pd.Series, pd.Index, np.ndarray, list)):
            return np.asarray(df)[mask]
        return df.loc[mask]

    return {
        "region": region,
        "train_mask": train_mask,
        "val_mask": val_mask,
        "test_mask": test_mask,
        "train": _sub(train_mask),
        "val": _sub(val_mask),
        "test": _sub(test_mask),
        "bounds": {
            "train_start": spec["train_start"],
            "val_start": spec["val_start"],
            "test_start": spec["test_start"],
            "test_end": spec["test_end"],
        },
    }


def carve_validation(df, region: str):
    """Carve a validation slice from the END of the training span.

    Returns ``(train_core_mask, val_mask)`` boolean arrays that are disjoint and
    together cover the whole training period. The test period is never touched.
    """
    sp = time_split(df, region)
    val_mask = sp["val_mask"]
    train_core_mask = sp["train_mask"] & (~val_mask)
    return train_core_mask, val_mask


def timeseries_cv(n_splits: int = 5, **kwargs) -> TimeSeriesSplit:
    """sklearn ``TimeSeriesSplit`` for hyper-parameter tuning.

    Intended to be applied to the **training portion only** (never the test
    set), so that tuning stays strictly out-of-sample in time.
    """
    return TimeSeriesSplit(n_splits=n_splits, **kwargs)


def rolling_origin_folds(
    df,
    test_start,
    step_days: int = 90,
    min_train_days: int = 365,
    expanding: bool = True,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(train_idx, test_idx)`` rolling-origin folds for OOF backtesting.

    Starting at ``test_start``, each fold predicts the next ``step_days`` days,
    trained on everything before the fold window (``expanding``) or on a fixed
    ``min_train_days`` window (``expanding=False``). Indices are positional into
    ``df`` (row order preserved).
    """
    d = _dates_of(df).reset_index(drop=True)
    idx = np.arange(len(d))
    cur = pd.Timestamp(test_start)
    end = d.max()
    while cur <= end:
        nxt = cur + pd.Timedelta(days=step_days)
        if expanding:
            train_idx = idx[(d < cur).to_numpy()]
        else:
            lo = cur - pd.Timedelta(days=min_train_days)
            train_idx = idx[((d >= lo) & (d < cur)).to_numpy()]
        test_idx = idx[((d >= cur) & (d < nxt)).to_numpy()]
        if len(train_idx) >= min_train_days and len(test_idx) > 0:
            yield train_idx, test_idx
        cur = nxt


# ---------------------------------------------------------------------------
# Backward-compatible shims (used by later-phase runners)
# ---------------------------------------------------------------------------
def time_masks(dates, test_start, val_start=None):
    """Return boolean masks (train, [val], test) by calendar time.

    Legacy helper retained for later-phase modules. ``train`` excludes ``val``
    when ``val_start`` is given.
    """
    d = pd.to_datetime(pd.Series(np.asarray(dates)).reset_index(drop=True))
    test = (d >= pd.Timestamp(test_start)).to_numpy()
    if val_start is not None:
        val = ((d >= pd.Timestamp(val_start)) & (~pd.Series(test))).to_numpy()
        train = (d < pd.Timestamp(val_start)).to_numpy()
        return train, val, test
    return (~test), test


def ts_cv(n_splits: int = 4) -> TimeSeriesSplit:
    return TimeSeriesSplit(n_splits=n_splits)


def rolling_origin(dates, start_test, step_days: int = 90, min_train_days: int = 365):
    """Legacy alias for :func:`rolling_origin_folds` over a date Series."""
    yield from rolling_origin_folds(
        pd.DataFrame({"date": pd.to_datetime(pd.Series(np.asarray(dates)))}),
        start_test,
        step_days=step_days,
        min_train_days=min_train_days,
    )
