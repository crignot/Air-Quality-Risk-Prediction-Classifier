"""Next-day (t+1) prediction targets built from a processed daily frame.

The frame is assumed to be on a *continuous* daily calendar (one row per
calendar day), so ``shift(-1)`` is exactly "tomorrow". All targets are the
realized day ``t+1`` values; rows whose t+1 is missing (or whose base-day PM2.5
is missing) are dropped by :func:`align_xy`.

Targets
-------
* ``y_cat``            : next-day AQI category ordinal 0..5          (multi-class)
* ``y_alert_usg``      : 1 if next-day category >= USG (AQI >= 101)  (binary)
* ``y_alert_unhealthy``: 1 if next-day category >= Unhealthy(>=151)  (binary)
* ``y_pm25``           : next-day PM2.5 concentration (ug/m3)        (regression)

Legacy aliases ``y_usg`` / ``y_unh`` are kept for later-phase runners.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import aqi


def build_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Return a target frame indexed by ``date`` (DatetimeIndex)."""
    df = df.sort_values("date").reset_index(drop=True)
    dt = pd.to_datetime(df["date"])

    next_ord = df["aqi_ord"].shift(-1)
    next_pm25 = df["PM2.5"].shift(-1)

    out = pd.DataFrame(index=pd.DatetimeIndex(dt, name="date"))
    out["y_pm25"] = next_pm25.to_numpy()
    out["y_cat"] = next_ord.to_numpy()

    usg = (next_ord >= aqi.ALERT_USG).astype("float")
    unh = (next_ord >= aqi.ALERT_UNHEALTHY).astype("float")
    # Preserve NaN where the next day's category is undefined.
    usg[next_ord.isna().to_numpy()] = np.nan
    unh[next_ord.isna().to_numpy()] = np.nan

    out["y_alert_usg"] = usg.to_numpy()
    out["y_alert_unhealthy"] = unh.to_numpy()
    # Legacy aliases.
    out["y_usg"] = out["y_alert_usg"]
    out["y_unh"] = out["y_alert_unhealthy"]
    return out


def align_xy(X: pd.DataFrame, y, base_pm25: pd.Series | None = None):
    """Align a feature matrix and a target, dropping rows with undefined target.

    Drops rows where the target is missing and (when ``base_pm25`` is provided)
    where the base-day PM2.5 is missing, since an undefined base day means the
    autoregressive features are uninformative. Alignment is by the shared
    DatetimeIndex. Returns ``(X_aligned, y_aligned)`` with a common index.
    """
    if isinstance(y, pd.DataFrame):
        raise ValueError("pass a single target Series to align_xy")
    y = pd.Series(y)
    idx = X.index
    y = y.reindex(idx)

    keep = y.notna().to_numpy()
    if base_pm25 is not None:
        bp = pd.Series(np.asarray(base_pm25), index=idx)
        keep = keep & bp.notna().to_numpy()

    return X.loc[keep].copy(), y.loc[keep].copy()
