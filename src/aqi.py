"""One consistent AQI definition for the whole project.

We use the **EPA 2024-revised PM2.5 24-hour breakpoint table** (effective
May 6, 2024), the same table shipped in the repo's ``aqi_breakpoints.csv``
(``PM2.5 - Local Conditions``, ``24 HOUR``). We apply this single table to
*every* region and *every* year so that the AQI label is defined identically
for Beijing (2013-2017) and San Francisco (2018-2024).

Why the 2024 table (not the pre-2024 one)?
  * It is the current regulatory standard, so alerts match what agencies issue
    today.
  * It is stricter at the low end (Good tops out at 9.0 µg/m3 rather than
    12.0), which *increases* the count of rare "unhealthy" days slightly and
    makes the forecasting task a little harder/more useful -- we document this.
  * Using one table everywhere removes region/year as a confound in the
    cross-regional transfer experiment.

The label is a deterministic function of PM2.5, which is exactly why the
original *same-day* KNN was trivial. Here the label is always for day *t+1*
and the features come from days <= t, so the task is genuine forecasting.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import numpy as np
import pandas as pd

from . import config

# Ordinal category order (low -> high risk).
CATEGORIES = [
    "Good",
    "Moderate",
    "Unhealthy for Sensitive Groups",
    "Unhealthy",
    "Very Unhealthy",
    "Hazardous",
]
CAT_TO_ORD = {c: i for i, c in enumerate(CATEGORIES)}
ORD_TO_CAT = {i: c for i, c in enumerate(CATEGORIES)}

# Alert thresholds on the ordinal scale.
ALERT_USG = CAT_TO_ORD["Unhealthy for Sensitive Groups"]  # >= USG  (AQI >= 101)
ALERT_UNHEALTHY = CAT_TO_ORD["Unhealthy"]                 # >= Unhealthy (AQI >= 151)

# Map the breakpoint-file category spellings onto our canonical names.
_CSV_CAT_MAP = {
    "GOOD": "Good",
    "MODERATE": "Moderate",
    "UNHEALTHY FOR SENSITIVE": "Unhealthy for Sensitive Groups",
    "UNHEALTHY": "Unhealthy",
    "VERY UNHEALTHY": "Very Unhealthy",
    "HAZARDOUS": "Hazardous",
}


@lru_cache(maxsize=1)
def pm25_breakpoints() -> pd.DataFrame:
    """Return the PM2.5 24-hour breakpoint table used everywhere.

    Columns: category, ord, aqi_lo, aqi_hi, c_lo, c_hi (concentration in
    ug/m3). Sorted ascending by concentration.
    """
    df = pd.read_csv(config.AQI_BREAKPOINTS_CSV)
    df.columns = [c.strip() for c in df.columns]
    mask = (df["Parameter"] == "PM2.5 - Local Conditions") & (
        df["Duration Description"].str.strip() == "24 HOUR"
    )
    sub = df[mask].copy()
    sub["category"] = sub["AQI Category"].str.strip().str.upper().map(_CSV_CAT_MAP)
    sub = sub.dropna(subset=["category"])
    # Collapse the two Hazardous rows (301-500 and 501-999) into a single open
    # top segment so the piecewise map is continuous and monotone.
    rows = []
    for cat in CATEGORIES:
        seg = sub[sub["category"] == cat]
        if seg.empty:
            continue
        rows.append(
            {
                "category": cat,
                "ord": CAT_TO_ORD[cat],
                "aqi_lo": float(seg["Low AQI"].min()),
                "aqi_hi": float(seg["High AQI"].max()),
                "c_lo": float(seg["Low Breakpoint"].min()),
                "c_hi": float(seg["High Breakpoint"].max()),
            }
        )
    out = pd.DataFrame(rows).sort_values("c_lo").reset_index(drop=True)
    return out


def pm25_to_category(pm25: float | Iterable) -> "pd.Series | str":
    """Map a PM2.5 concentration (ug/m3, 24h mean) to an AQI *category*."""
    bp = pm25_breakpoints()
    edges = bp["c_lo"].to_numpy()  # lower edges, ascending

    def _one(x: float) -> str | float:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return np.nan
        x = max(x, 0.0)
        idx = np.searchsorted(edges, x, side="right") - 1
        idx = int(np.clip(idx, 0, len(bp) - 1))
        return bp.loc[idx, "category"]

    if np.isscalar(pm25):
        return _one(float(pm25))
    s = pd.Series(list(pm25))
    return s.map(lambda v: _one(float(v)) if pd.notna(v) else np.nan)


def pm25_to_aqi(pm25: float | Iterable) -> "pd.Series | float":
    """EPA piecewise-linear AQI index from a 24h PM2.5 mean (ug/m3).

    Concentration truncated to 0.1 ug/m3 per EPA convention.
    """
    bp = pm25_breakpoints()

    def _one(x: float) -> float:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return np.nan
        c = np.floor(max(x, 0.0) * 10) / 10.0  # truncate to 0.1
        for _, r in bp.iterrows():
            if c <= r["c_hi"]:
                clo, chi = r["c_lo"], r["c_hi"]
                ilo, ihi = r["aqi_lo"], r["aqi_hi"]
                if chi == clo:
                    return float(ihi)
                return float((ihi - ilo) / (chi - clo) * (c - clo) + ilo)
        # Above the top finite breakpoint: cap at the top AQI value.
        return float(bp["aqi_hi"].max())

    if np.isscalar(pm25):
        return _one(float(pm25))
    s = pd.Series(list(pm25))
    return s.map(lambda v: _one(float(v)) if pd.notna(v) else np.nan)


def category_to_ord(cat: "pd.Series | str"):
    if isinstance(cat, str):
        return CAT_TO_ORD.get(cat, np.nan)
    return pd.Series(cat).map(CAT_TO_ORD)


def ord_to_alert(ord_series, threshold: int = ALERT_USG):
    """Binary alert = 1 if ordinal category >= threshold."""
    return (pd.Series(ord_series) >= threshold).astype(int)
