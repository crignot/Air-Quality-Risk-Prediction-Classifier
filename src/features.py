"""Leakage-safe feature engineering for next-day (t+1) air-quality forecasting.

Golden rule
-----------
The target is day ``t+1``. **Every feature may use only information available by
the end of day ``t``** (i.e. days ``<= t``), with one explicit, clearly-labelled
exception: *forecast weather* (``fc_*``), which uses day ``t+1`` weather and is
only legitimate when a weather forecast is available at inference time
(Open-Meteo provides such forecasts). Forecast-weather columns are gated behind
``include_forecast_weather`` so they can be dropped for a strict no-future
ablation.

Leakage mechanics
-----------------
* Lags use ``.shift(L)`` with ``L >= 1`` -> value at ``t-L``.
* Rolling windows are computed on ``.shift(1)`` **before** rolling, so a rolling
  feature at day ``t`` summarises days ``t-1 .. t-w`` and NEVER includes day
  ``t`` itself. (This is deliberately stricter than necessary and makes the
  leakage test trivial to state.)
* No scaler / imputer / encoder is fit here. NaNs are preserved for the modeling
  pipeline to impute on the training split only. Rows are NOT dropped for NaN
  features here (that happens in :mod:`src.targets` when the TARGET is missing).

Nothing in this module touches the target, so features and targets can be built
independently and aligned afterwards.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
LAGS = [1, 2, 3, 7]
ROLL_WINDOWS = [3, 7]

# Pollutants we build autoregressive features for (skipping all-NaN columns).
LAG_POLLUTANTS = ["PM2.5", "PM10", "NO2", "O3", "CO", "SO2"]
# Rolling stats are built for PM2.5 and the co-pollutants.
ROLL_POLLUTANTS = ["PM2.5", "PM10", "NO2", "O3", "CO", "SO2"]
# AQI index / ordinal are also lagged (they are deterministic functions of
# past PM2.5, so lagging them is leakage-safe and informative).
LAG_AQI = ["aqi", "aqi_ord"]

WEATHER_CURRENT = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM", "RH"]
WEATHER_FORECAST = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM", "RH"]

FIRE_COLS = [
    "fire_count_100km", "fire_count_250km", "fire_count_500km",
    "frp_sum_100km", "frp_sum_250km", "frp_sum_500km",
    "nearest_fire_km", "upwind_fire_250km",
]

# Named feature sets (nested ladder). ``no_fire`` is the cross-region-comparable
# set (both regions have it); fire is San-Francisco-only.
FEATURE_SETS = ("pollutants_only", "pollutants_weather", "all", "no_fire")


def _present(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns and df[col].notna().any()


def _add_lags(df, out, groups, group, col):
    if not _present(df, col):
        return
    s = df[col]
    for L in LAGS:
        name = f"{col}_lag{L}"
        out[name] = s.shift(L)
        groups[group].append(name)


def _add_rolling(df, out, groups, group, col):
    if not _present(df, col):
        return
    # shift(1) BEFORE rolling -> window ends at t-1 (excludes day t).
    s = df[col].shift(1)
    for w in ROLL_WINDOWS:
        m = f"{col}_rollmean{w}"
        x = f"{col}_rollmax{w}"
        out[m] = s.rolling(w, min_periods=1).mean()
        out[x] = s.rolling(w, min_periods=1).max()
        groups[group] += [m, x]


def build_features(
    df: pd.DataFrame,
    region: str | None = None,
    include_forecast_weather: bool = True,
    feature_set: str = "all",
    include_fire: bool | None = None,
):
    """Build the leakage-safe feature matrix for a daily frame.

    Parameters
    ----------
    df : DataFrame
        Processed daily frame on a continuous calendar with a ``date`` column
        and the canonical pollutant/weather columns.
    region : str, optional
        ``"Beijing"`` or ``"SanFrancisco"``. Only used to decide whether fire
        features are considered (SF only) and recorded in ``meta``.
    include_forecast_weather : bool
        If True (default) add ``fc_<var>`` next-day weather columns.
    feature_set : str
        One of :data:`FEATURE_SETS`. Selects which columns are returned in ``X``.
        ``"all"`` returns every built column.
    include_fire : bool, optional
        Legacy override. If None, fire is considered for SF only (and only if
        the fire columns exist and are not all-NaN).

    Returns
    -------
    (X, meta)
        ``X`` : DataFrame indexed by ``date`` (a DatetimeIndex named ``"date"``)
        containing the columns of the requested ``feature_set``. NaNs are
        preserved. ``meta`` : dict with keys ``region``, ``groups``
        (group -> column list), ``feature_sets`` (name -> present column list),
        ``columns`` (all built columns), ``include_forecast_weather`` and
        ``fire_available``.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}, got {feature_set!r}")

    df = df.sort_values("date").reset_index(drop=True)
    dt = pd.to_datetime(df["date"])
    out = pd.DataFrame(index=np.arange(len(df)))

    groups = {
        "pollutant": [], "aqi": [], "calendar": [],
        "weather": [], "forecast_weather": [], "fire": [],
    }

    # ----- Autoregressive pollutant features -----------------------------
    for col in LAG_POLLUTANTS:
        _add_lags(df, out, groups, "pollutant", col)
    for col in ROLL_POLLUTANTS:
        _add_rolling(df, out, groups, "pollutant", col)
    for col in LAG_AQI:
        _add_lags(df, out, groups, "aqi", col)

    # ----- Calendar / seasonality (always safe) --------------------------
    out["dayofweek"] = dt.dt.dayofweek.to_numpy()
    out["month"] = dt.dt.month.to_numpy()
    doy = dt.dt.dayofyear.to_numpy()
    out["dayofyear_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["dayofyear_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["month_sin"] = np.sin(2 * np.pi * dt.dt.month.to_numpy() / 12)
    out["month_cos"] = np.cos(2 * np.pi * dt.dt.month.to_numpy() / 12)
    groups["calendar"] += [
        "dayofweek", "month", "dayofyear_sin", "dayofyear_cos",
        "month_sin", "month_cos",
    ]

    # ----- Weather current day (t) ---------------------------------------
    for col in WEATHER_CURRENT:
        if _present(df, col):
            out[col] = df[col].to_numpy()
            groups["weather"].append(col)
    if _present(df, "WDIR"):
        rad = np.deg2rad(df["WDIR"].to_numpy())
        out["wdir_sin"] = np.sin(rad)
        out["wdir_cos"] = np.cos(rad)
        groups["weather"] += ["wdir_sin", "wdir_cos"]

    # ----- Forecast weather for t+1 (requires inference-time forecast) ----
    if include_forecast_weather:
        for col in WEATHER_FORECAST:
            if _present(df, col):
                name = f"fc_{col}"
                out[name] = df[col].shift(-1)
                groups["forecast_weather"].append(name)
        if _present(df, "WDIR"):
            rad_next = np.deg2rad(df["WDIR"].shift(-1))
            out["fc_wdir_sin"] = np.sin(rad_next)
            out["fc_wdir_cos"] = np.cos(rad_next)
            groups["forecast_weather"] += ["fc_wdir_sin", "fc_wdir_cos"]

    # ----- Fire features (SF only; current day + lag1) -------------------
    consider_fire = include_fire
    if consider_fire is None:
        consider_fire = (region is None) or (str(region).lower().startswith("san"))
    fire_available = False
    if consider_fire:
        present_fire = [c for c in FIRE_COLS if _present(df, c)]
        for c in present_fire:
            out[c] = df[c].to_numpy()
            out[f"{c}_lag1"] = df[c].shift(1)
            groups["fire"] += [c, f"{c}_lag1"]
        fire_available = len(present_fire) > 0

    out = out.copy()  # consolidate blocks (avoid fragmentation warnings)
    out.index = pd.DatetimeIndex(dt, name="date")

    # ----- Named feature sets (only columns actually present) ------------
    base = groups["pollutant"] + groups["aqi"] + groups["calendar"]
    sets = {
        "pollutants_only": list(base),
        "pollutants_weather": list(base) + groups["weather"],
        "no_fire": list(base) + groups["weather"] + groups["forecast_weather"],
        "all": (list(base) + groups["weather"] + groups["forecast_weather"]
                + groups["fire"]),
    }

    meta = {
        "region": region,
        "groups": groups,
        "feature_sets": sets,
        "columns": list(out.columns),
        "include_forecast_weather": include_forecast_weather,
        "fire_available": fire_available,
    }

    cols = sets[feature_set]
    X = out[cols].copy()
    return X, meta


# ---------------------------------------------------------------------------
# Backward-compatible helper (used by later-phase runners / datasets.py)
# ---------------------------------------------------------------------------
def feature_set(meta_or_groups, name: str) -> list:
    """Return the column list for a named feature set.

    Accepts either the ``meta`` dict returned by :func:`build_features` or a bare
    ``groups`` dict. Handles legacy set names as well.
    """
    name = name.lower()
    if isinstance(meta_or_groups, dict) and "feature_sets" in meta_or_groups:
        sets = meta_or_groups["feature_sets"]
        if name in sets:
            return list(sets[name])
        groups = meta_or_groups["groups"]
    else:
        groups = meta_or_groups

    base = (groups.get("pollutant", []) + groups.get("aqi", [])
            + groups.get("calendar", []))
    weather = groups.get("weather", [])
    fcst = groups.get("forecast_weather", [])
    fire = groups.get("fire", [])
    if name in ("pollutants_only", "lags", "copollutants", "ar"):
        return list(base)
    if name in ("pollutants_weather",):
        return list(base) + weather
    if name in ("no_fire", "weather"):
        return list(base) + weather + fcst
    if name in ("all", "fire"):
        return list(base) + weather + fcst + fire
    raise ValueError(f"unknown feature set {name!r}")
