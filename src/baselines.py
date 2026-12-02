"""Simple, strong baselines for next-day air-quality forecasting.

These exist so that every learned model can be judged against a trivial-but-hard-
to-beat reference. Air quality is highly persistent day to day, so persistence is
a genuinely competitive baseline and we report it honestly.

All baselines return a DataFrame indexed by ``date`` with predicted columns:
    pred_cat   : predicted next-day AQI category ordinal (0..5)
    pred_pm25  : predicted next-day PM2.5 (ug/m3), where defined
    pred_usg   : predicted next-day USG+ alert (0/1)
    pred_unhealthy : predicted next-day Unhealthy+ alert (0/1)

Predictions are aligned to the row dates of the input frame; the caller selects
the test slice. Nothing here is fit on the test period (climatology is fit on a
supplied training frame only).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import aqi


def _alerts_from_ord(ord_series):
    o = pd.Series(ord_series)
    usg = (o >= aqi.ALERT_USG).astype("float")
    unh = (o >= aqi.ALERT_UNHEALTHY).astype("float")
    usg[o.isna().to_numpy()] = np.nan
    unh[o.isna().to_numpy()] = np.nan
    return usg.to_numpy(), unh.to_numpy()


def persistence(df: pd.DataFrame) -> pd.DataFrame:
    """Predict next-day == today.

    Next-day category = today's category (``aqi_ord``); next-day PM2.5 =
    today's PM2.5.
    """
    df = df.sort_values("date").reset_index(drop=True)
    idx = pd.DatetimeIndex(pd.to_datetime(df["date"]), name="date")
    pred_cat = df["aqi_ord"].to_numpy()
    pred_pm25 = df["PM2.5"].to_numpy()
    usg, unh = _alerts_from_ord(pred_cat)
    return pd.DataFrame(
        {"pred_cat": pred_cat, "pred_pm25": pred_pm25,
         "pred_usg": usg, "pred_unhealthy": unh},
        index=idx,
    )


def naive_breakpoint(df: pd.DataFrame) -> pd.DataFrame:
    """Map *today's* PM2.5 through the AQI breakpoints as tomorrow's prediction.

    This is the "yesterday's PM2.5 -> breakpoints" naive baseline: we take the
    most recent available PM2.5 value and read off its AQI category directly.
    """
    df = df.sort_values("date").reset_index(drop=True)
    idx = pd.DatetimeIndex(pd.to_datetime(df["date"]), name="date")
    pm = df["PM2.5"]
    cats = aqi.pm25_to_category(pm.to_numpy())
    pred_cat = aqi.category_to_ord(cats).to_numpy()
    pred_pm25 = pm.to_numpy()
    usg, unh = _alerts_from_ord(pred_cat)
    return pd.DataFrame(
        {"pred_cat": pred_cat, "pred_pm25": pred_pm25,
         "pred_usg": usg, "pred_unhealthy": unh},
        index=idx,
    )


def seasonal_climatology(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    by: str = "dayofyear",
    window: int = 15,
) -> pd.DataFrame:
    """Climatological baseline fit on TRAIN only.

    For each test day we predict the training-period average PM2.5 for the same
    day-of-year (smoothed over a +/- ``window`` day circular window) or the same
    month (``by="month"``). The predicted PM2.5 is mapped through the AQI
    breakpoints to a category / alert. Fit uses ``train_df`` exclusively.
    """
    tr = train_df.sort_values("date").copy()
    te = test_df.sort_values("date").copy()
    tr["date"] = pd.to_datetime(tr["date"])
    te["date"] = pd.to_datetime(te["date"])

    if by == "month":
        clim = tr.groupby(tr["date"].dt.month)["PM2.5"].mean()
        global_mean = tr["PM2.5"].mean()
        key = te["date"].dt.month
        pred_pm25 = key.map(clim).fillna(global_mean).to_numpy()
    else:  # day-of-year with a circular smoothing window
        tr_doy = tr["date"].dt.dayofyear.to_numpy()
        tr_pm = tr["PM2.5"].to_numpy()
        valid = ~np.isnan(tr_pm)
        tr_doy, tr_pm = tr_doy[valid], tr_pm[valid]
        global_mean = float(np.nanmean(tr["PM2.5"].to_numpy()))
        lookup = {}
        for doy in range(1, 367):
            diff = np.abs(tr_doy - doy)
            circ = np.minimum(diff, 366 - diff)
            sel = circ <= window
            lookup[doy] = tr_pm[sel].mean() if sel.any() else global_mean
        te_doy = te["date"].dt.dayofyear.to_numpy()
        pred_pm25 = np.array([lookup.get(int(d), global_mean) for d in te_doy])

    cats = aqi.pm25_to_category(pred_pm25)
    pred_cat = aqi.category_to_ord(cats).to_numpy()
    usg, unh = _alerts_from_ord(pred_cat)
    return pd.DataFrame(
        {"pred_cat": pred_cat, "pred_pm25": pred_pm25,
         "pred_usg": usg, "pred_unhealthy": unh},
        index=pd.DatetimeIndex(te["date"], name="date"),
    )
