"""Beijing Multi-Site Air Quality loader (UCI dataset 501).

12 sites, hourly, 2013-03-01 .. 2017-02-28. We aggregate to a single
*city-level daily* series.

Aggregation decisions (documented in DECISIONS.md / README):
  * Pollutants (PM2.5, PM10, SO2, NO2, CO, O3): daily **mean** per site, then
    mean across sites. Rationale: the EPA PM2.5 AQI is defined on the 24-hour
    *mean*, so the daily mean is the physically correct quantity for the label
    and for the co-pollutant features. (A daily-max variant is available via
    ``agg="max"`` for sensitivity checks.)
  * Temperature / pressure / dew point / wind speed: daily mean.
  * Rain: daily **sum** (total precipitation), the meteorologically correct
    aggregation.
  * Wind direction: vector-averaged (speed-weighted) to a daily resultant
    direction in degrees; later encoded as sin/cos.
  * Relative humidity is computed from TEMP and DEWP via the Magnus formula
    (UCI provides dew point, not RH), giving an RH feature comparable to the
    Open-Meteo RH used for San Francisco.

Missing values: a site-day is formed only from hours present; a site-day is
kept if >= ``min_hours`` (default 18/24) valid hours exist for a variable,
else that site-day variable is NaN. No look-ahead imputation is done here --
NaNs are passed through and imputed *inside* the modeling pipeline using
training-split statistics only.
"""
from __future__ import annotations

import glob
import numpy as np
import pandas as pd

from . import config

SITE_GLOB = str(config.DATA_RAW / "PRSA_Data_*" / "PRSA_Data_*.csv")

# 16-point compass -> degrees.
_WD_DEG = {
    "N": 0, "NNE": 22.5, "NE": 45, "ENE": 67.5, "E": 90, "ESE": 112.5,
    "SE": 135, "SSE": 157.5, "S": 180, "SSW": 202.5, "SW": 225, "WSW": 247.5,
    "W": 270, "WNW": 292.5, "NW": 315, "NNW": 337.5,
}


def _rh_from_t_dewp(t_c, td_c):
    """Relative humidity (%) from temperature and dew point (Magnus)."""
    a, b = 17.625, 243.04
    with np.errstate(invalid="ignore"):
        rh = 100.0 * np.exp((a * td_c) / (b + td_c) - (a * t_c) / (b + t_c))
    return rh.clip(0, 100)


def load_sites() -> pd.DataFrame:
    files = sorted(glob.glob(SITE_GLOB))
    if not files:
        raise FileNotFoundError(
            f"No Beijing site CSVs found at {SITE_GLOB}. Run the download step first."
        )
    frames = [pd.read_csv(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df["date"] = df["datetime"].dt.normalize()
    df["wd_deg"] = df["wd"].map(_WD_DEG)
    return df


def aggregate_daily(df: pd.DataFrame, agg: str = "mean", min_hours: int = 18) -> pd.DataFrame:
    """City-level daily frame with the canonical schema.

    Returns columns: date, PM2.5, PM10, SO2, NO2, CO, O3, TEMP, PRES, DEWP,
    RAIN, WSPM, RH, WDIR, plus n_sites.
    """
    df = df.copy()
    pollutants = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
    temp_vars = ["TEMP", "PRES", "DEWP", "WSPM"]

    # Wind components (speed-weighted) for vector averaging.
    rad = np.deg2rad(df["wd_deg"])
    df["wu"] = df["WSPM"] * np.sin(rad)
    df["wv"] = df["WSPM"] * np.cos(rad)

    g = df.groupby(["station", "date"])

    def _daily_mean(cols):
        agg_fn = "max" if agg == "max" else "mean"
        val = g[cols].agg(agg_fn)
        cnt = g[cols].count()
        val = val.where(cnt >= min_hours)
        return val

    poll_daily = _daily_mean(pollutants)
    wx_daily = _daily_mean(temp_vars)
    rain_daily = g["RAIN"].sum().to_frame("RAIN")
    rain_cnt = g["RAIN"].count()
    rain_daily["RAIN"] = rain_daily["RAIN"].where(rain_cnt >= min_hours)
    wind = g[["wu", "wv"]].mean()

    site_daily = poll_daily.join([wx_daily, rain_daily, wind]).reset_index()

    # Average across the 12 sites to a single city-level series.
    agg_map = {c: "mean" for c in pollutants + temp_vars + ["RAIN", "wu", "wv"]}
    city = site_daily.groupby("date").agg(agg_map)
    city["n_sites"] = site_daily.groupby("date")["station"].nunique()

    city["WSPM"] = np.sqrt(city["wu"] ** 2 + city["wv"] ** 2)
    city["WDIR"] = (np.rad2deg(np.arctan2(city["wu"], city["wv"])) % 360)
    city["RH"] = _rh_from_t_dewp(city["TEMP"], city["DEWP"])
    city = city.drop(columns=["wu", "wv"]).reset_index()
    city["region"] = "Beijing"
    return city


def build(agg: str = "mean") -> pd.DataFrame:
    raw = load_sites()
    daily = aggregate_daily(raw, agg=agg)
    return daily.sort_values("date").reset_index(drop=True)
