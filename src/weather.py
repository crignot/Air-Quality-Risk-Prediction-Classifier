"""Daily weather from the Open-Meteo Historical (archive) API. No key required.

We pull *hourly* variables and aggregate to daily so the schema matches the
Beijing UCI weather columns (mean temperature/pressure/dew-point/RH/wind
speed, summed precipitation, vector-averaged wind direction). Results are
cached per region+range as CSV in data/raw/weather/.

Beijing weather for modeling uses the on-site UCI columns (measured at the
monitors); Open-Meteo Beijing weather is fetched only as a consistency
cross-check. San Francisco weather comes from Open-Meteo (reanalysis), since
the EPA AirData files carry no meteorology. This Beijing-measured vs
SF-reanalysis difference is noted as a limitation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config

CACHE_DIR = config.DATA_RAW / "weather"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HOURLY_VARS = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m",
    "surface_pressure", "precipitation", "wind_speed_10m", "wind_direction_10m",
]


def _cache_path(name: str, start: str, end: str) -> Path:
    return CACHE_DIR / f"{name}_{start}_{end}.csv"


def fetch_hourly(lat: float, lon: float, start: str, end: str, name: str) -> pd.DataFrame:
    cache = _cache_path(name, start, end)
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["time"])
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(HOURLY_VARS),
        "timezone": "UTC",
        # Open-Meteo defaults to km/h; Beijing's UCI WSPM is m/s, so ask for m/s.
        "wind_speed_unit": "ms",
    }
    resp = requests.get(config.OPENMETEO_ARCHIVE, params=params, timeout=120)
    resp.raise_for_status()
    h = resp.json()["hourly"]
    df = pd.DataFrame(h)
    df["time"] = pd.to_datetime(df["time"])
    df.to_csv(cache, index=False)
    return df


def to_daily(hourly: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly Open-Meteo to the canonical daily weather schema."""
    df = hourly.copy()
    df["date"] = df["time"].dt.normalize()
    rad = np.deg2rad(df["wind_direction_10m"])
    df["wu"] = df["wind_speed_10m"] * np.sin(rad)
    df["wv"] = df["wind_speed_10m"] * np.cos(rad)
    g = df.groupby("date")
    daily = pd.DataFrame({
        "TEMP": g["temperature_2m"].mean(),
        "RH": g["relative_humidity_2m"].mean(),
        "DEWP": g["dew_point_2m"].mean(),
        "PRES": g["surface_pressure"].mean(),
        "RAIN": g["precipitation"].sum(),
        "WSPM_mean": g["wind_speed_10m"].mean(),
        "wu": g["wu"].mean(),
        "wv": g["wv"].mean(),
    })
    daily["WSPM"] = np.sqrt(daily["wu"] ** 2 + daily["wv"] ** 2)
    daily["WDIR"] = (np.rad2deg(np.arctan2(daily["wu"], daily["wv"])) % 360)
    daily = daily.drop(columns=["wu", "wv", "WSPM_mean"]).reset_index()
    return daily


def build(lat: float, lon: float, start: str, end: str, name: str) -> pd.DataFrame:
    hourly = fetch_hourly(lat, lon, start, end, name)
    return to_daily(hourly)
