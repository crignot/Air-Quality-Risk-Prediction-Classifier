"""Offline fixtures for ``pipeline/live_inference.py --selftest``.

These synthesize OpenAQ-v3 daily payloads and an Open-Meteo hourly forecast
payload in exactly the shapes the live fetchers parse (``_parse_openaq_days``
and ``weather.to_daily``), so the end-to-end live path can be exercised with no
network access and no API key. The numbers are plausible (clean SF air), not
real observations; the fixture exists only to prove the assembly + feature +
model + calibration path runs and returns a valid probability.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HISTORY_DAYS = 18
FIXTURE_END = pd.Timestamp("2025-01-15")


def _dates(n: int = HISTORY_DAYS, end: pd.Timestamp = FIXTURE_END) -> pd.DatetimeIndex:
    return pd.date_range(end - pd.Timedelta(days=n - 1), end, freq="D")


def _openaq_payload(dates, values) -> dict:
    return {
        "results": [
            {
                "period": {"datetimeFrom": {"local": d.strftime("%Y-%m-%dT00:00:00-08:00")}},
                "value": float(v),
            }
            for d, v in zip(dates, values)
        ]
    }


def make_fixtures() -> dict:
    rng = np.random.default_rng(0)
    dates = _dates()
    k = np.arange(len(dates))

    pm25 = np.clip(8 + 4 * np.sin(k / 3) + rng.normal(0, 1, len(dates)), 2, None)
    no2_ppb = 15 + rng.normal(0, 2, len(dates))      # realized units (ppb)
    o3 = 0.030 + rng.normal(0, 0.004, len(dates))    # ppm
    co = 0.30 + rng.normal(0, 0.04, len(dates))       # ppm

    openaq = {
        "PM2.5": _openaq_payload(dates, pm25),
        # live fetcher multiplies NO2 by 1000 (ppm -> ppb); feed ppm here.
        "NO2": _openaq_payload(dates, no2_ppb / 1000.0),
        "O3": _openaq_payload(dates, o3),
        "CO": _openaq_payload(dates, co),
    }

    # Hourly weather spanning the history plus a next-day forecast.
    hours = pd.date_range(dates[0], dates[-1] + pd.Timedelta(days=1, hours=23), freq="h")
    n = len(hours)
    hk = np.arange(n)
    hourly = {
        "time": [t.strftime("%Y-%m-%dT%H:%M") for t in hours],
        "temperature_2m": list(12 + 4 * np.sin(hk / 12)),
        "relative_humidity_2m": list(70 + 10 * np.sin(hk / 12)),
        "dew_point_2m": list(8 + 3 * np.sin(hk / 12)),
        "surface_pressure": list(1015 + rng.normal(0, 0.8, n)),
        "precipitation": list(np.zeros(n)),
        "wind_speed_10m": list(3 + np.abs(rng.normal(0, 1, n))),
        "wind_direction_10m": list((hk * 13 % 360).astype(float)),
    }
    return {"openaq": openaq, "weather": {"hourly": hourly}}
