"""San Francisco daily air-quality loader from EPA AirData pre-generated files.

Source: https://aqs.epa.gov/aqsweb/airdata/ (no API key required).
We download the national ``daily_<param>_<year>.zip`` files, filter to San
Francisco County (FIPS 06-075) monitors, and aggregate to one daily value per
pollutant. Co-pollutants not measured in SF County fall back to the nearest
Bay-Area county monitors; every substitution is recorded in the availability
report.

Wildfire ("exceptional") events: EPA sometimes stores two rows for an
event-affected day -- one with the event *excluded* and one *included*. Because
wildfire smoke days are exactly the rare events we want to predict, we KEEP the
event-included concentration (drop rows whose Event Type indicates the event
was excluded).

PM2.5 uses the 24-hour sample duration to match the AQI definition. Gaseous
pollutants (NO2/O3/CO) use the daily arithmetic mean reported by EPA.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config

AIRDATA_BASE = "https://aqs.epa.gov/aqsweb/airdata"
FILTERED_DIR = config.DATA_RAW / "epa" / "filtered"
FILTERED_DIR.mkdir(parents=True, exist_ok=True)

USE_COLS = [
    "State Code", "County Code", "Site Num", "Parameter Code", "POC",
    "Sample Duration", "Pollutant Standard", "Date Local", "Arithmetic Mean",
    "1st Max Value", "AQI", "Event Type", "County Name", "Local Site Name",
    "Units of Measure",
]


def _filtered_path(param_code: str, year: int) -> Path:
    return FILTERED_DIR / f"{param_code}_{year}.csv"


def download_ca(param_code: str, year: int) -> pd.DataFrame:
    """Download one national daily file, cache all *California* rows.

    County filtering happens at read time so the SF-only and Bay-Area-fallback
    views share a single cache and no file is downloaded twice.
    """
    cache = _filtered_path(param_code, year)
    if cache.exists():
        return pd.read_csv(cache, low_memory=False)

    url = f"{AIRDATA_BASE}/daily_{param_code}_{year}.zip"
    resp = requests.get(url, timeout=180)
    resp.raise_for_status()
    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    name = zf.namelist()[0]
    with zf.open(name) as fh:
        df = pd.read_csv(fh, usecols=lambda c: c in USE_COLS, low_memory=False)

    df = df[df["State Code"].astype(str).str.zfill(2) == config.SF_STATE_CODE]
    df.to_csv(cache, index=False)
    return df


def download_and_filter(param_code: str, year: int, counties: list[str] | None = None) -> pd.DataFrame:
    df = download_ca(param_code, year)
    if counties is not None:
        df = df[df["County Name"].isin(counties)]
    return df


def _aggregate_pollutant(df: pd.DataFrame, pollutant: str) -> pd.DataFrame:
    """Collapse filtered EPA rows to one daily value per date for a pollutant."""
    if df.empty:
        return pd.DataFrame(columns=["date", pollutant])
    d = df.copy()
    # Keep event-included rows: drop those where the event was explicitly excluded.
    et = d["Event Type"].fillna("None").str.strip().str.lower()
    d = d[~et.str.contains("exclud")]
    if pollutant == "PM2.5":
        dur = d["Sample Duration"].str.strip()
        d = d[dur.str.contains("24", na=False)]
    d["date"] = pd.to_datetime(d["Date Local"]).dt.normalize()
    daily = d.groupby("date")["Arithmetic Mean"].mean().to_frame(pollutant)
    return daily.reset_index()


def build(years: list[int] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the SF daily multi-pollutant frame.

    Returns (daily_df, availability_df). ``availability_df`` reports, per
    pollutant, which county source was used and how many days were obtained.
    """
    years = years or config.SF_YEARS
    sf_counties = ["San Francisco"]
    bay_counties = list(config.BAY_AREA_COUNTIES.keys())

    per_pollutant = {}
    availability = []
    for pollutant, codes in config.EPA_PARAM_CODES.items():
        # Try San Francisco County first, across all param codes for this pollutant.
        def _collect(counties):
            frames = []
            for code in codes:
                for y in years:
                    f = download_and_filter(code, y, counties=counties)
                    if not f.empty:
                        frames.append(f)
            if not frames:
                return pd.DataFrame()
            return pd.concat(frames, ignore_index=True)

        sf_rows = _collect(sf_counties)
        agg = _aggregate_pollutant(sf_rows, pollutant)
        source = "San Francisco County"
        if agg.empty or agg[pollutant].notna().sum() < 30:
            # Fall back to the whole Bay Area for sparse co-pollutants.
            bay_rows = _collect(bay_counties)
            agg = _aggregate_pollutant(bay_rows, pollutant)
            source = "SF Bay Area (fallback)"
        per_pollutant[pollutant] = agg
        availability.append(
            {
                "pollutant": pollutant,
                "source": source if not agg.empty else "UNAVAILABLE",
                "n_days": int(agg[pollutant].notna().sum()) if not agg.empty else 0,
                "date_min": str(agg["date"].min().date()) if not agg.empty else None,
                "date_max": str(agg["date"].max().date()) if not agg.empty else None,
            }
        )

    # Merge all pollutants on date.
    merged = None
    for pollutant, frame in per_pollutant.items():
        if frame.empty:
            continue
        merged = frame if merged is None else merged.merge(frame, on="date", how="outer")
    if merged is None:
        raise RuntimeError("No SF pollutant data could be built.")

    merged = merged.sort_values("date").reset_index(drop=True)
    # Reindex to a continuous daily calendar so lags/rolling are well defined.
    full = pd.date_range(merged["date"].min(), merged["date"].max(), freq="D")
    merged = merged.set_index("date").reindex(full).rename_axis("date").reset_index()
    merged["SO2"] = np.nan  # not used for SF; keep schema parity with Beijing
    merged["region"] = "SanFrancisco"
    return merged, pd.DataFrame(availability)
