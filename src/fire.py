"""Wildfire-smoke features for San Francisco from NASA FIRMS active fires.

FIRMS requires a free ``MAP_KEY`` (https://firms.modaps.eosdis.nasa.gov/api/).
Read it from the ``FIRMS_MAP_KEY`` environment variable. If it is missing we
*skip* fire features (returning an all-NaN frame) and the caller records the
skip -- we never fabricate fire data.

Beijing's pollution is driven by industry/heating/dust, not wildfire, so fire
features apply to San Francisco only. The modeling code therefore defines a
"no-fire-features" feature set that is comparable across both regions, and adds
fire features on top only for SF-specific experiments.

Features (daily, around the SF coordinate):
  * fire_count_{100,250,500}km   -- active-fire detections within radius
  * frp_sum_{100,250,500}km      -- total fire radiative power (MW)
  * nearest_fire_km              -- distance to the closest detection
  * upwind_fire_{250}km          -- 1 if the nearest fire lies upwind given the
                                    day's resultant wind direction
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import requests

from . import config

RADII_KM = [100, 250, 500]
EARTH_R = 6371.0


def _haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


def available() -> bool:
    return config.firms_key() is not None


CACHE_DIR = config.DATA_RAW / "fire"
CHUNK_DIR = CACHE_DIR / "chunks"


def fetch_firms(start: str, end: str, lat=None, lon=None, radius_deg: float = 6.0,
                source: str = "VIIRS_SNPP_SP", verbose: bool = False) -> pd.DataFrame:
    """Fetch FIRMS VIIRS detections in a bounding box around SF for a date range.

    Returns an empty DataFrame if no MAP_KEY is set. The FIRMS area API serves
    <= 10-day windows per call, so we chunk and **cache each chunk** to
    data/raw/fire/chunks/ so the (long) fetch is fully resumable. Uses the
    standard-processing archive (SP) for historical dates.
    """
    key = config.firms_key()
    if key is None:
        return pd.DataFrame()
    lat = config.SF_COORD[0] if lat is None else lat
    lon = config.SF_COORD[1] if lon is None else lon
    west, east = lon - radius_deg, lon + radius_deg
    south, north = lat - radius_deg, lat + radius_deg
    area = f"{west},{south},{east},{north}"
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)

    out = []
    # The FIRMS area/csv endpoint allows a day range of 1..5 per request.
    span = 5
    chunks = list(pd.date_range(start, end, freq=f"{span}D"))
    for i, chunk_start in enumerate(chunks):
        day = chunk_start.strftime("%Y-%m-%d")
        cache = CHUNK_DIR / f"{source}_{day}.csv"
        if cache.exists():
            df = pd.read_csv(cache)
        else:
            url = f"{config.FIRMS_AREA}/{key}/{source}/{area}/{span}/{day}"
            try:
                resp = requests.get(url, timeout=60)
                if resp.status_code == 200 and resp.text[:4].lower() != "inva" and "," in resp.text:
                    from io import StringIO
                    df = pd.read_csv(StringIO(resp.text))
                else:
                    df = pd.DataFrame()
            except Exception:
                df = pd.DataFrame()
            df.to_csv(cache, index=False)  # cache even empty windows
        if verbose and i % 25 == 0:
            print(f"  FIRMS chunk {i+1}/{len(chunks)} ({day}) -> {len(df)} rows", flush=True)
        if not df.empty:
            out.append(df)
    if not out:
        return pd.DataFrame()
    combined = pd.concat(out, ignore_index=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(CACHE_DIR / f"firms_{start}_{end}.csv", index=False)
    return combined


def build_features(dates: pd.Series, wind_dir: pd.Series | None = None,
                   firms_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build daily fire features aligned to ``dates``.

    If no FIRMS data is available, returns a frame of NaNs (documented skip).
    """
    cols = (
        [f"fire_count_{r}km" for r in RADII_KM]
        + [f"frp_sum_{r}km" for r in RADII_KM]
        + ["nearest_fire_km", "upwind_fire_250km"]
    )
    base = pd.DataFrame({"date": pd.to_datetime(dates).values})
    if firms_df is None or firms_df.empty:
        for c in cols:
            base[c] = np.nan
        base.attrs["fire_available"] = False
        return base

    f = firms_df.copy()
    f["date"] = pd.to_datetime(f["acq_date"]).dt.normalize()
    slat, slon = config.SF_COORD
    f["dist_km"] = _haversine(slat, slon, f["latitude"], f["longitude"])
    f["bearing"] = (np.degrees(np.arctan2(
        np.radians(f["longitude"] - slon), np.radians(f["latitude"] - slat))) % 360)
    frp_col = "frp" if "frp" in f.columns else None

    recs = []
    for d, grp in f.groupby("date"):
        rec = {"date": d}
        for r in RADII_KM:
            within = grp[grp["dist_km"] <= r]
            rec[f"fire_count_{r}km"] = len(within)
            rec[f"frp_sum_{r}km"] = within[frp_col].sum() if frp_col else np.nan
        rec["nearest_fire_km"] = grp["dist_km"].min()
        recs.append(rec)
    fire = pd.DataFrame(recs)
    out = base.merge(fire, on="date", how="left")

    # Upwind indicator: a fire is upwind if it lies roughly in the direction the
    # wind is coming FROM (within +/-45 deg), within 250 km.
    out["upwind_fire_250km"] = 0
    if wind_dir is not None:
        wd = pd.Series(np.asarray(wind_dir), index=out.index)
        within250 = f[f["dist_km"] <= 250]
        for i, d in out["date"].items():
            grp = within250[within250["date"] == d]
            if grp.empty or pd.isna(wd.iloc[i]):
                continue
            diff = (grp["bearing"] - wd.iloc[i] + 180) % 360 - 180
            out.at[i, "upwind_fire_250km"] = int((diff.abs() <= 45).any())

    # Days with no detections but FIRMS coverage -> true zeros, not NaN.
    for r in RADII_KM:
        out[f"fire_count_{r}km"] = out[f"fire_count_{r}km"].fillna(0)
        out[f"frp_sum_{r}km"] = out[f"frp_sum_{r}km"].fillna(0)
    out.attrs["fire_available"] = True
    return out
