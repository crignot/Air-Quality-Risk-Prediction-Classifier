"""Regenerate the processed daily datasets for Beijing and San Francisco.

Run:  python -m src.build_datasets
Outputs (data/processed/):
  beijing_daily.csv, sf_daily.csv, sf_availability.csv, sf_pm25_crosscheck.csv

Everything here derives from cached raw downloads in data/raw/ so the build is
deterministic and offline after the first run.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import aqi, config, data_beijing, data_sf, fire, weather

CANON_COLS = [
    "date", "region", "PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
    "TEMP", "PRES", "DEWP", "RAIN", "WSPM", "RH", "WDIR",
]


def _add_aqi(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["aqi"] = aqi.pm25_to_aqi(df["PM2.5"].values)
    df["aqi_category"] = aqi.pm25_to_category(df["PM2.5"].values)
    df["aqi_ord"] = aqi.category_to_ord(df["aqi_category"])
    return df


def build_beijing() -> pd.DataFrame:
    bj = data_beijing.build(agg="mean")
    bj = _add_aqi(bj)
    for c in CANON_COLS:
        if c not in bj.columns:
            bj[c] = np.nan
    bj = bj[CANON_COLS + ["aqi", "aqi_category", "aqi_ord", "n_sites"]]
    bj.to_csv(config.DATA_PROCESSED / "beijing_daily.csv", index=False)
    return bj


def build_sf() -> pd.DataFrame:
    sf, avail = data_sf.build()
    avail.to_csv(config.DATA_PROCESSED / "sf_availability.csv", index=False)

    # Weather from Open-Meteo for the SF coordinate over the data span.
    start = str(sf["date"].min().date())
    end = str(sf["date"].max().date())
    wx = weather.build(*config.SF_COORD, start=start, end=end, name="sf")
    sf = sf.merge(wx, on="date", how="left")

    # Fire features. To keep this build fast and robust we only MERGE fire
    # features here if a cached FIRMS pull already exists (fetched separately by
    # `python -m src.build_fire`, which is ~255 chunked API calls). If no cache
    # and no key, fire columns are NaN (documented skip) -- never fabricated.
    firms_cache = fire.CACHE_DIR / f"firms_{start}_{end}.csv"
    firms_df = pd.read_csv(firms_cache) if firms_cache.exists() else None
    fire_feats = fire.build_features(sf["date"], wind_dir=sf.get("WDIR"), firms_df=firms_df)
    sf = sf.merge(fire_feats, on="date", how="left")

    sf = _add_aqi(sf)
    keep = CANON_COLS + ["aqi", "aqi_category", "aqi_ord"] + [
        c for c in fire_feats.columns if c != "date"
    ]
    for c in keep:
        if c not in sf.columns:
            sf[c] = np.nan
    sf = sf[keep]
    sf.to_csv(config.DATA_PROCESSED / "sf_daily.csv", index=False)

    meta = {
        "fire_available": bool(getattr(fire_feats, "attrs", {}).get("fire_available", False)),
        "date_min": start,
        "date_max": end,
        "n_days": int(len(sf)),
    }
    (config.DATA_PROCESSED / "sf_meta.json").write_text(json.dumps(meta, indent=2))
    return sf


def crosscheck_sf_pm25(sf: pd.DataFrame) -> pd.DataFrame:
    """Compare EPA-derived SF PM2.5 against the repo's existing SF file."""
    ref_path = config.REPO_ROOT / "SF_pm25_daily_mean_2020_2024.csv"
    if not ref_path.exists():
        return pd.DataFrame()
    ref = pd.read_csv(ref_path)
    ref["date"] = pd.to_datetime(ref["Date"]).dt.normalize()
    ref = ref.rename(columns={"PM2.5 Mean": "pm25_repo"})[["date", "pm25_repo"]]
    merged = sf[["date", "PM2.5"]].merge(ref, on="date", how="inner")
    merged = merged.rename(columns={"PM2.5": "pm25_epa"}).dropna()
    merged.to_csv(config.DATA_PROCESSED / "sf_pm25_crosscheck.csv", index=False)
    return merged


def main():
    config.set_global_seed()
    print("Building Beijing daily ...")
    bj = build_beijing()
    print(f"  Beijing: {len(bj)} days, {bj['date'].min().date()}..{bj['date'].max().date()}")
    print("Building San Francisco daily ...")
    sf = build_sf()
    print(f"  SF: {len(sf)} days, {sf['date'].min().date()}..{sf['date'].max().date()}")
    cc = crosscheck_sf_pm25(sf)
    if not cc.empty:
        corr = cc["pm25_epa"].corr(cc["pm25_repo"])
        mae = (cc["pm25_epa"] - cc["pm25_repo"]).abs().mean()
        print(f"  SF PM2.5 cross-check vs repo file: n={len(cc)}, corr={corr:.3f}, MAE={mae:.2f}")
    return bj, sf


if __name__ == "__main__":
    main()
