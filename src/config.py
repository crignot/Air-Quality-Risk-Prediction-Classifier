"""Central configuration: paths, coordinates, seeds, constants, feature sets.

All modules import from here so that paths and conventions stay consistent and
reproducible. No look-ahead or environment-specific logic lives here.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# src/ lives at <repo>/src/, so the repo root is one level up.
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"
DATA_SAMPLES = REPO_ROOT / "data" / "samples"
RESULTS = REPO_ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
MODELS_DIR = REPO_ROOT / "models"
AQI_BREAKPOINTS_CSV = REPO_ROOT / "aqi_breakpoints.csv"

for _p in (DATA_RAW, DATA_PROCESSED, DATA_SAMPLES, FIGURES, TABLES, MODELS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

def set_global_seed(seed: int = RANDOM_SEED) -> None:
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Geography
# ---------------------------------------------------------------------------
# Beijing: use the centroid of the 12 UCI monitoring sites for weather lookups.
BEIJING_COORD = (39.95, 116.40)
# San Francisco: AQS site 06-075-0005 (Arkansas St), the only PM2.5 monitor in
# San Francisco County. Used as the SF target location.
SF_COORD = (37.765946, -122.399044)

# EPA AQS codes used for the SF build.
EPA_PARAM_CODES = {
    "PM2.5": ["88101", "88502"],  # FRM/FEM + acceptable speciation mass
    "PM10": ["81102"],
    "NO2": ["42602"],
    "O3": ["44201"],
    "CO": ["42101"],
}
SF_YEARS = list(range(2018, 2025))  # 2018-2024 inclusive
# San Francisco County (FIPS 06-075). Primary location for the SF dataset.
SF_STATE_CODE = "06"
SF_COUNTY_CODE = "075"
# Fallback Bay Area counties for co-pollutants not measured in SF County.
BAY_AREA_COUNTIES = {
    "Alameda": "001", "Contra Costa": "013", "Marin": "041", "Napa": "055",
    "San Francisco": "075", "San Mateo": "081", "Santa Clara": "085",
    "Solano": "095", "Sonoma": "097",
}

# ---------------------------------------------------------------------------
# Canonical pollutant / weather column names (shared Beijing<->SF schema)
# ---------------------------------------------------------------------------
POLLUTANTS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
WEATHER = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM", "RH", "WDIR"]

# ---------------------------------------------------------------------------
# Named SF wildfire-smoke events (used as anchors; exact windows are confirmed
# from the data in notebook 05, never assumed for metrics).
# ---------------------------------------------------------------------------
SF_EVENTS = {
    "Camp Fire 2018": ("2018-11-08", "2018-11-21"),
    "Aug-Sep 2020 fires": ("2020-08-18", "2020-09-30"),
    "2021 smoke season": ("2021-08-01", "2021-09-30"),
}

# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------
OPENMETEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OPENMETEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
OPENAQ_BASE = "https://api.openaq.org/v3"
FIRMS_AREA = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"

def openaq_key() -> str | None:
    return os.environ.get("OPENAQ_API_KEY")

def firms_key() -> str | None:
    return os.environ.get("FIRMS_MAP_KEY")
