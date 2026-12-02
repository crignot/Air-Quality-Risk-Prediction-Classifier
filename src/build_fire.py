"""Fetch and cache NASA FIRMS active-fire detections for the SF region.

This is a separate step from the main dataset build because it makes ~255
chunked API calls (10-day windows over 2018-2024). Each chunk is cached under
data/raw/fire/chunks/ so the fetch is fully resumable -- rerun until it
completes. Requires FIRMS_MAP_KEY in the environment.

Run:  set -a && source .env && set +a
      python -m src.build_fire
Then re-run `python -m src.build_datasets` to merge fire features into
sf_daily.csv.
"""
from __future__ import annotations

import sys

import pandas as pd

from . import config, fire


def main():
    if not fire.available():
        print("FIRMS_MAP_KEY not set -> skipping fire features (no fabrication).")
        sys.exit(0)
    sf_path = config.DATA_PROCESSED / "sf_daily.csv"
    if sf_path.exists():
        sf = pd.read_csv(sf_path, parse_dates=["date"])
        start, end = str(sf["date"].min().date()), str(sf["date"].max().date())
    else:
        start = f"{config.SF_YEARS[0]}-01-01"
        end = f"{config.SF_YEARS[-1]}-12-31"
    print(f"Fetching FIRMS detections {start}..{end} (resumable, cached) ...")
    df = fire.fetch_firms(start, end, verbose=True)
    print(f"FIRMS done: {len(df)} total detections cached.")


if __name__ == "__main__":
    main()
