"""Fast smoke / correctness tests for the project foundation.

Run:  python -m pytest tests/ -q      (or: python tests/test_smoke.py)

These check the pieces that are easy to get subtly wrong:
  * the single AQI definition maps PM2.5 -> category/index correctly and
    monotonically (this is the labelling logic the whole project depends on);
  * every src module imports without network/heavy work;
  * the built Beijing daily dataset is sane (real, finite, correct span).
No network is required.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import aqi, config  # noqa: E402


def test_modules_import():
    for m in ["config", "aqi", "data_beijing", "data_sf", "weather", "fire"]:
        importlib.import_module(f"src.{m}")


def test_breakpoints_monotone_and_2024():
    bp = aqi.pm25_breakpoints()
    assert list(bp["category"]) == aqi.CATEGORIES
    # concentrations strictly increasing across segments
    assert bp["c_lo"].is_monotonic_increasing
    # 2024-revised table: "Good" tops out at 9.0 ug/m3 (pre-2024 was 12.0)
    good = bp[bp["category"] == "Good"].iloc[0]
    assert abs(good["c_hi"] - 9.0) < 1e-6, "expected 2024 PM2.5 table (Good ends at 9.0)"


def test_pm25_to_category_boundaries():
    cases = {
        5.0: "Good",
        9.1: "Moderate",
        35.5: "Unhealthy for Sensitive Groups",
        55.5: "Unhealthy",
        150.0: "Very Unhealthy",
        300.0: "Hazardous",
    }
    for pm, cat in cases.items():
        assert aqi.pm25_to_category(pm) == cat, (pm, aqi.pm25_to_category(pm), cat)


def test_pm25_to_aqi_monotone():
    xs = np.linspace(0, 400, 200)
    ys = np.array([aqi.pm25_to_aqi(x) for x in xs])
    assert np.all(np.diff(ys) >= -1e-9), "AQI index must be non-decreasing in PM2.5"
    assert abs(aqi.pm25_to_aqi(35.4) - 100.0) < 1.0  # top of Moderate ~ AQI 100


def test_nan_safe():
    assert pd.isna(aqi.pm25_to_category(np.nan))
    assert pd.isna(aqi.pm25_to_aqi(np.nan))


def test_beijing_dataset_if_built():
    p = config.DATA_PROCESSED / "beijing_daily.csv"
    if not p.exists():
        return  # built by src.build_datasets; skip if not yet present
    df = pd.read_csv(p, parse_dates=["date"])
    assert len(df) > 1000
    assert df["PM2.5"].notna().mean() > 0.9
    assert df["PM2.5"].min() >= 0
    assert set(["Good", "Moderate"]).issubset(set(df["aqi_category"].dropna().unique()))


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
        passed += 1
    print(f"\n{passed}/{len(fns)} smoke tests passed")
