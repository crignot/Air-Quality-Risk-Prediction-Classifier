"""Concrete leakage tests for Phase 2 feature/target construction.

These prove the no-leakage contract on a tiny, hand-checkable toy series:
  * a lag-L feature at day t equals the raw value at day t-L;
  * rolling features at day t summarise days < t (they do NOT include day t);
  * targets at day t equal the raw value at day t+1;
  * no feature column is identical to the target y (the original flaw was a
    same-day KNN whose features trivially determined the label).

Run:  python -m pytest tests/test_leakage.py -q   (or: python tests/test_leakage.py)
No network required.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import aqi, features, targets  # noqa: E402


def _toy_frame(n: int = 40) -> pd.DataFrame:
    """A continuous daily calendar with a strictly increasing PM2.5 ramp.

    Monotone values make lag/rolling/target relationships unambiguous.
    """
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    pm = np.arange(1, n + 1, dtype=float) * 3.0  # 3, 6, 9, ...
    df = pd.DataFrame({
        "date": dates,
        "PM2.5": pm,
        "PM10": pm * 1.5,
        "NO2": pm * 0.5,
        "O3": pm * 0.2,
        "CO": pm * 0.1,
        "SO2": np.nan,              # all-NaN column must be skipped safely
        "TEMP": np.linspace(0, 20, n),
        "PRES": np.linspace(1000, 1020, n),
        "DEWP": np.linspace(-5, 15, n),
        "RAIN": np.zeros(n),
        "WSPM": np.linspace(0, 5, n),
        "RH": np.linspace(30, 90, n),
        "WDIR": np.linspace(0, 350, n),
    })
    df["aqi"] = aqi.pm25_to_aqi(df["PM2.5"].to_numpy())
    cats = aqi.pm25_to_category(df["PM2.5"].to_numpy())
    df["aqi_category"] = cats
    df["aqi_ord"] = aqi.category_to_ord(cats).to_numpy()
    return df


def test_lag_feature_matches_raw_shift():
    df = _toy_frame()
    X, _ = features.build_features(df, region="Beijing", feature_set="all")
    raw = df.set_index(pd.DatetimeIndex(df["date"]))["PM2.5"]
    for L in features.LAGS:
        col = f"PM2.5_lag{L}"
        # lag-L at day t equals the raw PM2.5 at day t-L.
        expected = raw.shift(L)
        pd.testing.assert_series_equal(
            X[col], expected, check_names=False)
    # Spot check a concrete value: raw[t] = 3*(t+1); lag1 at index 5 == raw[4].
    assert X["PM2.5_lag1"].iloc[5] == df["PM2.5"].iloc[4]
    assert X["PM2.5_lag7"].iloc[10] == df["PM2.5"].iloc[3]


def test_rolling_excludes_current_day():
    df = _toy_frame()
    X, _ = features.build_features(df, region="Beijing", feature_set="all")
    pm = df["PM2.5"].to_numpy()
    # rollmean3 at day t must be mean of days t-1, t-2, t-3 (NOT t).
    t = 10
    expected = np.mean([pm[t - 1], pm[t - 2], pm[t - 3]])
    assert abs(X["PM2.5_rollmean3"].iloc[t] - expected) < 1e-9
    # rollmax3 at t excludes pm[t]: must be strictly less than today's value
    # on a strictly increasing series.
    assert X["PM2.5_rollmax3"].iloc[t] < pm[t]
    assert abs(X["PM2.5_rollmax3"].iloc[t] - pm[t - 1]) < 1e-9


def test_targets_are_next_day():
    df = _toy_frame()
    tgt = targets.build_targets(df)
    # y_pm25 at day t == raw PM2.5 at day t+1.
    for t in range(len(df) - 1):
        assert tgt["y_pm25"].iloc[t] == df["PM2.5"].iloc[t + 1]
    # y_cat at day t == aqi_ord at day t+1.
    nxt = df["aqi_ord"].shift(-1)
    for t in range(len(df) - 1):
        assert tgt["y_cat"].iloc[t] == nxt.iloc[t]
    # Last row's target is undefined (no t+1).
    assert pd.isna(tgt["y_pm25"].iloc[-1])
    assert pd.isna(tgt["y_cat"].iloc[-1])


def test_no_feature_equals_target():
    df = _toy_frame()
    X, _ = features.build_features(df, region="Beijing", feature_set="all")
    tgt = targets.build_targets(df)
    for yname in ("y_pm25", "y_cat"):
        y = tgt[yname]
        for col in X.columns:
            s = X[col]
            if s.isna().all():
                continue
            # Compare only where both are defined; a feature identical to the
            # next-day target would be leakage.
            both = s.notna() & y.notna()
            if both.sum() == 0:
                continue
            identical = np.allclose(s[both].to_numpy(dtype=float),
                                    y[both].to_numpy(dtype=float))
            assert not identical, f"feature {col} is identical to target {yname}"


def test_forecast_weather_gate():
    df = _toy_frame()
    X_on, _ = features.build_features(df, region="Beijing",
                                      include_forecast_weather=True, feature_set="no_fire")
    X_off, _ = features.build_features(df, region="Beijing",
                                       include_forecast_weather=False, feature_set="no_fire")
    assert any(c.startswith("fc_") for c in X_on.columns)
    assert not any(c.startswith("fc_") for c in X_off.columns)
    # fc_TEMP at day t equals raw TEMP at day t+1 (the labelled, legitimate peek).
    raw = df.set_index(pd.DatetimeIndex(df["date"]))["TEMP"]
    pd.testing.assert_series_equal(X_on["fc_TEMP"], raw.shift(-1), check_names=False)


def test_all_nan_column_skipped():
    df = _toy_frame()
    X, meta = features.build_features(df, region="Beijing", feature_set="all")
    # SO2 is all-NaN in the toy frame -> no SO2 lag/rolling columns.
    assert not any(c.startswith("SO2") for c in X.columns)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
        passed += 1
    print(f"\n{passed}/{len(fns)} leakage tests passed")
