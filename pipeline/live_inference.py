"""Live 24-hour air-quality risk forecaster for San Francisco.

Pulls the most recent daily PM2.5 + co-pollutants from the OpenAQ v3 API and
recent + next-day weather from Open-Meteo, rebuilds the *exact same features*
used in training (via ``src.features`` -- no duplicated logic), loads the saved
best model + isotonic calibrator, and emits a next-24h AQI risk category,
calibrated probability, and alert flag with a timestamp.

Every prediction is appended to ``results/live_predictions.csv``. A separate
``--evaluate`` step later joins predictions with realized outcomes (fetched from
OpenAQ) and reports live precision / recall / MAE.

Secrets: the OpenAQ key is read from ``OPENAQ_API_KEY`` (never hard-coded). If
it is missing the script explains how to obtain/set one and exits.

Usage:
    OPENAQ_API_KEY=... python pipeline/live_inference.py --run
    OPENAQ_API_KEY=... python pipeline/live_inference.py --evaluate
    python pipeline/live_inference.py --selftest        # offline, uses fixtures

Cron (daily at 16:10 local, after the monitor reports the prior day):
    10 16 * * *  cd <repo> && OPENAQ_API_KEY=... \
        /Users/gene/.venvs/airquality-data144/bin/python pipeline/live_inference.py --run \
        >> results/live_cron.log 2>&1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# Make src importable whether run as a script or a module.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import aqi, config, features, weather  # noqa: E402
import joblib  # noqa: E402

# OpenAQ v3 San Francisco regulatory monitor (location 2009; same site as the
# EPA AQS 06-075-0005 monitor used in training).
SF_LOCATION_ID = 2009
SF_SENSORS = {"PM2.5": 3569, "NO2": 25673, "O3": 3570, "CO": 25672}
PRED_CSV = config.RESULTS / "live_predictions.csv"
HISTORY_DAYS = 16  # enough history for 7-day lags/rolling windows


# ---------------------------------------------------------------------------
# Fetchers (accept offline fixtures for unit testing)
# ---------------------------------------------------------------------------
def _require_key() -> str:
    key = os.environ.get("OPENAQ_API_KEY")
    if not key:
        print(
            "ERROR: OPENAQ_API_KEY is not set.\n"
            "  1. Create a free account at https://explore.openaq.org/ and copy your API key.\n"
            "  2. export OPENAQ_API_KEY=<your key>\n"
            "  (A key was found hard-coded in the old Risk.ipynb; it is exposed and "
            "should be rotated, then set via this environment variable.)",
            file=sys.stderr,
        )
        sys.exit(2)
    return key


def fetch_openaq_sensor_days(sensor_id: int, start: str, end: str, api_key: str) -> pd.DataFrame:
    url = f"{config.OPENAQ_BASE}/sensors/{sensor_id}/days"
    # OpenAQ v3 daily endpoint filters on date_from/date_to. datetime_from is
    # ignored and the API then returns the sensor's oldest page (2016).
    params = {"date_from": start, "date_to": end, "limit": 100}
    r = requests.get(url, params=params, headers={"X-API-Key": api_key}, timeout=60)
    r.raise_for_status()
    return _parse_openaq_days(r.json())


def _parse_openaq_days(payload: dict) -> pd.DataFrame:
    rows = []
    for res in payload.get("results", []):
        dt = res["period"]["datetimeFrom"]["local"][:10]
        rows.append({"date": pd.Timestamp(dt), "value": res["value"]})
    if not rows:
        return pd.DataFrame(columns=["date", "value"])
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def get_sf_pollutants(api_key: str, start: str, end: str,
                      fixtures: dict | None = None) -> pd.DataFrame:
    """Daily pollutant frame from OpenAQ, converted to EPA/training units."""
    frames = {}
    for pollutant, sid in SF_SENSORS.items():
        if fixtures is not None:
            df = _parse_openaq_days(fixtures[pollutant])
        else:
            df = fetch_openaq_sensor_days(sid, start, end, api_key)
        if df.empty:
            continue
        s = df.set_index("date")["value"]
        if pollutant == "NO2":
            s = s * 1000.0  # OpenAQ ppm -> EPA ppb
        frames[pollutant] = s
    if not frames:
        raise RuntimeError("OpenAQ returned no recent data for any SF sensor.")
    out = pd.DataFrame(frames)
    return out.rename_axis("date").reset_index()


def get_weather(lat: float, lon: float, past_days: int = HISTORY_DAYS,
                fixture: dict | None = None) -> pd.DataFrame:
    """Recent + next-day daily weather from Open-Meteo (hourly -> daily)."""
    if fixture is not None:
        payload = fixture
    else:
        params = {
            "latitude": lat, "longitude": lon,
            "hourly": ",".join(weather.HOURLY_VARS),
            "past_days": past_days, "forecast_days": 2, "timezone": "UTC",
            "wind_speed_unit": "ms",  # match training data (m/s)
        }
        r = requests.get(config.OPENMETEO_FORECAST, params=params, timeout=60)
        r.raise_for_status()
        payload = r.json()
    h = pd.DataFrame(payload["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    return weather.to_daily(h)


# ---------------------------------------------------------------------------
# Assembly + prediction (shares src.features with training)
# ---------------------------------------------------------------------------
def assemble_daily(pollutants: pd.DataFrame, wx: pd.DataFrame) -> pd.DataFrame:
    df = pollutants.merge(wx, on="date", how="outer").sort_values("date")
    for c in ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
              "TEMP", "PRES", "DEWP", "RAIN", "WSPM", "RH", "WDIR"]:
        if c not in df.columns:
            df[c] = np.nan
    # continuous daily calendar so lags/rolling are well defined
    full = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    df = df.set_index("date").reindex(full).rename_axis("date").reset_index()
    return df


def load_model():
    cfg = json.loads((config.MODELS_DIR / "feature_cols.json").read_text())
    clf = joblib.load(config.MODELS_DIR / "best_sf.joblib")
    cal = joblib.load(config.MODELS_DIR / "calibrator_sf.joblib")
    return clf, cal, cfg


def _alert_score(clf, X):
    classes = list(clf.classes_)
    if 1 in classes:
        return clf.predict_proba(X)[:, classes.index(1)]
    return clf.predict(X).astype(float)


def predict_next_day(daily: pd.DataFrame, clf, cal, cfg,
                     stakeholder: str | None = None,
                     max_staleness_days: int | None = 3) -> dict:
    # src.features returns X indexed by a DatetimeIndex named "date" (no raw
    # "date"/"PM2.5_t" columns), so we select the feature day off the index.
    feat, _ = features.build_features(daily, include_fire=False)
    cols = cfg["columns"]
    for c in cols:
        if c not in feat.columns:
            feat[c] = np.nan
    # Feature day t = most recent day with a finalized PM2.5 reading AND a
    # populated autoregressive history (yesterday's PM2.5 known). The next-day
    # (t+1) forecast then legitimately uses the fc_* forecast-weather columns.
    daily_pm = daily.set_index("date")["PM2.5"]
    key = "PM2.5_lag1"
    present = (feat[key].notna() if key in feat.columns
               else feat[cols].notna().any(axis=1))
    has_today = pd.Series(
        [bool(pd.notna(daily_pm.get(d, np.nan))) for d in feat.index],
        index=feat.index)
    present = present & has_today
    if not present.any():
        raise RuntimeError("No valid feature day (missing recent PM2.5 history).")
    i = feat.index[present][-1]
    feature_date = pd.Timestamp(i)
    lag_days = (pd.Timestamp.now().normalize() - feature_date.normalize()).days
    if max_staleness_days is not None and lag_days > max_staleness_days:
        raise RuntimeError(
            f"Latest PM2.5 reading is {feature_date.date()} ({lag_days} days old). "
            "Refusing to issue a forecast from stale monitor data."
        )
    x = feat.loc[[i], cols]
    raw = float(_alert_score(clf, x)[0])
    prob = float(cal.transform([raw])[0])
    stakeholder = stakeholder or cfg.get("default_stakeholder", "School district")
    thr = cfg["thresholds"].get(stakeholder, {}).get("threshold", 0.5)
    target_date = feature_date + pd.Timedelta(days=1)
    pm_row = daily.loc[daily["date"] == feature_date, "PM2.5"]
    pm25_today = (float(pm_row.iloc[0]) if len(pm_row) and pd.notna(pm_row.iloc[0])
                  else float("nan"))
    return {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "feature_date": str(feature_date.date()),
        "target_date": str(target_date.date()),
        "pm25_today": round(pm25_today, 2),
        "alert_prob_usg": round(prob, 4),
        "stakeholder": stakeholder,
        "threshold": thr,
        "alert": int(prob >= thr),
        "risk_label": "Unhealthy for Sensitive Groups or worse"
                      if prob >= thr else "Below USG",
    }


def append_prediction(pred: dict, path: Path = PRED_CSV) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([pred])
    header = not path.exists()
    df.to_csv(path, mode="a", header=header, index=False)


# ---------------------------------------------------------------------------
# Live validation: join predictions with realized outcomes
# ---------------------------------------------------------------------------
def evaluate_live(api_key: str | None = None, path: Path = PRED_CSV) -> pd.DataFrame:
    if not path.exists():
        print("No predictions logged yet."); return pd.DataFrame()
    preds = pd.read_csv(path)
    api_key = api_key or _require_key()
    start = (pd.Timestamp(preds["target_date"].min())).strftime("%Y-%m-%d")
    end = (pd.Timestamp(preds["target_date"].max()) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    realized = fetch_openaq_sensor_days(SF_SENSORS["PM2.5"], start, end, api_key)
    realized["target_date"] = realized["date"].dt.strftime("%Y-%m-%d")
    realized["actual_pm25"] = realized["value"]
    realized["actual_cat"] = aqi.pm25_to_category(realized["actual_pm25"].values)
    realized["actual_usg"] = (aqi.category_to_ord(realized["actual_cat"]) >= aqi.ALERT_USG).astype(int)
    m = preds.merge(realized[["target_date", "actual_pm25", "actual_usg"]], on="target_date", how="inner")
    if m.empty:
        print("No realized outcomes available yet for logged target dates."); return m
    tp = int(((m["alert"] == 1) & (m["actual_usg"] == 1)).sum())
    fp = int(((m["alert"] == 1) & (m["actual_usg"] == 0)).sum())
    fn = int(((m["alert"] == 0) & (m["actual_usg"] == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    mae = float((m["pm25_today"] - m["actual_pm25"]).abs().mean())  # context only
    print(f"Live validation over {len(m)} days: precision={prec:.3f} recall={rec:.3f} "
          f"(tp={tp} fp={fp} fn={fn}); persistence PM2.5 MAE={mae:.2f}")
    m.to_csv(config.RESULTS / "live_validation.csv", index=False)
    return m


# ---------------------------------------------------------------------------
def run_live(stakeholder: str | None = None):
    key = _require_key()
    end = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    start = (datetime.now(timezone.utc) - pd.Timedelta(days=HISTORY_DAYS)).strftime("%Y-%m-%d")
    pollutants = get_sf_pollutants(key, start, end)
    wx = get_weather(*config.SF_COORD)
    daily = assemble_daily(pollutants, wx)
    clf, cal, cfg = load_model()
    pred = predict_next_day(daily, clf, cal, cfg, stakeholder)
    append_prediction(pred)
    print(json.dumps(pred, indent=2))
    return pred


def selftest():
    """Offline end-to-end test using recorded fixtures (no network, no key)."""
    from tests.fixtures_live import make_fixtures
    fx = make_fixtures()
    pollutants = get_sf_pollutants("x", "", "", fixtures=fx["openaq"])
    wx = get_weather(*config.SF_COORD, fixture=fx["weather"])
    daily = assemble_daily(pollutants, wx)
    clf, cal, cfg = load_model()
    pred = predict_next_day(daily, clf, cal, cfg, max_staleness_days=None)
    print("SELFTEST prediction:\n", json.dumps(pred, indent=2))
    assert {"target_date", "alert_prob_usg", "alert", "risk_label"} <= set(pred)
    assert 0.0 <= pred["alert_prob_usg"] <= 1.0
    print("SELFTEST OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="fetch live data and predict")
    ap.add_argument("--evaluate", action="store_true", help="join predictions with outcomes")
    ap.add_argument("--selftest", action="store_true", help="offline fixture test")
    ap.add_argument("--stakeholder", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest()
    elif args.evaluate:
        evaluate_live()
    elif args.run:
        run_live(args.stakeholder)
    else:
        ap.print_help()
