"""Phase 1 EDA figures: time series, seasonality, missingness, class balance.

Run:  python -m src.run_eda
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt  # noqa: E402

from . import aqi, config, datasets, viz  # noqa: E402

VARS_MISS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "RH", "WSPM", "RAIN"]


def timeseries():
    viz.set_style()
    bj = pd.read_csv(config.DATA_PROCESSED / "beijing_daily.csv", parse_dates=["date"])
    sf = pd.read_csv(config.DATA_PROCESSED / "sf_daily.csv", parse_dates=["date"])
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=False)
    for ax, df, name in [(axes[0], bj, "Beijing"), (axes[1], sf, "San Francisco")]:
        ax.plot(df["date"], df["PM2.5"], lw=0.6, color=viz.REGION_COLORS[
            "Beijing" if name == "Beijing" else "SanFrancisco"])
        ax.axhline(55.5, color="red", ls=":", alpha=0.6, label="Unhealthy (55.5)")
        ax.axhline(35.5, color="orange", ls=":", alpha=0.6, label="USG (35.5)")
        ax.set_title(f"Daily PM2.5 — {name}")
        ax.set_ylabel("PM2.5 (ug/m3)")
        ax.legend(fontsize=8)
    viz.save(fig, "eda_timeseries_pm25")


def seasonality():
    viz.set_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, region, fn in [(axes[0], "Beijing", "beijing_daily.csv"),
                           (axes[1], "San Francisco", "sf_daily.csv")]:
        df = pd.read_csv(config.DATA_PROCESSED / fn, parse_dates=["date"])
        df["month"] = df["date"].dt.month
        data = [df[df["month"] == m]["PM2.5"].dropna() for m in range(1, 13)]
        ax.boxplot(data, showfliers=False)
        ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
        ax.set_title(f"PM2.5 seasonality — {region}")
        ax.set_ylabel("PM2.5 (ug/m3)")
    viz.save(fig, "eda_seasonality")


def missingness():
    viz.set_style()
    fig, ax = plt.subplots(figsize=(9, 5))
    rows = {}
    for region, fn in [("Beijing", "beijing_daily.csv"), ("San Francisco", "sf_daily.csv")]:
        df = pd.read_csv(config.DATA_PROCESSED / fn)
        rows[region] = [df[v].isna().mean() * 100 if v in df else 100.0 for v in VARS_MISS]
    miss = pd.DataFrame(rows, index=VARS_MISS)
    miss.plot(kind="bar", ax=ax, color=[viz.REGION_COLORS["Beijing"], viz.REGION_COLORS["SanFrancisco"]])
    ax.set_ylabel("% missing days"); ax.set_title("Missingness by variable and region")
    miss.round(1).to_csv(config.TABLES / "missingness.csv")
    viz.save(fig, "eda_missingness")


def class_balance():
    viz.set_style()
    fig, ax = plt.subplots(figsize=(10, 5))
    counts = {}
    for region, fn in [("Beijing", "beijing_daily.csv"), ("San Francisco", "sf_daily.csv")]:
        df = pd.read_csv(config.DATA_PROCESSED / fn)
        vc = df["aqi_category"].value_counts()
        counts[region] = [vc.get(c, 0) for c in aqi.CATEGORIES]
    cb = pd.DataFrame(counts, index=aqi.CATEGORIES)
    cb.plot(kind="bar", ax=ax, color=[viz.REGION_COLORS["Beijing"], viz.REGION_COLORS["SanFrancisco"]])
    ax.set_ylabel("days"); ax.set_yscale("log")
    ax.set_title("AQI category balance (log scale) — note SF rarity of unhealthy days")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
    cb.to_csv(config.TABLES / "class_balance.csv")
    viz.save(fig, "eda_class_balance")


def run():
    timeseries(); seasonality(); missingness(); class_balance()
    print("EDA figures written to results/figures/")


if __name__ == "__main__":
    run()
