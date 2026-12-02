"""Assembly layer: load processed daily data -> model-ready matrices.

Combines features (src.features), targets (src.targets), and time splits
(src.splits) into a single object per region, used by every notebook and
experiment runner so there is no duplicated logic.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config, features, splits, targets


@dataclass
class RegionData:
    region: str
    daily: pd.DataFrame            # processed daily frame (continuous calendar)
    feat: pd.DataFrame             # feature matrix (has 'date')
    groups: dict                   # feature-group -> columns
    tgt: pd.DataFrame              # targets (has 'date')
    dates: pd.Series = field(default=None)

    def __post_init__(self):
        self.dates = pd.to_datetime(self.feat["date"]).reset_index(drop=True)

    def Xy(self, feature_set: str = "no_fire", target: str = "y_usg",
           dropna_target: bool = True):
        cols = features.feature_set(self.groups, feature_set)
        cols = [c for c in cols if c in self.feat.columns]
        X = self.feat[cols].copy()
        y = self.tgt[target].copy()
        d = self.dates
        if dropna_target:
            mask = y.notna().to_numpy()
            return X.loc[mask].reset_index(drop=True), \
                   y.loc[mask].reset_index(drop=True), \
                   d.loc[mask].reset_index(drop=True), cols
        return X, y, d, cols


def load_region(region: str) -> RegionData:
    fn = "beijing_daily.csv" if region == "Beijing" else "sf_daily.csv"
    daily = pd.read_csv(config.DATA_PROCESSED / fn, parse_dates=["date"])
    daily = daily.sort_values("date").reset_index(drop=True)
    include_fire = region == "SanFrancisco"
    X, meta = features.build_features(daily, region=region, feature_set="all",
                                      include_fire=include_fire)
    feat = X.reset_index()  # restore a 'date' column for legacy consumers
    tgt = targets.build_targets(daily).reset_index()
    return RegionData(region=region, daily=daily, feat=feat, groups=meta, tgt=tgt)


def region_split(rd: RegionData, target="y_usg", feature_set="no_fire"):
    """Return train/val/test splits as dicts of arrays for a region."""
    X, y, d, cols = rd.Xy(feature_set=feature_set, target=target)
    if rd.region == "SanFrancisco":
        tr, va, te = splits.time_masks(d, splits.SF_TEST_START, splits.SF_VAL_START)
    else:
        tr, te = splits.time_masks(d, splits.BEIJING_TEST_START)
        va = np.zeros(len(d), dtype=bool)
    return {
        "X": X, "y": y, "dates": d, "cols": cols,
        "train": tr, "val": va, "test": te,
    }
