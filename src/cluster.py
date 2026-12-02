"""Regime discovery and anomaly detection on daily pollutant+weather states.

K-means / GMM cluster daily standardized states to find air-quality *regimes*
(e.g., clean marine, stagnant inversion, smoke). k is chosen by silhouette
(k-means) and BIC (GMM). Isolation Forest flags extreme days for comparison
against known smoke events. All fitting uses training-period statistics only
where a split is provided.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from . import config

CLUSTER_VARS = ["PM2.5", "PM10", "NO2", "O3", "CO", "TEMP", "RH", "WSPM", "PRES", "RAIN"]


def _prep(daily: pd.DataFrame):
    cols = [c for c in CLUSTER_VARS if c in daily.columns and daily[c].notna().any()]
    X = daily[cols].copy()
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    Xs = sc.fit_transform(imp.fit_transform(X))
    return Xs, cols, imp, sc


def choose_k_kmeans(Xs, ks=range(2, 9), seed=config.RANDOM_SEED):
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(Xs)
        rows.append({"k": k, "silhouette": silhouette_score(Xs, km.labels_),
                     "inertia": km.inertia_})
    return pd.DataFrame(rows)


def choose_k_gmm(Xs, ks=range(2, 9), seed=config.RANDOM_SEED):
    rows = []
    for k in ks:
        gm = GaussianMixture(n_components=k, random_state=seed, covariance_type="full").fit(Xs)
        rows.append({"k": k, "bic": gm.bic(Xs), "aic": gm.aic(Xs)})
    return pd.DataFrame(rows)


def fit_kmeans(daily, k, seed=config.RANDOM_SEED):
    Xs, cols, imp, sc = _prep(daily)
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(Xs)
    labels = km.labels_
    pca = PCA(n_components=2, random_state=seed).fit(Xs)
    coords = pca.transform(Xs)
    centers = pd.DataFrame(sc.inverse_transform(km.cluster_centers_), columns=cols)
    return {"labels": labels, "coords": coords, "centers": centers,
            "cols": cols, "Xs": Xs, "pca": pca}


def label_regimes(centers: pd.DataFrame) -> dict:
    """Heuristic names for clusters from their center characteristics."""
    names = {}
    pm = centers["PM2.5"] if "PM2.5" in centers else None
    for i, row in centers.iterrows():
        if pm is not None and row.get("PM2.5", 0) >= centers["PM2.5"].quantile(0.75):
            if row.get("WSPM", 1) <= centers["WSPM"].median():
                names[i] = "Stagnant / high-PM"
            else:
                names[i] = "Smoke / transported-PM"
        elif pm is not None and row.get("PM2.5", 99) <= centers["PM2.5"].quantile(0.25):
            names[i] = "Clean"
        else:
            names[i] = "Moderate / mixed"
    return names


def isolation_forest(daily, contamination=0.03, seed=config.RANDOM_SEED):
    Xs, cols, imp, sc = _prep(daily)
    iso = IsolationForest(contamination=contamination, random_state=seed).fit(Xs)
    scores = -iso.score_samples(Xs)  # higher = more anomalous
    flags = iso.predict(Xs) == -1
    return scores, flags
