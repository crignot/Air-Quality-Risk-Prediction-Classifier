"""Model factory: baselines, ML classifiers/regressors, and a PyTorch NN.

All ML models are wrapped in an sklearn ``Pipeline`` that imputes (median) and
scales *inside* cross-validation, so those statistics are fit on the training
fold only -- never on validation/test. Class imbalance is handled with
``class_weight='balanced'`` where supported, and optionally with SMOTE applied
to the training folds only (via imbalanced-learn's pipeline).

Gradient boosting uses XGBoost when importable, otherwise falls back to
scikit-learn's HistGradientBoosting (documented).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import aqi, config

# ---- optional gradient boosting backend -----------------------------------
try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except Exception:  # pragma: no cover
    HAS_XGB = False
    from sklearn.ensemble import (HistGradientBoostingClassifier as _HGBC,
                                  HistGradientBoostingRegressor as _HGBR)


# ===========================================================================
# Baselines (operate on the daily frame's current-day AQI, not the feature mx)
# ===========================================================================
class PersistenceClassifier:
    """Tomorrow's category = today's category."""
    name = "Persistence"

    def fit(self, today_ord, y=None):
        return self

    def predict(self, today_ord):
        return np.asarray(today_ord, dtype=float)


class SeasonalClimatology:
    """Predict the modal next-day category for the day-of-year (+/- window)."""
    name = "Climatology"

    def __init__(self, window: int = 7):
        self.window = window
        self.table_ = {}
        self.global_mode_ = 0

    def fit(self, doy, y):
        doy = np.asarray(doy).astype(int)
        y = np.asarray(y).astype(int)
        self.global_mode_ = int(pd.Series(y).mode().iloc[0])
        for d in range(1, 367):
            diff = np.minimum(np.abs(doy - d), 366 - np.abs(doy - d))
            sel = y[diff <= self.window]
            if len(sel):
                self.table_[d] = int(pd.Series(sel).mode().iloc[0])
        return self

    def predict(self, doy):
        doy = np.asarray(doy).astype(int)
        return np.array([self.table_.get(int(d), self.global_mode_) for d in doy], dtype=float)


# ===========================================================================
# PyTorch MLP (sklearn-style) -- the required Neural Network
# ===========================================================================
class TorchMLPClassifier:
    """Small, regularized feed-forward net with class weights and early-ish
    stopping. Sklearn-like API so it drops into the same evaluation code."""
    name = "TorchMLP"

    def __init__(self, hidden=(64, 32), epochs=200, lr=1e-3, weight_decay=1e-4,
                 dropout=0.2, class_weight=True, random_state=config.RANDOM_SEED):
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.class_weight = class_weight
        self.random_state = random_state

    def fit(self, X, y):
        import torch
        import torch.nn as nn
        torch.manual_seed(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(int)
        self.classes_ = np.unique(y)
        self._cls_to_idx = {c: i for i, c in enumerate(self.classes_)}
        yi = np.array([self._cls_to_idx[v] for v in y])
        n_out = len(self.classes_)

        layers, prev = [], X.shape[1]
        for h in self.hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(self.dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.net_ = nn.Sequential(*layers)

        if self.class_weight:
            counts = np.bincount(yi, minlength=n_out).astype(float)
            w = len(yi) / (n_out * np.clip(counts, 1, None))
            weight = torch.tensor(w, dtype=torch.float32)
        else:
            weight = None
        crit = nn.CrossEntropyLoss(weight=weight)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr,
                               weight_decay=self.weight_decay)
        Xt = torch.tensor(X)
        yt = torch.tensor(yi, dtype=torch.long)
        self.net_.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            out = self.net_(Xt)
            loss = crit(out, yt)
            loss.backward()
            opt.step()
        return self

    def predict_proba(self, X):
        import torch
        self.net_.eval()
        with torch.no_grad():
            out = self.net_(torch.tensor(np.asarray(X, dtype=np.float32)))
            p = torch.softmax(out, dim=1).numpy()
        return p

    def predict(self, X):
        p = self.predict_proba(X)
        return self.classes_[np.argmax(p, axis=1)]


# ===========================================================================
# Factory
# ===========================================================================
def _gb_classifier(random_state, scale_pos_weight=None):
    if HAS_XGB:
        return XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            tree_method="hist", random_state=random_state, n_jobs=4,
            eval_metric="mlogloss",
        )
    return _HGBC(max_iter=300, learning_rate=0.05, max_depth=None,
                 random_state=random_state)


def make_classifier(name: str, class_weight=True, random_state=config.RANDOM_SEED,
                    use_smote: bool = False) -> Pipeline:
    name = name.lower()
    cw = "balanced" if class_weight else None
    steps = [("impute", SimpleImputer(strategy="median"))]

    if name == "knn":
        steps += [("scale", StandardScaler()),
                  ("clf", KNeighborsClassifier(n_neighbors=15, weights="distance"))]
    elif name in ("logreg", "logistic"):
        steps += [("scale", StandardScaler()),
                  ("clf", LogisticRegression(max_iter=2000, class_weight=cw,
                                             multi_class="auto", C=1.0))]
    elif name in ("rf", "randomforest"):
        steps += [("clf", RandomForestClassifier(
            n_estimators=400, max_depth=None, min_samples_leaf=2,
            class_weight=cw if cw else None, random_state=random_state, n_jobs=4))]
    elif name in ("gb", "xgb", "gradientboosting"):
        steps += [("clf", _gb_classifier(random_state))]
    elif name == "mlp":
        steps += [("scale", StandardScaler()),
                  ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                        max_iter=500, random_state=random_state))]
    elif name in ("torchmlp", "nn"):
        steps += [("scale", StandardScaler()),
                  ("clf", TorchMLPClassifier(class_weight=class_weight,
                                             random_state=random_state))]
    else:
        raise ValueError(f"unknown classifier {name}")

    if use_smote:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        # Insert SMOTE after imputation/scaling, before the classifier.
        imb_steps = steps[:-1] + [("smote", SMOTE(random_state=random_state)), steps[-1]]
        return ImbPipeline(imb_steps)
    return Pipeline(steps)


def make_regressor(name: str = "gb", random_state=config.RANDOM_SEED) -> Pipeline:
    steps = [("impute", SimpleImputer(strategy="median"))]
    name = name.lower()
    if name in ("gb", "xgb"):
        if HAS_XGB:
            est = XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05,
                               subsample=0.8, colsample_bytree=0.8,
                               tree_method="hist", random_state=random_state, n_jobs=4)
        else:
            est = _HGBR(max_iter=400, learning_rate=0.05, random_state=random_state)
        steps += [("reg", est)]
    elif name == "rf":
        steps += [("reg", RandomForestRegressor(n_estimators=400, n_jobs=4,
                                                 random_state=random_state))]
    else:
        raise ValueError(f"unknown regressor {name}")
    return Pipeline(steps)


CLASSIFIER_NAMES = ["knn", "logreg", "rf", "gb", "mlp", "torchmlp"]
