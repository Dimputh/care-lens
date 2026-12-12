"""Preprocessing + model factory. All preprocessing lives inside the sklearn Pipeline so it is
re-fit on every training fold (no information from test folds leaks into imputation or scaling).

Numeric preprocessing (decided after the SHAP review, reports/results/explain.md):
- Counts and income are signed-log transformed (one person with 263 outpatient visits otherwise
  dominated the linear model).
- Missing-value indicators only for features missing in >= 1% of people. Indicators for items missing in a
  handful of people (e.g. 6) got huge, unstable coefficients.
"""
from functools import lru_cache

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config as C

LOG_FEATURES = ["OBTOTVY1", "OPTOTVY1", "ERTOTY1", "IPDISY1", "RXTOTY1", "RX_DRUGS_Y1", "RX_DAYSUP_Y1", "TTLPY1X"]
INDICATOR_MIN_MISSING = 0.01


def signed_log1p(X):
    X = np.asarray(X, dtype=float)
    return np.sign(X) * np.log1p(np.abs(X))


@lru_cache(maxsize=1)
def _missing_rates():
    # Label-free structural property of the inputs (which questions were asked of whom).
    from .data import load_analytic
    return load_analytic().isna().mean().to_dict()


def _numeric_block(features, indicators: bool):
    logged = [f for f in features if f in LOG_FEATURES]
    plain = [f for f in features if f not in LOG_FEATURES]
    return Pipeline([
        ("log", ColumnTransformer([
            ("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one"), logged),
            ("plain", "passthrough", plain),
        ], verbose_feature_names_out=False)),
        ("impute", SimpleImputer(strategy="median", add_indicator=indicators)),
        ("scale", StandardScaler()),
    ])


def make_preprocessor(features):
    rates = _missing_rates()
    cat = [f for f in features if f in C.CATEGORICAL]
    num = [f for f in features if f not in C.CATEGORICAL]
    often = [f for f in num if rates.get(f, 0) >= INDICATOR_MIN_MISSING]
    rare = [f for f in num if f not in often]
    return ColumnTransformer([
        ("num", _numeric_block(often, True), often),
        ("num_rare", _numeric_block(rare, False), rare),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ], verbose_feature_names_out=False)


def make_model(name: str, **params):
    seed = params.pop("random_state", C.SEED)
    if name == "lr":
        return LogisticRegression(max_iter=5000, C=params.pop("C", 0.1), random_state=seed, **params)
    if name == "lgbm":
        return LGBMClassifier(random_state=seed, verbose=-1, n_jobs=4, **params)
    if name == "catboost":
        return CatBoostClassifier(random_seed=seed, verbose=0, thread_count=4, allow_writing_files=False, **params)
    if name == "xgb":
        return XGBClassifier(random_state=seed, n_jobs=4, eval_metric="logloss", **params)
    if name == "rf":
        return RandomForestClassifier(random_state=seed, n_jobs=4, **params)
    raise ValueError(f"unknown model {name}")


def make_pipeline(name: str, features, **params) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(features)), ("model", make_model(name, **params))])
