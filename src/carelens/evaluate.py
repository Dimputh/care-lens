"""Household-grouped cross-validation and metrics.

Every number reported by the project should come through `grouped_cv` so the CV scheme is identical
everywhere (StratifiedGroupKFold on household, 5 folds, seed 42)."""
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C


def fold_ids(y, groups, n_folds=C.N_FOLDS, seed=C.SEED) -> np.ndarray:
    folds = np.full(len(y), -1)
    for k, (_, te) in enumerate(StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
                                .split(np.zeros(len(y)), y, groups)):
        folds[te] = k
    return folds


def metrics(y, p, w=None) -> dict:
    return {
        "auroc": roc_auc_score(y, p, sample_weight=w),
        "auprc": average_precision_score(y, p, sample_weight=w),
        "brier": brier_score_loss(y, p, sample_weight=w),
        "prevalence": float(np.average(y, weights=w)),
    }


def grouped_cv(pipeline, X: pd.DataFrame, y, groups, weights=None, n_folds=C.N_FOLDS, seed=C.SEED,
               fit_params: Callable = None):
    """Return (oof_pred, folds, per_fold DataFrame). `pipeline` is cloned per fold.
    fit_params(y_train) -> dict of extra fit kwargs (e.g. sample weights) if needed."""
    folds = fold_ids(y, groups, n_folds, seed)
    oof = np.zeros(len(y))
    rows = []
    for k in range(n_folds):
        tr, te = folds != k, folds == k
        m = clone(pipeline)
        m.fit(X[tr], y[tr], **(fit_params(y[tr]) if fit_params else {}))
        oof[te] = m.predict_proba(X[te])[:, 1]
        r = {"fold": k, **metrics(y[te], oof[te])}
        if weights is not None:
            r["auroc_weighted"] = roc_auc_score(y[te], oof[te], sample_weight=weights[te])
        rows.append(r)
    return oof, folds, pd.DataFrame(rows)


def summarize(per_fold: pd.DataFrame) -> dict:
    out = {}
    for c in [c for c in per_fold.columns if c != "fold"]:
        out[c] = round(float(per_fold[c].mean()), 4)
        out[f"{c}_sd"] = round(float(per_fold[c].std()), 4)
    return out


def cluster_bootstrap_ci(y, p, groups, stat=roc_auc_score, n=1000, seed=C.SEED, alpha=0.05):
    """95% CI resampling whole households (respects within-household correlation)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by_g = pd.Series(np.arange(len(y))).groupby(inv).apply(np.array).to_list()
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([idx_by_g[i] for i in pick])
        if y[idx].min() == y[idx].max():
            continue
        vals.append(stat(y[idx], p[idx]))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def threshold_table(y, p, flag_rates=(0.05, 0.10, 0.15, 0.20, 0.30)) -> pd.DataFrame:
    """Operating points framed as 'review the top X% riskiest patients'."""
    rows = []
    for fr in flag_rates:
        thr = np.quantile(p, 1 - fr)
        flag = p >= thr
        tp = int((flag & (y == 1)).sum())
        rows.append({
            "flag_rate": fr, "threshold": float(thr), "flagged": int(flag.sum()),
            "sensitivity": tp / max(int(y.sum()), 1),
            "ppv": tp / max(int(flag.sum()), 1),
            "specificity": int((~flag & (y == 0)).sum()) / max(int((y == 0).sum()), 1),
            "lift": (tp / max(int(flag.sum()), 1)) / y.mean(),
        })
    return pd.DataFrame(rows)
