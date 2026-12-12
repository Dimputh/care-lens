"""LazyPredict sweep (all classifiers LazyPredict ships) on pooled MEPS Panel 24 + 25.

Uses the cleaned analytic dataset: year-1 features -> year-2 care-gap label, household-grouped CV (StratifiedGroupKFold on DUID).
LazyPredict only does one train/test split, so we call it once per fold and average.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lazypredict.Supervised import LazyClassifier
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "lazy_sweep"
OUT.mkdir(parents=True, exist_ok=True)

DATA = ROOT / "data" / "processed" / "care_lens_analytic.parquet"  # built by src/build_dataset.py
CATEGORICAL = ["SEX", "RACETHX", "REGIONY1", "MARRYY1X", "POVCATY1", "INSCOVY1"]


def build_xy():
    df = pd.read_parquet(DATA)
    dd = pd.read_csv(ROOT / "data" / "processed" / "data_dictionary.csv")
    # communication items exist only in Panel 24 (100% missing in Panel 25), so leave them out here
    feats = dd.loc[dd.signal != "communication", "variable"].tolist()
    X = df[feats].copy()
    X[CATEGORICAL] = X[CATEGORICAL].astype("Int64").astype(str)  # strings -> one-hot in LazyPredict
    return X, df["CARE_GAP_Y2"].to_numpy(), df["DUID"].to_numpy()


def main(n_folds: int = 5):
    X, y, groups = build_xy()
    print(f"persons={len(y)} households={len(np.unique(groups))} "
          f"positives={y.sum()} prevalence={y.mean():.3f}", flush=True)

    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=42)
    per_fold = []
    for k, (tr, te) in enumerate(cv.split(X, y, groups)):
        t0 = time.time()
        clf = LazyClassifier(verbose=0, ignore_warnings=True, random_state=42)
        models, _ = clf.fit(X.iloc[tr], X.iloc[te], y[tr], y[te])
        models = models.reset_index().assign(fold=k)
        per_fold.append(models)
        models.to_csv(OUT / f"fold{k}.csv", index=False)
        print(f"fold {k}: {len(models)} models in {time.time() - t0:.0f}s", flush=True)

    allf = pd.concat(per_fold)
    summary = (allf.groupby("Model")
               .agg(ROC_AUC=("ROC AUC", "mean"), ROC_AUC_sd=("ROC AUC", "std"),
                    BalAcc=("Balanced Accuracy", "mean"), F1=("F1 Score", "mean"),
                    Accuracy=("Accuracy", "mean"), Time_s=("Time Taken", "mean"),
                    folds=("fold", "nunique"))
               .sort_values("ROC_AUC", ascending=False))
    summary.to_csv(OUT / "summary.csv")
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(summary.round(3))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
