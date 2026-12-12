"""Baseline model + the artifacts contract every downstream module reads.

Writes (overwritten later by src/train_final.py with the selected model, same schema):
  artifacts/model.joblib            fitted sklearn Pipeline (prep + model) on ALL rows, MAIN_FEATURES
  artifacts/model_meta.json         {model, params, features, cv metrics, threshold, flag_rate, trained_at}
  artifacts/oof_predictions.parquet DUPERSID, DUID, PANEL, LONGWT, y, risk (out-of-fold), fold
Usage: python src/train_baseline.py
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carelens import config as C  # noqa: E402
from carelens.data import get_dataset  # noqa: E402
from carelens.evaluate import cluster_bootstrap_ci, grouped_cv, metrics, summarize, threshold_table  # noqa: E402
from carelens.pipeline import make_pipeline  # noqa: E402


def save_artifacts(name, params, ds, oof, folds, per_fold, flag_rate=0.15):
    pipe = make_pipeline(name, list(ds.X.columns), **params)
    pipe.fit(ds.X, ds.y)
    joblib.dump(pipe, C.ARTIFACTS / "model.joblib")

    pooled = metrics(ds.y, oof)
    lo, hi = cluster_bootstrap_ci(ds.y, oof, ds.groups, n=500)
    thr = float(np.quantile(oof, 1 - flag_rate))
    meta = {
        "model": name, "params": params, "features": list(ds.X.columns),
        "cv": {**summarize(per_fold), "pooled_oof": {k: round(v, 4) for k, v in pooled.items()},
               "auroc_95ci_cluster_bootstrap": [round(lo, 4), round(hi, 4)]},
        "threshold": thr, "flag_rate": flag_rate,
        "n": int(len(ds)), "positives": int(ds.y.sum()),
        "cv_scheme": f"StratifiedGroupKFold(n_splits={C.N_FOLDS}, groups=DUID, seed={C.SEED})",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    (C.ARTIFACTS / "model_meta.json").write_text(json.dumps(meta, indent=2))
    out = ds.meta[[C.ID, C.GROUP, "PANEL", C.WEIGHT]].assign(y=ds.y, risk=oof, fold=folds)
    out.to_parquet(C.ARTIFACTS / "oof_predictions.parquet", index=False)
    return meta


def main():
    ds = get_dataset()
    name, params = "lr", {"C": 0.1}
    oof, folds, per_fold = grouped_cv(make_pipeline(name, list(ds.X.columns), **params),
                                      ds.X, ds.y, ds.groups, ds.weights)
    meta = save_artifacts(name, params, ds, oof, folds, per_fold)
    print(json.dumps(meta["cv"], indent=2))
    print(threshold_table(ds.y, oof).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
