"""Train the selected CARE-Lens model and write the artifact contract (same schema as train_baseline).

The model + params come from the decision recorded by src/experiments/model_selection.py
(reports/results/model_decision.json); they are pinned below so this script is re-runnable on its own.
Writes (at the end only):
  artifacts/model.joblib, artifacts/model_meta.json, artifacts/oof_predictions.parquet
  reports/results/model_thresholds.csv  (operating points of the final OOF predictions)
Usage: python src/train_final.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carelens import config as C  # noqa: E402
from carelens.data import get_dataset  # noqa: E402
from carelens.evaluate import grouped_cv, threshold_table  # noqa: E402
from carelens.pipeline import make_pipeline  # noqa: E402
from train_baseline import save_artifacts  # noqa: E402

# Pinned from reports/results/model_decision.json (see reports/results/model_selection.md)
MODEL = "lr"
PARAMS = {"C": 0.01}   # nested inner search chose 0.01 in 3/5 outer folds and on all rows
FLAG_RATE = 0.15


def main():
    ds = get_dataset()
    oof, folds, per_fold = grouped_cv(make_pipeline(MODEL, list(ds.X.columns), **PARAMS),
                                      ds.X, ds.y, ds.groups, ds.weights)
    thr = threshold_table(ds.y, oof).assign(model=MODEL)
    thr["true_positives"] = (thr.sensitivity * ds.y.sum()).round().astype(int)
    thr["flagged_per_1000"] = (thr.flag_rate * 1000).round().astype(int)
    thr["cases_found_per_1000"] = (thr.ppv * thr.flag_rate * 1000).round(1)
    thr["reviews_per_case_found"] = 1 / thr.ppv
    # artifacts written last, after every computation succeeded
    meta = save_artifacts(MODEL, dict(PARAMS), ds, oof, folds, per_fold, flag_rate=FLAG_RATE)
    thr.to_csv(C.RESULTS / "model_thresholds.csv", index=False)
    print(json.dumps(meta["cv"], indent=2))
    print(thr.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
