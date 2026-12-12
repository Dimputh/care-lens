"""Per-patient top drivers for the PRIMARY output: needs care in year 2 (artifacts/need_model.joblib).

    python src/explain_need.py

Writes artifacts/need_drivers.parquet with exactly the patient_drivers.parquet schema
(carelens.explain.DRIVER_COLUMNS), top-5 non-demographic drivers per person.

Method: the need model is Pipeline(prep, LogisticRegression). For a linear model with independent features the
exact (interventional) SHAP value of transformed column j is coef_j * (x_j - mean_j), using the mean over all
persons of the transformed matrix as the background. Transformed columns (scaled value, missing indicator,
one-hot levels) are summed back to their original feature with the same mapping as src/explain_model.py.
base value = intercept + coef . mean, so base + sum(SHAP) = the model's log-odds for every person.
"direction" keeps the shared contract wording: "raises risk" = raises the predicted probability of needing care.
Does not retrain anything.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from carelens import config as C  # noqa: E402
from carelens import explain as E  # noqa: E402
from carelens.data import get_dataset  # noqa: E402

TOP_K = 5   # same as patient_drivers.parquet


def linear_shap(pipe, X: pd.DataFrame):
    """Exact SHAP (log-odds) for prep + linear model, grouped to original features.
    Returns (shap DataFrame n x features, base_value, logit)."""
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    features = list(X.columns)
    Xt = np.asarray(prep.transform(X), dtype=float)
    coef = np.asarray(model.coef_, float).ravel()
    mu = Xt.mean(axis=0)
    sv_t = (Xt - mu) * coef
    M = E.group_matrix(E.transformed_to_original(prep, features), features)
    S = pd.DataFrame(sv_t @ M, columns=features, index=X.index)
    base = float(np.asarray(model.intercept_).ravel()[0] + coef @ mu)
    logit = model.decision_function(Xt)
    return S, base, logit


def main():
    art = C.ARTIFACTS
    meta = json.loads((art / "need_meta.json").read_text())
    pipe = joblib.load(art / "need_model.joblib")
    features = list(meta["features"])
    fitted = list(pipe.named_steps["prep"].feature_names_in_)
    if features != fitted:
        raise SystemExit(f"need_meta.json features ({len(features)}) != fitted pipeline features ({len(fitted)})")
    ds = get_dataset(features, target=meta["target"])
    X, ids = ds.X, ds.meta[C.ID].to_numpy()
    print(f"need model: {type(pipe.named_steps['model']).__name__}, n={len(X)}, p={len(features)}")

    S, base, logit = linear_shap(pipe, X)

    # sanity: additivity in log-odds and against predict_proba
    recon = S.sum(axis=1).to_numpy() + base
    err = np.abs(recon - logit)
    p = pipe.predict_proba(X)[:, 1]
    perr = np.abs(1 / (1 + np.exp(-recon)) - p)
    print(f"base value {base:+.4f} (= {1 / (1 + np.exp(-base)):.1%}); additivity max |err| logit {err.max():.2e}, "
          f"prob {perr.max():.2e}")
    for i in np.random.default_rng(C.SEED).choice(len(X), 3, replace=False):
        print(f"  DUPERSID {ids[i]}: base {base:+.4f} + sum SHAP {S.iloc[i].sum():+.4f} = {recon[i]:+.4f}; "
              f"model logit {logit[i]:+.4f}; p={p[i]:.4f}")
    assert err.max() < 1e-8, "SHAP additivity failed"

    drivers = E.top_drivers(S, X, ids, k=TOP_K)
    assert list(drivers.columns) == E.DRIVER_COLUMNS
    assert len(drivers) == TOP_K * len(X)
    drivers.to_parquet(art / "need_drivers.parquet", index=False)
    print(f"wrote {art / 'need_drivers.parquet'} shape={drivers.shape}")

    mabs = S.abs().mean().sort_values(ascending=False)
    gi = pd.DataFrame({"feature": mabs.index, "label": [C.DESCRIPTIONS.get(f, f) for f in mabs.index],
                       "mean_abs_shap": mabs.values,
                       "demographic": mabs.index.isin(E.DEMOGRAPHIC_FEATURES)})
    print("global importance (mean |SHAP|, log-odds of USES_CARE_Y2):")
    print(gi.head(10).to_string(index=False))
    print("most frequent rank-1 drivers:")
    print(drivers[drivers["rank"] == 1].feature.value_counts().head(5).to_string())


if __name__ == "__main__":
    main()
