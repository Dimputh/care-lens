"""Pipeline integrity tests: dataset, leakage guards, household-grouped folds, preprocessing, artifact schemas.

Artifact checks are skipped when the artifact has not been generated yet."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data" / "processed" / "care_lens_analytic.parquet"
ART = ROOT / "artifacts"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="analytic dataset not built (python src/build_dataset.py)")

if DATA.exists():
    from carelens import config as C
    from carelens.data import get_dataset, load_analytic
    from carelens.evaluate import fold_ids
    from carelens.pipeline import make_pipeline, make_preprocessor


@pytest.fixture(scope="module")
def df():
    return load_analytic()


# ----------------------------------------------------------------------------- dataset
def test_dataset_shape_and_unique_ids(df):
    log = json.loads((ROOT / "data" / "processed" / "cleaning_log.json").read_text())
    assert len(df) == log["final_persons"]
    assert len(df) > 10_000
    assert df[C.ID].is_unique, "duplicate DUPERSID"
    assert set(df.PANEL.unique()) == {24, 25}
    assert df[C.TARGET].isin([0, 1]).all()
    assert int(df[C.TARGET].sum()) == log["positives"]
    assert df[C.GROUP].nunique() == log["households"]


def test_persons_nested_in_households(df):
    # each person belongs to exactly one household; DUPERSID starts with its DUID
    assert (df[C.ID].astype(str).str[:-3] == df[C.GROUP].astype(str)).all()


# ----------------------------------------------------------------------------- leakage guards
@pytest.mark.parametrize("features", ["MAIN_FEATURES", "P24_FEATURES"])
def test_no_outcome_in_features(features):
    feats = getattr(C, features)
    assert C.TARGET not in feats
    assert not [f for f in feats if f.startswith("Y2_")]
    assert not set(feats) & set(C.LEAKAGE_COLS)
    assert not set(feats) & set(C.DROPPED)


def test_main_features_exclude_communication():
    assert not set(C.MAIN_FEATURES) & set(C.COMMUNICATION)


def test_get_dataset_rejects_leaky_features(df):
    with pytest.raises(ValueError):
        get_dataset(features=C.MAIN_FEATURES + [C.LEAKAGE_COLS[0]], df=df)


# ----------------------------------------------------------------------------- grouped CV
def test_folds_never_split_household(df):
    ds = get_dataset(df=df)
    folds = fold_ids(ds.y, ds.groups)
    assert (folds >= 0).all()
    per_hh = pd.Series(folds).groupby(ds.groups).nunique()
    assert (per_hh == 1).all(), f"{int((per_hh > 1).sum())} households split across folds"
    # folds are reasonably balanced in outcome rate
    rates = pd.Series(ds.y).groupby(folds).mean()
    assert rates.max() - rates.min() < 0.02


def test_folds_deterministic(df):
    ds = get_dataset(df=df)
    assert np.array_equal(fold_ids(ds.y, ds.groups), fold_ids(ds.y, ds.groups))


# ----------------------------------------------------------------------------- preprocessing
def test_preprocessing_fits_small_sample(df):
    ds = get_dataset(df=df)
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.choice(np.where(ds.y == k)[0], 150, replace=False) for k in (0, 1)])
    X, y = ds.X.iloc[idx], ds.y[idx]
    Xt = make_preprocessor(list(X.columns)).fit_transform(X)
    assert Xt.shape[0] == len(X) and not np.isnan(Xt).any()
    pipe = make_pipeline("lr", list(X.columns)).fit(X, y)
    p = pipe.predict_proba(ds.X.iloc[:200])[:, 1]
    assert p.shape == (200,) and ((p >= 0) & (p <= 1)).all()


# ----------------------------------------------------------------------------- artifact schemas
def _need(path: Path):
    if not path.exists():
        pytest.skip(f"{path.name} not generated yet")


def test_model_meta_schema():
    _need(ART / "model_meta.json")
    m = json.loads((ART / "model_meta.json").read_text())
    for k in ["model", "params", "features", "cv", "threshold", "flag_rate", "n", "positives", "cv_scheme",
              "trained_at"]:
        assert k in m, k
    for k in ["auroc", "auroc_sd", "auprc", "brier", "auroc_weighted", "pooled_oof",
              "auroc_95ci_cluster_bootstrap"]:
        assert k in m["cv"], k
    lo, hi = m["cv"]["auroc_95ci_cluster_bootstrap"]
    assert 0.5 < lo <= m["cv"]["pooled_oof"]["auroc"] <= hi < 1
    assert not set(m["features"]) & set(C.LEAKAGE_COLS + [C.TARGET])
    assert 0 < m["flag_rate"] < 1 and 0 < m["threshold"] < 1


def test_oof_predictions_schema(df):
    _need(ART / "oof_predictions.parquet")
    o = pd.read_parquet(ART / "oof_predictions.parquet")
    assert {"DUPERSID", "DUID", "PANEL", "LONGWT", "y", "risk", "fold"} <= set(o.columns)
    assert len(o) == len(df) and o.DUPERSID.is_unique
    assert set(o.DUPERSID) == set(df[C.ID])
    assert o.risk.between(0, 1).all()
    assert (o.groupby("DUID").fold.nunique() == 1).all(), "OOF folds split a household"
    merged = o.merge(df[[C.ID, C.TARGET]], on=C.ID)
    assert (merged.y == merged[C.TARGET]).all()


def test_patient_drivers_schema():
    _need(ART / "patient_drivers.parquet")
    d = pd.read_parquet(ART / "patient_drivers.parquet")
    cols = {"DUPERSID", "rank", "feature", "label", "signal", "value_raw", "value_text", "shap", "direction"}
    assert cols <= set(d.columns)
    assert d["rank"].between(1, 5).all()
    assert not d.duplicated(["DUPERSID", "rank"]).any()
    assert set(d.direction.unique()) <= {"raises risk", "lowers risk"}
    assert ((d.shap > 0) == (d.direction == "raises risk")).mean() > 0.99
    assert not set(d.feature) & set(C.LEAKAGE_COLS + [C.TARGET])


def test_review_notes_schema():
    _need(ART / "review_notes.jsonl")
    lines = [ln for ln in (ART / "review_notes.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines
    for ln in lines:
        n = json.loads(ln)
        for k in ["DUPERSID", "risk", "summary", "drivers", "actions", "urgency", "verification", "generated_by"]:
            assert k in n, k
        assert isinstance(n["actions"], list) and isinstance(n["drivers"], list)
        assert "passed" in n["verification"]
