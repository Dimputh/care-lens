"""Unit tests for the two-model (needs care = primary, care-gap = secondary) contract in app/dashboard_data.py,
plus the need_drivers.parquet schema produced by src/explain_need.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import dashboard_data as D  # noqa: E402

REAL_ART = ROOT / "artifacts"
PRIORITIES = {"High need + gap risk", "Gap risk only", "Needs care, low gap risk", "Low priority"}


@pytest.fixture
def empty_art(tmp_path, monkeypatch):
    monkeypatch.setenv("CARELENS_ARTIFACTS", str(tmp_path))
    return tmp_path


def _oof(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"DUPERSID": np.arange(1000, 1000 + n), "DUID": np.arange(n) // 2,
                         "PANEL": 24, "y": rng.integers(0, 2, n), "risk": rng.random(n)})


def _outputs(oof, seed=1):
    rng = np.random.default_rng(seed)
    p = rng.random(len(oof))
    return pd.DataFrame({"DUPERSID": oof.DUPERSID, "DUID": oof.DUID, "PANEL": oof.PANEL,
                         "needs_care_prob": p, "needs_care": (p >= 0.5).astype(int),
                         "needs_care_actual": rng.integers(0, 2, len(oof)),
                         "care_gap_risk": oof.risk, "care_gap_actual": oof.y,
                         "care_gap_flag": (oof.risk >= 0.85).astype(int)})


# ----------------------------------------------------------------------------- loaders
@pytest.mark.parametrize("loader", ["load_need_meta", "load_outputs", "load_need_drivers"])
def test_need_loaders_return_none_when_missing(empty_art, loader):
    assert getattr(D, loader)() is None


def test_need_loaders_read_files(empty_art):
    (empty_art / "need_meta.json").write_text('{"target": "USES_CARE_Y2", "decision_threshold": 0.79}')
    oof = _oof()
    _outputs(oof).to_parquet(empty_art / "patient_outputs.parquet", index=False)
    assert D.load_need_meta()["decision_threshold"] == 0.79
    assert len(D.load_outputs()) == len(oof)


# ----------------------------------------------------------------------------- build_queue
def test_build_queue_merges_need_columns_without_changing_rows():
    oof = _oof()
    out = _outputs(oof)
    q = D.build_queue(oof, None, None, None, outputs=out)
    assert len(q) == len(oof)
    for c in ["needs_care_prob", "needs_care", "needs_care_actual"]:
        assert c in q.columns
    m = q.set_index("DUPERSID").needs_care_prob
    pd.testing.assert_series_equal(m.sort_index(), out.set_index("DUPERSID").needs_care_prob.sort_index(),
                                   check_names=False)
    assert q.risk.is_monotonic_decreasing and list(q["rank"]) == list(range(1, len(q) + 1))


def test_build_queue_partial_outputs_keeps_rows():
    oof = _oof()
    out = _outputs(oof).iloc[:10]              # only some persons covered
    q = D.build_queue(oof, None, None, None, outputs=out)
    assert len(q) == len(oof)
    assert q.needs_care_prob.notna().sum() == 10


def test_build_queue_without_outputs():
    oof = _oof()
    q = D.build_queue(oof, None, None, None, outputs=None)
    q2 = D.build_queue(oof, None, None, None)
    assert len(q) == len(oof)
    assert "needs_care_prob" not in q.columns
    pd.testing.assert_frame_equal(q, q2)


# ----------------------------------------------------------------------------- labels
@pytest.mark.parametrize("prob,thr,expected", [
    (0.9, 0.79, "Likely needs care"),
    (0.79, 0.79, "Likely needs care"),
    (0.5, 0.79, "Unlikely to need care"),
    (None, 0.79, "n/a"),
    (float("nan"), 0.79, "n/a"),
    (np.nan, 0.79, "n/a"),
])
def test_need_care_label(prob, thr, expected):
    assert D.need_care_label(prob, thr) == expected


# ----------------------------------------------------------------------------- priority
def test_add_priority_all_four_categories():
    df = pd.DataFrame({"needs_care": [1, 0, 1, 0], "care_gap_flag": [1, 1, 0, 0]})
    out = D.add_priority(df)
    assert list(out.priority) == ["High need + gap risk", "Gap risk only", "Needs care, low gap risk",
                                  "Low priority"]
    assert "priority" not in df.columns          # input not mutated


def test_add_priority_without_need_columns():
    q = D.build_queue(_oof(), None, None, None)
    out = D.add_priority(q)
    assert len(out) == len(q)
    assert set(out.priority) <= {"Gap risk only", "Low priority"}
    assert ((out.priority == "Gap risk only") == out.flagged.astype(bool)).all()


def test_add_priority_on_merged_queue():
    oof = _oof()
    q = D.add_priority(D.build_queue(oof, None, None, None, outputs=_outputs(oof)))
    assert set(q.priority) <= PRIORITIES
    assert q.priority.notna().all() and len(q) == len(oof)


# ----------------------------------------------------------------------------- need_drivers schema
def test_need_drivers_schema_matches_patient_drivers():
    a, b = REAL_ART / "need_drivers.parquet", REAL_ART / "patient_drivers.parquet"
    if not (a.exists() and b.exists()):
        pytest.skip("need_drivers.parquet / patient_drivers.parquet not generated yet")
    need, gap = pd.read_parquet(a), pd.read_parquet(b)
    assert list(need.columns) == list(gap.columns)
    assert [str(t) for t in need.dtypes] == [str(t) for t in gap.dtypes]
    k_need = need.groupby("DUPERSID").size()
    k_gap = gap.groupby("DUPERSID").size()
    assert k_need.nunique() == 1 and k_need.iloc[0] == k_gap.iloc[0]
    assert set(need.DUPERSID) == set(gap.DUPERSID)
    assert ((need.shap > 0) == (need.direction == "raises risk")).all()
