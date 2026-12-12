"""Dashboard tests: every page renders without exceptions, with real artifacts, with none, and with
synthetic optional artifacts (drivers + review notes) that may not exist yet."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")
sys.path.insert(0, str(ROOT / "app"))
import dashboard_data as D  # noqa: E402

PAGES = ["Overview", "Review queue", "Patient detail", "Live AI notes", "Model & evidence", "Data"]
REAL_ART = ROOT / "artifacts"


def run_all_pages(at: AppTest):
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    for page in PAGES:
        at.sidebar.radio(key="nav").set_value(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])
    return at


def new_app():
    return AppTest.from_file(APP, default_timeout=120)


@pytest.fixture
def empty_env(tmp_path, monkeypatch):
    for var, sub in [("CARELENS_ARTIFACTS", "a"), ("CARELENS_RESULTS", "r"), ("CARELENS_PROCESSED", "p")]:
        (tmp_path / sub).mkdir()
        monkeypatch.setenv(var, str(tmp_path / sub))
    return tmp_path


def _driver_rows(pids, label_prefix="Feature"):
    rows = []
    for pid in pids:
        for r in range(1, 6):
            s = 0.5 / r * (1 if r != 4 else -1)
            rows.append({"DUPERSID": pid, "rank": r, "feature": f"F{r}", "label": f"{label_prefix} {r}",
                         "signal": "medication", "value_raw": 1.0, "value_text": f"value {r}", "shap": s,
                         "direction": "raises risk" if s > 0 else "lowers risk", "demographic_shap_total": -0.1})
    return pd.DataFrame(rows)


def _write_need_artifacts(art: Path, oof: pd.DataFrame, top):
    """Synthetic primary-model artifacts: need_meta.json, patient_outputs.parquet, need_drivers.parquet."""
    rng = np.random.default_rng(0)
    thr = 0.79
    prob = rng.random(len(oof))
    gap_thr = float(np.quantile(oof["risk"], 0.85))
    out = pd.DataFrame({
        "DUPERSID": oof["DUPERSID"].to_numpy(),
        "DUID": (oof["DUID"] if "DUID" in oof else oof["DUPERSID"] // 100).to_numpy(),
        "PANEL": (oof["PANEL"] if "PANEL" in oof else pd.Series(24, index=oof.index)).to_numpy(),
        "needs_care_prob": prob, "needs_care": (prob >= thr).astype(int),
        "needs_care_actual": rng.integers(0, 2, len(oof)),
        "care_gap_risk": oof["risk"].to_numpy(),
        "care_gap_actual": (oof["y"] if "y" in oof else pd.Series(0, index=oof.index)).to_numpy(),
        "care_gap_flag": (oof["risk"] >= gap_thr).astype(int).to_numpy()})
    out.to_parquet(art / "patient_outputs.parquet", index=False)
    meta = {"output": "primary: needs care in year 2", "target": "USES_CARE_Y2", "model": "lr",
            "params": {"C": 0.01}, "features": ["F1", "F2", "F3", "F4", "F5"],
            "cv": {"auroc": 0.88, "auroc_sd": 0.005, "auprc": 0.97, "auprc_sd": 0.001, "brier": 0.11,
                   "brier_sd": 0.002, "prevalence": 0.8, "prevalence_sd": 0.0,
                   "pooled_oof": {"auroc": 0.88, "auprc": 0.97, "brier": 0.11, "prevalence": 0.8},
                   "auroc_95ci_cluster_bootstrap": [0.87, 0.89]},
            "cross_panel_auroc": {"P24->P25": 0.88, "P25->P24": 0.87},
            "decision_threshold": thr, "threshold_rule": "Youden J on out-of-fold predictions",
            "at_threshold": {"threshold": thr, "sensitivity": 0.75, "specificity": 0.85, "ppv": 0.95,
                             "npv": 0.45, "accuracy": 0.77, "predicted_yes_pct": 63.0},
            "at_0.5": {"threshold": 0.5, "sensitivity": 0.94, "specificity": 0.44, "ppv": 0.87,
                       "npv": 0.65, "accuracy": 0.84, "predicted_yes_pct": 86.8},
            "n": len(oof), "positives": int(out.needs_care_actual.sum()), "weighted_rate": 0.81,
            "best_vs_lr_auroc_diff": None, "trained_at": "2026-10-14T00:00:00"}
    (art / "need_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    _driver_rows(top, "Need feature").to_parquet(art / "need_drivers.parquet", index=False)


@pytest.fixture(params=[True, False], ids=["with_need_artifacts", "without_need_artifacts"])
def synthetic_env(request, tmp_path, monkeypatch):
    """Real model outputs + synthetic drivers/notes/results in an isolated artifacts dir; parametrized so the
    primary-model artifacts (need_meta.json, patient_outputs.parquet, need_drivers.parquet) are present or absent."""
    if not (REAL_ART / "oof_predictions.parquet").exists():
        pytest.skip("oof_predictions.parquet not generated yet")
    art, res = tmp_path / "a", tmp_path / "r"
    art.mkdir(), res.mkdir()
    for f in ["model_meta.json", "oof_predictions.parquet"]:
        if (REAL_ART / f).exists():
            shutil.copy(REAL_ART / f, art / f)
    oof = pd.read_parquet(art / "oof_predictions.parquet")
    top = oof.sort_values("risk", ascending=False).DUPERSID.head(3).tolist()
    _driver_rows(top).to_parquet(art / "patient_drivers.parquet", index=False)
    if request.param:
        _write_need_artifacts(art, oof, top)
    notes = [{"DUPERSID": pid, "risk": 0.8, "risk_percentile": 99.9, "generated_by": "template",
              "summary": "Synthetic summary.", "drivers": [],
              "actions": [{"action_id": "A1", "action": "Call patient", "rationale": "test", "driver": "F1"}],
              "urgency": "high", "caveats": ["synthetic"],
              "verification": {"passed": i != 1, "score": 0.9, "issues": [] if i != 1 else ["bad claim"]},
              "generated_at": "2026-10-07T00:00:00"} for i, pid in enumerate(top)]
    (art / "review_notes.jsonl").write_text("\n".join(json.dumps(n) for n in notes) + "\nnot json\n",
                                            encoding="utf-8")
    pd.DataFrame({"model": ["lr", "lgbm"], "auroc": [0.81, 0.80]}).to_csv(res / "model_comparison.csv", index=False)
    pd.DataFrame({"group": ["a", "b"], "auroc": [0.8, 0.79]}).to_csv(res / "fairness_table.csv", index=False)
    (res / "ablation.md").write_text("# Ablation\nsynthetic", encoding="utf-8")
    monkeypatch.setenv("CARELENS_ARTIFACTS", str(art))
    monkeypatch.setenv("CARELENS_RESULTS", str(res))
    return top


def test_pages_with_current_artifacts():
    run_all_pages(new_app())


NEED_ARTIFACTS = ["need_meta.json", "patient_outputs.parquet", "need_drivers.parquet"]


def test_real_need_artifacts_present():
    """The real artifacts dir carries the primary-model outputs the dashboard reads."""
    missing = [f for f in NEED_ARTIFACTS if not (REAL_ART / f).exists()]
    if missing:
        pytest.skip(f"not generated yet: {missing}")
    assert D.load_need_meta()["target"] == "USES_CARE_Y2"
    out, oof = D.load_outputs(), D.load_oof()
    assert len(out) == len(oof) and out.DUPERSID.is_unique


def test_pages_with_real_artifacts_minus_need(tmp_path, monkeypatch):
    """Real care-gap artifacts but none of the primary-model artifacts (older run)."""
    if not (REAL_ART / "oof_predictions.parquet").exists():
        pytest.skip("oof_predictions.parquet not generated yet")
    art = tmp_path / "a"
    art.mkdir()
    for f in REAL_ART.iterdir():
        if f.is_file() and f.name not in NEED_ARTIFACTS and f.suffix != ".joblib":
            shutil.copy(f, art / f.name)
    monkeypatch.setenv("CARELENS_ARTIFACTS", str(art))
    assert D.load_outputs() is None and D.load_need_meta() is None and D.load_need_drivers() is None
    run_all_pages(new_app())


def test_pages_without_any_artifacts(empty_env):
    at = run_all_pages(new_app())
    assert any("not generated yet" in i.value for i in at.info)


def test_need_loaders_absent_in_empty_env(empty_env):
    assert D.load_need_meta() is None
    assert D.load_outputs() is None
    assert D.load_need_drivers() is None


def test_need_loaders_follow_synthetic_env(synthetic_env, request):
    present = request.node.callspec.params["synthetic_env"]
    for loader in (D.load_need_meta, D.load_outputs, D.load_need_drivers):
        assert (loader() is not None) == present, loader.__name__
    if present:
        cols = ["DUPERSID", "DUID", "PANEL", "needs_care_prob", "needs_care", "needs_care_actual",
                "care_gap_risk", "care_gap_actual", "care_gap_flag"]
        assert list(D.load_outputs().columns) == cols
        assert list(D.load_need_drivers().columns) == list(D.load_drivers().columns)


def test_pages_with_synthetic_optional_artifacts(synthetic_env):
    top = synthetic_env
    at = run_all_pages(new_app())
    # open a patient with a failed verification from the queue
    at.sidebar.radio(key="nav").set_value("Review queue").run()
    at.toggle(key="f_note").set_value(True).run()
    at.selectbox(key="queue_pick").set_value(top[1]).run()
    next(b for b in at.button if b.label == "Open patient detail").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["nav"] == "Patient detail"
    assert at.session_state["patient_id"] == top[1]
    md = " ".join(m.value for m in at.markdown)
    assert "Verification FAILED" in md and "Synthetic summary." in md
    # filters
    at.sidebar.radio(key="nav").set_value("Review queue").run()
    at.multiselect(key="f_ins").set_value(["Uninsured"]).run()
    at.toggle(key="f_flag").set_value(False).run()
    assert not at.exception


# ----------------------------------------------------------------------------- helpers
def test_threshold_table_matches_shared_definition():
    sys.path.insert(0, str(ROOT / "src"))
    from carelens.evaluate import threshold_table
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    pd.testing.assert_frame_equal(D.threshold_table(y, p), threshold_table(y, p))


def test_read_jsonl_skips_bad_lines(tmp_path):
    f = tmp_path / "n.jsonl"
    f.write_text('{"DUPERSID": 1, "summary": "x"}\n\nbroken\n{"no_id": 1}\n', encoding="utf-8")
    assert list(D.read_jsonl(f)) == [1]
    assert D.read_jsonl(tmp_path / "missing.jsonl") is None


def test_result_grouping():
    paths = {"csv": [Path("model_comparison.csv"), Path("fairness_gaps.csv"), Path("weird.csv")],
             "md": [], "png": [Path("shap_beeswarm.png")]}
    g = D.group_results(paths)
    assert list(g) == ["Model comparison", "Fairness / subgroup performance", "Explainability (SHAP)",
                       "Other results"]


def test_live_notes_reader(tmp_path):
    import json
    from dashboard_data import live_note_kind, read_live_notes
    assert read_live_notes(tmp_path) is None
    (tmp_path / "live_ollama_v2").mkdir()
    (tmp_path / "live_ollama_v2_all").mkdir()
    ok = {"DUPERSID": "11", "generated_by": "ollama-v2:llama3.2", "verification": {"passed": True}}
    bad = {"DUPERSID": "12", "generated_by": "ollama-v2:llama3.2", "verification": {"passed": False}}
    fb = {"DUPERSID": "13", "generated_by": "offline-rules", "verification": {"passed": True}}
    (tmp_path / "live_ollama_v2" / "01_x.json").write_text(json.dumps({"note": ok}))
    (tmp_path / "live_ollama_v2_all" / "notes.jsonl").write_text(
        "\n".join([json.dumps({"note": bad}), json.dumps({"error": "x"}), "not json", json.dumps({"note": fb})]))
    n = read_live_notes(tmp_path)
    assert set(n) == {11, 12, 13} and n[11]["live_run"].startswith("version 2")
    assert [live_note_kind(n[i])[1] for i in (11, 12, 13)] == ["good", "crit", "warn"]
