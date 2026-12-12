"""Data access + pure helpers for the CARE-Lens dashboard.

Kept free of Streamlit calls so it can be unit-tested and so every page degrades gracefully: each
loader returns None (never raises) when an artifact has not been generated yet.

Paths can be redirected with environment variables (used by the tests):
  CARELENS_ARTIFACTS  -> artifacts/
  CARELENS_RESULTS    -> reports/results/
  CARELENS_PROCESSED  -> data/processed/
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def artifacts_dir() -> Path:
    return Path(os.environ.get("CARELENS_ARTIFACTS", ROOT / "artifacts"))


def results_dir() -> Path:
    return Path(os.environ.get("CARELENS_RESULTS", ROOT / "reports" / "results"))


def processed_dir() -> Path:
    return Path(os.environ.get("CARELENS_PROCESSED", ROOT / "data" / "processed"))


# Which script produces each artifact (shown in "not generated yet" messages)
PRODUCER = {
    "model_meta.json": "python src/train_final.py  (or src/train_baseline.py)",
    "oof_predictions.parquet": "python src/train_final.py  (or src/train_baseline.py)",
    "patient_drivers.parquet": "python src/explain_model.py",
    "need_meta.json": "python src/train_need.py",
    "patient_outputs.parquet": "python src/train_need.py",
    "need_drivers.parquet": "python src/explain_need.py",
    "review_notes.jsonl": "python src/run_agent.py",
    "care_lens_analytic.parquet": "python src/build_dataset.py",
    "data_dictionary.csv": "python src/build_dataset.py",
    "cleaning_log.json": "python src/build_dataset.py",
    "results": "python run_all.py --from train_final",
}

SIGNAL_LABELS = {
    "communication": "Communication",
    "medication": "Medication",
    "appointments": "Appointments",
    "patient_reported": "Patient-reported",
    "context": "Background",
}

# MEPS public-use codes for the categorical context variables
CODEBOOK = {
    "SEX": {1: "Male", 2: "Female"},
    "RACETHX": {1: "Hispanic", 2: "Non-Hispanic White", 3: "Non-Hispanic Black",
                4: "Non-Hispanic Asian", 5: "Non-Hispanic other/multiple"},
    "REGIONY1": {1: "Northeast", 2: "Midwest", 3: "South", 4: "West"},
    "MARRYY1X": {1: "Married", 2: "Widowed", 3: "Divorced", 4: "Separated", 5: "Never married",
                 6: "Under 16"},
    "POVCATY1": {1: "Poor (<100% FPL)", 2: "Near poor (100-125%)", 3: "Low income (125-200%)",
                 4: "Middle income (200-400%)", 5: "High income (>=400%)"},
    "INSCOVY1": {1: "Any private", 2: "Public only", 3: "Uninsured"},
}
GAP_LIST_MIN_AGE = 18  # care-gap flag for adults only; children's gap score is unreliable (age_scope.md)
AGE_BINS = [-1, 17, 34, 49, 64, 200]
AGE_LABELS = ["0-17", "18-34", "35-49", "50-64", "65+"]


# ----------------------------------------------------------------------------- loaders
def read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def read_parquet(path: Path):
    try:
        return pd.read_parquet(path) if Path(path).exists() else None
    except Exception:
        return None


def read_csv(path: Path):
    try:
        return pd.read_csv(path) if Path(path).exists() else None
    except Exception:
        return None


def read_jsonl(path: Path) -> dict | None:
    """review_notes.jsonl -> {DUPERSID(int): note}. Malformed lines are skipped."""
    path = Path(path)
    if not path.exists():
        return None
    notes = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            notes[int(rec["DUPERSID"])] = rec
        except Exception:
            continue
    return notes



def read_live_notes(folder: Path) -> dict | None:
    """Live AI notes from the local Ollama runs -> {DUPERSID(int): note}. Read-only; the AI does not need to run.

    Reads live_ollama_v2/*.json (the 10 audited test notes) and live_ollama_v2_all/notes.jsonl (the full run).
    Records without a note (errors) and malformed lines are skipped.
    """
    folder = Path(folder)
    out = {}
    for f in sorted((folder / "live_ollama_v2").glob("[0-9][0-9]_*.json")):
        try:
            n = json.loads(f.read_text(encoding="utf-8"))["note"]
            out[int(n["DUPERSID"])] = dict(n, live_run="version 2 test run (audited)")
        except Exception:
            continue
    f = folder / "live_ollama_v2_all" / "notes.jsonl"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                n = json.loads(line)["note"]
                out.setdefault(int(n["DUPERSID"]), dict(n, live_run="full live run"))
            except Exception:
                continue
    return out or None


REVIEW_LIST_GROUPS = ("High need + gap risk", "Gap risk only")


def read_live_runs(folder: Path) -> pd.DataFrame | None:
    """Full version-2 live run (live_ollama_v2_all/notes.jsonl) -> one row per patient, for the Live AI page.

    Columns: patient_id, group, on_review_list, status (AI passed / rule-based backup / rejected), seconds,
    attempts, summary, generated_by. None if the run file is missing.
    """
    f = Path(folder) / "live_ollama_v2_all" / "notes.jsonl"
    if not f.exists():
        return None
    rows = []
    for line in f.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
            n = r["note"]
        except Exception:
            continue
        by = str(n.get("generated_by", ""))
        ok = (n.get("verification") or {}).get("passed")
        status = ("AI note passed" if by.startswith("ollama") and ok else
                  "AI note rejected" if by.startswith("ollama") else "Rule-based backup")
        group = r.get("group") or n.get("priority_group", "")
        rows.append({"patient_id": int(float(r.get("patient_id", n.get("DUPERSID")))), "group": group,
                     "on_review_list": group in REVIEW_LIST_GROUPS, "status": status,
                     "seconds": r.get("seconds"), "attempts": r.get("attempts"),
                     "summary": n.get("summary", ""), "generated_by": by})
    return pd.DataFrame(rows) if rows else None


def read_live_test_runs(folder: Path) -> pd.DataFrame | None:
    """The 10-patient version-2 test run (live_ollama_v2/runs.jsonl). None if missing."""
    f = Path(folder) / "live_ollama_v2" / "runs.jsonl"
    if not f.exists():
        return None
    rows = []
    for line in f.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        rows.append({"rank": r.get("rank"), "patient_id": int(float(r.get("patient_id"))),
                     "attempts": r.get("attempts"), "seconds": r.get("seconds"),
                     "passed": bool(r.get("verifier_passed")),
                     "issues": "; ".join(r.get("issues") or []) or "none"})
    return pd.DataFrame(rows) if rows else None


def live_note_kind(n: dict) -> tuple[str, str]:
    """(label, badge kind) saying who wrote the note."""
    by = str(n.get("generated_by", ""))
    ok = (n.get("verification") or {}).get("passed")
    if by.startswith("ollama") and ok:
        return f"Live AI ({by.split(':')[-1]}) - passed checks", "good"
    if by.startswith("ollama"):
        return "Live AI - REJECTED by checks, do not use", "crit"
    return "Rule-based backup (the AI's text was rejected)", "warn"


def load_meta():
    return read_json(artifacts_dir() / "model_meta.json")


def load_oof():
    return read_parquet(artifacts_dir() / "oof_predictions.parquet")


def load_drivers():
    return read_parquet(artifacts_dir() / "patient_drivers.parquet")


def load_need_meta():
    """Primary model (needs care in year 2) metadata."""
    return read_json(artifacts_dir() / "need_meta.json")


def load_outputs():
    """Combined per-person table: needs-care + care-gap outputs."""
    return read_parquet(artifacts_dir() / "patient_outputs.parquet")


def load_need_drivers():
    """Per-person SHAP drivers for the needs-care model (same schema as patient_drivers)."""
    return read_parquet(artifacts_dir() / "need_drivers.parquet")


def load_notes():
    return read_jsonl(artifacts_dir() / "review_notes.jsonl")


def load_analytic():
    return read_parquet(processed_dir() / "care_lens_analytic.parquet")


def load_dictionary():
    return read_csv(processed_dir() / "data_dictionary.csv")


def load_cleaning_log():
    return read_json(processed_dir() / "cleaning_log.json")


def list_results() -> dict[str, list[Path]]:
    """Discover everything in reports/results by extension."""
    d = results_dir()
    out = {"csv": [], "md": [], "png": []}
    if d.exists():
        for ext in out:
            out[ext] = sorted(d.glob(f"*.{ext}"))
    return out


# ----------------------------------------------------------------------------- pure helpers
def threshold_table(y, p, flag_rates=(0.05, 0.10, 0.15, 0.20, 0.30)) -> pd.DataFrame:
    """Same definition as carelens.evaluate.threshold_table ("review the top X%")."""
    y, p = np.asarray(y), np.asarray(p)
    rows = []
    for fr in flag_rates:
        thr = float(np.quantile(p, 1 - fr))
        flag = p >= thr
        tp = int((flag & (y == 1)).sum())
        nflag = max(int(flag.sum()), 1)
        rows.append({
            "flag_rate": fr, "threshold": thr, "flagged": int(flag.sum()),
            "sensitivity": tp / max(int(y.sum()), 1),
            "ppv": tp / nflag,
            "specificity": int((~flag & (y == 0)).sum()) / max(int((y == 0).sum()), 1),
            "lift": (tp / nflag) / max(y.mean(), 1e-12),
        })
    return pd.DataFrame(rows)


def decode(var: str, value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "not reported"
    if var in CODEBOOK:
        return CODEBOOK[var].get(int(value), str(value))
    return str(value)


def yes_no(value) -> str:
    if value is None or pd.isna(value):
        return "not reported"
    return "Yes" if float(value) == 1 else "No"


def fmt_num(value, digits=0) -> str:
    if value is None or pd.isna(value):
        return "not reported"
    return f"{float(value):,.{digits}f}"


NEED_COLS = ["needs_care_prob", "needs_care", "needs_care_actual"]


def build_queue(oof: pd.DataFrame, analytic: pd.DataFrame | None, notes: dict | None,
                threshold: float | None, outputs: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per person, ranked by OOF risk, with filterable attributes.

    If `outputs` (patient_outputs.parquet) is given, the needs-care columns are left-merged on
    DUPERSID; when it is missing or lacks those columns they are simply absent.
    """
    q = oof.copy()
    q["risk_percentile"] = q["risk"].rank(pct=True) * 100
    if threshold is None:
        threshold = float(np.quantile(q["risk"], 0.85))
    if analytic is not None:
        keep = [c for c in ["DUPERSID", "AGEY1X", "SEX", "INSCOVY1", "POVCATY1"] if c in analytic]
        q = q.merge(analytic[keep], on="DUPERSID", how="left")
    q["flagged"] = q["risk"] >= threshold
    if "AGEY1X" in q:  # care-gap review list is adults only (same rule as carelens.config.GAP_LIST_MIN_AGE)
        q["flagged"] &= q["AGEY1X"] >= GAP_LIST_MIN_AGE
    if "AGEY1X" in q:
        q["age_group"] = pd.cut(q["AGEY1X"], AGE_BINS, labels=AGE_LABELS).astype(str)
    else:
        q["age_group"] = "unknown"
    if "INSCOVY1" in q:
        q["insurance"] = q["INSCOVY1"].map(CODEBOOK["INSCOVY1"]).fillna("unknown")
    else:
        q["insurance"] = "unknown"
    if outputs is not None and "DUPERSID" in outputs:
        need = [c for c in NEED_COLS if c in outputs and c not in q]
        if need:
            q = q.merge(outputs[["DUPERSID"] + need].drop_duplicates("DUPERSID"),
                        on="DUPERSID", how="left")
            if "needs_care" in q and q["needs_care"].notna().all():
                q["needs_care"] = q["needs_care"].astype(int)
    ids = set(notes) if notes else set()
    q["has_note"] = q["DUPERSID"].isin(ids)
    q = q.sort_values("risk", ascending=False).reset_index(drop=True)
    q.insert(0, "rank", np.arange(1, len(q) + 1))
    return q


def need_care_label(prob, threshold) -> str:
    """Plain-English verdict of the primary (needs-care) model for one probability."""
    try:
        if prob is None or threshold is None or pd.isna(prob) or pd.isna(threshold):
            return "n/a"
        return "Likely needs care" if float(prob) >= float(threshold) else "Unlikely to need care"
    except (TypeError, ValueError):
        return "n/a"


PRIORITY_ORDER = ["High need + gap risk", "Gap risk only", "Needs care, low gap risk",
                  "Low priority"]


def _is_one(value) -> bool:
    try:
        return value is not None and not pd.isna(value) and float(value) == 1
    except (TypeError, ValueError):
        return False


def combined_priority(row) -> str:
    """Review-queue category from the two model outputs (needs_care x care_gap_flag).

    Falls back to the queue's boolean `flagged` column when `care_gap_flag` is absent.
    """
    g = row.get
    gap = g("care_gap_flag") if g("care_gap_flag") is not None else g("flagged")
    need, gap = _is_one(g("needs_care")), _is_one(gap)
    if need and gap:
        return "High need + gap risk"
    if gap:
        return "Gap risk only"
    if need:
        return "Needs care, low gap risk"
    return "Low priority"


def add_priority(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorised combined_priority -> adds column "priority" (copy returned).

    Without needs-care columns, it falls back to the gap flag only
    ("Gap risk only" / "Low priority").
    """
    out = df.copy()

    def flag(col):
        return pd.to_numeric(out[col], errors="coerce").fillna(0).eq(1).to_numpy()

    if "care_gap_flag" in out:
        gap = flag("care_gap_flag")
    elif "flagged" in out:
        gap = flag("flagged")
    else:
        gap = np.zeros(len(out), dtype=bool)
    need = flag("needs_care") if "needs_care" in out else np.zeros(len(out), dtype=bool)
    out["priority"] = np.select([need & gap, gap, need], PRIORITY_ORDER[:3],
                                default=PRIORITY_ORDER[3])
    return out


def patient_profile(row: pd.Series) -> list[tuple[str, str, str]]:
    """(signal, fact, value) plain-English year-1 facts for one person."""
    g = row.get
    f = []
    f.append(("Background", "Age at end of year 1", fmt_num(g("AGEY1X"))))
    f.append(("Background", "Sex", decode("SEX", g("SEX"))))
    f.append(("Background", "Insurance", decode("INSCOVY1", g("INSCOVY1"))))
    f.append(("Background", "Family income", decode("POVCATY1", g("POVCATY1"))))
    f.append(("Background", "Region", decode("REGIONY1", g("REGIONY1"))))
    f.append(("Background", "Diagnosed high blood pressure", yes_no(g("HIBPDXY1"))))
    f.append(("Patient-reported", "Delayed medical care", yes_no(g("DLAYCA2"))))
    f.append(("Patient-reported", "Could not afford medical care", yes_no(g("AFRDCA2"))))
    f.append(("Patient-reported", "Delayed dental care", yes_no(g("DLAYDN2"))))
    f.append(("Patient-reported", "Could not afford dental care", yes_no(g("AFRDDN2"))))
    f.append(("Patient-reported", "Perceived health (1 excellent - 5 poor)", fmt_num(g("RTHLTH2"))))
    f.append(("Patient-reported", "Perceived mental health (1-5)", fmt_num(g("MNHLTH2"))))
    f.append(("Patient-reported", "Kessler-6 distress (0-24)", fmt_num(g("K6SUM2"))))
    f.append(("Patient-reported", "PHQ-2 depression screen (0-6)", fmt_num(g("PHQ22"))))
    f.append(("Medication", "Delayed prescription medicines", yes_no(g("DLAYPM2"))))
    f.append(("Medication", "Could not afford prescriptions", yes_no(g("AFRDPM2"))))
    f.append(("Medication", "Prescription fills", fmt_num(g("RXTOTY1"))))
    f.append(("Medication", "Distinct drugs", fmt_num(g("RX_DRUGS_Y1"))))
    cov = g("RX_COVER_Y1")
    f.append(("Medication", "Days-supply coverage",
              "not reported" if cov is None or pd.isna(cov) else f"{float(cov):.0%}"))
    f.append(("Appointments", "Has a usual source of care", yes_no(g("HAVEUS2"))))
    f.append(("Appointments", "Office-based visits", fmt_num(g("OBTOTVY1"))))
    f.append(("Appointments", "Outpatient visits", fmt_num(g("OPTOTVY1"))))
    f.append(("Appointments", "Emergency room visits", fmt_num(g("ERTOTY1"))))
    f.append(("Appointments", "Inpatient discharges", fmt_num(g("IPDISY1"))))
    return f


# Known result files -> (section, title). Anything not listed still shows under "Other results".
RESULT_SECTIONS = [
    ("Needs-care model (primary)", ["need_model"]),
    ("Model comparison", ["model_comparison", "model_zoo", "model_selection", "model_decision"]),
    ("Operating points", ["model_thresholds", "threshold"]),
    ("Cross-panel generalization", ["cross_panel"]),
    ("Signal ablation", ["ablation"]),
    ("Communication sub-model (Panel 24)", ["communication"]),
    ("Fairness / subgroup performance", ["fairness", "subgroup"]),
    ("Explainability (SHAP)", ["shap"]),
    ("Calibration", ["calibration"]),
    ("GenAI review agent", ["agent"]),
]


def section_of(path: Path) -> str:
    stem = path.stem.lower()
    for section, keys in RESULT_SECTIONS:
        if any(k in stem for k in keys):
            return section
    return "Other results"


def group_results(found: dict[str, list[Path]]) -> dict[str, dict[str, list[Path]]]:
    order = [s for s, _ in RESULT_SECTIONS] + ["Other results"]
    out: dict[str, dict[str, list[Path]]] = {}
    for ext, paths in found.items():
        for p in paths:
            out.setdefault(section_of(p), {"csv": [], "md": [], "png": []})[ext].append(p)
    return {s: out[s] for s in order if s in out}
