"""Export the per-person predictions and AI review notes to one readable Excel file.

    python src/export_predictions_excel.py

Reads  artifacts/patient_outputs.parquet  (both models' out-of-fold scores, written by src/train_need.py)
       artifacts/review_notes.jsonl       (AI review notes, written by src/run_agent.py)
Writes FOR_PROFESSOR/CARE-Lens Predictions (one row per person).xlsx  (sheets: Summary, Predictions, AI review notes)
"""
from __future__ import annotations

import json
from pathlib import Path

import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "FOR_PROFESSOR" / "CARE-Lens Predictions (one row per person).xlsx"
YN = {1: "Yes", 0: "No"}


def group(r) -> str:
    if r.needs_care == 1 and r.care_gap_flag == 1:
        return "1. High need + gap risk"
    if r.care_gap_flag == 1:
        return "2. Gap risk only"
    if r.needs_care == 1:
        return "3. Needs care, low gap risk"
    return "4. Low priority"


po = pd.read_parquet(ROOT / "artifacts" / "patient_outputs.parquet")
pred = pd.DataFrame({
    "Person ID": po.DUPERSID.astype(str),
    "Survey panel": po.PANEL,
    "Chance of needing care next year": po.needs_care_prob.round(3),
    "Prediction: needs care?": po.needs_care.map(YN),
    "Actually used care in year 2?": po.needs_care_actual.map(YN),
    "Risk of cost-related care gap": po.care_gap_risk.round(3),
    "Flagged for review? (adults)": po.care_gap_flag.map(YN),
    "Actually had a care gap in year 2?": po.care_gap_actual.map(YN),
    "Priority group": po.apply(group, axis=1),
}).sort_values(["Priority group", "Risk of cost-related care gap"], ascending=[True, False])

summary = pred.groupby("Priority group").agg(
    People=("Person ID", "size"),
    **{"Share who actually used care": ("Actually used care in year 2?", lambda s: f"{(s == 'Yes').mean():.0%}"),
       "Share who actually had a care gap": ("Actually had a care gap in year 2?", lambda s: f"{(s == 'Yes').mean():.0%}")},
).reset_index()

notes = [json.loads(l) for l in open(ROOT / "artifacts" / "review_notes.jsonl", encoding="utf-8")]
note_tbl = pd.DataFrame({
    "Person ID": [str(n["DUPERSID"]) for n in notes],
    "Priority group": [n["priority_group"] for n in notes],
    "Risk of care gap": [round(n["care_gap_risk"], 3) for n in notes],
    "AI review note": [n["summary"] for n in notes],
    "Suggested actions": ["\n".join("- " + a.get("action", "") for a in (n["actions"] or [])) for n in notes],
    "Passed checker?": ["Yes" if (n.get("verification") or {}).get("passed") else "No" for n in notes],
})

OUT.parent.mkdir(parents=True, exist_ok=True)
try:
    open(OUT, "ab").close() if OUT.exists() else None
except PermissionError:
    sys.exit(f"Cannot save {OUT.name}: it is open in Excel. Close it and run again.")
with pd.ExcelWriter(OUT, engine="openpyxl") as w:
    summary.to_excel(w, sheet_name="Summary", index=False)
    pred.to_excel(w, sheet_name="Predictions", index=False)
    note_tbl.to_excel(w, sheet_name="AI review notes", index=False)
    for ws in w.book.worksheets:
        for col in ws.columns:
            head = str(col[0].value)
            ws.column_dimensions[col[0].column_letter].width = 70 if head in ("AI review note", "Suggested actions") \
                else max(14, min(40, len(head) + 2))
            if head in ("AI review note", "Suggested actions"):
                for c in col[1:]:
                    c.alignment = openpyxl.styles.Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "A2"

print(summary.to_string(index=False))
print(f"saved {OUT}  ({len(pred):,} people, {len(note_tbl)} notes)")
