"""Copy the key reports, decks, results, figures and code into FOR_PROFESSOR/ (one place to show).

    python src/make_showcase.py

Copies only; nothing in the pipeline reads from FOR_PROFESSOR/. Missing sources are reported, not fatal.
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "FOR_PROFESSOR"

PLAN = {
    "01_Reports": [
        "reports/CARE-Lens Progress Report 1.pdf",
        "reports/CARE-Lens Progress Report 2.pdf",
        "reports/final/CARE-Lens Final Report.pdf",
        "reports/CARE-Lens Data Cleaning Report.pdf",
    ],
    "02_Presentations": [
        "ppt/ppt-6 CARE-Lens Meeting Deck.pptx",
        "ppt/ppt-3 CARE-Lens Final Presentation.pptx",
    ],
    "03_Results": [
        "reports/results/final_results.md",
        "reports/results/need_model.md",
        "reports/results/model_selection.md",
        "reports/results/model_zoo.md",
        "reports/results/ablation.md",
        "reports/results/communication.md",
        "reports/results/fairness.md",
        "reports/results/age_scope.md",
        "reports/results/explain.md",
        "reports/results/agent_evaluation.md",
        "reports/data_prep/audit.md",
    ],
    "03_Results/figures": [
        "reports/progress/eda/fig1_funnel.png",
        "reports/progress/eda/fig2_persistence.png",
        "reports/progress/eda/fig3_subgroups.png",
        "reports/progress/eda/fig4_missing.png",
        "reports/results/model_calibration.png",
        "reports/results/model_zoo.png",
        "reports/results/ablation_auroc.png",
        "reports/results/fairness_tpr_flag.png",
        "reports/results/shap_global_bar.png",
        "reports/results/shap_beeswarm.png",
        "reports/results/shap_signal_importance.png",
        "ppt/screens/dash_overview.png",
        "ppt/screens/dash_queue.png",
        "ppt/screens/dash_patient.png",
        "ppt/screens/dash_evidence.png",
        "ppt/screens/dash_data.png",
    ],
    "04_Code": [
        "CARE-Lens_Complete_Code.py",
        "CARE-Lens_Complete_Code.ipynb",
    ],
}

missing = []
for sub, files in PLAN.items():
    d = DST / sub
    d.mkdir(parents=True, exist_ok=True)
    for f in files:
        src = ROOT / f
        if src.exists():
            shutil.copy2(src, d / src.name)
        else:
            missing.append(f)
(DST / "05_Proof").mkdir(parents=True, exist_ok=True)
print("copied into", DST)
for m in missing:
    print("MISSING:", m)
