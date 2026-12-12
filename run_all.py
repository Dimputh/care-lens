"""Run the full CARE-Lens pipeline in order.

    python run_all.py                  # all standard steps
    python run_all.py --from explain   # resume from a step (name or 1-based number)
    python run_all.py --only fairness  # a single step
    python run_all.py --full           # also run the slow model-search steps (model zoo, model selection)
    python run_all.py --list           # show the steps and whether their scripts exist
    python run_all.py --dry-run        # print what would run

Steps whose script does not exist yet are skipped with a warning. The run stops at the first failing step
(use --keep-going to continue). Each step runs as `python <script>` from the project root.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# (name, script, description, slow)
STEPS = [
    ("convert_raw", "src/convert_meps.py", "raw MEPS .xlsx -> data/interim/*.parquet (only files not converted yet)", False),
    ("build_dataset", "src/build_dataset.py", "MEPS files -> data/processed/care_lens_analytic.parquet", False),
    ("eda", "src/eda.py", "exploratory figures + eda_facts.json", False),
    ("train_baseline", "src/train_baseline.py", "baseline LR + artifact contract", False),
    ("model_zoo", "src/experiments/model_zoo.py", "40+ classifiers under grouped CV", True),
    ("model_selection", "src/experiments/model_selection.py", "nested grouped CV, tuning, decision", True),
    ("train_final", "src/train_final.py", "selected model -> artifacts/ (overwrites baseline)", False),
    ("explain", "src/explain_model.py", "SHAP global importance + per-patient drivers (care-gap model)", False),
    ("train_need", "src/train_need.py", "primary needs-care model + patient_outputs.parquet (needs oof_predictions)", False),
    ("explain_need", "src/explain_need.py", "per-patient drivers for the needs-care model", False),
    ("ablation", "src/experiments/ablation.py", "signal ablation + communication sub-model", False),
    ("fairness", "src/experiments/fairness.py", "subgroup performance audit", False),
    ("age_scope", "src/experiments/age_scope.py", "age-group performance + adults-only retrain check", False),
    ("freeze", "src/freeze_results.py", "every headline number -> reports/results/final_results.{json,md}", False),
    ("agent", "src/run_agent.py", "GenAI review notes + verification", False),
    ("export", "src/export_predictions_excel.py", "per-person predictions + AI notes -> Excel (FOR_PROFESSOR/)", False),
    ("showcase", "src/make_showcase.py", "copy reports, decks, results, code into FOR_PROFESSOR/", False),
]


def print_results():
    """Print the headline results and where the output files are, after a run."""
    import json
    try:
        need = json.loads((ROOT / "artifacts" / "need_meta.json").read_text(encoding="utf-8"))
        gap = json.loads((ROOT / "artifacts" / "model_meta.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return
    nc, gc = need["cv"], gap["cv"]
    line = "=" * 74
    print(f"\n{line}\nRESULTS\n{line}")
    print(f"People analysed: {gap['n']:,}\n")
    print(f"{'':34}{'Needs care next year':>20}{'Cost-related gap':>20}")
    print(f"{'AUROC (1.0 perfect, 0.5 guessing)':34}{nc['auroc']:>20.3f}{gc['auroc']:>20.3f}")
    ci = lambda c: f"{c[0]:.3f}-{c[1]:.3f}"
    print(f"{'95% confidence interval':34}{ci(nc['auroc_95ci_cluster_bootstrap']):>20}{ci(gc['auroc_95ci_cluster_bootstrap']):>20}")
    xp = need.get("cross_panel_auroc", {})
    if xp:
        print(f"{'Needs care, panel 24->25 / 25->24':34}{xp.get('P24->P25', 0):>20.3f}{xp.get('P25->P24', 0):>20.3f}")
    try:
        import pandas as pd
        po = pd.read_parquet(ROOT / "artifacts" / "patient_outputs.parquet")
        groups = {
            "High need + gap risk": (po.needs_care == 1) & (po.care_gap_flag == 1),
            "Gap risk only": (po.needs_care == 0) & (po.care_gap_flag == 1),
            "Needs care, low gap risk": (po.needs_care == 1) & (po.care_gap_flag == 0),
            "Low priority": (po.needs_care == 0) & (po.care_gap_flag == 0),
        }
        print(f"\n{'Priority group':28}{'People':>10}{'Actually used care':>20}{'Actually had gap':>18}")
        for g, m in groups.items():
            sub = po[m]
            print(f"{g:28}{len(sub):>10,}{sub.needs_care_actual.mean():>20.0%}{sub.care_gap_actual.mean():>18.0%}")
    except Exception as e:  # results table is a convenience; never fail the run for it
        print(f"(priority table skipped: {e})")
    notes = ROOT / "artifacts" / "review_notes.jsonl"
    if notes.exists():
        rows = [json.loads(l) for l in notes.read_text(encoding="utf-8").splitlines() if l.strip()]
        ok = sum(1 for r in rows if (r.get("verification") or {}).get("passed"))
        print(f"\nAI review notes: {ok} of {len(rows)} passed the checker")
    print(f"\nOUTPUT FILES (folder: FOR_PROFESSOR)")
    for p in ["FOR_PROFESSOR/CARE-Lens Predictions (one row per person).xlsx",
              "reports/results/final_results.md", "artifacts/patient_outputs.parquet"]:
        print(f"  {'ok ' if (ROOT / p).exists() else '-- '} {p}")
    print(line)
NAMES = [s[0] for s in STEPS]


def log(msg: str):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def resolve(step: str) -> int:
    if step.isdigit() and 1 <= int(step) <= len(STEPS):
        return int(step) - 1
    aliases = {"explain_model": "explain", "run_agent": "agent", "build": "build_dataset", "convert": "convert_raw",
               "baseline": "train_baseline", "final": "train_final", "need": "train_need",
               "freeze_results": "freeze"}
    step = aliases.get(step, step)
    if step not in NAMES:
        raise SystemExit(f"unknown step '{step}'. Choose from: {', '.join(NAMES)}")
    return NAMES.index(step)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", help="first step to run (name or number)")
    ap.add_argument("--to", dest="stop", help="last step to run (name or number)")
    ap.add_argument("--only", help="run just this step")
    ap.add_argument("--full", action="store_true", help="include slow model-search steps")
    ap.add_argument("--list", action="store_true", help="list steps and exit")
    ap.add_argument("--dry-run", action="store_true", help="print the plan without running")
    ap.add_argument("--keep-going", action="store_true", help="continue after a failing step")
    a = ap.parse_args(argv)

    if a.list:
        for i, (name, script, desc, slow) in enumerate(STEPS, 1):
            ok = "ok     " if (ROOT / script).exists() else "MISSING"
            print(f"{i:>2}. {name:<16} {ok} {script:<38} {desc}{'  [slow, --full]' if slow else ''}")
        return 0

    if a.only:
        i = resolve(a.only)
        plan = [STEPS[i]]
    else:
        lo = resolve(a.start) if a.start else 0
        hi = resolve(a.stop) if a.stop else len(STEPS) - 1
        plan = [s for s in STEPS[lo:hi + 1] if a.full or not s[3]]
        skipped_slow = [s[0] for s in STEPS[lo:hi + 1] if s[3] and not a.full]
        if skipped_slow:
            log(f"skipping slow steps (use --full): {', '.join(skipped_slow)}")

    results = []
    t_all = time.time()
    for name, script, desc, _ in plan:
        path = ROOT / script
        if not path.exists():
            log(f"SKIP  {name:<16} {script} not found yet")
            results.append((name, "skipped", 0.0))
            continue
        log(f"START {name:<16} {desc}")
        if a.dry_run:
            results.append((name, "dry-run", 0.0))
            continue
        t0 = time.time()
        rc = subprocess.call([sys.executable, str(path)], cwd=ROOT)
        dt = time.time() - t0
        status = "ok" if rc == 0 else f"FAILED (exit {rc})"
        log(f"{'DONE ' if rc == 0 else 'FAIL '} {name:<16} {dt:6.1f}s")
        results.append((name, status, dt))
        if rc != 0 and not a.keep_going:
            break

    print("\nSummary")
    for name, status, dt in results:
        print(f"  {name:<16} {status:<18} {dt:7.1f}s")
    print(f"  total {time.time() - t_all:.1f}s")
    if not a.dry_run:
        print_results()
    print("\nDashboard: python -m streamlit run app/streamlit_app.py")
    return 1 if any(s.startswith("FAILED") for _, s, _ in results) else 0


if __name__ == "__main__":
    sys.exit(main())
