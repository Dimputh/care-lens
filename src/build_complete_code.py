"""Build CARE-Lens_Complete_Code.py (all code in one commented file, for reading) and CARE-Lens_Complete_Code.ipynb
(the same code as a runnable notebook) from the project sources. Re-run after any code change:
    python src/build_complete_code.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEAM = "Dimputh Raj Pabbathi, Preethika Kuppuri, Rishika Reddy Pallerla"

# (step name, script, what it does, slow?) -- same order as run_all.py
STEPS = [
    ("1. Convert raw MEPS files", "src/convert_meps.py", "Raw MEPS .xlsx files -> data/interim/*.parquet (only files not converted yet).", False),
    ("2. Build the analytic dataset", "src/build_dataset.py", "Cleans Panels 24 + 25 and builds data/processed/care_lens_analytic.parquet (15,382 persons).", False),
    ("3. Exploratory data analysis", "src/eda.py", "EDA figures and eda_facts.json.", False),
    ("4. Baseline model", "src/train_baseline.py", "Baseline logistic regression and the artifact contract.", False),
    ("5. Model zoo (slow)", "src/experiments/model_zoo.py", "52 classifier configurations under household-grouped CV.", True),
    ("6. Model selection (slow)", "src/experiments/model_selection.py", "Nested grouped CV, tuning and the model decision.", True),
    ("7. Train the care-gap model", "src/train_final.py", "Secondary output: final care-gap model -> artifacts/.", False),
    ("8. Explain the care-gap model", "src/explain_model.py", "SHAP global importance and per-patient drivers.", False),
    ("9. Train the needs-care model", "src/train_need.py", "Primary output: needs care in year 2, plus patient_outputs.parquet.", False),
    ("10. Explain the needs-care model", "src/explain_need.py", "Per-patient drivers for the needs-care model.", False),
    ("11. Signal ablation", "src/experiments/ablation.py", "Which signal groups matter; communication sub-model.", False),
    ("12. Fairness audit", "src/experiments/fairness.py", "Performance and calibration by subgroup.", False),
    ("13. Age scope", "src/experiments/age_scope.py", "Age-group performance and the adults-only review list check.", False),
    ("14. Freeze results", "src/freeze_results.py", "Every headline number -> reports/results/final_results.{json,md}.", False),
    ("15. AI review agent", "src/run_agent.py", "Review notes for flagged patients + verification (offline mode without an API key).", False),
    ("16. Export predictions to Excel", "src/export_predictions_excel.py", "One row per person with predictions and AI notes -> FOR_PROFESSOR/.", False),
    ("17. Build the showcase folder", "src/make_showcase.py", "Copies reports, decks, results and code into FOR_PROFESSOR/.", False),
]
LIBRARY = [
    ("Configuration", "src/carelens/config.py"),
    ("Data loading", "src/carelens/data.py"),
    ("Preprocessing pipeline", "src/carelens/pipeline.py"),
    ("Evaluation (grouped CV, bootstrap CI)", "src/carelens/evaluate.py"),
    ("Explanations (SHAP)", "src/carelens/explain.py"),
    ("Agent: review-note agent", "src/carelens/agent/agent.py"),
    ("Agent: tools", "src/carelens/agent/tools.py"),
    ("Agent: verifier", "src/carelens/agent/verify.py"),
    ("Agent: LLM client and offline writer", "src/carelens/agent/llm.py"),
    ("Package init", "src/carelens/__init__.py"),
    ("Agent package init", "src/carelens/agent/__init__.py"),
]
DASHBOARD = [
    ("Dashboard app", "app/streamlit_app.py"),
    ("Dashboard data layer", "app/dashboard_data.py"),
    ("Dashboard look and feel", "app/ui.py"),
]
EXTRAS = [
    ("Live AI note with a local model (Ollama, version 1)", "src/live_agent_demo.py"),
    ("Live AI agent, version 2 (AI writes only the summary)", "src/carelens/agent/agent_v2.py"),
    ("Live AI agent, version 2.1 (all priority groups)", "src/carelens/agent/agent_v21.py"),
    ("Live AI test run, version 2 (10 patients)", "src/live_agent_v2.py"),
    ("Live AI full run (resumable)", "src/live_agent_v2_all.py"),
    ("Final report and slides builder", "src/build_final.py"),
    ("Final report: new page 2 and Sections 10-11", "src/final_live_section.py"),
    ("Pre-final report Section 10 (used by the final report)", "src/prefinal_live_section.py"),
    ("LazyPredict sweep (early experiment)", "src/lazy_sweep.py"),
    ("LLM-as-predictor baseline (optional experiment)", "src/llm_predictor.py"),
]
TESTS = [(p.stem, f"tests/{p.name}") for p in sorted((ROOT / "tests").glob("test_*.py"))]
RUNNER = [("Pipeline runner", "run_all.py")]


def src(rel):
    return (ROOT / rel).read_text(encoding="utf-8").rstrip("\n")


# ---------------------------------------------------------------- single .py
import ast
import textwrap

# Plain-English purpose of each file, shown in its section header.
PURPOSE = {
    "run_all.py": "Runs every pipeline step below in order, each as its own process, and prints a timed summary. "
                  "Slow model-search steps are skipped unless --full is given.",
    "src/carelens/config.py": "One place for all settings: folder paths, the 32 model features grouped by signal, "
                              "random seed, number of CV folds, model cut-offs and the adults-only rule for the care-gap list.",
    "src/carelens/data.py": "Loads the cleaned analytic dataset and returns the model inputs (X), the label (y) "
                            "and the household id (DUID) used to keep households together in cross-validation.",
    "src/carelens/pipeline.py": "Builds the preprocessing + model pipeline (signed-log counts, missing-value indicators, "
                                "scaling, then the classifier) so that all preprocessing is fitted inside each CV fold.",
    "src/carelens/evaluate.py": "Household-grouped stratified cross-validation, the metrics (AUROC, AUPRC, Brier score) "
                                "and household cluster-bootstrap confidence intervals.",
    "src/carelens/explain.py": "SHAP explanations: global feature importance and each patient's top drivers, "
                               "translated into plain-English labels for the dashboard and the agent.",
    "src/carelens/agent/agent.py": "The review-note agent: gathers a patient's facts through tools, has a writer draft the note "
                                   "(Claude when an API key is set, otherwise the offline rule writer), then verifies it.",
    "src/carelens/agent/tools.py": "The tools the agent may call. Each reads only one patient's own data: profile, "
                                   "care-gap drivers, needs-care drivers and the playbook of allowed actions.",
    "src/carelens/agent/verify.py": "The verifier: checks every driver, value, direction, number and action in a note "
                                    "against the data, so the note cannot state anything the data does not support.",
    "src/carelens/agent/llm.py": "Writer back-ends behind one interface: the Claude API client (with prompt caching, "
                                 "retries and cost tracking), the local Ollama client and the deterministic offline writer.",
    "src/carelens/__init__.py": "Marks src/carelens as a Python package.",
    "src/carelens/agent/__init__.py": "Marks the agent folder as a package and exposes its main classes.",
    "src/convert_meps.py": "Step 1. Converts the raw MEPS Excel downloads into fast parquet files (skips files already converted).",
    "src/build_dataset.py": "Step 2. Builds the analytic dataset from MEPS Panels 24 and 25: keeps people in scope both years "
                            "with a valid year-2 outcome, creates the year-1 features and both year-2 labels (15,382 people).",
    "src/eda.py": "Step 3. Exploratory data analysis: label rates, key comparisons and figures, saved to eda_facts.json.",
    "src/train_baseline.py": "Step 4. Trains the first logistic regression and writes the artifact files that later steps read.",
    "src/experiments/model_zoo.py": "Step 5 (slow). Scores 52 classifier configurations from 13 model families with the same grouped CV.",
    "src/experiments/model_selection.py": "Step 6 (slow). Nested grouped CV and tuning of the best candidates; "
                                          "decides on logistic regression (others not significantly better).",
    "src/train_final.py": "Step 7. Trains the chosen care-gap model (secondary output) and saves the model, "
                          "its metadata and out-of-fold predictions.",
    "src/explain_model.py": "Step 8. SHAP explanations for the care-gap model: global importance and each patient's top drivers.",
    "src/train_need.py": "Step 9. Trains the needs-care model (primary output: will this person use care in year 2?) "
                         "and writes one combined table with both scores and the priority group per person.",
    "src/explain_need.py": "Step 10. Each patient's top drivers for the needs-care score (exact SHAP for logistic regression).",
    "src/experiments/ablation.py": "Step 11. Signal ablation: how much each signal group adds; also tests whether "
                                   "patient-provider communication helps (it does not).",
    "src/experiments/fairness.py": "Step 12. Fairness audit: AUROC, calibration and flag rates by age, sex, race, "
                                   "insurance and income groups.",
    "src/experiments/age_scope.py": "Step 13. Age scope: performance for children vs adults and the check behind "
                                    "the adults-only care-gap review list.",
    "src/freeze_results.py": "Step 14. Collects every headline number with its source file into one frozen results table.",
    "src/run_agent.py": "Step 15. Runs the AI review agent over the review list and saves each verified note.",
    "app/streamlit_app.py": "The Streamlit dashboard: overview, review queue, patient detail, evidence and data pages.",
    "app/dashboard_data.py": "Loads the saved outputs for the dashboard and holds its pure helper functions "
                             "(queue building, filters, summaries).",
    "app/ui.py": "The dashboard's look: colour tokens, CSS, chart template and HTML tiles.",
    "src/export_predictions_excel.py": "Step 16. Writes the per-person Excel file: both predictions, the priority group and the AI note.",
    "src/make_showcase.py": "Step 17. Rebuilds the FOR_PROFESSOR showcase folder from the latest reports, results and code.",
    "src/live_agent_demo.py": "Writes one review note live with a free local model through Ollama, then checks it. "
                              "Version 1 was run on Dec 2, 2026: results in reports/results/live_ollama/.",
    "src/carelens/agent/agent_v2.py": "Version 2 of the live agent: code looks up the patient's facts and fills the scores, "
                                      "reasons, actions and caveats; the local model writes only a three-sentence summary, "
                                      "which strict checks test. Tested on 10 patients: 9 passed (reports/results/live_ollama_v2/).",
    "src/carelens/agent/agent_v21.py": "Version 2.1: version 2 for every priority group (\"not flagged\" wording, code writes a "
                                       "reasons sentence when no fact raises a score); a rejected AI note is replaced by the "
                                       "labelled rule-based note.",
    "src/live_agent_v2.py": "Runs version 2 on chosen ranks of the top group (--ranks 1-10; --dev saves to a separate folder).",
    "src/live_agent_v2_all.py": "Runs version 2.1 over everyone, highest risk first; resumable, stops on a STOP file. "
                                "Dec 2-4 run: 93.4% of the review list got a passing AI note (reports/results/live_ollama_v2_all/).",
    "src/build_final.py": "Builds FINAL/: the final report PDF (from the pre-final report plus new pages) and the final slides.",
    "src/final_live_section.py": "Text and tables of the final report's page 2 and Sections 10-11 (live AI).",
    "src/prefinal_live_section.py": "Section 10 of the pre-final report (first live AI test) and the page-drawing helpers.",
    "src/lazy_sweep.py": "Early experiment: LazyPredict sweep of 26 classifiers on the pooled data.",
    "src/llm_predictor.py": "Optional experiment: asks an LLM to predict the care gap from a patient's year-1 answers, "
                            "as a baseline against the trained models (needs an API key).",
}

PARTS = {
    "PIPELINE RUNNER": "The entry point. One command runs the whole project in order.",
    "SHARED LIBRARY (src/carelens)": "Building blocks every step imports: settings, data loading, preprocessing, "
                                     "evaluation, explanations and the AI review agent.",
    "PIPELINE STEPS, IN RUN ORDER": "Steps 1 to 17: raw MEPS data -> cleaned dataset -> models -> explanations -> "
                                    "experiments -> frozen results -> AI review notes -> Excel export and showcase folder.",
    "DASHBOARD (app)": "The Streamlit dashboard that shows both models' results per patient.",
    "EXTRA EXPERIMENTS (not part of the pipeline)": "Earlier or optional experiments kept for the record.",
    "TESTS": "Automated tests (100 in total) for the data, pipeline, models, agent and dashboard. Run with: pytest",
}


def humanize(name):
    words = name.strip("_").replace("_", " ")
    return words[:1].upper() + words[1:]


def add_dividers(text):
    """Put a named divider above every top-level function, class and the script entry point."""
    lines = text.split("\n")
    tree = ast.parse(text)
    marks = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            kind = "Class" if isinstance(node, ast.ClassDef) else "Function"
            doc = ast.get_docstring(node)
            if doc:
                label = f"{kind} {node.name}(): {doc.strip().splitlines()[0].rstrip('.')}"
            elif node.name == "main":
                label = "Function main(): runs this file's work from start to finish"
            elif node.name.startswith("test_"):
                label = f"Test: {humanize(node.name[5:])}"
            else:
                label = f"{kind} {node.name}" + ("()" if kind == "Function" else "")
        elif (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
              and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__"):
            start, label = node.lineno, "Entry point: runs when this file is executed directly"
        else:
            continue
        i = start - 1
        while i > 0 and lines[i - 1].lstrip().startswith("#"):   # keep comments that sit on top of the def
            i -= 1
        marks.append((i, label))
    for i, label in sorted(marks, reverse=True):
        label = textwrap.shorten(label, 94, placeholder="...")
        lines[i:i] = [f"# {'-' * 4} {label} {'-' * max(4, 92 - len(label))}"]
    return "\n".join(lines)


def file_header(n, rel, title):
    bar = "#" * 100
    desc = PURPOSE.get(rel)
    if desc is None:   # tests: use the file's own docstring
        doc = ast.get_docstring(ast.parse(src(rel))) or title
        desc = doc.strip().splitlines()[0]
    wrapped = "\n".join("#   " + l for l in textwrap.wrap(desc, 94))
    return f"\n\n{bar}\n# SECTION {n}: {title}\n# FILE: {rel}\n#\n# WHAT THIS CODE IS FOR:\n{wrapped}\n{bar}\n\n"


def build_py():
    groups = [("PIPELINE RUNNER", RUNNER),
              ("SHARED LIBRARY (src/carelens)", LIBRARY),
              ("PIPELINE STEPS, IN RUN ORDER", [(s[0], s[1]) for s in STEPS]),
              ("DASHBOARD (app)", DASHBOARD),
              ("EXTRA EXPERIMENTS (not part of the pipeline)", EXTRAS),
              ("TESTS", TESTS)]
    toc, body, n = [], [], 0
    for p, (gname, items) in enumerate(groups, 1):
        toc.append(f"#   PART {p}: {gname}")
        eq = "=" * 100
        part_desc = "\n".join("#   " + l for l in textwrap.wrap(PARTS[gname], 94))
        body.append(f"\n\n\n# {eq[2:]}\n# {eq[2:]}\n# PART {p}: {gname}\n#\n{part_desc}\n# {eq[2:]}\n# {eq[2:]}")
        for title, rel in items:
            n += 1
            toc.append(f"#     {n:>2}. {rel:<40} {title}")
            text = add_dividers(src(rel))
            text = text.replace("\nfrom __future__ import annotations\n",
                                "\n# from __future__ import annotations  (moved to the top of this combined file)\n")
            if text.startswith("from __future__ import annotations\n"):
                text = "# from __future__ import annotations  (moved to the top of this combined file)\n" + text.split("\n", 1)[1]
            body.append(file_header(n, rel, title) + text + "\n")
    head = f'''# {"=" * 98}
# CARE-Lens: AI-Driven Detection of Continuity-of-Care Gaps for Proactive Clinical Review
# Team: {TEAM}
# UMBC M.S. Data Science capstone
#
# COMPLETE SOURCE CODE IN ONE FILE (for reading and submission).
# Every project code file is copied below in the order the pipeline uses it. Each file starts with
# a SECTION header saying what the code is for, and every function, class and entry point has a
# named divider (---- Function name(): what it does ----). The code itself is unchanged.
# The project itself keeps these as separate files under src/, app/ and tests/.
#
# HOW THE PARTS FIT TOGETHER
#   raw MEPS files -> Part 3 steps 1-2 (clean data) -> steps 4-10 (train + explain both models)
#   -> steps 11-13 (ablation, fairness, age checks) -> step 14 (freeze numbers)
#   -> step 15 (AI review notes) -> steps 16-17 (Excel, showcase) -> Part 4 dashboard shows everything.
#   Part 2 is the shared library all steps import. Part 6 tests all of it.
#
# How to run the project (from the project folder):
#   python run_all.py --to freeze      # full pipeline, raw data -> results (about 12 minutes)
#   python src/run_agent.py            # AI review notes (offline mode without an API key)
#   streamlit run app/streamlit_app.py # dashboard
#   pytest                             # 100 tests
#
# Not included: slide/report builders (src/build_deck.py, src/build_final_deck.py,
# src/build_prefinal.py and other builders)
# and the agent's action list (src/carelens/agent/playbook.json, a data file).
#
# CONTENTS ({n} files)
{chr(10).join(toc)}
# {"=" * 98}

from __future__ import annotations

if __name__ == "__main__":
    import sys
    sys.exit("This file is a combined listing of all CARE-Lens code for reading. "
             "To run the project use: python run_all.py --to freeze")
'''
    out = ROOT / "CARE-Lens_Complete_Code.py"
    out.write_text(head + "".join(body), encoding="utf-8")
    return out, n


# ---------------------------------------------------------------- notebook
def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


COLAB_MD = """## Running in Google Colab (optional)

Skip this on your own computer: the next cell does nothing outside Colab.

1. Upload the whole project folder to Google Drive as **My Drive/Capestone project** (it must include `src/`, `datasets/`, `data/` and `run_all.py`; about 1 GB).
2. Run the next cell. Allow Colab to connect to your Drive when asked.
3. If Colab then shows **Restart session**, click it, run the next cell again, and carry on."""

COLAB = '''# Colab setup: connects Google Drive, moves into the project folder and installs the libraries.
# Does nothing when this notebook runs on your own computer.
import os, sys, subprocess

PROJECT_DIR = "/content/drive/MyDrive/Capestone project"   # change this if you put the folder elsewhere

if "google.colab" in sys.modules:
    from google.colab import drive
    drive.mount("/content/drive")
    assert os.path.exists(os.path.join(PROJECT_DIR, "run_all.py")), f"Project folder not found at {PROJECT_DIR}"
    os.chdir(PROJECT_DIR)
    from importlib.metadata import version, PackageNotFoundError
    try:
        ready = version("pandas") == "3.0.3" and version("shap") == "0.52.0"
    except PackageNotFoundError:
        ready = False
    if ready:
        print("Libraries already installed.")
    else:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
        print("Libraries installed. If Colab shows 'Restart session', click it, then run this cell again.")
    print("Working folder:", os.getcwd())
else:
    print("Not running in Colab: nothing to do here. Continue with the setup cell.")
'''

SETUP = '''# Setup: run this cell first. The notebook must sit in the project folder (next to run_all.py).
import os, sys, time
from pathlib import Path
from IPython.core.magic import register_cell_magic

ROOT = Path.cwd()
assert (ROOT / "run_all.py").exists(), "Open this notebook from the project folder"
sys.path.insert(0, str(ROOT / "src"))
RUN_SLOW = False   # True also runs steps 5 and 6 (model search, slow)


@register_cell_magic
def step(line, cell):
    """Run the cell exactly as the script file would run: python <path>."""
    rel, *flags = line.split()
    if "--slow" in flags and not RUN_SLOW:
        print(f"Skipped {rel} (slow model search). Set RUN_SLOW = True in the setup cell to run it.")
        return
    path = ROOT / rel
    ns = {"__name__": "__main__", "__file__": str(path)}
    saved_argv, sys.argv = sys.argv, [str(path)]
    t0 = time.time()
    try:
        exec(compile(cell, str(path), "exec"), ns)
    except SystemExit as e:
        if e.code not in (None, 0):
            raise
    finally:
        sys.argv = saved_argv
    print(f"\\n[{rel}] done in {time.time() - t0:.1f} s")


@register_cell_magic
def show(line, cell):
    """Library, dashboard and test files: shown for reading; the steps import them from src/."""
    print(f"{line.strip()}: shown for reading (imported or run separately, not executed here).")
'''


def build_ipynb():
    cells = [md(f"""# CARE-Lens: Complete Code

**AI-Driven Detection of Continuity-of-Care Gaps for Proactive Clinical Review**

**Team:** {TEAM} (UMBC M.S. Data Science capstone)

This notebook holds all of the project's code in one place. Part 1 runs the full pipeline step by step, from the raw MEPS files to the final results and the AI review notes. Each code cell is the unchanged source of one project file. Part 2 shows the shared library, the dashboard and the tests for reading.

**How to run:** open this notebook from the project folder, then run the cells in order (Kernel > Restart & Run All). In Google Colab, follow the Colab setup cell first. The full run takes about 12 minutes. Steps 5 and 6 are slow model searches and are skipped unless `RUN_SLOW = True`.

| Step | File | What it does |
| --- | --- | --- |
""" + "\n".join(f"| {s[0].split('. ', 1)[0]} | `{s[1]}` | {s[2]} |" for s in STEPS)),
             md(COLAB_MD),
             code(COLAB),
             md("## Setup\n\nRun this cell before any step. It defines how each step cell runs."),
             code(SETUP),
             md("# Part 1: Pipeline, in run order")]
    for title, rel, desc, slow in STEPS:
        cells.append(md(f"## Step {title}\n\n**File:** `{rel}`\n\n**What this code is for:** {PURPOSE[rel]}"))
        cells.append(code(f"%%step {rel}{' --slow' if slow else ''}\n{add_dividers(src(rel))}\n"))
    cells.append(md("# Part 2: Code for reading\n\nThese files are imported by the steps above (library), "
                     "run separately (dashboard: `streamlit run app/streamlit_app.py`; tests: `pytest`), "
                     "or were early experiments. Running these cells only prints a note."))
    for part, items in [("Shared library (`src/carelens`)", LIBRARY), ("Dashboard (`app`)", DASHBOARD),
                        ("Extra experiments (not part of the pipeline)", EXTRAS), ("Tests (`tests`)", TESTS),
                        ("Pipeline runner", RUNNER)]:
        cells.append(md(f"## {part}"))
        for title, rel in items:
            what = PURPOSE.get(rel) or (ast.get_docstring(ast.parse(src(rel))) or title).strip().splitlines()[0]
            cells.append(md(f"### {title}\n\n**File:** `{rel}`\n\n**What this code is for:** {what}"))
            cells.append(code(f"%%show {rel}\n{add_dividers(src(rel))}\n"))
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:03d}"
    out = ROOT / "CARE-Lens_Complete_Code.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return out, len(cells)


if __name__ == "__main__":
    p, n = build_py()
    print(p, n, "files", sum(1 for _ in open(p, encoding="utf-8")), "lines")
    q, m = build_ipynb()
    print(q, m, "cells")
