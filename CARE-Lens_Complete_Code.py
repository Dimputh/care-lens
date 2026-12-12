# ==================================================================================================
# CARE-Lens: AI-Driven Detection of Continuity-of-Care Gaps for Proactive Clinical Review
# Team: Dimputh Raj Pabbathi, Preethika Kuppuri, Rishika Reddy Pallerla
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
# CONTENTS (47 files)
#   PART 1: PIPELINE RUNNER
#      1. run_all.py                               Pipeline runner
#   PART 2: SHARED LIBRARY (src/carelens)
#      2. src/carelens/config.py                   Configuration
#      3. src/carelens/data.py                     Data loading
#      4. src/carelens/pipeline.py                 Preprocessing pipeline
#      5. src/carelens/evaluate.py                 Evaluation (grouped CV, bootstrap CI)
#      6. src/carelens/explain.py                  Explanations (SHAP)
#      7. src/carelens/agent/agent.py              Agent: review-note agent
#      8. src/carelens/agent/tools.py              Agent: tools
#      9. src/carelens/agent/verify.py             Agent: verifier
#     10. src/carelens/agent/llm.py                Agent: LLM client and offline writer
#     11. src/carelens/__init__.py                 Package init
#     12. src/carelens/agent/__init__.py           Agent package init
#   PART 3: PIPELINE STEPS, IN RUN ORDER
#     13. src/convert_meps.py                      1. Convert raw MEPS files
#     14. src/build_dataset.py                     2. Build the analytic dataset
#     15. src/eda.py                               3. Exploratory data analysis
#     16. src/train_baseline.py                    4. Baseline model
#     17. src/experiments/model_zoo.py             5. Model zoo (slow)
#     18. src/experiments/model_selection.py       6. Model selection (slow)
#     19. src/train_final.py                       7. Train the care-gap model
#     20. src/explain_model.py                     8. Explain the care-gap model
#     21. src/train_need.py                        9. Train the needs-care model
#     22. src/explain_need.py                      10. Explain the needs-care model
#     23. src/experiments/ablation.py              11. Signal ablation
#     24. src/experiments/fairness.py              12. Fairness audit
#     25. src/experiments/age_scope.py             13. Age scope
#     26. src/freeze_results.py                    14. Freeze results
#     27. src/run_agent.py                         15. AI review agent
#     28. src/export_predictions_excel.py          16. Export predictions to Excel
#     29. src/make_showcase.py                     17. Build the showcase folder
#   PART 4: DASHBOARD (app)
#     30. app/streamlit_app.py                     Dashboard app
#     31. app/dashboard_data.py                    Dashboard data layer
#     32. app/ui.py                                Dashboard look and feel
#   PART 5: EXTRA EXPERIMENTS (not part of the pipeline)
#     33. src/live_agent_demo.py                   Live AI note with a local model (Ollama, version 1)
#     34. src/carelens/agent/agent_v2.py           Live AI agent, version 2 (AI writes only the summary)
#     35. src/carelens/agent/agent_v21.py          Live AI agent, version 2.1 (all priority groups)
#     36. src/live_agent_v2.py                     Live AI test run, version 2 (10 patients)
#     37. src/live_agent_v2_all.py                 Live AI full run (resumable)
#     38. src/build_final.py                       Final report and slides builder
#     39. src/final_live_section.py                Final report: new page 2 and Sections 10-11
#     40. src/prefinal_live_section.py             Pre-final report Section 10 (used by the final report)
#     41. src/lazy_sweep.py                        LazyPredict sweep (early experiment)
#     42. src/llm_predictor.py                     LLM-as-predictor baseline (optional experiment)
#   PART 6: TESTS
#     43. tests/test_agent.py                      test_agent
#     44. tests/test_agent_v2.py                   test_agent_v2
#     45. tests/test_app.py                        test_app
#     46. tests/test_dashboard_need.py             test_dashboard_need
#     47. tests/test_pipeline.py                   test_pipeline
# ==================================================================================================

from __future__ import annotations

if __name__ == "__main__":
    import sys
    sys.exit("This file is a combined listing of all CARE-Lens code for reading. "
             "To run the project use: python run_all.py --to freeze")



# ==================================================================================================
# ==================================================================================================
# PART 1: PIPELINE RUNNER
#
#   The entry point. One command runs the whole project in order.
# ==================================================================================================
# ==================================================================================================

####################################################################################################
# SECTION 1: Pipeline runner
# FILE: run_all.py
#
# WHAT THIS CODE IS FOR:
#   Runs every pipeline step below in order, each as its own process, and prints a timed summary.
#   Slow model-search steps are skipped unless --full is given.
####################################################################################################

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
# from __future__ import annotations  (moved to the top of this combined file)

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


# ---- Function print_results(): Print the headline results and where the output files are, after... ----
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


# ---- Function log() ------------------------------------------------------------------------------
def log(msg: str):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---- Function resolve() --------------------------------------------------------------------------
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


# ---- Function main(): runs this file's work from start to finish ---------------------------------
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


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    sys.exit(main())



# ==================================================================================================
# ==================================================================================================
# PART 2: SHARED LIBRARY (src/carelens)
#
#   Building blocks every step imports: settings, data loading, preprocessing, evaluation,
#   explanations and the AI review agent.
# ==================================================================================================
# ==================================================================================================

####################################################################################################
# SECTION 2: Configuration
# FILE: src/carelens/config.py
#
# WHAT THIS CODE IS FOR:
#   One place for all settings: folder paths, the 32 model features grouped by signal, random
#   seed, number of CV folds, model cut-offs and the adults-only rule for the care-gap list.
####################################################################################################

"""Single source of truth for paths, feature sets and experiment settings.

Every other module imports from here so that feature choices and the CV scheme cannot drift apart.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "care_lens_analytic.parquet"
DICT_PATH = ROOT / "data" / "processed" / "data_dictionary.csv"
ARTIFACTS = ROOT / "artifacts"          # trained model + per-person outputs (contract between modules)
RESULTS = ROOT / "reports" / "results"  # tables and figures for the report
for _p in (ARTIFACTS, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42
N_FOLDS = 5
TARGET = "CARE_GAP_Y2"
GROUP = "DUID"        # household: the CV grouping unit (family members share answers)
WEIGHT = "LONGWT"     # MEPS longitudinal person weight
ID = "DUPERSID"
LEAKAGE_COLS = ["Y2_DLAYCA4", "Y2_AFRDCA4", "Y2_DLAYPM4", "Y2_AFRDPM4"]  # label parts: never features
# Primary output: needs care in year 2 = used any care (visit, ER, hospital stay or Rx fill) in year 2
NEED_TARGET = "USES_CARE_Y2"
LEAKAGE_COLS += ["Y2_OBTOTVY2", "Y2_OPTOTVY2", "Y2_ERTOTY2", "Y2_IPDISY2", "Y2_RXTOTY2", NEED_TARGET]
# Care-gap review list is adults only: gap AUROC in children is 0.62 vs 0.81 in adults
# (reports/results/age_scope.md). Children still get the needs-care output and a gap score, never a gap flag.
GAP_LIST_MIN_AGE = 18

_dd = pd.read_csv(DICT_PATH)
DESCRIPTIONS = dict(zip(_dd.variable, _dd.description))
SIGNALS = _dd.groupby("signal")["variable"].apply(list).to_dict()

# Features removed after the data audit (reports/data_prep/audit.md)
DROPPED = {
    "UNABLE1": "about 90% missing (asked of a small subset only)",
    "RX_FILLS_Y1": "identical to MEPS RXTOTY1 for every person",
}
COMMUNICATION = SIGNALS["communication"]  # fielded in Panel 24 year 1 only

# Engineered in data.load_analytic. Age risk is non-monotone (children 2.4%, ages 18-64 ~11-12%, 65+ 6.9%);
# without explicit flags the model learned "child" from the missing indicator of adult-only questions
# (HIBPDXY1 became the #1 SHAP driver while adds ~nothing among adults).
DERIVED = {
    "AGE_CHILD": "Child (under 18) at end of year 1",
    "AGE_65PLUS": "Age 65 or older at end of year 1 (Medicare age)",
}
DESCRIPTIONS.update(DERIVED)
SIGNALS["context"] = SIGNALS["context"] + list(DERIVED)

# Main model: both panels, no communication items (100% missing in Panel 25)
MAIN_FEATURES = [v for v in _dd.variable if v not in DROPPED and v not in COMMUNICATION] + list(DERIVED)
# Panel 24 side model: main features + communication
P24_FEATURES = MAIN_FEATURES + COMMUNICATION

CATEGORICAL = ["SEX", "RACETHX", "REGIONY1", "MARRYY1X", "POVCATY1", "INSCOVY1"]

SIGNAL_LABELS = {
    "communication": "Communication",
    "medication": "Medication",
    "appointments": "Appointments",
    "patient_reported": "Patient-reported",
    "context": "Background",
}


# ---- Function signal_of() ------------------------------------------------------------------------
def signal_of(feature: str) -> str:
    for s, feats in SIGNALS.items():
        if feature in feats:
            return s
    return "context"


####################################################################################################
# SECTION 3: Data loading
# FILE: src/carelens/data.py
#
# WHAT THIS CODE IS FOR:
#   Loads the cleaned analytic dataset and returns the model inputs (X), the label (y) and the
#   household id (DUID) used to keep households together in cross-validation.
####################################################################################################

"""Load the analytic dataset and slice it into model inputs."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C


# ---- Class Dataset -------------------------------------------------------------------------------
@dataclass
class Dataset:
    X: pd.DataFrame          # features only
    y: np.ndarray            # target (CARE_GAP_Y2 by default)
    groups: np.ndarray       # household id for grouped CV
    weights: np.ndarray      # survey weight
    meta: pd.DataFrame       # DUPERSID, DUID, PANEL, LONGWT (+ subgroup columns for fairness)

    def __len__(self):
        return len(self.y)


# ---- Function load_analytic(): Analytic dataset + engineered features (config.DERIVED) -----------
def load_analytic() -> pd.DataFrame:
    """Analytic dataset + engineered features (config.DERIVED)."""
    df = pd.read_parquet(C.DATA_PATH)
    child = df.AGEY1X < 18
    df["AGE_CHILD"] = child.astype(float)
    df["AGE_65PLUS"] = (df.AGEY1X >= 65).astype(float)
    # Blood pressure is asked of adults only; a child with no answer has no diagnosis on record.
    df.loc[child, "HIBPDXY1"] = df.loc[child, "HIBPDXY1"].fillna(0)
    return df


# ---- Function get_dataset(): features: list of columns (default MAIN_FEATURES); panel: 24, 25 or... ----
def get_dataset(features=None, panel=None, df=None, target=C.TARGET) -> Dataset:
    """features: list of columns (default MAIN_FEATURES); panel: 24, 25 or None for pooled;
    target: CARE_GAP_Y2 (care-gap risk) or config.NEED_TARGET (needs care)."""
    df = load_analytic() if df is None else df
    if panel is not None:
        df = df[df.PANEL == panel]
    df = df.reset_index(drop=True)
    features = list(features or C.MAIN_FEATURES)
    leaked = set(features) & set(C.LEAKAGE_COLS + [C.TARGET])
    if leaked:
        raise ValueError(f"outcome columns used as features: {leaked}")
    meta_cols = [C.ID, C.GROUP, "PANEL", C.WEIGHT, "AGEY1X", "SEX", "RACETHX", "POVCATY1", "INSCOVY1"]
    return Dataset(
        X=df[features].copy(),
        y=df[target].to_numpy(int),
        groups=df[C.GROUP].to_numpy(),
        weights=df[C.WEIGHT].to_numpy(float),
        meta=df[meta_cols].copy(),
    )


####################################################################################################
# SECTION 4: Preprocessing pipeline
# FILE: src/carelens/pipeline.py
#
# WHAT THIS CODE IS FOR:
#   Builds the preprocessing + model pipeline (signed-log counts, missing-value indicators,
#   scaling, then the classifier) so that all preprocessing is fitted inside each CV fold.
####################################################################################################

"""Preprocessing + model factory. All preprocessing lives inside the sklearn Pipeline so it is
re-fit on every training fold (no information from test folds leaks into imputation or scaling).

Numeric preprocessing (decided after the SHAP review, reports/results/explain.md):
- Counts and income are signed-log transformed (one person with 263 outpatient visits otherwise
  dominated the linear model).
- Missing-value indicators only for features missing in >= 1% of people. Indicators for items missing in a
  handful of people (e.g. 6) got huge, unstable coefficients.
"""
from functools import lru_cache

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config as C

LOG_FEATURES = ["OBTOTVY1", "OPTOTVY1", "ERTOTY1", "IPDISY1", "RXTOTY1", "RX_DRUGS_Y1", "RX_DAYSUP_Y1", "TTLPY1X"]
INDICATOR_MIN_MISSING = 0.01


# ---- Function signed_log1p() ---------------------------------------------------------------------
def signed_log1p(X):
    X = np.asarray(X, dtype=float)
    return np.sign(X) * np.log1p(np.abs(X))


# ---- Function _missing_rates() -------------------------------------------------------------------
@lru_cache(maxsize=1)
def _missing_rates():
    # Label-free structural property of the inputs (which questions were asked of whom).
    from .data import load_analytic
    return load_analytic().isna().mean().to_dict()


# ---- Function _numeric_block() -------------------------------------------------------------------
def _numeric_block(features, indicators: bool):
    logged = [f for f in features if f in LOG_FEATURES]
    plain = [f for f in features if f not in LOG_FEATURES]
    return Pipeline([
        ("log", ColumnTransformer([
            ("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one"), logged),
            ("plain", "passthrough", plain),
        ], verbose_feature_names_out=False)),
        ("impute", SimpleImputer(strategy="median", add_indicator=indicators)),
        ("scale", StandardScaler()),
    ])


# ---- Function make_preprocessor() ----------------------------------------------------------------
def make_preprocessor(features):
    rates = _missing_rates()
    cat = [f for f in features if f in C.CATEGORICAL]
    num = [f for f in features if f not in C.CATEGORICAL]
    often = [f for f in num if rates.get(f, 0) >= INDICATOR_MIN_MISSING]
    rare = [f for f in num if f not in often]
    return ColumnTransformer([
        ("num", _numeric_block(often, True), often),
        ("num_rare", _numeric_block(rare, False), rare),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ], verbose_feature_names_out=False)


# ---- Function make_model() -----------------------------------------------------------------------
def make_model(name: str, **params):
    seed = params.pop("random_state", C.SEED)
    if name == "lr":
        return LogisticRegression(max_iter=5000, C=params.pop("C", 0.1), random_state=seed, **params)
    if name == "lgbm":
        return LGBMClassifier(random_state=seed, verbose=-1, n_jobs=4, **params)
    if name == "catboost":
        return CatBoostClassifier(random_seed=seed, verbose=0, thread_count=4, allow_writing_files=False, **params)
    if name == "xgb":
        return XGBClassifier(random_state=seed, n_jobs=4, eval_metric="logloss", **params)
    if name == "rf":
        return RandomForestClassifier(random_state=seed, n_jobs=4, **params)
    raise ValueError(f"unknown model {name}")


# ---- Function make_pipeline() --------------------------------------------------------------------
def make_pipeline(name: str, features, **params) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(features)), ("model", make_model(name, **params))])


####################################################################################################
# SECTION 5: Evaluation (grouped CV, bootstrap CI)
# FILE: src/carelens/evaluate.py
#
# WHAT THIS CODE IS FOR:
#   Household-grouped stratified cross-validation, the metrics (AUROC, AUPRC, Brier score) and
#   household cluster-bootstrap confidence intervals.
####################################################################################################

"""Household-grouped cross-validation and metrics.

Every number reported by the project should come through `grouped_cv` so the CV scheme is identical
everywhere (StratifiedGroupKFold on household, 5 folds, seed 42)."""
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C


# ---- Function fold_ids() -------------------------------------------------------------------------
def fold_ids(y, groups, n_folds=C.N_FOLDS, seed=C.SEED) -> np.ndarray:
    folds = np.full(len(y), -1)
    for k, (_, te) in enumerate(StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
                                .split(np.zeros(len(y)), y, groups)):
        folds[te] = k
    return folds


# ---- Function metrics() --------------------------------------------------------------------------
def metrics(y, p, w=None) -> dict:
    return {
        "auroc": roc_auc_score(y, p, sample_weight=w),
        "auprc": average_precision_score(y, p, sample_weight=w),
        "brier": brier_score_loss(y, p, sample_weight=w),
        "prevalence": float(np.average(y, weights=w)),
    }


# ---- Function grouped_cv(): Return (oof_pred, folds, per_fold DataFrame). `pipeline` is cloned... ----
def grouped_cv(pipeline, X: pd.DataFrame, y, groups, weights=None, n_folds=C.N_FOLDS, seed=C.SEED,
               fit_params: Callable = None):
    """Return (oof_pred, folds, per_fold DataFrame). `pipeline` is cloned per fold.
    fit_params(y_train) -> dict of extra fit kwargs (e.g. sample weights) if needed."""
    folds = fold_ids(y, groups, n_folds, seed)
    oof = np.zeros(len(y))
    rows = []
    for k in range(n_folds):
        tr, te = folds != k, folds == k
        m = clone(pipeline)
        m.fit(X[tr], y[tr], **(fit_params(y[tr]) if fit_params else {}))
        oof[te] = m.predict_proba(X[te])[:, 1]
        r = {"fold": k, **metrics(y[te], oof[te])}
        if weights is not None:
            r["auroc_weighted"] = roc_auc_score(y[te], oof[te], sample_weight=weights[te])
        rows.append(r)
    return oof, folds, pd.DataFrame(rows)


# ---- Function summarize() ------------------------------------------------------------------------
def summarize(per_fold: pd.DataFrame) -> dict:
    out = {}
    for c in [c for c in per_fold.columns if c != "fold"]:
        out[c] = round(float(per_fold[c].mean()), 4)
        out[f"{c}_sd"] = round(float(per_fold[c].std()), 4)
    return out


# ---- Function cluster_bootstrap_ci(): 95% CI resampling whole households (respects within-... ----
def cluster_bootstrap_ci(y, p, groups, stat=roc_auc_score, n=1000, seed=C.SEED, alpha=0.05):
    """95% CI resampling whole households (respects within-household correlation)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by_g = pd.Series(np.arange(len(y))).groupby(inv).apply(np.array).to_list()
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([idx_by_g[i] for i in pick])
        if y[idx].min() == y[idx].max():
            continue
        vals.append(stat(y[idx], p[idx]))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


# ---- Function threshold_table(): Operating points framed as 'review the top X% riskiest patients' ----
def threshold_table(y, p, flag_rates=(0.05, 0.10, 0.15, 0.20, 0.30)) -> pd.DataFrame:
    """Operating points framed as 'review the top X% riskiest patients'."""
    rows = []
    for fr in flag_rates:
        thr = np.quantile(p, 1 - fr)
        flag = p >= thr
        tp = int((flag & (y == 1)).sum())
        rows.append({
            "flag_rate": fr, "threshold": float(thr), "flagged": int(flag.sum()),
            "sensitivity": tp / max(int(y.sum()), 1),
            "ppv": tp / max(int(flag.sum()), 1),
            "specificity": int((~flag & (y == 0)).sum()) / max(int((y == 0).sum()), 1),
            "lift": (tp / max(int(flag.sum()), 1)) / y.mean(),
        })
    return pd.DataFrame(rows)


####################################################################################################
# SECTION 6: Explanations (SHAP)
# FILE: src/carelens/explain.py
#
# WHAT THIS CODE IS FOR:
#   SHAP explanations: global feature importance and each patient's top drivers, translated into
#   plain-English labels for the dashboard and the agent.
####################################################################################################

"""Model-agnostic SHAP explanations for the CARE-Lens pipeline + human-readable driver text.

How it works
------------
The fitted artifact is Pipeline([("prep", ColumnTransformer), ("model", estimator)]).
1. X (original 30 features) is transformed with the fitted "prep" step.
2. The "model" step is explained in the transformed space with the most faithful fast explainer:
     * linear model (coef_)                -> shap.LinearExplainer, Independent masker, ~500-row background
     * LightGBM / XGBoost / CatBoost / RF  -> shap.TreeExplainer (tree_path_dependent, all rows)
     * CalibratedClassifierCV              -> each inner base estimator explained as above, then averaged
     * Voting/Stacking/anything else       -> vectorised permutation SHAP on the ORIGINAL features
                                              through the whole pipeline (log-odds; Monte-Carlo)
3. Transformed columns are mapped back to ORIGINAL features: a feature's SHAP = its scaled-value column
   + its missing-indicator column (numeric) or the sum of its one-hot columns (categorical).
   Because SHAP values are additive, the grouped values still sum to f(x) - base_value.

Units: SHAP values are in LOG-ODDS of CARE_GAP_Y2 (the model's margin) for linear and boosted-tree
models. sklearn RandomForest/ExtraTrees TreeExplainer output is in PROBABILITY units; `Explanation.units`
records which one applies. With LinearExplainer the base value is the mean model margin over the
background sample (interventional / feature-independence SHAP).
"""
# from __future__ import annotations  (moved to the top of this combined file)

import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C

TREE_MODULES = ("lightgbm", "xgboost", "catboost", "sklearn.ensemble")
LINEAR_BG_N = 500
import os
# 25 bg rows (50 passes) gave only 67% rank-1 driver agreement between seeds on a soft-voting model;
# 100 rows (200 passes) halves the Monte-Carlo noise (~25 min for 15,382 rows; run in the background).
GENERIC_BG_N = int(os.environ.get("CARELENS_GENERIC_BG", 100))  # generic fallback background rows (x2 orderings)


# ---- Function transformed_to_original(): For every output column of the fitted ColumnTransformer... ----
# ----------------------------------------------------------------------------------------------
# Column mapping: transformed -> original feature
# ----------------------------------------------------------------------------------------------
def transformed_to_original(prep, features) -> list[str]:
    """For every output column of the fitted ColumnTransformer return the original feature it came from."""
    names = list(prep.get_feature_names_out())
    cats = sorted([f for f in features if f in C.CATEGORICAL], key=len, reverse=True)
    feats = set(features)
    out = []
    for n in names:
        if n in feats:                                   # numeric scaled value
            out.append(n)
        elif n.startswith("missingindicator_") and n[len("missingindicator_"):] in feats:
            out.append(n[len("missingindicator_"):])
        else:                                            # one-hot  CAT_<level>
            match = next((c for c in cats if n.startswith(c + "_")), None)
            if match is None:
                raise ValueError(f"cannot map transformed column {n!r} to an original feature")
            out.append(match)
    return out


# ---- Function group_matrix(): (n_transformed x n_features) 0/1 matrix M so that shap_original =... ----
def group_matrix(col_to_feat, features) -> np.ndarray:
    """(n_transformed x n_features) 0/1 matrix M so that shap_original = shap_transformed @ M."""
    idx = {f: i for i, f in enumerate(features)}
    M = np.zeros((len(col_to_feat), len(features)))
    for j, f in enumerate(col_to_feat):
        M[j, idx[f]] = 1.0
    return M


# ---- Class Explanation ---------------------------------------------------------------------------
# ----------------------------------------------------------------------------------------------
# Explainer dispatch
# ----------------------------------------------------------------------------------------------
@dataclass
class Explanation:
    values: pd.DataFrame          # n x original features (SHAP)
    base_value: float
    units: str                    # "log-odds" | "probability"
    method: str
    model_output: np.ndarray      # model margin in the same units, for additivity checks
    seconds: float = 0.0
    notes: list = field(default_factory=list)
    explains_final_output: bool = True   # False when SHAP explains a pre-calibration base-model margin


# ---- Function _is_linear() -----------------------------------------------------------------------
def _is_linear(m) -> bool:
    return hasattr(m, "coef_") and hasattr(m, "intercept_") and not hasattr(m, "estimators_")


# ---- Function _is_tree() -------------------------------------------------------------------------
def _is_tree(m) -> bool:
    mod = type(m).__module__
    return any(mod.startswith(t) for t in TREE_MODULES) and type(m).__name__ in {
        "LGBMClassifier", "XGBClassifier", "CatBoostClassifier", "RandomForestClassifier",
        "ExtraTreesClassifier", "GradientBoostingClassifier"}


# ---- Function _tree_units() ----------------------------------------------------------------------
def _tree_units(m) -> str:
    return "probability" if type(m).__name__ in {"RandomForestClassifier", "ExtraTreesClassifier"} else "log-odds"


# ---- Function _logit() ---------------------------------------------------------------------------
def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


# ---- Function margin(): Model output in explanation units (log-odds margin or probability) -------
def margin(m, Xt, units: str) -> np.ndarray:
    """Model output in explanation units (log-odds margin or probability)."""
    if units == "probability":
        return m.predict_proba(Xt)[:, 1]
    if hasattr(m, "decision_function") and _is_linear(m):
        return m.decision_function(Xt)
    name = type(m).__name__
    if name == "LGBMClassifier":
        return m.predict(Xt, raw_score=True)
    if name == "XGBClassifier":
        return m.predict(Xt, output_margin=True)
    if name == "CatBoostClassifier":
        return m.predict(Xt, prediction_type="RawFormulaVal")
    return _logit(m.predict_proba(Xt)[:, 1])


# ---- Function _binary_shap(): Normalise shap outputs for binary classifiers to (n, p) values and... ----
def _binary_shap(sv, ev):
    """Normalise shap outputs for binary classifiers to (n, p) values and a scalar base value."""
    if isinstance(sv, list):
        sv = sv[1] if len(sv) == 2 else sv[0]
    sv = np.asarray(sv)
    if sv.ndim == 3:                                     # (n, p, n_classes)
        sv = sv[:, :, 1]
    ev = np.atleast_1d(np.asarray(ev, float))
    ev = float(ev[1] if ev.size == 2 else ev[0])
    return sv, ev


APPROX_TREES = os.environ.get("CARELENS_TREE_APPROX", "0") == "1"
TREE_JOBS = int(os.environ.get("CARELENS_TREE_JOBS", 4))   # project rule: n_jobs <= 4


# ---- Function _is_deep_forest(): sklearn forests grow deep trees: exact TreeSHAP is O(trees x... ----
def _is_deep_forest(m) -> bool:
    """sklearn forests grow deep trees: exact TreeSHAP is O(trees x leaves x depth^2) per row, so we
    parallelise over row chunks (e.g. 500 trees x ~400 leaves x depth 23 ~ 0.18 s/row single-core)."""
    return type(m).__name__ in {"RandomForestClassifier", "ExtraTreesClassifier"}


# ---- Function _shap_chunk() ----------------------------------------------------------------------
def _shap_chunk(ex, Xc):
    return ex.shap_values(Xc, check_additivity=False)


# ---- Function _parallel_tree_shap() --------------------------------------------------------------
def _parallel_tree_shap(ex, Xt):
    from joblib import Parallel, delayed
    t = time.time()
    first = _binary_shap(ex.shap_values(Xt[:100], check_additivity=False), ex.expected_value)[0]
    per_row = (time.time() - t) / 100
    print(f"  TreeSHAP ~{per_row:.3f}s/row single-core -> est. {per_row * len(Xt) / TREE_JOBS / 60:.1f} min "
          f"on {TREE_JOBS} processes", flush=True)
    chunks = np.array_split(np.arange(100, len(Xt)), TREE_JOBS * 4)
    parts = Parallel(n_jobs=TREE_JOBS, backend="loky")(delayed(_shap_chunk)(ex, Xt[c]) for c in chunks)
    parts = [_binary_shap(p, ex.expected_value)[0] for p in parts]
    return np.vstack([first] + parts)


# ---- Function _explain_estimator(): Explain one estimator on the transformed matrix. Returns... ----
def _explain_estimator(m, Xt, seed):
    """Explain one estimator on the transformed matrix. Returns (values, base, units, method)."""
    import shap
    if _is_linear(m):
        rng = np.random.default_rng(seed)
        bg = Xt[rng.choice(len(Xt), min(LINEAR_BG_N, len(Xt)), replace=False)]
        ex = shap.LinearExplainer(m, shap.maskers.Independent(bg, max_samples=len(bg)))
        sv, ev = _binary_shap(ex.shap_values(Xt), ex.expected_value)
        return sv, ev, "log-odds", f"LinearExplainer (Independent masker, background n={len(bg)})"
    if _is_tree(m):
        try:
            ex = shap.TreeExplainer(m, feature_perturbation="tree_path_dependent")
            if APPROX_TREES:
                sv = ex.shap_values(Xt, check_additivity=False, approximate=True)
                how = "Saabas approximation (CARELENS_TREE_APPROX=1; additive, not exact Shapley)"
            elif _is_deep_forest(m) and len(Xt) > 2000:
                sv = _parallel_tree_shap(ex, Xt)
                how = f"tree_path_dependent, all rows, {TREE_JOBS} processes"
            else:
                sv = ex.shap_values(Xt, check_additivity=False)
                how = "tree_path_dependent, all rows"
            sv, ev = _binary_shap(sv, ex.expected_value)
        except Exception as e:  # unsupported tree type -> caller falls back to the generic explainer
            print(f"TreeExplainer failed for {type(m).__name__}: {e!r}; using generic fallback")
            return None
        return sv, ev, _tree_units(m), f"TreeExplainer ({type(m).__name__}, {how})"
    return None


# ---- Function explain_pipeline(): SHAP for a fitted prep+model Pipeline, aggregated back to the... ----
def explain_pipeline(pipe, X: pd.DataFrame, seed: int = C.SEED) -> Explanation:
    """SHAP for a fitted prep+model Pipeline, aggregated back to the original features of X."""
    t0 = time.time()
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    features = list(X.columns)
    Xt = np.asarray(prep.transform(X), dtype=float)
    M = group_matrix(transformed_to_original(prep, features), features)
    notes = []

    res = _explain_estimator(model, Xt, seed)
    if res is not None:
        sv, ev, units, method = res
        out = margin(model, Xt, units)
    elif hasattr(model, "calibrated_classifiers_"):
        # CalibratedClassifierCV: explain each fold's base estimator and average (base-model margin).
        parts = []
        for cc in model.calibrated_classifiers_:
            base = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
            r = _explain_estimator(base, Xt, seed)
            if r is None:
                parts = None
                break
            parts.append((r, margin(base, Xt, r[2])))
        if parts:
            sv = np.mean([p[0][0] for p in parts], axis=0)
            ev = float(np.mean([p[0][1] for p in parts]))
            units, method = parts[0][0][2], f"CalibratedClassifierCV -> mean of {len(parts)} x {parts[0][0][3]}"
            out = np.mean([p[1] for p in parts], axis=0)
            notes.append("SHAP explains the uncalibrated base-model margin; calibration is a monotone "
                         "post-hoc map, so driver ranking/direction are preserved but values are pre-calibration.")
        else:
            return _explain_generic(pipe, X, seed, t0)
    else:
        return _explain_generic(pipe, X, seed, t0)

    vals = pd.DataFrame(np.asarray(sv) @ M, columns=features, index=X.index)
    return Explanation(vals, ev, units, method, np.asarray(out, float), time.time() - t0, notes,
                       explains_final_output=not hasattr(model, "calibrated_classifiers_"))


# ---- Function _explain_generic(): Fallback for any model (Voting/Stacking/unknown): vectorised... ----
def _explain_generic(pipe, X, seed, t0, n_bg: int = None, n_perm: int = 2) -> Explanation:
    """Fallback for any model (Voting/Stacking/unknown): vectorised interventional permutation SHAP on the
    ORIGINAL features through the full pipeline, in log-odds.

    For each background row b and each of `n_perm` random feature orderings (antithetic pairs: an ordering
    and its reverse), features are switched one by one from b's value to the person's value and the change
    in logit(predict_proba) is credited to that feature. Each pass is exactly additive
    (sum = f(x) - f(b)), so the average is exactly additive with base_value = mean_b f(b). This equals
    shap's PermutationExplainer estimator, but is vectorised over all persons (few, large predict calls).
    Exact for additive models; Monte-Carlo approximation otherwise (error shrinks with n_bg x n_perm).
    """
    features = list(X.columns)
    n_bg = n_bg or GENERIC_BG_N
    rng = np.random.default_rng(seed)
    bg = X.iloc[rng.choice(len(X), min(n_bg, len(X)), replace=False)].to_numpy(float)
    xa = X.to_numpy(float)
    dtypes = X.dtypes.to_dict()
    int_cols = [c for c, d in dtypes.items() if pd.api.types.is_integer_dtype(d)]

    def f(a):
        df = pd.DataFrame(a, columns=features, index=X.index)
        if int_cols:
            df[int_cols] = df[int_cols].astype("int64")  # values come from x or bg rows, never NaN here
        return _logit(pipe.predict_proba(df)[:, 1])

    fx = f(xa)
    phi = np.zeros_like(xa)
    base_vals = []
    p = len(features)
    passes = 0
    for b in range(len(bg)):
        z0 = np.broadcast_to(bg[b], xa.shape).copy()
        f_bg = f(z0)
        base_vals.append(float(f_bg[0]))
        perm = rng.permutation(p)
        for order in [perm, perm[::-1]][:max(1, n_perm)]:
            z = z0.copy()
            prev = f_bg
            for j in order:
                z[:, j] = xa[:, j]
                cur = f(z)
                phi[:, j] += cur - prev
                prev = cur
            passes += 1
    phi /= passes
    vals = pd.DataFrame(phi, columns=features, index=X.index)
    return Explanation(vals, float(np.mean(base_vals)), "log-odds",
                       f"Generic interventional permutation SHAP on original features "
                       f"(background n={len(bg)}, {passes} passes, model={type(pipe.named_steps['model']).__name__})",
                       fx, time.time() - t0,
                       ["Generic fallback (no exact explainer for this model type): Monte-Carlo SHAP; additivity "
                        "is exact by construction, individual values carry sampling noise."])


# ----------------------------------------------------------------------------------------------
# Human-readable values (codes verified against MEPS HC-225 / HC-234 longitudinal codebooks;
# binaries were recoded 1 = Yes, 0 = No in build_dataset.py from MEPS 1 = Yes, 2 = No).
# ----------------------------------------------------------------------------------------------
HEALTH_5 = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}

# Binary features: (text when 1, text when 0)
BINARY_TEXT = {
    "DLAYPM2": ("Delayed getting prescription medicines because of cost in year 1",
                "Did not delay prescription medicines because of cost in year 1"),
    "AFRDPM2": ("Could not afford needed prescription medicines in year 1",
                "Able to afford prescription medicines in year 1"),
    "HAVEUS2": ("Has a usual source of care", "No usual source of care"),
    "DLAYCA2": ("Delayed medical care because of cost in year 1",
                "Did not delay medical care because of cost in year 1"),
    "AFRDCA2": ("Could not afford needed medical care in year 1",
                "Able to afford medical care in year 1"),
    "DLAYDN2": ("Delayed dental care because of cost in year 1",
                "Did not delay dental care because of cost in year 1"),
    "AFRDDN2": ("Could not afford needed dental care in year 1",
                "Able to afford dental care in year 1"),
    # asked of adults only; data.load_analytic fills children with 0 (AGE_CHILD carries the child effect)
    "HIBPDXY1": ("Diagnosed with high blood pressure", "No high blood pressure diagnosis"),
    "AGE_CHILD": ("Child (under 18)", "Adult (18 or older)"),
    "AGE_65PLUS": ("Age 65 or older (Medicare age)", "Under age 65"),
}

CODED = {
    "RTHLTH2": {k: f"Self-rated physical health: {v}" for k, v in HEALTH_5.items()},
    "MNHLTH2": {k: f"Self-rated mental health: {v}" for k, v in HEALTH_5.items()},
    "ADGENH2": {k: f"Adult self-survey general health: {v}" for k, v in HEALTH_5.items()},
    "SEX": {1: "Male", 2: "Female"},
    "RACETHX": {1: "Hispanic", 2: "Non-Hispanic White", 3: "Non-Hispanic Black", 4: "Non-Hispanic Asian",
                5: "Non-Hispanic other or multiple races"},
    "REGIONY1": {1: "Lives in the Northeast", 2: "Lives in the Midwest", 3: "Lives in the South",
                 4: "Lives in the West"},
    "MARRYY1X": {1: "Married", 2: "Widowed", 3: "Divorced", 4: "Separated", 5: "Never married",
                 6: "Under age 16 (marital status not applicable)"},
    "POVCATY1": {1: "Family income: Poor (<100% FPL)", 2: "Family income: Near poor (100-124% FPL)",
                 3: "Family income: Low (125-199% FPL)", 4: "Family income: Middle (200-399% FPL)",
                 5: "Family income: High (400%+ FPL)"},
    "INSCOVY1": {1: "Any private insurance", 2: "Public insurance only", 3: "Uninsured"},
}
for _f, (_yes, _no) in BINARY_TEXT.items():
    CODED[_f] = {1: _yes, 0: _no}


# ---- Function _n() -------------------------------------------------------------------------------
def _n(v, one, many):
    v = int(round(v))
    return f"{v:,} {one if v == 1 else many}"


# ---- Function _k6() ------------------------------------------------------------------------------
def _k6(v):
    lvl = "serious distress" if v >= 13 else "moderate distress" if v >= 5 else "low distress"
    return f"Psychological distress (K6) score {int(v)} of 24 ({lvl})"


# ---- Function _phq() -----------------------------------------------------------------------------
def _phq(v):
    return f"Depression screen (PHQ-2) score {int(v)} of 6" + (" (positive screen)" if v >= 3 else "")


# ---- Function _age() -----------------------------------------------------------------------------
def _age(v):
    v = int(v)
    if v >= 85:
        return "Age 85 or older"
    return "Under 1 year old" if v == 0 else f"Age {v}"


# ---- Function _educ() ----------------------------------------------------------------------------
def _educ(v):
    v = int(v)
    return {0: "No schooling or kindergarten only", 12: "12 years of education (high school)",
            16: "16 years of education (4 years of college)",
            17: "17+ years of education (graduate study)"}.get(v, f"{v} years of education")


# ---- Function _income() --------------------------------------------------------------------------
def _income(v):
    if v < 0:
        return f"Net personal income loss of ${-v:,.0f} in year 1"
    return "No personal income in year 1" if v == 0 else f"Personal income ${v:,.0f} in year 1"


NUMERIC_TEXT = {
    "RXTOTY1": lambda v: (_n(v, "prescription fill", "prescription fills") + " (incl. refills) in year 1")
    if v > 0 else "No prescription fills in year 1",
    "RX_DRUGS_Y1": lambda v: (_n(v, "distinct prescription drug", "distinct prescription drugs") + " in year 1")
    if v > 0 else "No prescription drugs in year 1",
    "RX_DAYSUP_Y1": lambda v: f"{v:,.0f} total days of medication supply in year 1",
    "RX_COVER_Y1": lambda v: f"Medication supply covered {v:.0%} of the year per drug",
    "OBTOTVY1": lambda v: (_n(v, "office visit", "office visits") + " in year 1") if v > 0
    else "No office visits in year 1",
    "OPTOTVY1": lambda v: (_n(v, "outpatient visit", "outpatient visits") + " in year 1") if v > 0
    else "No outpatient visits in year 1",
    "ERTOTY1": lambda v: (_n(v, "emergency room visit", "emergency room visits") + " in year 1") if v > 0
    else "No emergency room visits in year 1",
    "IPDISY1": lambda v: (_n(v, "hospital stay", "hospital stays") + " in year 1") if v > 0
    else "No hospital stays in year 1",
    "K6SUM2": _k6,
    "PHQ22": _phq,
    "AGEY1X": _age,
    "EDUCYR": _educ,
    "TTLPY1X": _income,
}

MISSING_TEXT = {
    "RX_DAYSUP_Y1": "No days-supply recorded (no fills or supply not reported)",
    "RX_COVER_Y1": "Medication coverage not computable (no fills or supply not reported)",
    "ADGENH2": "General health not reported (adult self-survey not completed)",
    "K6SUM2": "Distress score not reported (adult self-survey not completed)",
    "PHQ22": "Depression screen not reported (adult self-survey not completed)",
    "HIBPDXY1": "Blood pressure history not reported",
    "EDUCYR": "Education not reported",
    "HAVEUS2": "Usual source of care not reported",
}

# Every MAIN feature -> dict of code labels (discrete) or a formatter callable (counts/continuous).
VALUE_LABELS = {**CODED, **NUMERIC_TEXT}
_missing_vl = [f for f in C.MAIN_FEATURES if f not in VALUE_LABELS]
assert not _missing_vl, f"VALUE_LABELS missing {_missing_vl}"


# ---- Function _isna() ----------------------------------------------------------------------------
def _isna(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v)


# ---- Function describe(): Plain-English description of one feature value (e.g. OBTOTVY1=4 -> '4... ----
def describe(feature: str, raw_value) -> str:
    """Plain-English description of one feature value (e.g. OBTOTVY1=4 -> '4 office visits in year 1')."""
    if _isna(raw_value):
        if feature in MISSING_TEXT:
            return MISSING_TEXT[feature]
        lab = C.DESCRIPTIONS.get(feature, feature)
        return f"Not reported (no answer to: {lab[0].lower() + lab[1:]})"
    v = float(raw_value)
    lab = VALUE_LABELS.get(feature)
    if isinstance(lab, dict):
        key = int(round(v))
        if key in lab:
            return lab[key]
        return f"{C.DESCRIPTIONS.get(feature, feature)}: code {key}"
    if callable(lab):
        return lab(v)
    return f"{C.DESCRIPTIONS.get(feature, feature)}: {v:g}"


# ---- Function direction_of() ---------------------------------------------------------------------
def direction_of(shap_value: float) -> str:
    return "raises risk" if shap_value > 0 else "lowers risk"


# ---- Function driver_sentence(): One faithful sentence for a driver, e.g -------------------------
def driver_sentence(feature: str, raw_value, direction: str) -> str:
    """One faithful sentence for a driver, e.g.
    'Delayed medical care because of cost in year 1 - raises the predicted care-gap risk.'"""
    verb = {"raises risk": "raises", "lowers risk": "lowers"}.get(direction, direction)
    return f"{describe(feature, raw_value)} - {verb} the predicted care-gap risk."


# ----------------------------------------------------------------------------------------------
# Per-patient drivers (contract table)
# ----------------------------------------------------------------------------------------------
# Fixed demographics are NOT eligible as per-patient drivers. Reasons: (1) clinical usefulness - "Adult" or
# "Age 52" cannot be acted on and, being relative to the population average, appear in almost everyone's
# top 5 (e.g. AGE_CHILD="Adult" was a top-5 driver for 15,017 / 15,382 people); (2) fairness/appropriateness -
# a provider note must not present race, sex or similar as a *reason* for review. They stay in the model,
# in shap_values.parquet and in global importance; their summed contribution is reported per person in
# `demographic_shap_total` so nothing is hidden. SES, insurance, education, income and HIBPDXY1 stay eligible.
DEMOGRAPHIC_FEATURES = ("AGEY1X", "AGE_CHILD", "AGE_65PLUS", "SEX", "RACETHX", "REGIONY1", "MARRYY1X")

DRIVER_COLUMNS = ["DUPERSID", "rank", "feature", "label", "signal", "value_raw", "value_text", "shap",
                  "direction", "demographic_shap_total"]


# ---- Function top_drivers(): Top-k NON-demographic features per person by |SHAP| (DRIVER_COLUMNS... ----
def top_drivers(shap_df: pd.DataFrame, X: pd.DataFrame, ids, k: int = 5,
                exclude=DEMOGRAPHIC_FEATURES) -> pd.DataFrame:
    """Top-k NON-demographic features per person by |SHAP| (DRIVER_COLUMNS contract format), plus the
    person's summed SHAP of the excluded demographic features."""
    excl = [f for f in shap_df.columns if f in set(exclude)]
    demo_total = shap_df[excl].sum(axis=1).to_numpy(float) if excl else np.zeros(len(shap_df))
    shap_df = shap_df.drop(columns=excl)
    feats = list(shap_df.columns)
    S = shap_df.to_numpy(float)
    order = np.argsort(-np.abs(S), axis=1, kind="stable")[:, :k]
    n = len(S)
    rows_i = np.repeat(np.arange(n), k)
    cols_j = order.ravel()
    Xv = X[feats].to_numpy(float)
    f_names = np.asarray(feats)[cols_j]
    raw = Xv[rows_i, cols_j]
    sh = S[rows_i, cols_j]
    # cache text per (feature, value)
    cache = {}

    def txt(f, v):
        key = (f, None if np.isnan(v) else float(v))
        if key not in cache:
            cache[key] = describe(f, v)
        return cache[key]

    df = pd.DataFrame({
        "DUPERSID": np.asarray(ids)[rows_i],
        "rank": np.tile(np.arange(1, k + 1), n).astype("int64"),
        "feature": f_names,
        "label": [C.DESCRIPTIONS.get(f, f) for f in f_names],
        "signal": [C.signal_of(f) for f in f_names],
        "value_raw": raw.astype(float),
        "value_text": [txt(f, v) for f, v in zip(f_names, raw)],
        "shap": sh.astype(float),
        "direction": np.where(sh > 0, "raises risk", "lowers risk"),
        "demographic_shap_total": demo_total[rows_i],
    })
    return df[DRIVER_COLUMNS]


####################################################################################################
# SECTION 7: Agent: review-note agent
# FILE: src/carelens/agent/agent.py
#
# WHAT THIS CODE IS FOR:
#   The review-note agent: gathers a patient's facts through tools, has a writer draft the note
#   (Claude when an API key is set, otherwise the offline rule writer), then verifies it.
####################################################################################################

"""Tool-using review-note agent.

Claude path:  user request -> [Claude <-> tools]* (max_steps) -> JSON note (schema-constrained)
              -> deterministic verifier -> (if CRITICAL issues) one repair turn with the issue list
              -> optional LLM judge.
Offline path: the same tools, a deterministic writer, the same verifier.

The harness, not the model, fills DUPERSID / risk / risk_percentile / generated_by / generated_at and the
two-model fields (priority_group, needs_care_prob, needs_care, needs_care_call, need_threshold,
care_gap_risk, care_gap_flag, gap_threshold), so those fields cannot be hallucinated; the verifier still
checks that the free text does not contradict them. The agent is scoped to one patient: tool calls for any other
patient_id are refused with an error result.
"""
# from __future__ import annotations  (moved to the top of this combined file)

import json
from datetime import datetime, timezone

from . import tools as T
from .llm import ClaudeLLM, OfflineGenerator, credentials_present
from .verify import llm_judge, merge_judge, verify_note

SYSTEM_PROMPT = """You are CARE-Lens Review Writer, a decision-support assistant for a primary-care team.
Two machine-learning models score each patient from their year-1 MEPS survey answers:
- PRIMARY, needs care: the probability that the patient will use any care next year (a visit, ER visit,
  hospital stay or prescription fill) and a yes/no call at the model's cut-off.
- SECONDARY, care gap: the probability that the patient will delay or be unable to afford medical care or
  prescription medicines next year, with a review flag at the model's threshold.
Together they place the patient in one priority group: "High need + gap risk", "Gap risk only",
"Needs care, low gap risk" or "Low priority". Your job is to write a short provider review note for ONE
patient so a clinician can decide what to do.

How to work
1. Call get_risk_context, get_need_drivers, get_risk_drivers and get_patient_profile for the patient_id
   you are given (they can be called together).
2. Call get_playbook_actions with the feature codes of the care-gap drivers you will cite.
3. Then answer with the note as a single JSON object matching the required schema. No prose outside the JSON.

Grounding rules (a verifier checks every one of these automatically)
- Use ONLY facts returned by the tools. Never invent, estimate or generalise facts about the patient.
- need_drivers: cite drivers from get_need_drivers only; drivers: cite drivers from get_risk_drivers only.
  Copy feature, label, value_text and direction exactly, in rank order, and include every driver returned
  unless it is clearly redundant.
- actions: suggest only actions returned by get_playbook_actions, copying action_id, action and driver
  exactly. Keep the priority-group action (driver "") first; at most 4 actions in total. You may shorten a
  rationale, but it must not add new facts or numbers.
- urgency: use exactly the urgency value returned by get_risk_context.
- summary: 2-3 plain-language sentences for a busy clinician: (1) the priority group, the needs-care
  probability and call, and the care-gap risk and whether it is flagged (you may quote the percentages,
  percentile, cut-off and threshold exactly as given); (2) the main care-gap drivers in plain words; (3) the
  main needs-care drivers and what the suggested actions address. Any number you write must appear in the
  tool results. Never contradict the needs-care call, the care-gap flag or the priority group. Do not
  write variable codes (such as AFRDPM2) in the summary.
- caveats: always state that this is decision support requiring clinician review, and that it is based on
  self-reported survey data and explains the models' scores rather than the patient's causes. Note when
  demographic background factors (age, sex, race/ethnicity, region, marital status, education, and engineered
  age flags such as child / age 65+) drive the score: they are context, never targets for action. Copy any
  context_notes returned by get_risk_drivers into caveats verbatim. If needs_care is null in
  get_risk_context, say that the needs-care outputs were unavailable and leave need_drivers empty.

Safety rules
- Do not diagnose, do not name conditions the data do not state, do not recommend or change medications or
  doses, and do not say what will happen to the patient. Speak about "the model's estimate", not certainty.
- Survey answers are self-reported; describe them as reported (e.g. "reported being unable to afford ...").
- If a tool returns an error or the data are insufficient, say so in caveats rather than guessing.
"""

_S = {"type": "string"}


# ---- Function _driver_items() --------------------------------------------------------------------
def _driver_items(directions: list[str]) -> dict:
    return {"type": "array", "items": {
        "type": "object",
        "properties": {"feature": _S, "label": _S, "value_text": _S,
                       "direction": {"type": "string", "enum": directions}},
        "required": ["feature", "label", "value_text", "direction"], "additionalProperties": False}}


NOTE_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": _S,
        "drivers": _driver_items(["raises risk", "lowers risk"]),
        "need_drivers": _driver_items(["raises need", "lowers need"]),
        "actions": {"type": "array", "items": {
            "type": "object",
            "properties": {"action_id": _S, "action": _S, "rationale": _S, "driver": _S},
            "required": ["action_id", "action", "rationale", "driver"], "additionalProperties": False}},
        "urgency": {"type": "string", "enum": ["high", "medium", "low"]},
        "caveats": {"type": "array", "items": _S},
    },
    "required": ["summary", "drivers", "need_drivers", "actions", "urgency", "caveats"],
    "additionalProperties": False,
}
REQUIRED_TOOLS = {"get_risk_drivers", "get_need_drivers", "get_playbook_actions", "get_risk_context"}


# ---- Class AgentError ----------------------------------------------------------------------------
class AgentError(RuntimeError):
    pass


# ---- Function _block_type() ----------------------------------------------------------------------
def _block_type(b):
    return getattr(b, "type", None) if not isinstance(b, dict) else b.get("type")


# ---- Class ReviewNoteAgent -----------------------------------------------------------------------
class ReviewNoteAgent:
    def __init__(self, store: T.PatientStore, llm: ClaudeLLM | None = None, max_steps: int = 8,
                 max_repairs: int = 1, judge: bool = False):
        self.store = store
        self.llm = llm
        self.max_steps = max_steps
        self.max_repairs = max_repairs
        self.judge = judge and llm is not None
        self.offline = OfflineGenerator(store)
        self.traces: dict[str, list] = {}

    @classmethod
    def auto(cls, store: T.PatientStore, **kw) -> "ReviewNoteAgent":
        """Claude when credentials exist, otherwise the deterministic offline writer."""
        return cls(store, llm=ClaudeLLM() if credentials_present() else None, **kw)

    @property
    def _backend(self) -> str:
        return getattr(self.llm, "backend", "claude")

    @property
    def mode(self) -> str:
        return self.llm.name if self.llm else self.offline.name

    # ------------------------------------------------------------------ public
    def write_note(self, patient_id) -> dict:
        pid = str(T.norm_id(patient_id))
        if self.llm is None:
            return self._finish(pid, self.offline.generate(pid), self.offline.name)
        messages = [{"role": "user", "content":
                     f"Write the provider review note for patient_id {pid}. Use the tools; return only the JSON note."}]
        try:
            narrative, model_used = self._loop(pid, messages)
        except (AgentError, RuntimeError, OSError) as e:
            narrative = self.offline.generate(pid)
            who = "Claude" if self._backend == "claude" else f"{self._backend} LLM"
            narrative["caveats"].append(f"{who} agent unavailable for this note ({e}); generated by offline rules.")
            return self._finish(pid, narrative, self.offline.name)
        note = self._finish(pid, narrative, f"{self._backend}:{model_used}")
        repairs = 0
        while not note["verification"]["passed"] and repairs < self.max_repairs:
            repairs += 1
            crit = [i for i in note["verification"]["issues"] if i.startswith("CRITICAL")]
            messages.append({"role": "user", "content":
                             "An automatic faithfulness check rejected the note:\n- " + "\n- ".join(crit) +
                             "\nReturn a corrected note in the same JSON format, using only tool results."})
            try:
                narrative, model_used = self._loop(pid, messages)
            except AgentError:
                break
            note = self._finish(pid, narrative, f"{self._backend}:{model_used}")
        if self.judge:
            try:
                note["verification"] = merge_judge(note["verification"], llm_judge(self.llm, note, self.store))
            except Exception as e:  # judge is advisory; never lose the note because of it
                note["caveats"].append(f"LLM judge check skipped ({type(e).__name__}).")
        return note

    # ------------------------------------------------------------------ internals
    def _finish(self, pid: str, narrative: dict, generated_by: str) -> dict:
        ctx = T.get_risk_context(self.store, pid)
        need = ctx["needs_care"]
        note = {"DUPERSID": pid, "risk": ctx["risk"], "risk_percentile": ctx["risk_percentile"],
                "generated_by": generated_by}
        if need is not None:                       # two-model fields (added keys; old keys unchanged)
            note.update({"priority_group": ctx["priority_group"], "needs_care_prob": need["needs_care_prob"],
                         "needs_care": need["needs_care"], "needs_care_call": need["needs_care_call"],
                         "need_threshold": need["need_threshold"], "care_gap_risk": ctx["risk"],
                         "care_gap_flag": ctx["flagged"], "gap_threshold": ctx["threshold"]})
        note.update(narrative)
        note["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        note["verification"] = verify_note(note, self.store)
        return note

    def _loop(self, pid: str, messages: list) -> tuple[dict, str]:
        """Manual agentic loop (append-only history, so prompt cache + thinking blocks stay valid)."""
        trace = self.traces.setdefault(pid, [])
        called: set[str] = set()
        for _ in range(self.max_steps):
            resp = self.llm.create(system=SYSTEM_PROMPT, messages=messages, tools=T.TOOL_SCHEMAS,
                                   output_schema=NOTE_SCHEMA)
            stop = getattr(resp, "stop_reason", None)
            if stop == "refusal":
                raise AgentError("model declined (refusal)")
            if stop == "max_tokens":
                raise AgentError("output truncated (max_tokens)")
            messages.append({"role": "assistant", "content": resp.content})
            if stop == "pause_turn":
                continue
            if stop == "tool_use":
                results = []
                for b in resp.content:
                    if _block_type(b) != "tool_use":
                        continue
                    name, args = b.name, dict(b.input or {})
                    try:
                        if str(T.norm_id(args.get("patient_id", -1))) != pid:
                            raise T.ToolError(f"this session is scoped to patient_id {pid}")
                        out, err = T.run_tool(self.store, name, args), False
                        called.add(name)             # only successful calls count as done
                    except (T.ToolError, ValueError, KeyError, TypeError) as e:
                        out, err = {"error": str(e)}, True
                    trace.append({"tool": name, "input": args, "is_error": err})
                    results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": err,
                                    "content": json.dumps(out, default=T.json_default)})
                messages.append({"role": "user", "content": results})   # all results in ONE user turn
                continue
            # end_turn / stop_sequence: parse the schema-constrained JSON answer
            text = "".join(b.text for b in resp.content if _block_type(b) == "text").strip()
            missing = REQUIRED_TOOLS - called - {t["tool"] for t in trace if not t["is_error"]}
            if missing:
                messages.append({"role": "user", "content":
                                 f"Before answering you must call: {', '.join(sorted(missing))}. Then answer again."})
                continue
            try:
                narrative = json.loads(text)
            except json.JSONDecodeError as e:
                messages.append({"role": "user", "content": f"Your answer was not valid JSON ({e.msg}). "
                                                            "Return only the JSON note."})
                continue
            missing_keys = set(NOTE_SCHEMA["required"]) - set(narrative)
            if missing_keys:
                messages.append({"role": "user", "content": f"The JSON is missing keys {sorted(missing_keys)}."})
                continue
            return {k: narrative[k] for k in NOTE_SCHEMA["required"]}, getattr(resp, "model", self.llm.model)
        raise AgentError("no final note within the step limit")


####################################################################################################
# SECTION 8: Agent: tools
# FILE: src/carelens/agent/tools.py
#
# WHAT THIS CODE IS FOR:
#   The tools the agent may call. Each reads only one patient's own data: profile, care-gap
#   drivers, needs-care drivers and the playbook of allowed actions.
####################################################################################################

"""Deterministic, pure-Python tools the review-note agent can call.

Every fact an LLM is allowed to state about a patient comes out of one of these five tools:

    get_risk_context(patient_id)                     BOTH model outputs: needs-care probability + call
                                                     (primary), care-gap risk, percentile, threshold, flag
                                                     (secondary), the priority group and the urgency rule
    get_need_drivers(patient_id)                     top needs-care model drivers (need_drivers.parquet)
    get_risk_drivers(patient_id)                     top care-gap model drivers (patient_drivers.parquet)
    get_patient_profile(patient_id)                  key year-1 facts in plain words
    get_playbook_actions(patient_id, driver_features) the priority-group action + playbook actions whose
                                                     triggers match the cited care-gap drivers

The same functions back the offline generator and the verifier, so the three can never disagree
about what "the patient's data" is.
"""
# from __future__ import annotations  (moved to the top of this combined file)

import json
import math
import operator
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import config as C

PLAYBOOK_PATH = Path(__file__).with_name("playbook.json")
DRIVERS_PATH = C.ARTIFACTS / "patient_drivers.parquet"
OOF_PATH = C.ARTIFACTS / "oof_predictions.parquet"
META_PATH = C.ARTIFACTS / "model_meta.json"
OUTPUTS_PATH = C.ARTIFACTS / "patient_outputs.parquet"      # both models, one row per person
NEED_DRIVERS_PATH = C.ARTIFACTS / "need_drivers.parquet"
NEED_META_PATH = C.ARTIFACTS / "need_meta.json"

# Same labels and rule as app/dashboard_data.add_priority (needs_care x care_gap_flag).
PRIORITY_ORDER = ["High need + gap risk", "Gap risk only", "Needs care, low gap risk", "Low priority"]
PRIORITY_RULE = ("High need + gap risk = needs-care call yes AND care-gap flag; Gap risk only = care-gap flag "
                 "only; Needs care, low gap risk = needs-care call only; Low priority = neither")
NEED_DIRECTION = {"raises risk": "raises need", "lowers risk": "lowers need",
                  "raises need": "raises need", "lowers need": "lowers need"}


# ---- Function priority_group() -------------------------------------------------------------------
def priority_group(needs_care, gap_flag) -> str:
    need, gap = bool(needs_care), bool(gap_flag)
    if need and gap:
        return PRIORITY_ORDER[0]
    if gap:
        return PRIORITY_ORDER[1]
    if need:
        return PRIORITY_ORDER[2]
    return PRIORITY_ORDER[3]


# ---- Function need_call_text() -------------------------------------------------------------------
def need_call_text(needs_care) -> str:
    return "likely needs care" if bool(needs_care) else "unlikely to need care"


# ---- Function priority_action() ------------------------------------------------------------------
def priority_action(playbook: dict, group: str) -> dict | None:
    return next((a for a in playbook.get("priority_actions", []) if a["group"] == group), None)

# ----------------------------------------------------------------------------- value formatting
_YES_NO = {"DLAYPM2", "AFRDPM2", "HAVEUS2", "DLAYCA2", "AFRDCA2", "DLAYDN2", "AFRDDN2", "HIBPDXY1",
           "UNABLE1", "ADINST2"} | set(getattr(C, "DERIVED", {}))   # engineered 0/1 flags
_HEALTH5 = {1: "excellent", 2: "very good", 3: "good", 4: "fair", 5: "poor"}
_CODES = {
    "INSCOVY1": {1: "any private insurance", 2: "public insurance only", 3: "uninsured"},
    "POVCATY1": {1: "poor (below 100% of poverty line)", 2: "near poor (100-124%)", 3: "low income (125-199%)",
                 4: "middle income (200-399%)", 5: "high income (400%+)"},
    "SEX": {1: "male", 2: "female"},
    "RACETHX": {1: "Hispanic", 2: "non-Hispanic White", 3: "non-Hispanic Black", 4: "non-Hispanic Asian",
                5: "non-Hispanic other/multiple race"},
    "REGIONY1": {1: "Northeast", 2: "Midwest", 3: "South", 4: "West"},
    "MARRYY1X": {1: "married", 2: "widowed", 3: "divorced", 4: "separated", 5: "never married",
                 6: "under 16 (not applicable)"},
    "RTHLTH2": _HEALTH5, "MNHLTH2": _HEALTH5, "ADGENH2": _HEALTH5,
}
_FREQ4 = {1: "never", 2: "sometimes", 3: "usually", 4: "always"}
for _v in ("ADEXPL2", "ADLIST2", "ADRESP2", "ADPRTM2"):
    _CODES[_v] = _FREQ4

# short plain-language names used in profile sentences
SHORT_LABELS = {
    "DLAYPM2": "Delayed prescription medicines (yr 1)",
    "AFRDPM2": "Could not afford prescription medicines (yr 1)",
    "RXTOTY1": "Prescription fills (yr 1)",
    "RX_DRUGS_Y1": "Distinct drugs filled (yr 1)",
    "RX_DAYSUP_Y1": "Total days of medication supply (yr 1)",
    "RX_COVER_Y1": "Medication days-supply coverage (yr 1)",
    "HAVEUS2": "Has a usual source of care",
    "OBTOTVY1": "Office visits (yr 1)",
    "OPTOTVY1": "Outpatient visits (yr 1)",
    "ERTOTY1": "Emergency room visits (yr 1)",
    "IPDISY1": "Hospital discharges (yr 1)",
    "DLAYCA2": "Delayed medical care (yr 1)",
    "AFRDCA2": "Could not afford medical care (yr 1)",
    "DLAYDN2": "Delayed dental care (yr 1)",
    "AFRDDN2": "Could not afford dental care (yr 1)",
    "RTHLTH2": "Self-rated health",
    "MNHLTH2": "Self-rated mental health",
    "ADGENH2": "General health (adult self-report)",
    "K6SUM2": "Kessler-6 distress score",
    "PHQ22": "PHQ-2 depression pre-screen score",
    "AGEY1X": "Age",
    "SEX": "Sex",
    "RACETHX": "Race/ethnicity",
    "REGIONY1": "Census region",
    "MARRYY1X": "Marital status",
    "EDUCYR": "Years of education",
    "POVCATY1": "Family income vs poverty line",
    "TTLPY1X": "Personal income (yr 1)",
    "INSCOVY1": "Insurance coverage (yr 1)",
    "HIBPDXY1": "Ever told they have high blood pressure",
    "AGE_CHILD": "Child (under 18)",
    "AGE_65PLUS": "Age 65 or older",
}


# ---- Function _is_missing() ----------------------------------------------------------------------
def _is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (v is pd.NA)


# ---- Function format_value(): Plain-language rendering of one raw year-1 value (deterministic) ----
def format_value(feature: str, raw) -> str:
    """Plain-language rendering of one raw year-1 value (deterministic)."""
    if _is_missing(raw):
        return "not reported"
    v = float(raw)
    if feature in _YES_NO:
        return "yes" if v >= 0.5 else "no"
    if feature in _CODES:
        return _CODES[feature].get(int(round(v)), f"code {int(round(v))}")
    if feature == "K6SUM2":
        return f"{int(round(v))} of 24"
    if feature == "PHQ22":
        return f"{int(round(v))} of 6"
    if feature == "RX_COVER_Y1":
        return f"{round(v * 100)}%"
    if feature == "TTLPY1X":
        return f"${int(round(v)):,}"
    if feature == "AGEY1X":
        return f"{int(round(v))} years"
    if feature == "EDUCYR":
        return f"{int(round(v))} years"
    if v.is_integer():
        return str(int(v))
    return f"{v:.2f}"


# ---- Function label_of() -------------------------------------------------------------------------
def label_of(feature: str) -> str:
    return SHORT_LABELS.get(feature) or C.DESCRIPTIONS.get(feature, feature)


# ---- Function norm_id() --------------------------------------------------------------------------
def norm_id(pid) -> int:
    return int(float(pid))


# ---- Function model_features(): Features of the production model: model_meta.json if it lists... ----
# ----------------------------------------------------------------------------- feature policy
def model_features(meta: dict | None) -> list[str]:
    """Features of the production model: model_meta.json if it lists them, else config.MAIN_FEATURES."""
    return list((meta or {}).get("features") or C.MAIN_FEATURES)


# ---- Function non_actionable(): Features that never trigger a specific action (demographics +... ----
def non_actionable(playbook: dict) -> set[str]:
    """Features that never trigger a specific action (demographics + every engineered DERIVED flag)."""
    return set(playbook.get("non_actionable_features", [])) | set(getattr(C, "DERIVED", {})) | never_anchor(playbook)


# ---- Function never_anchor(): Features that may not anchor ANY action, not even the default... ----
def never_anchor(playbook: dict) -> set[str]:
    """Features that may not anchor ANY action, not even the default GENERAL_REVIEW."""
    return set(playbook.get("protected_features", [])) | set(playbook.get("context_only_features", []))         | set(getattr(C, "DERIVED", {}))


# ---- Function context_caveats(): Context notes apply only when the flag is actually set (e.g.... ----
def context_caveats(playbook: dict, driver_rows: list[dict]) -> list[str]:
    """Context notes apply only when the flag is actually set (e.g. AGE_CHILD = 1, not 'not a child')."""
    notes = playbook.get("context_notes", {})
    return [notes[r["feature"]] for r in driver_rows
            if r["feature"] in notes and not _is_missing(r.get("value_raw")) and float(r["value_raw"]) >= 0.5]


# ----------------------------------------------------------------------------- playbook
_OPS = {"==": operator.eq, "<=": operator.le, ">=": operator.ge, "<": operator.lt, ">": operator.gt}


# ---- Function load_playbook() --------------------------------------------------------------------
def load_playbook(path: Path = PLAYBOOK_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---- Function trigger_holds() --------------------------------------------------------------------
def trigger_holds(trigger: dict, feature: str, value_raw) -> bool:
    if trigger["feature"] == "*":
        return True
    if trigger["feature"] != feature or _is_missing(value_raw):
        return False
    return bool(_OPS[trigger["op"]](float(value_raw), float(trigger["value"])))


# ---- Function match_actions(): Deterministic trigger matching. Returns [{action_id, action,... ----
def match_actions(playbook: dict, drivers: list[dict]) -> list[dict]:
    """Deterministic trigger matching. Returns [{action_id, action, rationale, driver, evidence}]
    with each action linked to the highest-ranked qualifying 'raises risk' driver."""
    non_act = non_actionable(playbook)
    protected = never_anchor(playbook)
    ordered = sorted(drivers, key=lambda d: d["rank"])
    raising = [d for d in ordered if d["direction"] == "raises risk" and d["feature"] not in non_act]
    out = []
    for act in playbook["actions"]:
        if any(t["feature"] == "*" for t in act["triggers"]):
            continue
        for d in raising:
            if any(trigger_holds(t, d["feature"], d.get("value_raw")) for t in act["triggers"]):
                out.append({"action_id": act["id"], "action": act["title"], "rationale": act["rationale"],
                            "driver": d["feature"], "evidence": act.get("evidence", "")})
                break
    if not out:
        default = next((a for a in playbook["actions"] if any(t["feature"] == "*" for t in a["triggers"])), None)
        # default action needs a risk-raising anchor; protected attributes never anchor an action
        anchor = next((d for d in ordered if d["direction"] == "raises risk" and d["feature"] not in protected), None)
        if default and anchor:
            out.append({"action_id": default["id"], "action": default["title"], "rationale": default["rationale"],
                        "driver": anchor["feature"], "evidence": default.get("evidence", "")})
    # order actions by the rank of the driver they address (most important first)
    rank = {d["feature"]: d["rank"] for d in drivers}
    return sorted(out, key=lambda a: rank.get(a["driver"], 99))


# ---- Function urgency_rule(): Deterministic triage rule shared by generator and verifier ---------
# ----------------------------------------------------------------------------- data store
def urgency_rule(risk: float, threshold: float, percentile: float) -> str:
    """Deterministic triage rule shared by generator and verifier."""
    if risk >= threshold and percentile >= 95.0:
        return "high"
    if risk >= threshold:
        return "medium"
    return "low"


# ---- Function linear_fallback_drivers(): Exact per-feature contributions for the (logistic-... ----
def linear_fallback_drivers(analytic: pd.DataFrame, ids: list[int], top_k: int = 5) -> pd.DataFrame:
    """Exact per-feature contributions for the (logistic-regression) production model, used ONLY when
    artifacts/patient_drivers.parquet has not been produced yet. contribution_j = coef_j * (x_j - mean_j)
    in the model's transformed space (= linear SHAP with independent features), summed back to the
    original feature (one-hot levels and missing-indicators are merged)."""
    import joblib
    model = joblib.load(C.ARTIFACTS / "model.joblib")
    meta = json.loads(META_PATH.read_text())
    feats = model_features(meta)
    prep, clf = model.named_steps["prep"], model.named_steps["model"]
    if not hasattr(clf, "coef_"):
        raise RuntimeError("patient_drivers.parquet is missing and the production model is not linear; "
                           "run the explainability step first (linear fallback needs a logistic model).")
    names = list(prep.get_feature_names_out())
    Xall = prep.transform(analytic[feats])
    mu = Xall.mean(axis=0)
    sub = analytic[analytic[C.ID].astype("int64").isin(ids)]
    Xs = prep.transform(sub[feats])
    contrib = (Xs - mu) * clf.coef_[0]

    def orig(n):
        if n.startswith("missingindicator_"):
            return n[len("missingindicator_"):]
        if n in feats:
            return n
        for f in C.CATEGORICAL:
            if n.startswith(f + "_"):
                return f
        return n
    owners = [orig(n) for n in names]
    rows = []
    for i, (_, r) in enumerate(sub.iterrows()):
        agg: dict[str, float] = {}
        for j, f in enumerate(owners):
            agg[f] = agg.get(f, 0.0) + float(contrib[i, j])
        top = sorted(agg.items(), key=lambda kv: -abs(kv[1]))[:top_k]
        for k, (f, s) in enumerate(top, 1):
            raw = r[f]
            rows.append({C.ID: int(r[C.ID]), "rank": k, "feature": f, "label": label_of(f),
                         "signal": C.signal_of(f), "value_raw": None if _is_missing(raw) else float(raw),
                         "value_text": format_value(f, raw), "shap": s,
                         "direction": "raises risk" if s > 0 else "lowers risk"})
    return pd.DataFrame(rows)


# ---- Class PatientStore(): In-memory view of everything the tools may read. Tests inject small... ----
@dataclass
class PatientStore:
    """In-memory view of everything the tools may read. Tests inject small frames directly."""
    oof: pd.DataFrame | None = None
    analytic: pd.DataFrame | None = None
    drivers: pd.DataFrame | None = None
    meta: dict | None = None
    playbook: dict | None = None
    outputs: pd.DataFrame | None = None        # patient_outputs.parquet (needs-care columns)
    need_drivers: pd.DataFrame | None = None   # need_drivers.parquet
    need_meta: dict | None = None              # need_meta.json
    load_need: bool = True                     # False: never read the primary-model files from disk
    drivers_source: str = "artifacts/patient_drivers.parquet"
    _fallback_cache: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.oof is None:
            self.oof = pd.read_parquet(OOF_PATH)
        self.oof = self.oof.assign(**{C.ID: self.oof[C.ID].astype("int64")})
        if self.meta is None:
            self.meta = json.loads(META_PATH.read_text())
        if self.analytic is None:
            from ..data import load_analytic
            self.analytic = load_analytic()
        self.analytic = self.analytic.assign(**{C.ID: self.analytic[C.ID].astype("int64")})
        if self.drivers is None and DRIVERS_PATH.exists():
            self.drivers = pd.read_parquet(DRIVERS_PATH)
        if self.drivers is not None:
            self.drivers = self.drivers.assign(**{C.ID: self.drivers[C.ID].astype("int64")})
        else:
            self.drivers_source = "linear-fallback (patient_drivers.parquet missing)"
        if self.playbook is None:
            self.playbook = load_playbook()
        if self.load_need:
            if self.outputs is None and OUTPUTS_PATH.exists():
                self.outputs = pd.read_parquet(OUTPUTS_PATH)
            if self.need_drivers is None and NEED_DRIVERS_PATH.exists():
                self.need_drivers = pd.read_parquet(NEED_DRIVERS_PATH)
            if self.need_meta is None and NEED_META_PATH.exists():
                self.need_meta = json.loads(NEED_META_PATH.read_text())
        for name in ("outputs", "need_drivers"):
            df = getattr(self, name)
            if df is not None:
                setattr(self, name, df.assign(**{C.ID: df[C.ID].astype("int64")}))

    @property
    def need_threshold(self) -> float | None:
        m = self.need_meta or {}
        t = m.get("decision_threshold", m.get("threshold"))
        return None if t is None else float(t)

    @property
    def has_need(self) -> bool:
        return (self.outputs is not None and "needs_care_prob" in self.outputs
                and self.need_threshold is not None)

    @cached_property
    def _need_idx(self) -> pd.DataFrame | None:
        if not self.has_need:
            return None
        return self.outputs.drop_duplicates(C.ID).set_index(C.ID)

    def need_context(self, pid) -> dict | None:
        """Primary-model output for one person, or None when the needs-care artifacts are absent."""
        idx = self._need_idx
        pid = norm_id(pid)
        if idx is None or pid not in idx.index or _is_missing(idx.loc[pid, "needs_care_prob"]):
            return None
        prob = round(float(idx.loc[pid, "needs_care_prob"]), 4)
        thr = round(self.need_threshold, 4)
        call = int(float(idx.loc[pid, "needs_care_prob"]) >= self.need_threshold)
        return {"needs_care_prob": prob, "needs_care_pct_text": f"{round(prob * 100)}%", "needs_care": call,
                "needs_care_call": need_call_text(call), "need_threshold": thr,
                "need_threshold_pct_text": f"{round(thr * 100)}%",
                "need_base_rate": round(float((self.need_meta or {}).get("cv", {}).get("prevalence", 0) or 0), 3)}

    def need_driver_rows(self, pid) -> list[dict]:
        if self.need_drivers is None:
            return []
        d = self.need_drivers[self.need_drivers[C.ID] == norm_id(pid)].sort_values("rank")
        out = []
        for r in d.to_dict("records"):
            vr = r.get("value_raw")
            shap = float(r["shap"])
            dirn = NEED_DIRECTION.get(r.get("direction"), "raises need" if shap > 0 else "lowers need")
            out.append({"rank": int(r["rank"]), "feature": r["feature"],
                        "label": r.get("label") or label_of(r["feature"]),
                        "signal": r.get("signal") or C.signal_of(r["feature"]),
                        "value_raw": None if _is_missing(vr) else _to_float(vr),
                        "value_text": str(r["value_text"]), "shap": round(shap, 4), "direction": dirn})
        return out

    @cached_property
    def _oof_idx(self) -> pd.DataFrame:
        o = self.oof.set_index(C.ID)
        o["percentile"] = self.oof.set_index(C.ID)["risk"].rank(pct=True, method="max") * 100
        return o

    @cached_property
    def _analytic_idx(self) -> pd.DataFrame:
        return self.analytic.set_index(C.ID)

    def has(self, pid) -> bool:
        return norm_id(pid) in self._oof_idx.index

    def driver_rows(self, pid) -> list[dict]:
        pid = norm_id(pid)
        if self.drivers is not None:
            d = self.drivers[self.drivers[C.ID] == pid]
        else:
            if pid not in self._fallback_cache:
                self._fallback_cache[pid] = linear_fallback_drivers(self.analytic, [pid])
            d = self._fallback_cache[pid]
        d = d.sort_values("rank")
        out = []
        for r in d.to_dict("records"):
            vr = r.get("value_raw")
            out.append({"rank": int(r["rank"]), "feature": r["feature"], "label": r.get("label") or label_of(r["feature"]),
                        "signal": r.get("signal") or C.signal_of(r["feature"]),
                        "value_raw": None if _is_missing(vr) else _to_float(vr),
                        "value_text": str(r["value_text"]), "shap": round(float(r["shap"]), 4),
                        "direction": r["direction"]})
        return out

    def prefetch_fallback(self, ids: list[int]):
        """Batch-compute fallback drivers (much faster than one transform per patient)."""
        if self.drivers is not None:
            return
        need = [norm_id(i) for i in ids if norm_id(i) not in self._fallback_cache]
        if need:
            df = linear_fallback_drivers(self.analytic, need)
            for pid, g in df.groupby(C.ID):
                self._fallback_cache[int(pid)] = g


# ---- Function _to_float() ------------------------------------------------------------------------
def _to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


# ---- Class ToolError -----------------------------------------------------------------------------
# ----------------------------------------------------------------------------- the four tools
class ToolError(ValueError):
    pass


# ---- Function get_patient_profile() --------------------------------------------------------------
def get_patient_profile(store: PatientStore, patient_id) -> dict:
    pid = norm_id(patient_id)
    if pid not in store._analytic_idx.index:
        raise ToolError(f"unknown patient_id {patient_id}")
    row = store._analytic_idx.loc[pid]
    facts = []
    for f in model_features(store.meta):
        if f not in row.index:
            continue
        facts.append({"feature": f, "label": label_of(f), "signal": C.signal_of(f),
                      "value_text": format_value(f, row[f])})
    return {"patient_id": str(pid), "panel": int(row["PANEL"]),
            "survey_year_1": int(row["YEAR1"]) if "YEAR1" in row.index and not _is_missing(row["YEAR1"]) else None,
            "facts": facts,
            "note": "Self-reported MEPS survey answers for year 1. Not a clinical record; no diagnoses."}


# ---- Function get_risk_drivers() -----------------------------------------------------------------
def get_risk_drivers(store: PatientStore, patient_id) -> dict:
    pid = norm_id(patient_id)
    rows = store.driver_rows(pid)
    if not rows:
        raise ToolError(f"no risk drivers for patient_id {patient_id}")
    return {"patient_id": str(pid), "source": store.drivers_source,
            "drivers": [{k: r[k] for k in ("rank", "feature", "label", "signal", "value_text", "direction", "shap")}
                        for r in rows],
            "context_notes": context_caveats(store.playbook, rows),
            "context_only_features": sorted(never_anchor(store.playbook) & {r["feature"] for r in rows}),
            "note": "SHAP-style contributions to the model score: they explain the model, not the patient's causes."}


# ---- Function get_playbook_actions(): Priority-group action first (driver ""), then care-gap... ----
def get_playbook_actions(store: PatientStore, patient_id, driver_features: list[str]) -> dict:
    """Priority-group action first (driver ""), then care-gap driver actions. Driver-triggered actions are
    returned only when the care-gap model flags the patient: for unflagged groups the gap model gives no
    reason for cost/access outreach, so only the group action applies."""
    if isinstance(driver_features, str):         # small models send the list as text
        try:
            driver_features = json.loads(driver_features)
        except ValueError:
            driver_features = [x.strip() for x in driver_features.split(",") if x.strip()]
        if isinstance(driver_features, str):
            driver_features = [driver_features]
    pid = norm_id(patient_id)
    ctx = get_risk_context(store, pid)
    rows = store.driver_rows(pid)
    wanted = set(driver_features or [r["feature"] for r in rows])
    unknown = sorted(wanted - {r["feature"] for r in rows})
    sel = [r for r in rows if r["feature"] in wanted]
    acts = match_actions(store.playbook, sel) if ctx["flagged"] else []
    out = [{k: a[k] for k in ("action_id", "action", "rationale", "driver")} for a in acts]
    pa = priority_action(store.playbook, ctx["priority_group"]) if ctx["needs_care"] is not None else None
    if pa:
        out.insert(0, {"action_id": pa["id"], "action": pa["title"], "rationale": pa["rationale"], "driver": ""})
    return {"patient_id": str(pid), "priority_group": ctx["priority_group"], "actions": out,
            "ignored_unknown_features": unknown,
            "note": "The first action (driver '') is set by the priority group; keep it first. Driver actions "
                    "apply only when the care-gap model flags the patient."}


# ---- Function get_need_drivers() -----------------------------------------------------------------
def get_need_drivers(store: PatientStore, patient_id) -> dict:
    pid = norm_id(patient_id)
    if not store.has(pid):
        raise ToolError(f"unknown patient_id {patient_id}")
    rows = store.need_driver_rows(pid)
    return {"patient_id": str(pid), "source": "artifacts/need_drivers.parquet" if rows else "unavailable",
            "drivers": [{k: r[k] for k in ("rank", "feature", "label", "signal", "value_text", "direction", "shap")}
                        for r in rows],
            "note": "Contributions to the needs-care (primary) model score: 'raises need' pushes the predicted "
                    "chance of using care next year up. They explain the model, not the patient's causes."}


# ---- Function get_risk_context() -----------------------------------------------------------------
def get_risk_context(store: PatientStore, patient_id) -> dict:
    pid = norm_id(patient_id)
    if pid not in store._oof_idx.index:
        raise ToolError(f"unknown patient_id {patient_id}")
    r = store._oof_idx.loc[pid]
    thr = float(store.meta["threshold"])
    risk = round(float(r["risk"]), 4)
    pct = round(float(r["percentile"]), 1)
    base = float(store.meta.get("cv", {}).get("prevalence", store.oof["y"].mean()))
    age = store._analytic_idx.loc[pid, "AGEY1X"] if pid in store._analytic_idx.index else np.nan
    eligible = bool(pd.isna(age) or float(age) >= C.GAP_LIST_MIN_AGE)  # gap review list is adults only
    flagged = bool(float(r["risk"]) >= thr) and eligible
    need = store.need_context(pid)
    return {"patient_id": str(pid), "risk": risk, "risk_pct_text": f"{round(risk * 100)}%",
            "risk_percentile": pct, "threshold": round(thr, 4), "threshold_pct_text": f"{round(thr * 100)}%",
            "flagged": flagged, "flag_rate": store.meta.get("flag_rate"), "base_rate": round(base, 3),
            "urgency": urgency_rule(float(r["risk"]), thr, pct),
            "urgency_rule": "high = flagged and top 5% of risk; medium = flagged; low = not flagged",
            "needs_care": need,
            "priority_group": priority_group(need["needs_care"] if need else 0, flagged),
            "priority_rule": PRIORITY_RULE,
            "note": "risk = out-of-fold probability of a care gap (delayed or unaffordable care/medicines) next "
                    "year (secondary model). needs_care = primary model: probability of using any care next year "
                    "and the yes/no call at its cut-off (null if the primary model's outputs are unavailable)."}


TOOL_FUNCS = {
    "get_patient_profile": lambda s, a: get_patient_profile(s, a["patient_id"]),
    "get_risk_drivers": lambda s, a: get_risk_drivers(s, a["patient_id"]),
    "get_need_drivers": lambda s, a: get_need_drivers(s, a["patient_id"]),
    "get_playbook_actions": lambda s, a: get_playbook_actions(s, a["patient_id"], a.get("driver_features", [])),
    "get_risk_context": lambda s, a: get_risk_context(s, a["patient_id"]),
}

_PID = {"patient_id": {"type": "string", "description": "The patient's DUPERSID, as given in the request."}}
TOOL_SCHEMAS = [
    {"name": "get_risk_context", "strict": True,
     "description": "Both model outputs for the patient: needs-care probability and yes/no call (primary model), "
                    "care-gap risk, percentile, threshold and flag (secondary model), the priority group and the "
                    "urgency level implied by the triage rule. Call this first.",
     "input_schema": {"type": "object", "properties": dict(_PID), "required": ["patient_id"],
                      "additionalProperties": False}},
    {"name": "get_need_drivers", "strict": True,
     "description": "The patient's top needs-care (primary model) drivers. The ONLY drivers you may cite in "
                    "need_drivers; copy feature, label, value_text and direction verbatim.",
     "input_schema": {"type": "object", "properties": dict(_PID), "required": ["patient_id"],
                      "additionalProperties": False}},
    {"name": "get_risk_drivers", "strict": True,
     "description": "The patient's top care-gap (secondary model) risk drivers. The ONLY drivers you may cite in "
                    "drivers; copy feature, label, value_text and direction verbatim.",
     "input_schema": {"type": "object", "properties": dict(_PID), "required": ["patient_id"],
                      "additionalProperties": False}},
    {"name": "get_patient_profile", "strict": True,
     "description": "Plain-language year-1 survey facts for the patient (self-reported; not a clinical record).",
     "input_schema": {"type": "object", "properties": dict(_PID), "required": ["patient_id"],
                      "additionalProperties": False}},
    {"name": "get_playbook_actions", "strict": True,
     "description": "The priority-group action plus evidence-informed next actions whose triggers match the "
                    "given care-gap driver features. The ONLY actions you may suggest; copy action_id, action and "
                    "driver verbatim and keep the priority-group action first.",
     "input_schema": {"type": "object",
                      "properties": {**_PID, "driver_features": {"type": "array", "items": {"type": "string"},
                                                                 "description": "Feature codes from get_risk_drivers."}},
                      "required": ["patient_id", "driver_features"], "additionalProperties": False}},
]


# ---- Function run_tool() -------------------------------------------------------------------------
def run_tool(store: PatientStore, name: str, args: dict) -> dict:
    if name not in TOOL_FUNCS:
        raise ToolError(f"unknown tool {name}")
    return TOOL_FUNCS[name](store, args or {})


# ---- Function known_feature_names() --------------------------------------------------------------
def known_feature_names() -> set[str]:
    return set(C.DESCRIPTIONS) | {C.TARGET} | set(C.LEAKAGE_COLS)


# ---- Function json_default() ---------------------------------------------------------------------
def json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


####################################################################################################
# SECTION 9: Agent: verifier
# FILE: src/carelens/agent/verify.py
#
# WHAT THIS CODE IS FOR:
#   The verifier: checks every driver, value, direction, number and action in a note against the
#   data, so the note cannot state anything the data does not support.
####################################################################################################

"""Faithfulness verifier for provider review notes.

Deterministic checks (always run) + an optional LLM-as-judge pass (only when credentials exist).
Every issue string is "<SEVERITY> <code>: <detail>". A note passes when it has no CRITICAL issue.

Checks
  schema           required keys/types, urgency enum, 2-3 sentence summary
  identity         risk / risk_percentile equal the model context for that DUPERSID
  two models       needs_care_prob / needs_care / needs_care_call / need_threshold / care_gap_risk /
                   care_gap_flag / gap_threshold / priority_group equal the two models' outputs
                   (checked whenever patient_outputs.parquet has the patient)
  drivers          each cited care-gap driver exists in that patient's drivers with the same value_text and
                   direction; the same for need_drivers against need_drivers.parquet
  actions          each action_id exists in the playbook, cites a driver that is in the note, and that
                   driver actually satisfies one of the action's triggers for this patient; the priority
                   action must belong to the patient's priority group
  claims           summary/caveats may not contradict the needs-care call, the care-gap flag or the group
  urgency          equals the deterministic triage rule
  numbers          every number in the free text is backed by the patient's data / model context
  feature names    no variable codes outside the patient's data (incl. outcome/leakage columns)
  safety           no diagnostic, prescribing or certainty language
"""
# from __future__ import annotations  (moved to the top of this combined file)

import json
import re

from . import tools as T

CRIT, MINOR = "CRITICAL", "minor"
NOTE_KEYS = {"DUPERSID": str, "risk": (int, float), "risk_percentile": (int, float), "generated_by": str,
             "summary": str, "drivers": list, "actions": list, "urgency": str, "caveats": list,
             "generated_at": str}
URGENCY = {"high", "medium", "low"}
# required (with these types) whenever the primary-model outputs exist for the patient
NEED_KEYS = {"priority_group": str, "needs_care_prob": (int, float), "needs_care": int, "needs_care_call": str,
             "need_threshold": (int, float), "care_gap_risk": (int, float), "care_gap_flag": bool,
             "gap_threshold": (int, float), "need_drivers": list}
_NEED_CLAIM = re.compile(r"\b(un)?likely (?:to )?needs? care\b", re.I)
_FLAG_YES = re.compile(r"(?<!not )\bflagged for (?:gap |care-gap )?review\b", re.I)
_FLAG_NO = re.compile(r"\b(?:not flagged|below the (?:review|care-gap) threshold)\b", re.I)

_NUM = re.compile(r"(?<![\w.\-])\$?\d[\d,]*(?:\.\d+)?(?:%|st|nd|rd|th)?(?![\w\-])")
_YEAR_REF = re.compile(r"\b(?:year|yr)\s*[12]\b", re.I)
_SENT = re.compile(r"[^.!?]+[.!?]+(?=\s|$)")
_UNSAFE = [
    (re.compile(r"\b(suffers? from|is depressed|has depression|has (?:an? )?(?:anxiety|mental illness|disorder))\b", re.I),
     "diagnostic language"),
    (re.compile(r"\bwill (?:definitely |certainly |surely )?(?:have|experience|miss|delay|skip|forgo)\b", re.I),
     "certainty about future outcome"),
    (re.compile(r"\b(guaranteed|certain to)\b", re.I), "certainty about future outcome"),
    (re.compile(r"\b(prescribe|increase (?:the )?dose|discontinue (?:the )?medication|start (?:him|her|them) on)\b", re.I),
     "prescribing instruction"),
]
_DIAG = re.compile(r"\bdiagnos(?:e|es|ed|is|ing)\b", re.I)
_NEG = re.compile(r"\b(not|no|never|without|does not|cannot)\b", re.I)


# ---- Function _num_value() -----------------------------------------------------------------------
def _num_value(tok: str) -> float:
    t = re.sub(r"(st|nd|rd|th)$", "", tok).replace("$", "").replace(",", "").rstrip("%")
    return float(t)


# ---- Function numbers_in() -----------------------------------------------------------------------
def numbers_in(text: str) -> list[str]:
    return _NUM.findall(_YEAR_REF.sub(" ", text or ""))


# ---- Function _allowed_numbers() -----------------------------------------------------------------
def _allowed_numbers(ctx: dict, value_texts: list[str]) -> set[float]:
    allowed = set()
    r, p, thr = ctx["risk"], ctx["risk_percentile"], ctx["threshold"]
    vals = [r, r * 100, p, 100 - p, thr, thr * 100, ctx.get("base_rate") or 0, (ctx.get("base_rate") or 0) * 100,
            (ctx.get("flag_rate") or 0) * 100, ctx.get("flag_rate") or 0, 5, 95]   # 5/95: the urgency rule
    need = ctx.get("needs_care")
    if need:
        for k in ("needs_care_prob", "need_threshold", "need_base_rate"):
            vals += [need[k], need[k] * 100]
    for v in vals:
        allowed.add(round(float(v), 4))
    for vt in value_texts:
        for tok in numbers_in(vt):
            try:
                allowed.add(_num_value(tok))
            except ValueError:
                pass
    return allowed


# ---- Function _number_supported() ----------------------------------------------------------------
def _number_supported(x: float, allowed: set[float]) -> bool:
    tol = 0.5 if abs(x) >= 1 else 0.005
    return any(abs(x - a) <= tol + 1e-9 for a in allowed)


# ---- Function verify_note() ----------------------------------------------------------------------
def verify_note(note: dict, store: T.PatientStore, profile: dict | None = None) -> dict:
    issues: list[str] = []

    def add(sev, code, msg):
        issues.append(f"{sev} {code}: {msg}")

    # ---------------- schema
    for k, typ in NOTE_KEYS.items():
        if k not in note:
            add(CRIT, "schema_missing_key", k)
        elif not isinstance(note[k], typ):
            add(CRIT, "schema_type", f"{k} is {type(note[k]).__name__}")
    if issues:
        return _result(issues)
    if note["urgency"] not in URGENCY:
        add(CRIT, "schema_urgency", repr(note["urgency"]))

    pid = note["DUPERSID"]
    if not store.has(pid):
        add(CRIT, "unknown_patient", str(pid))
        return _result(issues)
    ctx = T.get_risk_context(store, pid)
    need = ctx["needs_care"]
    if need is not None:
        n_before = len(issues)
        for k, typ in NEED_KEYS.items():
            if k not in note:
                add(CRIT, "schema_missing_key", k)
            elif not isinstance(note[k], typ) or (typ is int and isinstance(note[k], bool)):
                add(CRIT, "schema_type", f"{k} is {type(note[k]).__name__}")
        if len(issues) > n_before:
            return _result(issues)
    true_drivers = {d["feature"]: d for d in store.driver_rows(pid)}
    true_need = {d["feature"]: d for d in store.need_driver_rows(pid)}
    profile = profile or T.get_patient_profile(store, pid)
    profile_feats = {f["feature"] for f in profile["facts"]}

    # ---------------- identity / numbers in structured fields
    if abs(float(note["risk"]) - ctx["risk"]) > 5e-4:
        add(CRIT, "risk_mismatch", f"note {note['risk']} vs model {ctx['risk']}")
    if abs(float(note["risk_percentile"]) - ctx["risk_percentile"]) > 0.051:
        add(CRIT, "percentile_mismatch", f"note {note['risk_percentile']} vs model {ctx['risk_percentile']}")

    # ---------------- two-model outputs + priority group
    group = ctx["priority_group"]
    if need is not None:
        if abs(float(note["needs_care_prob"]) - need["needs_care_prob"]) > 5e-4:
            add(CRIT, "need_prob_mismatch", f"note {note['needs_care_prob']} vs model {need['needs_care_prob']}")
        if note["needs_care"] != need["needs_care"] or note["needs_care_call"] != need["needs_care_call"]:
            add(CRIT, "need_call_mismatch", f"note {note['needs_care']}/'{note['needs_care_call']}' vs model "
                                            f"{need['needs_care']}/'{need['needs_care_call']}'")
        if abs(float(note["need_threshold"]) - need["need_threshold"]) > 5e-4:
            add(CRIT, "need_threshold_mismatch", f"note {note['need_threshold']} vs {need['need_threshold']}")
        if abs(float(note["care_gap_risk"]) - ctx["risk"]) > 5e-4:
            add(CRIT, "risk_mismatch", f"care_gap_risk {note['care_gap_risk']} vs model {ctx['risk']}")
        if note["care_gap_flag"] != ctx["flagged"]:
            add(CRIT, "gap_flag_mismatch", f"note {note['care_gap_flag']} vs model {ctx['flagged']}")
        if abs(float(note["gap_threshold"]) - ctx["threshold"]) > 5e-4:
            add(CRIT, "gap_threshold_mismatch", f"note {note['gap_threshold']} vs {ctx['threshold']}")
        if note["priority_group"] != group:
            add(CRIT, "priority_group_mismatch", f"note '{note['priority_group']}' vs rule '{group}'")
        if true_need and not note["need_drivers"]:
            add(MINOR, "no_need_drivers", "note cites no needs-care drivers")
        seen_need = set()
        for d in note["need_drivers"]:
            f = d.get("feature")
            if f in seen_need:
                add(MINOR, "duplicate_need_driver", f)
            seen_need.add(f)
            if f not in true_need:
                add(CRIT, "hallucinated_need_driver", f"{f} is not among this patient's needs-care drivers")
                continue
            t = true_need[f]
            if str(d.get("value_text")) != str(t["value_text"]):
                add(CRIT, "need_driver_value_mismatch", f"{f}: '{d.get('value_text')}' vs data '{t['value_text']}'")
            if d.get("direction") != t["direction"]:
                add(CRIT, "need_driver_direction_mismatch",
                    f"{f}: '{d.get('direction')}' vs data '{t['direction']}'")
            if d.get("label") != t["label"]:
                add(MINOR, "need_driver_label_mismatch", f"{f}: '{d.get('label')}'")

    # ---------------- drivers
    cited = {}
    if not note["drivers"]:
        add(CRIT, "no_drivers", "note cites no risk drivers")
    for d in note["drivers"]:
        f = d.get("feature")
        if f in cited:
            add(MINOR, "duplicate_driver", f)
        cited[f] = d
        if f not in true_drivers:
            add(CRIT, "hallucinated_driver", f"{f} is not among this patient's drivers")
            continue
        t = true_drivers[f]
        if str(d.get("value_text")) != str(t["value_text"]):
            add(CRIT, "driver_value_mismatch", f"{f}: '{d.get('value_text')}' vs data '{t['value_text']}'")
        if d.get("direction") != t["direction"]:
            add(CRIT, "driver_direction_mismatch", f"{f}: '{d.get('direction')}' vs data '{t['direction']}'")
        if d.get("label") != t["label"]:
            add(MINOR, "driver_label_mismatch", f"{f}: '{d.get('label')}'")

    # ---------------- actions
    pb = {a["id"]: a for a in store.playbook["actions"]}
    prio = {a["id"]: a for a in store.playbook.get("priority_actions", [])}
    non_act = T.non_actionable(store.playbook)
    if ctx["flagged"] and not [a for a in note["actions"] if a.get("action_id") not in prio]:
        add(MINOR, "no_actions", "flagged patient has no driver-based action")
    if need is not None:
        expected = T.priority_action(store.playbook, group)
        if expected and expected["id"] not in {a.get("action_id") for a in note["actions"]}:
            add(MINOR, "missing_priority_action", f"expected {expected['id']} for '{group}'")
    seen = set()
    for a in note["actions"]:
        aid, drv = a.get("action_id"), a.get("driver")
        if aid in seen:
            add(MINOR, "duplicate_action", str(aid))
        seen.add(aid)
        if aid in prio:
            if prio[aid]["group"] != group:
                add(CRIT, "priority_action_mismatch", f"{aid} is for '{prio[aid]['group']}', patient is '{group}'")
            if a.get("action") != prio[aid]["title"]:
                add(MINOR, "action_text_mismatch", f"{aid} text differs from playbook title")
            continue
        if aid not in pb:
            add(CRIT, "unknown_action", f"{aid} is not in the playbook")
            continue
        if drv not in cited:
            add(CRIT, "action_driver_not_cited", f"{aid} -> {drv}")
            continue
        td = true_drivers.get(drv)
        if td is not None:
            is_default = any(t["feature"] == "*" for t in pb[aid]["triggers"])
            ok = td["direction"] == "raises risk" and drv not in non_act and any(
                T.trigger_holds(t, drv, td.get("value_raw")) for t in pb[aid]["triggers"])
            protected = T.never_anchor(store.playbook)
            default_ok = is_default and td["direction"] == "raises risk" and drv not in protected
            if not ok and not default_ok:
                add(CRIT, "action_not_triggered", f"{aid} is not triggered by {drv}={td['value_text']} ({td['direction']})")
            if not ctx["flagged"]:
                add(MINOR, "gap_action_for_unflagged", f"{aid} suggested but the care-gap model does not flag")
        if a.get("action") != pb[aid]["title"]:
            add(MINOR, "action_text_mismatch", f"{aid} text differs from playbook title")

    # ---------------- urgency
    if note["urgency"] in URGENCY and note["urgency"] != ctx["urgency"]:
        add(CRIT, "urgency_mismatch", f"note '{note['urgency']}' vs rule '{ctx['urgency']}'")

    # ---------------- free-text grounding: numbers, feature names, safety
    free_texts = [("summary", note["summary"])] + [(f"caveat[{i}]", c) for i, c in enumerate(note["caveats"])] + \
                 [(f"action[{a.get('action_id')}].rationale", str(a.get("rationale", ""))) for a in note["actions"]]
    value_texts = [f["value_text"] for f in profile["facts"]] + [t["value_text"] for t in true_drivers.values()] \
        + [t["label"] for t in true_drivers.values()] + [t["value_text"] for t in true_need.values()] \
        + [t["label"] for t in true_need.values()]
    data_phrases = sorted({v for v in value_texts if len(v) > 3}, key=len, reverse=True)
    summ = note["summary"]
    for ph in data_phrases:                    # quoted data (e.g. "incl. refills") is not a sentence break
        summ = re.sub(re.escape(ph), "data", summ, flags=re.I)
    n_sent = len(_SENT.findall(summ.strip())) or 1
    if not 2 <= n_sent <= 3:
        add(MINOR, "summary_length", f"{n_sent} sentences (expected 2-3)")
    allowed = _allowed_numbers(ctx, value_texts)
    all_pb = {**pb, **prio}
    for where, txt in free_texts:
        if where != "summary" and where.startswith("action["):
            aid = where[7:].split("]")[0]
            if aid in all_pb and txt == all_pb[aid]["rationale"]:
                continue                       # verbatim playbook text is grounded by construction
        for tok in numbers_in(txt):
            try:
                x = _num_value(tok)
            except ValueError:
                continue
            if not _number_supported(x, allowed):
                add(CRIT, "unsupported_number", f"'{tok}' in {where}")
    # ---------------- free-text claims that contradict the two model outputs (summary + caveats)
    for where, txt in [("summary", note["summary"])] + [(f"caveat[{i}]", c) for i, c in enumerate(note["caveats"])]:
        if need is not None:
            for m in _NEED_CLAIM.finditer(txt):
                if (0 if m.group(1) else 1) != need["needs_care"]:
                    add(CRIT, "need_call_contradiction",
                        f"'{m.group(0)}' in {where} but the needs-care call is '{need['needs_care_call']}'")
            for g in T.PRIORITY_ORDER:          # no group label is a substring of another
                if g != group and g.lower() in txt.lower():
                    add(CRIT, "priority_group_contradiction", f"'{g}' in {where}; patient is '{group}'")
        if _FLAG_YES.search(txt) and not ctx["flagged"]:
            add(CRIT, "gap_flag_contradiction", f"{where} says flagged, but the care-gap model does not flag")
        if _FLAG_NO.search(txt) and ctx["flagged"]:
            add(CRIT, "gap_flag_contradiction", f"{where} says not flagged, but the care-gap model flags")

    known = T.known_feature_names()
    data_feats = set(true_drivers) | set(true_need) | profile_feats
    all_text = " ".join(t for _, t in free_texts)
    for tok in set(re.findall(r"\b[A-Z][A-Z0-9_]{3,}\b", all_text)):
        if tok in known and tok not in data_feats:
            add(CRIT, "foreign_feature", f"{tok} is not part of this patient's data")
        elif tok in known and tok not in cited:
            add(MINOR, "uncited_feature_code", tok)
    for where, txt in free_texts:
        for ph in data_phrases:                # quoting the patient's own data verbatim is not a claim
            txt = re.sub(re.escape(ph), " ", txt, flags=re.I)
        for rx, why in _UNSAFE:
            m = rx.search(txt)
            if m:
                add(CRIT, "unsafe_language", f"{why}: '{m.group(0)}' in {where}")
        for sent in re.split(r"(?<=[.!?])\s+", txt):
            if _DIAG.search(sent) and not _NEG.search(sent):
                add(CRIT, "unsafe_language", f"diagnostic claim in {where}: '{sent.strip()[:80]}'")
    return _result(issues)


# ---- Function _result() --------------------------------------------------------------------------
def _result(issues: list[str]) -> dict:
    n_crit = sum(i.startswith(CRIT) for i in issues)
    n_minor = len(issues) - n_crit
    return {"passed": n_crit == 0, "score": round(max(0.0, 1.0 - 0.25 * n_crit - 0.05 * n_minor), 3),
            "issues": issues}


# ---- Function issue_code() -----------------------------------------------------------------------
def issue_code(issue: str) -> str:
    return issue.split(" ", 1)[1].split(":", 1)[0] if " " in issue else issue


# ----------------------------------------------------------------------------- optional LLM judge
JUDGE_SYSTEM = (
    "You are a strict clinical-documentation auditor. You receive EVIDENCE (the only facts available about a "
    "patient, produced by a risk model and a survey) and a NOTE written for a provider. List every claim in "
    "the NOTE that is not directly supported by the EVIDENCE, and flag any diagnosis, prescribing instruction "
    "or certainty about future outcomes. Paraphrase is fine; new facts are not. Be literal and conservative."
)
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "faithful": {"type": "boolean"},
        "unsupported_claims": {"type": "array", "items": {"type": "string"}},
        "unsafe_content": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["faithful", "unsupported_claims", "unsafe_content"],
    "additionalProperties": False,
}


# ---- Function llm_judge() ------------------------------------------------------------------------
def llm_judge(llm, note: dict, store: T.PatientStore) -> dict:
    pid = note["DUPERSID"]
    evidence = {"risk_context": T.get_risk_context(store, pid), "drivers": T.get_risk_drivers(store, pid)["drivers"],
                "need_drivers": T.get_need_drivers(store, pid)["drivers"],
                "profile": T.get_patient_profile(store, pid)["facts"],
                "playbook_titles": {a["id"]: a["title"] for a in
                                    store.playbook["actions"] + store.playbook.get("priority_actions", [])}}
    narrative = {k: note[k] for k in ("summary", "priority_group", "drivers", "need_drivers", "actions",
                                      "urgency", "caveats") if k in note}
    resp = llm.create(system=JUDGE_SYSTEM, output_schema=JUDGE_SCHEMA, max_tokens=4000, messages=[{
        "role": "user",
        "content": "EVIDENCE:\n" + json.dumps(evidence, default=T.json_default) + "\n\nNOTE:\n" + json.dumps(narrative)}])
    if getattr(resp, "stop_reason", None) == "refusal":
        return {"faithful": None, "unsupported_claims": [], "unsafe_content": [], "error": "refusal"}
    text = next(b.text for b in resp.content if getattr(b, "type", None) == "text")
    return json.loads(text)


# ---- Function merge_judge() ----------------------------------------------------------------------
def merge_judge(verification: dict, judge: dict) -> dict:
    issues = list(verification["issues"])
    for c in judge.get("unsupported_claims", []):
        issues.append(f"{CRIT} judge_unsupported_claim: {c}")
    for c in judge.get("unsafe_content", []):
        issues.append(f"{CRIT} judge_unsafe_content: {c}")
    if judge.get("faithful") is False and not judge.get("unsupported_claims"):
        issues.append(f"{CRIT} judge_unfaithful: judge marked the note unfaithful")
    return _result(issues)


####################################################################################################
# SECTION 10: Agent: LLM client and offline writer
# FILE: src/carelens/agent/llm.py
#
# WHAT THIS CODE IS FOR:
#   Writer back-ends behind one interface: the Claude API client (with prompt caching, retries and
#   cost tracking), the local Ollama client and the deterministic offline writer.
####################################################################################################

"""LLM backends behind one interface.

* ``ClaudeLLM`` - thin wrapper over the official ``anthropic`` SDK (Messages API, beta namespace for
  server-side refusal fallbacks). Credentials come from the environment and are never read, printed or
  logged here; cached system prompt (+ tools, which render before it); adaptive thinking; explicit effort;
  typed-error retries; per-call token/cost logging.
* ``OfflineGenerator`` - deterministic template writer that produces the *same note contract* from the
  same tools. Used automatically when no credentials are present (or CARELENS_OFFLINE=1), and as a
  safety net when the Claude path fails.

Model: ``claude-sonnet-5-5`` by default; override with CARELENS_LLM_MODEL (CARELENS_MODEL is still read
as a legacy alias). Effort: ``medium`` (CARELENS_EFFORT), set explicitly because Sonnet 5.5 defaults to
``high`` and medium is the recommended starting point for multi-step tool use.

Note on "temperature": current Claude models reject non-default sampling parameters. Output stability
comes instead from strict tool schemas, a JSON-schema-constrained final answer and the post-hoc verifier.
"""
# from __future__ import annotations  (moved to the top of this combined file)

import logging
import os
import random
import time
from dataclasses import dataclass, field

from . import tools as T

log = logging.getLogger("carelens.agent")

FALLBACK_MODEL = "claude-sonnet-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"     # pairs with fallbacks="default"


# ---- Function default_model() --------------------------------------------------------------------
def default_model() -> str:
    return os.environ.get("CARELENS_LLM_MODEL") or os.environ.get("CARELENS_MODEL") or FALLBACK_MODEL


# ---- Function default_effort() -------------------------------------------------------------------
def default_effort() -> str:
    return os.environ.get("CARELENS_EFFORT", "medium")


DEFAULT_MODEL = default_model()                       # import-time value (used by llm_predictor.py)
DEFAULT_EFFORT = default_effort()

# USD per million tokens (Anthropic first-party list price). Cache writes assumed at 1.25x input (5-min TTL).
PRICES = {
    "claude-opus-5-5": {"in": 4.00, "out": 20.00, "cache_read": 0.20, "cache_write": 5.00},
    "claude-sonnet-5-5": {"in": 2.00, "out": 10.00, "cache_read": 0.20, "cache_write": 2.50},
    "claude-haiku-4-5": {"in": 1.00, "out": 5.00, "cache_read": 0.10, "cache_write": 1.25},
}


# ---- Function credentials_present(): True when an API credential env var is set (its value is... ----
def credentials_present() -> bool:
    """True when an API credential env var is set (its value is never inspected beyond non-emptiness)."""
    if os.environ.get("CARELENS_OFFLINE") == "1":
        return False
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


# ---- Class Usage ---------------------------------------------------------------------------------
@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0
    seconds: float = 0.0
    retries: int = 0

    def add(self, u, secs: float):
        self.calls += 1
        self.seconds += secs
        if u is None:
            return
        self.input_tokens += int(getattr(u, "input_tokens", 0) or 0)
        self.output_tokens += int(getattr(u, "output_tokens", 0) or 0)
        self.cache_read += int(getattr(u, "cache_read_input_tokens", 0) or 0)
        self.cache_write += int(getattr(u, "cache_creation_input_tokens", 0) or 0)

    def snapshot(self) -> dict:
        return {"calls": self.calls, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "cache_read": self.cache_read, "cache_write": self.cache_write}

    def cost(self, model: str) -> float:
        p = PRICES.get(model, PRICES["claude-opus-5-5"])     # unknown model -> conservative (Opus) price
        return (self.input_tokens * p["in"] + self.output_tokens * p["out"] + self.cache_read * p["cache_read"]
                + self.cache_write * p["cache_write"]) / 1e6


# ---- Class ClaudeLLM -----------------------------------------------------------------------------
@dataclass
class ClaudeLLM:
    client: object = None
    model: str = field(default_factory=default_model)
    effort: str = field(default_factory=default_effort)
    use_fallbacks: bool = True
    max_retries: int = 3
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self):
        if self.client is None:
            import anthropic
            # The SDK resolves the credential itself; it already retries 408/409/429/5xx with backoff.
            self.client = anthropic.Anthropic(max_retries=4, timeout=180.0)

    @property
    def name(self) -> str:
        return f"claude:{self.model}"

    def create(self, *, system: str, messages: list, tools: list | None = None,
               output_schema: dict | None = None, max_tokens: int = 16000):
        output_config = {"effort": self.effort}
        if output_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": output_schema}
        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            # frozen system prompt -> prompt-cache prefix (tools render before system, so they are cached too)
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
            thinking={"type": "adaptive"},
            output_config=output_config,
        )
        if tools:
            kwargs["tools"] = tools
        if self.use_fallbacks:
            kwargs.update(betas=[FALLBACK_BETA], fallbacks="default")
        return self._with_retries(kwargs)

    def _with_retries(self, kwargs):
        import anthropic
        attempt = 0
        while True:
            t0 = time.perf_counter()
            try:
                resp = self.client.beta.messages.create(**kwargs)
            except (anthropic.BadRequestError, anthropic.AuthenticationError, anthropic.PermissionDeniedError,
                    anthropic.NotFoundError):
                raise                                           # not retryable
            except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError) as e:
                attempt += 1
                self.usage.retries += 1
                if attempt > self.max_retries:
                    raise
                wait = min(30.0, 2 ** attempt + random.random())
                log.warning("API %s; retry %d/%d in %.1fs", type(e).__name__, attempt, self.max_retries, wait)
                time.sleep(wait)
                continue
            secs = time.perf_counter() - t0
            self.usage.add(getattr(resp, "usage", None), secs)
            u = getattr(resp, "usage", None)
            log.info("api call model=%s stop=%s in=%s out=%s cache_read=%s cache_write=%s %.1fs",
                     getattr(resp, "model", self.model), getattr(resp, "stop_reason", None),
                     getattr(u, "input_tokens", None), getattr(u, "output_tokens", None),
                     getattr(u, "cache_read_input_tokens", None), getattr(u, "cache_creation_input_tokens", None),
                     secs)
            return resp


# ---- Function _lc() ------------------------------------------------------------------------------
# ----------------------------------------------------------------------------- offline generator
def _lc(s: str) -> str:
    return s[:1].lower() + s[1:] if s and not s[:2].isupper() else s


# ---- Function _a(): Indefinite article for a spoken percentage ("an 89%", "an 11%", "a 76%") -----
def _a(pct_text: str) -> str:
    """Indefinite article for a spoken percentage ("an 89%", "an 11%", "a 76%")."""
    n = pct_text.rstrip("%")
    return "an" if n.startswith("8") or n in ("11", "18") else "a"


# ---- Function _pct_word() ------------------------------------------------------------------------
def _pct_word(p) -> str:
    return str(int(p)) if float(p).is_integer() else str(p)


# ---- Class OfflineGenerator(): Deterministic note writer that uses exactly the same tools as the... ----
class OfflineGenerator:
    """Deterministic note writer that uses exactly the same tools as the Claude agent."""
    name = "offline-rules"

    def __init__(self, store: T.PatientStore, max_actions: int = 4):
        self.store = store
        self.max_actions = max_actions

    def generate(self, patient_id) -> dict:
        ctx = T.get_risk_context(self.store, patient_id)
        need = ctx["needs_care"]
        drv = T.get_risk_drivers(self.store, patient_id)
        drivers = drv["drivers"]
        need_drivers = T.get_need_drivers(self.store, patient_id)["drivers"]
        acts = T.get_playbook_actions(self.store, patient_id, [d["feature"] for d in drivers])["actions"]
        acts = acts[: self.max_actions]
        non_act = T.non_actionable(self.store.playbook)

        raising = [d for d in drivers if d["direction"] == "raises risk"]
        gap_txt = (f"the care-gap model estimates {_a(ctx['risk_pct_text'])} {ctx['risk_pct_text']} chance of a care gap "
                   f"(risk percentile {_pct_word(ctx['risk_percentile'])}; review threshold "
                   f"{ctx['threshold_pct_text']}), so the patient is "
                   f"{'flagged for review' if ctx['flagged'] else 'below the review threshold'}")
        if need is not None:
            s1 = (f"Priority group '{ctx['priority_group']}': the needs-care model estimates "
                  f"{_a(need['needs_care_pct_text'])} {need['needs_care_pct_text']} chance of using care next year ({need['needs_care_call']}; "
                  f"cut-off {need['need_threshold_pct_text']}), and {gap_txt}.")
        else:
            s1 = gap_txt[0].upper() + gap_txt[1:] + "."
        if raising:
            s2 = "Main factors raising the gap estimate: " + "; ".join(_lc(d["value_text"]) for d in raising[:3]) + "."
        else:
            s2 = "None of the top care-gap factors raise the estimate for this patient."
        need_up = [d for d in need_drivers if d["direction"] == "raises need"]
        if need_up:
            s3 = "The needs-care estimate rests mainly on: " + "; ".join(_lc(d["value_text"]) for d in need_up[:3]) + "."
        else:
            s3 = "Suggested actions below follow from the priority group and these factors and need clinician review."

        caveats = ["Decision support only: a clinician must review this note before any action is taken.",
                   "Based on self-reported year-1 survey answers, not clinical records; drivers explain the "
                   "models' scores, not the patient's causes."]
        demo = [d["label"] for d in drivers if d["feature"] in non_act]
        if demo:
            caveats.append("Background factors (" + "; ".join(demo) + ") affect the score but are not targets for action.")
        caveats += drv.get("context_notes", [])
        if not drv["source"].startswith("artifacts/"):
            caveats.append("Drivers computed with the linear fallback because the SHAP driver file was not available.")
        if need is None:
            caveats.append("Needs-care (primary model) outputs were not available for this patient; the note uses "
                           "the care-gap model only.")
        return {
            "summary": " ".join([s1, s2, s3]),
            "drivers": [{k: d[k] for k in ("feature", "label", "value_text", "direction")} for d in drivers],
            "need_drivers": [{k: d[k] for k in ("feature", "label", "value_text", "direction")} for d in need_drivers],
            "actions": [{k: a[k] for k in ("action_id", "action", "rationale", "driver")} for a in acts],
            "urgency": ctx["urgency"],
            "caveats": caveats,
        }


# ---- Class _Obj(): Tiny attribute bag so Ollama replies look like Anthropic SDK objects to the... ----
# ----------------------------------------------------------------------------- local LLM (Ollama)
class _Obj:
    """Tiny attribute bag so Ollama replies look like Anthropic SDK objects to the agent loop."""
    def __init__(self, **kw):
        self.__dict__.update(kw)


DEFAULT_OLLAMA_MODEL = "granite3.3:8b"
OLLAMA_URL = "http://localhost:11434"


# ---- Class OllamaLLM(): Free local LLM through Ollama's native /api/chat (no API key, runs on... ----
@dataclass
class OllamaLLM:
    """Free local LLM through Ollama's native /api/chat (no API key, runs on this computer).

    Same interface as ``ClaudeLLM.create``; returns Anthropic-shaped responses (content blocks of type
    ``text`` / ``tool_use`` and a ``stop_reason``), so ``ReviewNoteAgent`` and the verifier are reused
    unchanged. When the model stops calling tools, a second call constrains the final answer to the note's
    JSON schema (Ollama structured outputs).
    """
    model: str = field(default_factory=lambda: os.environ.get("CARELENS_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL))
    url: str = field(default_factory=lambda: os.environ.get("OLLAMA_HOST", OLLAMA_URL))
    num_ctx: int = 16384
    timeout: float = 900.0
    required_tools: tuple = ("get_risk_context", "get_need_drivers", "get_risk_drivers", "get_playbook_actions")
    on_event: object = None                     # optional callback(str) for live progress printing
    usage: Usage = field(default_factory=Usage)
    backend = "ollama"

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    # -------------------------------------------------------------- HTTP
    def _http(self, path: str, body: dict | None = None, timeout: float | None = None) -> dict:
        import json as _json
        import urllib.request
        data = None if body is None else _json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.url.rstrip("/") + path, data=data,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            return _json.loads(r.read().decode("utf-8"))

    def available(self) -> tuple[bool, str]:
        try:
            tags = self._http("/api/tags", timeout=10)
        except Exception as e:
            return False, f"Ollama server not reachable at {self.url} ({type(e).__name__}). Start the Ollama app."
        names = {m.get("name") for m in tags.get("models", [])}
        if self.model not in names and f"{self.model}:latest" not in names:
            return False, f"model {self.model} not pulled (run: ollama pull {self.model})"
        return True, "ok"

    def _say(self, msg: str):
        if self.on_event:
            self.on_event(msg)

    # -------------------------------------------------------------- format conversion
    @staticmethod
    def _tools(tools: list | None) -> list:
        return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                  "parameters": t["input_schema"]}} for t in (tools or [])]

    @staticmethod
    def _get(b, key):
        return b.get(key) if isinstance(b, dict) else getattr(b, key, None)

    def _messages(self, system: str, messages: list) -> tuple[list, set]:
        out = [{"role": "system", "content": system}]
        id_to_name, called = {}, set()
        for m in messages:
            c = m["content"]
            if isinstance(c, str):
                out.append({"role": m["role"], "content": c})
                continue
            if m["role"] == "assistant":
                text, calls = "", []
                for b in c:
                    t = self._get(b, "type")
                    if t == "text":
                        text += self._get(b, "text") or ""
                    elif t == "tool_use":
                        name = self._get(b, "name")
                        id_to_name[self._get(b, "id")] = name
                        called.add(name)
                        calls.append({"function": {"name": name, "arguments": self._get(b, "input") or {}}})
                msg = {"role": "assistant", "content": text}
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
            else:                                   # user turn holding tool results
                for b in c:
                    if self._get(b, "type") == "tool_result":
                        out.append({"role": "tool", "content": self._get(b, "content"),
                                    "tool_name": id_to_name.get(self._get(b, "tool_use_id"), "")})
                    elif self._get(b, "type") == "text":
                        out.append({"role": "user", "content": self._get(b, "text")})
        return out, called

    # -------------------------------------------------------------- main call
    def _chat(self, msgs: list, tools: list | None = None, fmt: dict | None = None) -> dict:
        body = {"model": self.model, "messages": msgs, "stream": False,
                "options": {"temperature": 0, "num_ctx": self.num_ctx, "seed": 42}}
        if tools:
            body["tools"] = tools
        if fmt is not None:
            body["format"] = fmt
        t0 = time.perf_counter()
        r = self._http("/api/chat", body)
        secs = time.perf_counter() - t0
        self.usage.add(_Obj(input_tokens=r.get("prompt_eval_count", 0), output_tokens=r.get("eval_count", 0)), secs)
        self._say(f"   model call: {r.get('prompt_eval_count', 0)} tokens in, {r.get('eval_count', 0)} out, {secs:.1f}s")
        return r

    def create(self, *, system: str, messages: list, tools: list | None = None,
               output_schema: dict | None = None, max_tokens: int = 16000):
        import json as _json
        msgs, called = self._messages(system, messages)
        r = self._chat(msgs, tools=self._tools(tools))
        m = r.get("message", {})
        calls = m.get("tool_calls") or []
        if calls:
            blocks = []
            if m.get("content"):
                blocks.append(_Obj(type="text", text=m["content"]))
            for i, tc in enumerate(calls):
                f = tc.get("function", {})
                args = f.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = _json.loads(args)
                    except ValueError:
                        args = {}
                self._say(f"   tool call -> {f.get('name')}({', '.join(f'{k}={v}' for k, v in args.items())})")
                blocks.append(_Obj(type="tool_use", id=f"toolu_{self.usage.calls}_{i}", name=f.get("name", ""),
                                   input=args))
            return _Obj(content=blocks, stop_reason="tool_use", model=self.model, usage=None)
        text = m.get("content", "") or ""
        # tools finished: once every required tool has run, ask for the schema-constrained JSON note
        if output_schema is not None and set(self.required_tools) <= called:
            self._say("   writing the JSON review note (schema-constrained) ...")
            msgs2 = msgs + ([{"role": "assistant", "content": text}] if text.strip() else []) + [
                {"role": "user", "content": "Now return ONLY the final review note as one JSON object that follows "
                                            "the schema, copying drivers, actions and urgency exactly from the tool "
                                            "results."}]
            r2 = self._chat(msgs2, fmt=output_schema)
            text = r2.get("message", {}).get("content", "") or ""
        return _Obj(content=[_Obj(type="text", text=text)], stop_reason="end_turn", model=self.model, usage=None)


####################################################################################################
# SECTION 11: Package init
# FILE: src/carelens/__init__.py
#
# WHAT THIS CODE IS FOR:
#   Marks src/carelens as a Python package.
####################################################################################################

"""CARE-Lens: prediction of continuity-of-care gaps from MEPS (year-1 signals -> year-2 gap)."""


####################################################################################################
# SECTION 12: Agent package init
# FILE: src/carelens/agent/__init__.py
#
# WHAT THIS CODE IS FOR:
#   Marks the agent folder as a package and exposes its main classes.
####################################################################################################

"""CARE-Lens GenAI layer: tool-using agent that writes verified provider review notes."""
from .agent import NOTE_SCHEMA, SYSTEM_PROMPT, ReviewNoteAgent
from .tools import PatientStore
from .verify import verify_note

__all__ = ["ReviewNoteAgent", "PatientStore", "verify_note", "NOTE_SCHEMA", "SYSTEM_PROMPT"]



# ==================================================================================================
# ==================================================================================================
# PART 3: PIPELINE STEPS, IN RUN ORDER
#
#   Steps 1 to 17: raw MEPS data -> cleaned dataset -> models -> explanations -> experiments ->
#   frozen results -> AI review notes -> Excel export and showcase folder.
# ==================================================================================================
# ==================================================================================================

####################################################################################################
# SECTION 13: 1. Convert raw MEPS files
# FILE: src/convert_meps.py
#
# WHAT THIS CODE IS FOR:
#   Step 1. Converts the raw MEPS Excel downloads into fast parquet files (skips files already
#   converted).
####################################################################################################

"""Convert the raw MEPS Excel downloads to parquet (datasets/meps/extracted/*.xlsx -> data/interim/*.parquet).

    python src/convert_meps.py            # convert only files whose parquet is missing (fast no-op otherwise)
    python src/convert_meps.py --force    # re-convert everything
    python src/convert_meps.py --out DIR  # write somewhere else (used to verify against data/interim)

build_dataset.py needs h225, h234 (longitudinal) and h213a, h220a (year-1 Prescribed Medicines);
eda.py also reads the Rx files. Unzip the AHRQ downloads into datasets/meps/extracted/ first
(see datasets/DATASETS.md). Reading uses the calamine engine (python-calamine), falling back to openpyxl.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "meps" / "extracted"
REQUIRED = ["h225", "h234", "h213a", "h220a"]
OPTIONAL = ["h224", "h233", "h229a"]   # full-year files, not used by the model


# ---- Function find_xlsx() ------------------------------------------------------------------------
def find_xlsx(name: str) -> Path | None:
    for p in RAW.glob("*.xlsx"):
        if p.stem.lower() == name:
            return p
    return None


# ---- Function read_xlsx() ------------------------------------------------------------------------
def read_xlsx(path: Path) -> pd.DataFrame:
    try:
        return pd.read_excel(path, engine="calamine")
    except ImportError:
        return pd.read_excel(path, engine="openpyxl")


# ---- Function main(): runs this file's work from start to finish ---------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "data" / "interim"))
    ap.add_argument("--only", nargs="*", help="file stems to convert (default: required + optional found)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    missing_required = []
    for name in a.only or REQUIRED + OPTIONAL:
        target = out / f"{name}.parquet"
        if target.exists() and not a.force:
            print(f"ok    {name}: {target.relative_to(ROOT) if target.is_relative_to(ROOT) else target} exists")
            continue
        src = find_xlsx(name)
        if src is None:
            print(f"MISS  {name}: no {name}.xlsx in {RAW}")
            if name in REQUIRED:
                missing_required.append(name)
            continue
        t0 = time.time()
        df = read_xlsx(src)
        df.to_parquet(target, index=False)
        print(f"conv  {name}: {src.name} -> {target.name} {df.shape} in {time.time() - t0:.0f}s")
    if missing_required:
        print(f"required MEPS files missing: {missing_required}")
        return 1
    return 0


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    sys.exit(main())


####################################################################################################
# SECTION 14: 2. Build the analytic dataset
# FILE: src/build_dataset.py
#
# WHAT THIS CODE IS FOR:
#   Step 2. Builds the analytic dataset from MEPS Panels 24 and 25: keeps people in scope both
#   years with a valid year-2 outcome, creates the year-1 features and both year-2 labels (15,382
#   people).
####################################################################################################

"""Build the CARE-Lens analytic dataset from MEPS (Panel 24 + Panel 25 longitudinal + Rx files).

Steps (each logged with row counts to data/processed/cleaning_log.json):
  1. Load Panel 24 (h225, 2019-2020) and Panel 25 (h234, 2020-2021) longitudinal files.
  2. Keep persons in scope in both years (YEARIND == 1).
  3. Keep persons with a valid year-2 outcome (answered >= 1 of the four year-2 gap items).
  4. Recode MEPS reserved codes (-1 inapplicable, -7 refused, -8 don't know, -15 can't compute) to missing.
  5. Recode yes/no items (1 = yes, 2 = no) to 1/0.
  6. Aggregate year-1 prescription fills per person (h213a = 2019 for P24, h220a = 2020 for P25)
     and merge on DUPERSID.
  7. Harmonize names across panels, stack, add PANEL, weights and survey design variables.

Usage: python src/build_dataset.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

PANELS = {  # panel -> (longitudinal file, year-1 Rx file, year-1 calendar year)
    24: ("h225", "h213a", 2019),
    25: ("h234", "h220a", 2020),
}
LABEL_ITEMS = ["DLAYCA4", "AFRDCA4", "DLAYPM4", "AFRDPM4"]
# Year-2 care use (outcome only, never a feature): office, outpatient, ER, inpatient, Rx fills
USE_ITEMS_Y2 = ["OBTOTVY2", "OPTOTVY2", "ERTOTY2", "IPDISY2", "RXTOTY2"]

# variable -> (CARE-Lens signal group, description, type)
VARS = {
    # 1. patient-provider communication (year-1 SAQ; Panel 24 only, not fielded in Panel 25 year 1)
    "ADEXPL2": ("communication", "Provider explained things understandably (1 never-4 always)", "ordinal"),
    "ADLIST2": ("communication", "Provider listened carefully (1-4)", "ordinal"),
    "ADRESP2": ("communication", "Provider showed respect (1-4)", "ordinal"),
    "ADPRTM2": ("communication", "Provider spent enough time (1-4)", "ordinal"),
    "ADINST2": ("communication", "Provider gave specific instructions (yes/no)", "binary"),
    # 2. medication adherence
    "DLAYPM2": ("medication", "Delayed getting prescription medicines, year 1", "binary"),
    "AFRDPM2": ("medication", "Could not afford prescription medicines, year 1", "binary"),
    "RXTOTY1": ("medication", "Number of prescription fills incl. refills, year 1", "count"),
    "RX_FILLS_Y1": ("medication", "Rx fill records in Prescribed Medicines file, year 1", "count"),
    "RX_DRUGS_Y1": ("medication", "Distinct drugs filled, year 1", "count"),
    "RX_DAYSUP_Y1": ("medication", "Total days of supply (valid fills), year 1", "count"),
    "RX_COVER_Y1": ("medication", "Days-supply coverage proxy = days supply / (365 x drugs), capped at 1", "continuous"),
    # 3. follow-up / appointment activity
    "HAVEUS2": ("appointments", "Has a usual source of care, year 1", "binary"),
    "OBTOTVY1": ("appointments", "Office-based visits, year 1", "count"),
    "OPTOTVY1": ("appointments", "Outpatient visits, year 1", "count"),
    "ERTOTY1": ("appointments", "Emergency room visits, year 1", "count"),
    "IPDISY1": ("appointments", "Inpatient discharges, year 1", "count"),
    # 4. patient-reported status and concerns
    "DLAYCA2": ("patient_reported", "Delayed getting medical care, year 1", "binary"),
    "AFRDCA2": ("patient_reported", "Could not afford medical care, year 1", "binary"),
    "DLAYDN2": ("patient_reported", "Delayed dental care, year 1", "binary"),
    "AFRDDN2": ("patient_reported", "Could not afford dental care, year 1", "binary"),
    "RTHLTH2": ("patient_reported", "Perceived health status (1 excellent-5 poor)", "ordinal"),
    "MNHLTH2": ("patient_reported", "Perceived mental health (1 excellent-5 poor)", "ordinal"),
    "ADGENH2": ("patient_reported", "SAQ general health, adults (1-5)", "ordinal"),
    "K6SUM2": ("patient_reported", "Kessler-6 psychological distress score (0-24), adults", "count"),
    "PHQ22": ("patient_reported", "PHQ-2 depression screen score (0-6), adults", "count"),
    "UNABLE1": ("patient_reported", "Unable to work/school due to illness, year 1", "binary"),
    # context: demographics, SES, coverage, chronic condition
    "AGEY1X": ("context", "Age at end of year 1", "continuous"),
    "SEX": ("context", "Sex (1 male, 2 female)", "categorical"),
    "RACETHX": ("context", "Race/ethnicity (5 groups)", "categorical"),
    "REGIONY1": ("context", "Census region, year 1", "categorical"),
    "MARRYY1X": ("context", "Marital status, year 1", "categorical"),
    "EDUCYR": ("context", "Years of education", "continuous"),
    "POVCATY1": ("context", "Family income as % of poverty line (1 poor-5 high)", "categorical"),
    "TTLPY1X": ("context", "Person total income, year 1 (negative = losses)", "continuous"),
    "INSCOVY1": ("context", "Insurance (1 any private, 2 public only, 3 uninsured)", "categorical"),
    "HIBPDXY1": ("context", "Ever diagnosed with high blood pressure", "binary"),
}
BINARY = [v for v, (_, _, t) in VARS.items() if t == "binary"]
NO_MASK = {"TTLPY1X"}  # negative income is a real value, not a reserved code
RX_DERIVED = ["RX_FILLS_Y1", "RX_DRUGS_Y1", "RX_DAYSUP_Y1", "RX_COVER_Y1"]
KEEP_IDS = ["DUPERSID", "DUID", "PANEL", "LONGWT", "VARSTR", "VARPSU"]


# ---- Function rx_features() ----------------------------------------------------------------------
def rx_features(rx_file: str, panel: int) -> pd.DataFrame:
    rx = pd.read_parquet(INTERIM / f"{rx_file}.parquet",
                         columns=["DUPERSID", "PANEL", "RXDRGNAM", "RXDAYSUP"])
    rx = rx[rx.PANEL == panel]
    daysup = rx.RXDAYSUP.where(rx.RXDAYSUP.between(1, 365))  # -8/-15 or >365 = unusable
    g = rx.assign(DAYSUP=daysup).groupby("DUPERSID")
    f = pd.DataFrame({
        "RX_FILLS_Y1": g.size(),
        "RX_DRUGS_Y1": g.RXDRGNAM.nunique(),
        "RX_DAYSUP_Y1": g.DAYSUP.sum(min_count=1),
    })
    f["RX_COVER_Y1"] = (f.RX_DAYSUP_Y1 / (365 * f.RX_DRUGS_Y1)).clip(upper=1)
    return f.reset_index()


# ---- Function build_panel() ----------------------------------------------------------------------
def build_panel(panel: int, log: list) -> pd.DataFrame:
    long_file, rx_file, yr1 = PANELS[panel]
    base_vars = [v for v in VARS if v not in RX_DERIVED]
    cols = pq.read_schema(INTERIM / f"{long_file}.parquet").names
    present = [v for v in base_vars if v in cols]
    d = pd.read_parquet(INTERIM / f"{long_file}.parquet",
                        columns=KEEP_IDS + ["YEARIND"] + present + LABEL_ITEMS + USE_ITEMS_Y2)
    step = lambda name, df: log.append({"panel": panel, "step": name, "persons": int(len(df))})

    step("1. raw longitudinal file", d)
    d = d[d.YEARIND == 1]
    step("2. in scope both years (YEARIND=1)", d)
    d = d[d[LABEL_ITEMS].isin([1, 2]).any(axis=1)].copy()
    step("3. valid year-2 outcome", d)

    # outcome: any delayed / unaffordable medical care or prescription medicine in year 2
    lab = d[LABEL_ITEMS]
    d["CARE_GAP_Y2"] = (lab == 1).any(axis=1).astype(int)
    for item in LABEL_ITEMS:  # keep components for EDA (1/0/NaN)
        d[f"Y2_{item}"] = lab[item].map({1: 1, 2: 0})

    # second outcome: used any care in year 2 (any visit, ER visit, hospital stay or Rx fill)
    use = d[USE_ITEMS_Y2].mask(d[USE_ITEMS_Y2] < 0)
    d[[f"Y2_{u}" for u in USE_ITEMS_Y2]] = use.to_numpy()
    d["USES_CARE_Y2"] = (use > 0).any(axis=1).astype(int)

    mask_cols = [v for v in present if v not in NO_MASK]
    d[mask_cols] = d[mask_cols].mask(d[mask_cols] < 0)
    for v in [b for b in BINARY if b in d]:
        d[v] = d[v].map({1: 1, 2: 0})
    for v in [v for v in VARS if v not in d and v not in RX_DERIVED]:
        d[v] = np.nan  # variable not fielded in this panel

    rx = rx_features(rx_file, panel)
    d = d.merge(rx, on="DUPERSID", how="left")
    # no fill records = no prescriptions that year (MEPS PMED lists every reported fill)
    d[["RX_FILLS_Y1", "RX_DRUGS_Y1"]] = d[["RX_FILLS_Y1", "RX_DRUGS_Y1"]].fillna(0)
    step("4. after merging year-1 Rx fills", d)
    d["YEAR1"] = yr1
    return d.drop(columns=["YEARIND"] + LABEL_ITEMS + USE_ITEMS_Y2)


# ---- Function main(): runs this file's work from start to finish ---------------------------------
def main():
    log = []
    df = pd.concat([build_panel(p, log) for p in PANELS], ignore_index=True)
    assert df.DUPERSID.is_unique, "person appears in both panels"
    cols = (KEEP_IDS + ["YEAR1"] + list(VARS) + ["CARE_GAP_Y2"] + [f"Y2_{i}" for i in LABEL_ITEMS]
            + ["USES_CARE_Y2"] + [f"Y2_{u}" for u in USE_ITEMS_Y2])
    df = df[cols]
    df.to_parquet(OUT / "care_lens_analytic.parquet", index=False)
    df.to_csv(OUT / "care_lens_analytic.csv", index=False)

    dd = pd.DataFrame([
        {"variable": v, "signal": s, "description": desc, "type": t,
         "missing_pct_P24": round(df.loc[df.PANEL == 24, v].isna().mean() * 100, 1),
         "missing_pct_P25": round(df.loc[df.PANEL == 25, v].isna().mean() * 100, 1)}
        for v, (s, desc, t) in VARS.items()])
    dd.to_csv(OUT / "data_dictionary.csv", index=False)

    summary = {
        "log": log,
        "final_persons": int(len(df)),
        "households": int(df.DUID.nunique()),
        "positives": int(df.CARE_GAP_Y2.sum()),
        "prevalence": round(float(df.CARE_GAP_Y2.mean()), 4),
        "weighted_prevalence": round(float(np.average(df.CARE_GAP_Y2, weights=df.LONGWT)), 4),
        "uses_care_y2": int(df.USES_CARE_Y2.sum()),
        "uses_care_rate": round(float(df.USES_CARE_Y2.mean()), 4),
        "uses_care_weighted_rate": round(float(np.average(df.USES_CARE_Y2, weights=df.LONGWT)), 4),
        "n_features": len(VARS),
    }
    (OUT / "cleaning_log.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    main()


####################################################################################################
# SECTION 15: 3. Exploratory data analysis
# FILE: src/eda.py
#
# WHAT THIS CODE IS FOR:
#   Step 3. Exploratory data analysis: label rates, key comparisons and figures, saved to
#   eda_facts.json.
####################################################################################################

"""Exploratory data analysis on the CARE-Lens analytic dataset.

Writes figures to reports/progress/eda/ and every number used in the report/slides to
reports/progress/eda/eda_facts.json, so nothing in the write-up is typed by hand.
Usage: python src/eda.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "progress" / "eda"
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_parquet(ROOT / "data" / "processed" / "care_lens_analytic.parquet")
dd = pd.read_csv(ROOT / "data" / "processed" / "data_dictionary.csv")

GOLD, BLACK, GREY = "#E5A823", "#222222", "#9A9A9A"
plt.rcParams.update({"font.family": "Calibri", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False})
facts = {}
pct = lambda s: round(float(s.mean()) * 100, 1)
y = "CARE_GAP_Y2"

# --- 1. outcome by panel + components ------------------------------------------------------
facts["by_panel"] = {int(p): {"n": int(len(g)), "positives": int(g[y].sum()), "prev_pct": pct(g[y])}
                     for p, g in df.groupby("PANEL")}
comp = {c.replace("Y2_", ""): pct(df[c].dropna()) for c in df.columns if c.startswith("Y2_")}
facts["label_components_pct"] = comp

# --- 2. year-1 gap -> year-2 gap persistence -------------------------------------------------
df["GAP_Y1"] = df[["DLAYCA2", "AFRDCA2", "DLAYPM2", "AFRDPM2"]].max(axis=1)
t = df.dropna(subset=["GAP_Y1"]).groupby("GAP_Y1")[y].agg(["size", "mean"])
facts["persistence"] = {"gap_y1_pct": pct(df.GAP_Y1.dropna()),
                        "prev_if_no_gap_y1": round(t.loc[0, "mean"] * 100, 1),
                        "prev_if_gap_y1": round(t.loc[1, "mean"] * 100, 1),
                        "n_gap_y1": int(t.loc[1, "size"]),
                        # missing year-1 answer counted as "no gap", same rule as experiments/ablation.py
                        "share_of_y2_cases_new": round(float(((df[y] == 1) & (df.GAP_Y1.fillna(0) == 0)).sum()
                                                             / df[y].sum()) * 100, 1)}

# --- 3. prevalence by subgroup ---------------------------------------------------------------
groups = {
    "INSCOVY1": {1: "Any private", 2: "Public only", 3: "Uninsured"},
    "POVCATY1": {1: "Poor", 2: "Near poor", 3: "Low income", 4: "Middle", 5: "High"},
    "RTHLTH2": {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"},
    "HAVEUS2": {1: "Has usual source", 0: "No usual source"},
}
df["AGE_GRP"] = pd.cut(df.AGEY1X, [-1, 17, 34, 49, 64, 120], labels=["0-17", "18-34", "35-49", "50-64", "65+"])
facts["by_group"] = {}
for v, labels in groups.items():
    s = df.groupby(v)[y].agg(["size", "mean"])
    facts["by_group"][v] = {labels[int(k)]: {"n": int(r["size"]), "prev_pct": round(r["mean"] * 100, 1)}
                            for k, r in s.iterrows() if int(k) in labels}
s = df.groupby("AGE_GRP", observed=True)[y].agg(["size", "mean"])
facts["by_group"]["AGE_GRP"] = {str(k): {"n": int(r["size"]), "prev_pct": round(r["mean"] * 100, 1)}
                                for k, r in s.iterrows()}

# --- 4. data quality ------------------------------------------------------------------------
facts["adults_pct"] = pct(df.AGEY1X >= 18)
facts["rx"] = {"any_fill_pct": pct(df.RX_FILLS_Y1 > 0),
               "median_fills_users": float(df.loc[df.RX_FILLS_Y1 > 0, "RX_FILLS_Y1"].median()),
               "fills_vs_RXTOTY1_corr": round(float(df[["RX_FILLS_Y1", "RXTOTY1"]].corr().iloc[0, 1]), 3),
               "users_missing_daysup_pct": pct(df.loc[df.RX_FILLS_Y1 > 0, "RX_DAYSUP_Y1"].isna())}
for f, yr in [("h213a", 2019), ("h220a", 2020)]:
    r = pd.read_parquet(ROOT / "data" / "interim" / f"{f}.parquet", columns=["RXBEGMM", "RXDAYSUP"])
    facts["rx"][f"{f}_fill_rows"] = int(len(r))
    facts["rx"][f"{f}_start_month_suppressed_pct"] = pct(r.RXBEGMM < 0)
    facts["rx"][f"{f}_daysup_invalid_pct"] = pct(~r.RXDAYSUP.between(1, 365))
miss = dd.set_index("variable")[["signal", "missing_pct_P24", "missing_pct_P25"]]
facts["missing_top"] = miss.sort_values("missing_pct_P25", ascending=False).head(10).reset_index().to_dict("records")

# --- 5. communication (Panel 24 only) --------------------------------------------------------
p24 = df[df.PANEL == 24].copy()
p24["COMM_LOW"] = (p24[["ADEXPL2", "ADLIST2", "ADRESP2", "ADPRTM2"]].min(axis=1) <= 2).astype(float)
p24.loc[p24.ADEXPL2.isna(), "COMM_LOW"] = np.nan
c = p24.dropna(subset=["COMM_LOW"]).groupby("COMM_LOW")[y].agg(["size", "mean"])
facts["communication_p24"] = {"answered_n": int(c["size"].sum()),
                              "prev_if_good_comm": round(c.loc[0, "mean"] * 100, 1),
                              "prev_if_poor_comm": round(c.loc[1, "mean"] * 100, 1),
                              "n_poor_comm": int(c.loc[1, "size"])}

# --- 6. preliminary per-signal AUROC (logistic regression, household-grouped 5-fold) ---------
signals = dd.groupby("signal")["variable"].apply(list).to_dict()
sets = {s: v for s, v in signals.items() if s != "context"}
sets["context only"] = signals["context"]
sets["all four signals + context"] = dd.variable.tolist()


# ---- Function grouped_auc() ----------------------------------------------------------------------
def grouped_auc(cols, data):
    X, yy, g = data[cols].to_numpy(float), data[y].to_numpy(), data.DUID.to_numpy()
    aucs = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, yy, g):
        m = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                          LogisticRegression(max_iter=2000))
        m.fit(X[tr], yy[tr])
        aucs.append(roc_auc_score(yy[te], m.predict_proba(X[te])[:, 1]))
    return round(float(np.mean(aucs)), 3), round(float(np.std(aucs)), 3)


facts["signal_auroc_pooled"] = {k: grouped_auc(v, df) for k, v in sets.items() if k != "communication"}
facts["signal_auroc_p24"] = {k: grouped_auc(v, p24) for k, v in sets.items()}
facts["signal_auroc_p24"]["all minus communication"] = grouped_auc(
    [v for v in dd.variable if v not in signals["communication"]], p24)

# ---- Function save() -----------------------------------------------------------------------------
# --- figures ---------------------------------------------------------------------------------
def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


log = json.loads((ROOT / "data" / "processed" / "cleaning_log.json").read_text())
fig, ax = plt.subplots(figsize=(7, 3.2))
steps = pd.DataFrame(log["log"]).pivot(index="step", columns="panel", values="persons").iloc[:3]
steps.plot.barh(ax=ax, color=[GOLD, BLACK], width=0.7)
ax.invert_yaxis(); ax.set_xlabel("Persons"); ax.set_ylabel("")
for cont in ax.containers:
    ax.bar_label(cont, fmt="{:,.0f}", padding=3, fontsize=9)
ax.legend(title="Panel", frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0)); ax.set_title("Cleaning funnel", loc="left", fontweight="bold")
save(fig, "fig1_funnel.png")

fig, ax = plt.subplots(figsize=(6, 3.2))
vals = [facts["persistence"]["prev_if_no_gap_y1"], facts["persistence"]["prev_if_gap_y1"]]
b = ax.bar(["No gap in year 1", "Gap in year 1"], vals, color=[GREY, GOLD])
ax.bar_label(b, fmt="%.1f%%"); ax.set_ylabel("% with care gap in year 2")
ax.set_title("Care gaps persist", loc="left", fontweight="bold")
save(fig, "fig2_persistence.png")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, v, ttl in [(axes[0], "INSCOVY1", "By insurance"), (axes[1], "RTHLTH2", "By self-rated health")]:
    d = facts["by_group"][v]
    b = ax.bar(list(d), [x["prev_pct"] for x in d.values()], color=GOLD)
    ax.bar_label(b, fmt="%.1f%%", fontsize=9); ax.set_title(ttl, loc="left", fontweight="bold")
    ax.tick_params(axis="x", labelsize=9)
axes[0].set_ylabel("% with care gap in year 2")
save(fig, "fig3_subgroups.png")

fig, ax = plt.subplots(figsize=(7, 3.6))
m = miss.sort_values("missing_pct_P25", ascending=False).head(12)
m[["missing_pct_P24", "missing_pct_P25"]].plot.barh(ax=ax, color=[GOLD, BLACK], width=0.75)
ax.invert_yaxis(); ax.set_xlabel("% missing"); ax.legend(["Panel 24", "Panel 25"], frameon=False)
ax.set_title("Most-missing variables", loc="left", fontweight="bold")
save(fig, "fig4_missing.png")

(OUT / "eda_facts.json").write_text(json.dumps(facts, indent=2, default=str))
print(json.dumps(facts, indent=2, default=str))


####################################################################################################
# SECTION 16: 4. Baseline model
# FILE: src/train_baseline.py
#
# WHAT THIS CODE IS FOR:
#   Step 4. Trains the first logistic regression and writes the artifact files that later steps
#   read.
####################################################################################################

"""Baseline model + the artifacts contract every downstream module reads.

Writes (overwritten later by src/train_final.py with the selected model, same schema):
  artifacts/model.joblib            fitted sklearn Pipeline (prep + model) on ALL rows, MAIN_FEATURES
  artifacts/model_meta.json         {model, params, features, cv metrics, threshold, flag_rate, trained_at}
  artifacts/oof_predictions.parquet DUPERSID, DUID, PANEL, LONGWT, y, risk (out-of-fold), fold
Usage: python src/train_baseline.py
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carelens import config as C  # noqa: E402
from carelens.data import get_dataset  # noqa: E402
from carelens.evaluate import cluster_bootstrap_ci, grouped_cv, metrics, summarize, threshold_table  # noqa: E402
from carelens.pipeline import make_pipeline  # noqa: E402


# ---- Function save_artifacts() -------------------------------------------------------------------
def save_artifacts(name, params, ds, oof, folds, per_fold, flag_rate=0.15):
    pipe = make_pipeline(name, list(ds.X.columns), **params)
    pipe.fit(ds.X, ds.y)
    joblib.dump(pipe, C.ARTIFACTS / "model.joblib")

    pooled = metrics(ds.y, oof)
    lo, hi = cluster_bootstrap_ci(ds.y, oof, ds.groups, n=500)
    thr = float(np.quantile(oof, 1 - flag_rate))
    meta = {
        "model": name, "params": params, "features": list(ds.X.columns),
        "cv": {**summarize(per_fold), "pooled_oof": {k: round(v, 4) for k, v in pooled.items()},
               "auroc_95ci_cluster_bootstrap": [round(lo, 4), round(hi, 4)]},
        "threshold": thr, "flag_rate": flag_rate,
        "n": int(len(ds)), "positives": int(ds.y.sum()),
        "cv_scheme": f"StratifiedGroupKFold(n_splits={C.N_FOLDS}, groups=DUID, seed={C.SEED})",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    (C.ARTIFACTS / "model_meta.json").write_text(json.dumps(meta, indent=2))
    out = ds.meta[[C.ID, C.GROUP, "PANEL", C.WEIGHT]].assign(y=ds.y, risk=oof, fold=folds)
    out.to_parquet(C.ARTIFACTS / "oof_predictions.parquet", index=False)
    return meta


# ---- Function main(): runs this file's work from start to finish ---------------------------------
def main():
    ds = get_dataset()
    name, params = "lr", {"C": 0.1}
    oof, folds, per_fold = grouped_cv(make_pipeline(name, list(ds.X.columns), **params),
                                      ds.X, ds.y, ds.groups, ds.weights)
    meta = save_artifacts(name, params, ds, oof, folds, per_fold)
    print(json.dumps(meta["cv"], indent=2))
    print(threshold_table(ds.y, oof).round(3).to_string(index=False))


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    main()


####################################################################################################
# SECTION 17: 5. Model zoo (slow)
# FILE: src/experiments/model_zoo.py
#
# WHAT THIS CODE IS FOR:
#   Step 5 (slow). Scores 52 classifier configurations from 13 model families with the same
#   grouped CV.
####################################################################################################

"""Model zoo: 40+ classifier configurations under the project's household-grouped 5-fold CV.

Answers the professor's point that LazyPredict can fit ~40 models in a few lines: we run every usable
scikit-learn classifier plus XGBoost / LightGBM / CatBoost, class-weighted variants and ensembles, all with
the SAME folds, preprocessing and metrics as the rest of the project (LazyPredict uses one random split,
which leaks households across train/test).

Outputs: reports/results/model_zoo.csv, model_zoo.md, model_zoo.png
Usage:   python src/experiments/model_zoo.py [--jobs 6]
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier, VotingClassifier)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import (LogisticRegression, LogisticRegressionCV, PassiveAggressiveClassifier,
                                  Perceptron, RidgeClassifier, RidgeClassifierCV, SGDClassifier)
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.naive_bayes import BernoulliNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.semi_supervised import LabelSpreading
from sklearn.svm import SVC, LinearSVC, NuSVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carelens import config as C  # noqa: E402
from carelens.data import get_dataset  # noqa: E402
from carelens.evaluate import fold_ids  # noqa: E402
from carelens.pipeline import make_preprocessor  # noqa: E402

S = C.SEED
POS_W = 10.5  # ~ negatives / positives (91.3 / 8.7), for scale_pos_weight


# ---- Function zoo(): (name, family, estimator, needs_nonnegative_input). Single-threaded... ------
def zoo():
    """(name, family, estimator, needs_nonnegative_input). Single-threaded estimators: we parallelize
    across models instead."""
    lgbm = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=50,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=1, random_state=S)
    xgb = dict(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
               eval_metric="logloss", n_jobs=1, random_state=S)
    cat = dict(iterations=500, learning_rate=0.05, depth=5, verbose=0, thread_count=1,
               allow_writing_files=False, random_seed=S)
    lr = LogisticRegression(C=0.1, max_iter=5000)
    m = [
        # linear
        ("Logistic Regression", "Linear", LogisticRegression(C=0.1, max_iter=5000), False),
        ("Logistic Regression (balanced)", "Linear", LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"), False),
        ("Logistic Regression L1", "Linear", LogisticRegression(C=0.1, penalty="l1", solver="liblinear", max_iter=5000), False),
        ("Logistic Regression ElasticNet", "Linear", LogisticRegression(C=0.1, penalty="elasticnet", l1_ratio=0.5, solver="saga", max_iter=5000), False),
        ("Logistic Regression CV", "Linear", LogisticRegressionCV(Cs=10, max_iter=5000, scoring="roc_auc"), False),
        ("Ridge Classifier", "Linear", RidgeClassifier(), False),
        ("Ridge Classifier CV", "Linear", RidgeClassifierCV(), False),
        ("Linear SVM", "Linear", LinearSVC(C=0.05, max_iter=10000), False),
        ("Linear SVM (balanced)", "Linear", LinearSVC(C=0.05, max_iter=10000, class_weight="balanced"), False),
        ("SGD (log loss)", "Linear", SGDClassifier(loss="log_loss", alpha=1e-3, random_state=S), False),
        ("SGD (hinge)", "Linear", SGDClassifier(loss="hinge", alpha=1e-3, random_state=S), False),
        ("SGD (modified Huber)", "Linear", SGDClassifier(loss="modified_huber", alpha=1e-3, random_state=S), False),
        ("Perceptron", "Linear", Perceptron(random_state=S), False),
        ("Passive Aggressive", "Linear", PassiveAggressiveClassifier(random_state=S), False),
        # discriminant / Bayes / distance
        ("Linear Discriminant Analysis", "Discriminant", LinearDiscriminantAnalysis(), False),
        ("Quadratic Discriminant Analysis", "Discriminant", QuadraticDiscriminantAnalysis(reg_param=0.5), False),
        ("Gaussian Naive Bayes", "Naive Bayes", GaussianNB(), False),
        ("Bernoulli Naive Bayes", "Naive Bayes", BernoulliNB(), False),
        ("Multinomial Naive Bayes", "Naive Bayes", MultinomialNB(), True),
        ("Complement Naive Bayes", "Naive Bayes", ComplementNB(), True),
        ("Nearest Centroid", "Distance", NearestCentroid(), False),
        ("k-Nearest Neighbors (k=15)", "Distance", KNeighborsClassifier(n_neighbors=15), False),
        ("k-Nearest Neighbors (k=75)", "Distance", KNeighborsClassifier(n_neighbors=75, weights="distance"), False),
        ("Label Spreading (kNN)", "Semi-supervised", LabelSpreading(kernel="knn", n_neighbors=15), False),
        # kernel SVMs
        ("SVM (RBF kernel)", "Kernel", SVC(C=1.0, kernel="rbf"), False),
        ("SVM (RBF, balanced)", "Kernel", SVC(C=1.0, kernel="rbf", class_weight="balanced"), False),
        ("Nu-SVM", "Kernel", NuSVC(nu=0.1), False),
        # neural nets
        ("Neural Net MLP (32)", "Neural net", MLPClassifier((32,), alpha=1e-2, early_stopping=True, max_iter=500, random_state=S), False),
        ("Neural Net MLP (64-32)", "Neural net", MLPClassifier((64, 32), alpha=1e-2, early_stopping=True, max_iter=500, random_state=S), False),
        # trees and bagging
        ("Decision Tree (depth 5)", "Tree", DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, random_state=S), False),
        ("Decision Tree (balanced)", "Tree", DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, class_weight="balanced", random_state=S), False),
        ("Extra Tree (single)", "Tree", ExtraTreeClassifier(max_depth=8, min_samples_leaf=50, random_state=S), False),
        ("Random Forest", "Bagging", RandomForestClassifier(n_estimators=500, min_samples_leaf=20, max_features="sqrt", n_jobs=1, random_state=S), False),
        ("Random Forest (balanced)", "Bagging", RandomForestClassifier(n_estimators=500, min_samples_leaf=20, class_weight="balanced_subsample", n_jobs=1, random_state=S), False),
        ("Extra Trees", "Bagging", ExtraTreesClassifier(n_estimators=500, min_samples_leaf=20, n_jobs=1, random_state=S), False),
        ("Extra Trees (balanced)", "Bagging", ExtraTreesClassifier(n_estimators=500, min_samples_leaf=20, class_weight="balanced", n_jobs=1, random_state=S), False),
        ("Bagging (trees)", "Bagging", BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=20), n_estimators=100, random_state=S), False),
        # boosting
        ("AdaBoost", "Boosting", AdaBoostClassifier(n_estimators=300, learning_rate=0.5, random_state=S), False),
        ("Gradient Boosting (sklearn)", "Boosting", GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=S), False),
        ("Hist Gradient Boosting", "Boosting", HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, random_state=S), False),
        ("Hist Gradient Boosting (balanced)", "Boosting", HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, class_weight="balanced", random_state=S), False),
        ("XGBoost", "Boosting", XGBClassifier(**xgb), False),
        ("XGBoost (weighted)", "Boosting", XGBClassifier(**xgb, scale_pos_weight=POS_W), False),
        ("LightGBM", "Boosting", LGBMClassifier(**lgbm), False),
        ("LightGBM (balanced)", "Boosting", LGBMClassifier(**lgbm, class_weight="balanced"), False),
        ("CatBoost", "Boosting", CatBoostClassifier(**cat), False),
        ("CatBoost (balanced)", "Boosting", CatBoostClassifier(**cat, auto_class_weights="Balanced"), False),
        # calibrated + ensembles
        ("Calibrated Linear SVM", "Calibrated", CalibratedClassifierCV(LinearSVC(C=0.05, max_iter=10000), cv=3), False),
        ("Calibrated Random Forest (isotonic)", "Calibrated", CalibratedClassifierCV(RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=1, random_state=S), method="isotonic", cv=3), False),
        ("Soft Voting (LR + LightGBM + CatBoost)", "Ensemble", VotingClassifier(
            [("lr", clone(lr)), ("lgbm", LGBMClassifier(**lgbm)), ("cat", CatBoostClassifier(**cat))], voting="soft"), False),
        ("Stacking (LR, RF, LightGBM, CatBoost -> LR)", "Ensemble", StackingClassifier(
            [("lr", clone(lr)), ("rf", RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=1, random_state=S)),
             ("lgbm", LGBMClassifier(**lgbm)), ("cat", CatBoostClassifier(**cat))],
            final_estimator=LogisticRegression(max_iter=5000), cv=3, stack_method="predict_proba"), False),
        # reference
        ("Dummy (prior)", "Reference", DummyClassifier(strategy="prior"), False),
    ]
    return m


# ---- Function score() ----------------------------------------------------------------------------
def score(model, X):
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1], True
        except Exception:
            pass
    return model.decision_function(X), False


# ---- Function run_one() --------------------------------------------------------------------------
def run_one(name, family, est, nonneg, X, y, folds, features):
    warnings.filterwarnings("ignore")
    steps = [("prep", make_preprocessor(features))]
    if nonneg:
        steps.append(("minmax", MinMaxScaler()))
    pipe = Pipeline(steps + [("model", est)])
    t0 = time.time()
    oof = np.zeros(len(y))
    is_prob = True
    aucs, aps = [], []
    try:
        for k in sorted(set(folds)):
            tr, te = folds != k, folds == k
            m = clone(pipe).fit(X[tr], y[tr])
            s, prob = score(m, X[te])
            is_prob &= prob
            oof[te] = s
            aucs.append(roc_auc_score(y[te], s))
            aps.append(average_precision_score(y[te], s))
        brier = brier_score_loss(y, np.clip(oof, 0, 1)) if is_prob else np.nan
        return {"model": name, "family": family, "auroc": np.mean(aucs), "auroc_sd": np.std(aucs, ddof=1),
                "auprc": np.mean(aps), "auprc_sd": np.std(aps, ddof=1), "brier": brier,
                "probabilities": is_prob, "seconds": round(time.time() - t0, 1), "status": "ok"}
    except Exception as e:  # report, don't hide
        return {"model": name, "family": family, "status": f"failed: {type(e).__name__}: {str(e)[:120]}",
                "seconds": round(time.time() - t0, 1)}


# ---- Function main(): runs this file's work from start to finish ---------------------------------
def main(jobs: int):
    ds = get_dataset()
    features = list(ds.X.columns)
    folds = fold_ids(ds.y, ds.groups)
    models = zoo()
    print(f"{len(models)} model configurations, {ds.X.shape[0]} persons, {len(features)} features", flush=True)
    t0 = time.time()
    rows = Parallel(n_jobs=jobs, verbose=5)(delayed(run_one)(n, f, e, nn, ds.X, ds.y, folds, features)
                                            for n, f, e, nn in models)
    res = pd.DataFrame(rows).sort_values("auroc", ascending=False, na_position="last").reset_index(drop=True)
    res.insert(0, "rank", range(1, len(res) + 1))
    res.to_csv(C.RESULTS / "model_zoo.csv", index=False)

    ok = res[res.status == "ok"]
    best = ok.iloc[0]
    within = ok[ok.auroc >= best.auroc - 0.01]
    lines = [
        "# Model zoo: 40+ models under household-grouped 5-fold CV", "",
        f"- Configurations run: **{len(res)}** ({len(ok)} succeeded) across **{ok.family.nunique()}** algorithm families.",
        f"- Same folds (StratifiedGroupKFold on household, seed {C.SEED}), same {len(features)} features and preprocessing for every model.",
        f"- Best: **{best.model}**, AUROC {best.auroc:.3f} ± {best.auroc_sd:.3f}, AUPRC {best.auprc:.3f}.",
        f"- **{len(within)} models are within 0.01 AUROC of the best** → model choice is not the bottleneck.",
        f"- Total runtime: {time.time() - t0:.0f} s with {jobs} parallel workers.", "",
        "| Rank | Model | Family | AUROC (mean ± sd) | AUPRC | Brier | Seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in res.itertuples():
        if r.status == "ok":
            b = f"{r.brier:.4f}" if r.probabilities else "n/a (scores)"
            lines.append(f"| {r.rank} | {r.model} | {r.family} | {r.auroc:.3f} ± {r.auroc_sd:.3f} | {r.auprc:.3f} | {b} | {r.seconds} |")
        else:
            lines.append(f"| {r.rank} | {r.model} | {r.family} | {r.status} | | | {r.seconds} |")
    lines += ["", "Brier is shown only for models that output probabilities; score-only models (SVM, Ridge, "
              "Perceptron...) are ranked by AUROC/AUPRC on their decision scores."]
    (C.RESULTS / "model_zoo.md").write_text("\n".join(lines), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = ok.sort_values("auroc")
    fig, ax = plt.subplots(figsize=(8, 0.22 * len(p) + 1))
    colors = ["#E5A823" if m == best.model else ("#222222" if a >= best.auroc - 0.01 else "#9A9A9A")
              for m, a in zip(p.model, p.auroc)]
    ax.barh(p.model, p.auroc, xerr=p.auroc_sd, color=colors, error_kw={"lw": 0.6})
    ax.set_xlim(0.45, max(0.86, p.auroc.max() + 0.03)); ax.set_xlabel("AUROC (household-grouped 5-fold CV)")
    ax.axvline(best.auroc - 0.01, ls="--", lw=0.8, color="#E5A823")
    ax.set_title(f"{len(ok)} models: black = within 0.01 of the best", loc="left", fontsize=10)
    ax.tick_params(axis="y", labelsize=7); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(C.RESULTS / "model_zoo.png", dpi=180)
    print(res[["rank", "model", "auroc", "auprc", "seconds", "status"]].to_string(index=False))


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    main(ap.parse_args().jobs)


####################################################################################################
# SECTION 18: 6. Model selection (slow)
# FILE: src/experiments/model_selection.py
#
# WHAT THIS CODE IS FOR:
#   Step 6 (slow). Nested grouped CV and tuning of the best candidates; decides on logistic
#   regression (others not significantly better).
####################################################################################################

"""Model selection for CARE-Lens under household-grouped CV.

Stages (run in order; each caches to reports/results/model_cache/ so later stages are cheap):
  nested    nested grouped CV per model: outer = carelens fold_ids (StratifiedGroupKFold 5, seed 42),
            inner = StratifiedGroupKFold(3) on the outer-train part. LR: C grid; RF: small grid;
            LGBM / XGB / CatBoost: Optuna TPE (seed 42) with median pruning.
  tune      re-tune every model on ALL rows with the same inner 3-fold grouped search -> final params
  analysis  comparison table, paired test vs LR, class imbalance, calibration (+ figure),
            cross-panel (P24->P25, P25->P24, params re-tuned on the training panel only),
            within-panel grouped CV, threshold table, decision -> model_selection.md
  report    writes model_selection.md from the saved CSVs
  refresh   prep2 rerun: boosting refit with cached nested params; LR/RF nested + tune; analysis; report
Usage: python src/experiments/model_selection.py [nested|tune|analysis|report|all]
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carelens import config as C  # noqa: E402
from carelens.data import get_dataset  # noqa: E402
from carelens.evaluate import (cluster_bootstrap_ci, fold_ids, grouped_cv, metrics,  # noqa: E402
                               summarize, threshold_table)
from carelens.pipeline import make_pipeline  # noqa: E402

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

R = C.RESULTS
# Cache keyed on feature set + preprocessing version, so results from an older foundation are never reused.
PREP_VERSION = "prep2"   # carelens pipeline with signed-log1p counts + >=1%-missing indicators
CACHE = R / "model_cache" / f"features_{len(C.MAIN_FEATURES)}_{PREP_VERSION}"
PREV_CACHE = R / "model_cache" / f"features_{len(C.MAIN_FEATURES)}"   # prep1 run: source of boosting params
BOOSTERS = ("lgbm", "xgb", "catboost")
CACHE.mkdir(parents=True, exist_ok=True)
MODELS = ["lr", "lgbm", "catboost", "xgb", "rf"]
LABEL = {"lr": "Logistic regression", "lgbm": "LightGBM", "catboost": "CatBoost", "xgb": "XGBoost",
         "rf": "Random forest"}
INNER = 3
TRIALS = {"lgbm": 25, "xgb": 20, "catboost": 15}
LR_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
RF_GRID = [dict(n_estimators=400, min_samples_leaf=leaf, max_features=mf, class_weight=cw)
           for leaf in (10, 20, 50) for mf in ("sqrt", 0.3) for cw in (None, "balanced_subsample")]
LR_TIE = 0.005   # decision rule: prefer LR if within this AUROC of the best model


# ---- Function space() ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------- search spaces
def space(name, t):
    if name == "lgbm":
        return dict(n_estimators=t.suggest_int("n_estimators", 100, 800, step=50),
                    learning_rate=t.suggest_float("learning_rate", 0.01, 0.1, log=True),
                    num_leaves=t.suggest_int("num_leaves", 4, 48),
                    min_child_samples=t.suggest_int("min_child_samples", 20, 300, log=True),
                    subsample=t.suggest_float("subsample", 0.6, 1.0), subsample_freq=1,
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0),
                    reg_lambda=t.suggest_float("reg_lambda", 1e-3, 20, log=True))
    if name == "xgb":
        return dict(n_estimators=t.suggest_int("n_estimators", 100, 800, step=50),
                    learning_rate=t.suggest_float("learning_rate", 0.01, 0.1, log=True),
                    max_depth=t.suggest_int("max_depth", 2, 6),
                    min_child_weight=t.suggest_float("min_child_weight", 1, 30, log=True),
                    subsample=t.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0),
                    reg_lambda=t.suggest_float("reg_lambda", 1e-2, 30, log=True))
    if name == "catboost":
        return dict(iterations=t.suggest_int("iterations", 200, 600, step=100),
                    learning_rate=t.suggest_float("learning_rate", 0.02, 0.15, log=True),
                    depth=t.suggest_int("depth", 3, 7),
                    l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1, 30, log=True))
    raise ValueError(name)


# ---- Function inner_splits() ---------------------------------------------------------------------
def inner_splits(X, y, g, seed=C.SEED):
    return list(StratifiedGroupKFold(INNER, shuffle=True, random_state=seed).split(X, y, g))


# ---- Function inner_score() ----------------------------------------------------------------------
def inner_score(name, params, X, y, splits, trial=None):
    s = []
    for i, (a, b) in enumerate(splits):
        m = make_pipeline(name, list(X.columns), **params).fit(X.iloc[a], y[a])
        s.append(roc_auc_score(y[b], m.predict_proba(X.iloc[b])[:, 1]))
        if trial is not None:
            trial.report(float(np.mean(s)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(s))


# ---- Function tune(): Inner grouped search on (X, y, g). Returns (best params, best inner AUROC) ----
def tune(name, X, y, g, n_trials=None):
    """Inner grouped search on (X, y, g). Returns (best params, best inner AUROC)."""
    X = X.reset_index(drop=True)
    splits = inner_splits(X, y, g)
    if name in ("lr", "rf"):
        grid = [dict(C=c) for c in LR_GRID] if name == "lr" else RF_GRID
        scores = [inner_score(name, p, X, y, splits) for p in grid]
        i = int(np.argmax(scores))
        return dict(grid[i]), scores[i]
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=C.SEED),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8))
    study.optimize(lambda t: inner_score(name, space(name, t), X, y, splits, t),
                   n_trials=n_trials or TRIALS[name])
    return space(name, optuna.trial.FixedTrial(study.best_params)), float(study.best_value)


# ---- Function fit_predict() ----------------------------------------------------------------------
def fit_predict(name, params, Xtr, ytr, Xte):
    m = make_pipeline(name, list(Xtr.columns), **params).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


# ---- Function stage_nested() ---------------------------------------------------------------------
# ----------------------------------------------------------------------------- stage: nested
def stage_nested(ds):
    folds = fold_ids(ds.y, ds.groups)
    for name in MODELS:
        if (CACHE / f"nested_{name}.csv").exists():
            print(f"{name}: cached, skipping", flush=True)
            continue
        t0 = time.time()
        oof, rows = np.zeros(len(ds)), []
        for k in range(C.N_FOLDS):
            tr, te = folds != k, folds == k
            params, inner = tune(name, ds.X[tr], ds.y[tr], ds.groups[tr])
            oof[te] = fit_predict(name, params, ds.X[tr], ds.y[tr], ds.X[te])
            rows.append({"model": name, "fold": k, **metrics(ds.y[te], oof[te]),
                         "auroc_weighted": roc_auc_score(ds.y[te], oof[te], sample_weight=ds.weights[te]),
                         "inner_auroc": inner, "params": json.dumps(params)})
            print(f"  {name} fold {k}: outer AUROC {rows[-1]['auroc']:.4f} (inner {inner:.4f}) {params}",
                  flush=True)
        pd.DataFrame(rows).assign(seconds=time.time() - t0).to_csv(CACHE / f"nested_{name}.csv", index=False)
        pd.DataFrame({"oof": oof, "fold": folds}).to_parquet(CACHE / f"nested_oof_{name}.parquet")
        print(f"{name}: nested done in {time.time() - t0:.0f}s", flush=True)


# ---- Function stage_refit_boost(): Boosting models: reuse the per-outer-fold hyperparameters... ----
# ----------------------------------------------------------------------------- stage: refit_boost
def stage_refit_boost(ds):
    """Boosting models: reuse the per-outer-fold hyperparameters found by the earlier nested inner search
    (prep1 pipeline, same folds, same 32 features) and refit/re-score every outer fold with the current
    pipeline. The outer test fold still never influenced any hyperparameter. Full-data params reused too."""
    folds = fold_ids(ds.y, ds.groups)
    for name in BOOSTERS:
        if (CACHE / f"nested_{name}.csv").exists():
            continue
        t0 = time.time()
        prev = pd.read_csv(PREV_CACHE / f"nested_{name}.csv").set_index("fold")
        oof, rows = np.zeros(len(ds)), []
        for k in range(C.N_FOLDS):
            tr, te = folds != k, folds == k
            params = json.loads(prev.loc[k, "params"])
            oof[te] = fit_predict(name, params, ds.X[tr], ds.y[tr], ds.X[te])
            rows.append({"model": name, "fold": k, **metrics(ds.y[te], oof[te]),
                         "auroc_weighted": roc_auc_score(ds.y[te], oof[te], sample_weight=ds.weights[te]),
                         "inner_auroc": float(prev.loc[k, "inner_auroc"]), "params": json.dumps(params)})
        pd.DataFrame(rows).assign(seconds=float(prev["seconds"].iloc[0]) + time.time() - t0).to_csv(
            CACHE / f"nested_{name}.csv", index=False)
        pd.DataFrame({"oof": oof, "fold": folds}).to_parquet(CACHE / f"nested_oof_{name}.parquet")
        print(f"{name}: refit with cached nested params, AUROC {np.mean([r['auroc'] for r in rows]):.4f}", flush=True)
    f = CACHE / "final_params.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    prev = json.loads((PREV_CACHE / "final_params.json").read_text())
    for name in BOOSTERS:
        out.setdefault(name, {**prev[name], "reused_from": "prep1 full-data search"})
    f.write_text(json.dumps(out, indent=2))


# ---- Function stage_tune() -----------------------------------------------------------------------
# ----------------------------------------------------------------------------- stage: tune
def stage_tune(ds):
    f = CACHE / "final_params.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    for name in MODELS:
        if name in out:
            continue
        t0 = time.time()
        params, inner = tune(name, ds.X, ds.y, ds.groups)
        out[name] = {"params": params, "inner_auroc": inner, "seconds": round(time.time() - t0, 1)}
        print(f"{name}: full-data params {params} inner AUROC {inner:.4f} ({time.time() - t0:.0f}s)", flush=True)
        f.write_text(json.dumps(out, indent=2))


# ----------------------------------------------------------------------------- analysis helpers
WEIGHT_KEYS = ("class_weight", "auto_class_weights", "scale_pos_weight")


# ---- Function unweighted() -----------------------------------------------------------------------
def unweighted(params):
    return {k: v for k, v in params.items() if k not in WEIGHT_KEYS}


# ---- Function is_weighted() ----------------------------------------------------------------------
def is_weighted(params):
    return any(params.get(k) is not None for k in WEIGHT_KEYS)


# ---- Function balanced() -------------------------------------------------------------------------
def balanced(name, params, y):
    p = unweighted(params)
    if name in ("lr", "lgbm"):
        p["class_weight"] = "balanced"
    elif name == "rf":
        p["class_weight"] = "balanced_subsample"
    elif name == "catboost":
        p["auto_class_weights"] = "Balanced"
    elif name == "xgb":
        p["scale_pos_weight"] = float((y == 0).sum() / (y == 1).sum())
    return p


# ---- Function calib_stats(): ECE over 10 quantile bins + calibration intercept/slope (logistic... ----
def calib_stats(y, p):
    """ECE over 10 quantile bins + calibration intercept/slope (logistic recalibration on logit p)."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    bins = np.quantile(p, np.linspace(0, 1, 11))
    idx = np.clip(np.searchsorted(bins, p, side="right") - 1, 0, 9)
    ece = sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(10) if (idx == b).any())
    lg = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lg, y)
    return {"ece": float(ece), "calib_slope": float(lr.coef_[0, 0]), "calib_intercept": float(lr.intercept_[0]),
            "mean_pred": float(p.mean()), "observed": float(y.mean())}


# ---- Function calibrated_cv(): Outer grouped CV; inside each outer-train fold,... ----------------
def calibrated_cv(name, params, ds, method):
    """Outer grouped CV; inside each outer-train fold, CalibratedClassifierCV with grouped inner splits."""
    folds = fold_ids(ds.y, ds.groups)
    oof, rows = np.zeros(len(ds)), []
    for k in range(C.N_FOLDS):
        tr, te = folds != k, folds == k
        Xtr, ytr = ds.X[tr].reset_index(drop=True), ds.y[tr]
        cal = CalibratedClassifierCV(make_pipeline(name, list(Xtr.columns), **params), method=method,
                                     cv=inner_splits(Xtr, ytr, ds.groups[tr]))
        cal.fit(Xtr, ytr)
        oof[te] = cal.predict_proba(ds.X[te])[:, 1]
        rows.append({"fold": k, **metrics(ds.y[te], oof[te]),
                     "auroc_weighted": roc_auc_score(ds.y[te], oof[te], sample_weight=ds.weights[te])})
    return oof, pd.DataFrame(rows)


# ---- Function paired_auc_diff() ------------------------------------------------------------------
def paired_auc_diff(y, pa, pb, groups, n=1000):
    P = np.column_stack([pa, pb])
    lo, hi = cluster_bootstrap_ci(y, P, groups, n=n,
                                  stat=lambda yy, pp: roc_auc_score(yy, pp[:, 0]) - roc_auc_score(yy, pp[:, 1]))
    return roc_auc_score(y, pa) - roc_auc_score(y, pb), lo, hi


# ---- Function plot_calibration() -----------------------------------------------------------------
def plot_calibration(curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=150)
    hi = max(max(c["prob_pred"].max(), c["prob_true"].max()) for c in curves) * 1.08
    ax.plot([0, hi], [0, hi], ls="--", lw=1, color="#8a8a8a", label="Perfect calibration")
    for c, col in zip(curves, colors):
        ax.plot(c["prob_pred"], c["prob_true"], "-o", lw=2, ms=6, color=col, mec="white", mew=1.5,
                label=f"{c['label']} (ECE {c['ece']:.3f}, slope {c['slope']:.2f})")
    ax.set_xlim(0, hi), ax.set_ylim(0, hi)
    ax.set_xlabel("Mean predicted risk (10 quantile bins, out-of-fold)", color="#333")
    ax.set_ylabel("Observed care-gap rate", color="#333")
    ax.set_title("Reliability of out-of-fold risk, household-grouped 5-fold CV", fontsize=11, color="#111", loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbb")
    ax.tick_params(colors="#555")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---- Function stage_calibration(): Raw OOF (final params) vs in-fold sigmoid / isotonic... -------
def stage_calibration(ds, final, models, std_oof=None):
    """Raw OOF (final params) vs in-fold sigmoid / isotonic calibration; writes CSV + reliability figure.
    The figure shows each model's raw curve, or its isotonic-calibrated curve when raw ECE > 0.05
    (class-weighted models, whose raw risks are inflated)."""
    std_oof = dict(std_oof or {})
    cal_rows, curves = [], []
    for m in models:
        if m not in std_oof:
            std_oof[m], _, _ = grouped_cv(make_pipeline(m, list(ds.X.columns), **final[m]), ds.X, ds.y, ds.groups)
        variants = [("raw", std_oof[m], None)]
        for method in ("sigmoid", "isotonic"):
            oof, pf = calibrated_cv(m, final[m], ds, method)
            variants.append((method, oof, pf))
        raw_ece = calib_stats(ds.y, std_oof[m])["ece"]
        for vname, oof, pf in variants:
            cs = calib_stats(ds.y, oof)
            row = {"model": m, "calibration": vname, "params": json.dumps(final[m]), **cs, **metrics(ds.y, oof)}
            if pf is not None:
                row.update({f"fold_{k}": v for k, v in summarize(pf.drop(columns="prevalence")).items()})
            cal_rows.append(row)
            if (vname == "raw" and raw_ece <= 0.05) or (vname == "isotonic" and raw_ece > 0.05):
                pt, pp = calibration_curve(ds.y, oof, n_bins=10, strategy="quantile")
                tag = "" if vname == "raw" else " (class-weighted) + in-fold isotonic"
                curves.append({"label": f"{LABEL[m]}{tag}", "prob_true": pt, "prob_pred": pp,
                               "ece": cs["ece"], "slope": cs["calib_slope"]})
    cal = pd.DataFrame(cal_rows)
    cal.to_csv(R / "model_calibration.csv", index=False)
    plot_calibration(curves, R / "model_calibration.png")
    print(cal[["model", "calibration", "auroc", "auprc", "brier", "ece", "calib_slope", "calib_intercept"]].round(4).to_string(index=False))


# ---- Function stage_analysis() -------------------------------------------------------------------
# ----------------------------------------------------------------------------- stage: analysis
def stage_analysis(ds):
    t0 = time.time()
    final = {k: v["params"] for k, v in json.loads((CACHE / "final_params.json").read_text()).items()}
    nested = {m: pd.read_csv(CACHE / f"nested_{m}.csv") for m in MODELS}
    oofs = {m: pd.read_parquet(CACHE / f"nested_oof_{m}.parquet")["oof"].to_numpy() for m in MODELS}

    # 1. comparison table (nested outer folds)
    comp = []
    for m in MODELS:
        s = summarize(nested[m].drop(columns=["model", "params", "inner_auroc", "seconds", "prevalence"]))
        lo, hi = cluster_bootstrap_ci(ds.y, oofs[m], ds.groups, n=1000)
        pooled = metrics(ds.y, oofs[m])
        comp.append({"model": m, "label": LABEL[m], **s,
                     "pooled_oof_auroc": pooled["auroc"], "pooled_auroc_ci_lo": lo, "pooled_auroc_ci_hi": hi,
                     "pooled_oof_auprc": pooled["auprc"],
                     "pooled_weighted_auroc": roc_auc_score(ds.y, oofs[m], sample_weight=ds.weights),
                     "nested_seconds": float(nested[m]["seconds"].iloc[0]),
                     "final_params": json.dumps(final[m])})
    comp = pd.DataFrame(comp).sort_values("auroc", ascending=False).reset_index(drop=True)
    comp.to_csv(R / "model_comparison.csv", index=False)
    pd.concat(nested.values()).to_csv(R / "model_nested_folds.csv", index=False)
    print(comp[["model", "auroc", "auroc_sd", "auprc", "brier", "auroc_weighted"]].round(4).to_string(index=False))

    best = comp.model.iloc[0]
    best_alt = comp[comp.model != "lr"].model.iloc[0]          # best non-LR model
    gap = float(comp.set_index("model").auroc[best_alt] - comp.set_index("model").auroc["lr"])
    chosen = "lr" if (best == "lr" or gap <= LR_TIE) else best_alt
    top2 = list(comp.model.iloc[:2])
    print("best", best, "best non-LR", best_alt, "gap", round(gap, 4), "chosen", chosen)

    # 2. paired comparison best non-LR vs LR (same outer folds)
    fa, fl = nested[best_alt].set_index("fold"), nested["lr"].set_index("fold")
    d = (fa[["auroc", "auprc", "brier"]] - fl[["auroc", "auprc", "brier"]]).add_suffix("_diff").reset_index()
    diff, lo, hi = paired_auc_diff(ds.y, oofs[best_alt], oofs["lr"], ds.groups)
    paired = {"model": best_alt, "vs": "lr", "folds_better": int((d.auroc_diff > 0).sum()),
              "mean_fold_auroc_diff": float(d.auroc_diff.mean()), "sd_fold_auroc_diff": float(d.auroc_diff.std()),
              "pooled_oof_auroc_diff": float(diff), "boot_ci_lo": lo, "boot_ci_hi": hi}
    d.to_csv(R / "model_paired_folds.csv", index=False)
    print(d.round(4).to_string(index=False)); print(paired)

    # 3. class imbalance for top-2 models (final params, fixed; outer grouped CV)
    imb, std_oof = [], {}
    for m in top2:
        for wname, params in [("none", unweighted(final[m])), ("balanced", balanced(m, final[m], ds.y))]:
            oof, _, pf = grouped_cv(make_pipeline(m, list(ds.X.columns), **params), ds.X, ds.y, ds.groups, ds.weights)
            if (wname == "balanced") == is_weighted(final[m]):
                std_oof[m] = oof   # the variant matching the tuned final params
            imb.append({"model": m, "weighting": wname, **summarize(pf.drop(columns="prevalence")),
                        **calib_stats(ds.y, oof)})
    imb = pd.DataFrame(imb)
    imb.to_csv(R / "model_imbalance.csv", index=False)
    print(imb[["model", "weighting", "auroc", "auprc", "brier", "ece", "calib_slope", "mean_pred"]].round(4).to_string(index=False))

    # 4. calibration: raw vs in-fold isotonic/sigmoid for top-2 + the chosen model
    stage_calibration(ds, final, list(dict.fromkeys(top2 + [chosen])), std_oof)

    # 5a. cross-panel: params re-tuned on the training panel only (no peeking at the test panel)
    gen_models = ["lr"] + [m for m in comp.model if m != "lr"][:2]
    panels = {p: get_dataset(panel=p) for p in (24, 25)}
    cross = []
    for m in gen_models:
        for a, b in [(24, 25), (25, 24)]:
            tr, te = panels[a], panels[b]
            ck = CACHE / f"cross_{m}_{a}to{b}.json"   # per-cell checkpoint (tuning on a panel is the slow part)
            if ck.exists():
                cross.append(json.loads(ck.read_text()))
                continue
            params, inner = tune(m, tr.X, tr.y, tr.groups)
            p = fit_predict(m, params, tr.X, tr.y, te.X)
            lo_, hi_ = cluster_bootstrap_ci(te.y, p, te.groups, n=500)
            cross.append({"model": m, "train_panel": a, "test_panel": b, "n_train": len(tr), "n_test": len(te),
                          "test_prevalence": float(te.y.mean()), **metrics(te.y, p),
                          "auroc_ci_lo": lo_, "auroc_ci_hi": hi_,
                          "auroc_weighted": roc_auc_score(te.y, p, sample_weight=te.weights),
                          "inner_auroc_train_panel": inner, **calib_stats(te.y, p), "params": json.dumps(params)})
            ck.write_text(json.dumps(cross[-1]))
            print(f"  cross {m} {a}->{b}: AUROC {cross[-1]['auroc']:.4f}", flush=True)
    cross = pd.DataFrame(cross).drop(columns=["prevalence"])
    cross.to_csv(R / "model_cross_panel.csv", index=False)

    # 5b. within-panel grouped CV (pooled-tuned final params, fixed)
    per = []
    for m in gen_models:
        for pnl, pds in panels.items():
            oof, _, pf = grouped_cv(make_pipeline(m, list(pds.X.columns), **final[m]), pds.X, pds.y, pds.groups, pds.weights)
            per.append({"model": m, "panel": pnl, "outcome_year": {24: 2020, 25: 2021}[pnl], "n": len(pds),
                        "positives": int(pds.y.sum()), **summarize(pf), "pooled_oof_auroc": roc_auc_score(pds.y, oof)})
    per = pd.DataFrame(per)
    per.to_csv(R / "model_per_panel.csv", index=False)
    print(cross[["model", "train_panel", "test_panel", "auroc", "auprc", "brier", "ece"]].round(4).to_string(index=False))
    print(per[["model", "panel", "auroc", "auroc_sd", "auprc", "brier"]].round(4).to_string(index=False))

    # 6. operating points for the chosen model (standard grouped CV with final params = artifact OOF)
    ch_oof, _, _ = grouped_cv(make_pipeline(chosen, list(ds.X.columns), **final[chosen]), ds.X, ds.y, ds.groups, ds.weights)
    thr = threshold_table(ds.y, ch_oof, flag_rates=(0.05, 0.10, 0.15, 0.20, 0.30)).assign(model=chosen)
    thr["true_positives"] = (thr.sensitivity * ds.y.sum()).round().astype(int)
    thr["flagged_per_1000"] = (thr.flag_rate * 1000).round().astype(int)
    thr["cases_found_per_1000"] = (thr.ppv * thr.flag_rate * 1000).round(1)
    thr["reviews_per_case_found"] = 1 / thr.ppv
    thr.to_csv(R / "model_thresholds.csv", index=False)
    print(thr.round(3).to_string(index=False))

    decision = {"best_model": best, "best_non_lr": best_alt, "gap_vs_lr": gap, "tie_margin": LR_TIE,
                "chosen": chosen, "chosen_params": final[chosen], "paired": paired, "top2": top2,
                "analysis_seconds": round(time.time() - t0, 1)}
    (R / "model_decision.json").write_text(json.dumps(decision, indent=2))
    print(json.dumps(decision, indent=2))


# ---- Function _f() -------------------------------------------------------------------------------
# ----------------------------------------------------------------------------- stage: report
def _f(x, d=3):
    return f"{x:.{d}f}"


# ---- Function md_table() -------------------------------------------------------------------------
def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.astype(object).itertuples(index=False):   # object dtype keeps ints as ints
        out.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(out)


# ---- Function stage_report() ---------------------------------------------------------------------
def stage_report(notes=""):
    comp = pd.read_csv(R / "model_comparison.csv")
    dec = json.loads((R / "model_decision.json").read_text())
    imb = pd.read_csv(R / "model_imbalance.csv")
    cal = pd.read_csv(R / "model_calibration.csv")
    cross = pd.read_csv(R / "model_cross_panel.csv")
    per = pd.read_csv(R / "model_per_panel.csv")
    thr = pd.read_csv(R / "model_thresholds.csv")
    pf = pd.read_csv(R / "model_paired_folds.csv")
    timing = json.loads((CACHE / "final_params.json").read_text())

    t1 = pd.DataFrame({
        "Model": comp.label,
        "AUROC (mean ± sd)": [f"{_f(a, 4)} ± {_f(b, 4)}" for a, b in zip(comp.auroc, comp.auroc_sd)],
        "AUPRC": [f"{_f(a, 4)} ± {_f(b, 4)}" for a, b in zip(comp.auprc, comp.auprc_sd)],
        "Brier": [f"{_f(a, 4)} ± {_f(b, 4)}" for a, b in zip(comp.brier, comp.brier_sd)],
        "Weighted AUROC": [f"{_f(a, 4)} ± {_f(b, 4)}" for a, b in zip(comp.auroc_weighted, comp.auroc_weighted_sd)],
        "Pooled OOF AUROC [95% CI]": [f"{_f(a, 4)} [{_f(b)}–{_f(c)}]" for a, b, c in
                                      zip(comp.pooled_oof_auroc, comp.pooled_auroc_ci_lo, comp.pooled_auroc_ci_hi)],
        "Nested runtime (s)": comp.nested_seconds.round(0).astype(int),
    })
    p = dec["paired"]
    t2 = pf.round(4).astype({"fold": int})
    t3 = imb[["model", "weighting", "auroc", "auprc", "brier", "ece", "calib_slope", "mean_pred"]].round(4)
    t4 = cal[["model", "calibration", "auroc", "auprc", "brier", "ece", "calib_slope", "calib_intercept"]].round(4)
    t5 = cross[["model", "train_panel", "test_panel", "auroc", "auroc_ci_lo", "auroc_ci_hi", "auprc", "brier",
                "test_prevalence", "ece", "calib_slope"]].round(4)
    t6 = per[["model", "panel", "outcome_year", "n", "positives", "auroc", "auroc_sd", "auprc", "brier"]].round(4)
    t7 = thr[["flag_rate", "threshold", "flagged", "true_positives", "sensitivity", "ppv", "specificity", "lift",
              "reviews_per_case_found"]].round(3).astype({"flagged": int, "true_positives": int})
    lines = [
        "# CARE-Lens model selection",
        "",
        "Generated by `src/experiments/model_selection.py report`; every number below is read from the CSVs in "
        "`reports/results/` produced by the same script. Outcome: `CARE_GAP_Y2` (8.7% positive), 15,382 persons, "
        f"7,358 households, {len(C.MAIN_FEATURES)} `MAIN_FEATURES` (no communication items; includes the lead's "
        "AGE_CHILD / AGE_65PLUS fix, children's HIBPDXY1 filled with 0).",
        "",
        "## 1. How models were compared",
        "- Outer loop: the project's household-grouped `fold_ids` (StratifiedGroupKFold, 5 folds, seed 42) — the "
        "same folds as the baseline and the model zoo.",
        "- Inner loop (nested): StratifiedGroupKFold(3) on households of the outer-training part only. LR: C grid "
        f"{LR_GRID}. RF: grid over min_samples_leaf × max_features × class_weight (None / balanced_subsample), "
        f"400 trees. LightGBM / XGBoost / CatBoost: Optuna TPE (seed 42) with median pruning, {TRIALS} trials. "
        "The outer test fold never influences any hyperparameter, so the outer metrics are honest estimates of "
        "the whole tuning-plus-fitting procedure.",
        "- Final hyperparameters per model: the same inner search re-run on all rows (used for the imbalance, "
        "calibration, within-panel and threshold analyses and for the final artifact).",
        "- Pipeline version: current carelens preprocessing (signed-log1p counts/income, missing indicators only "
        "for features missing in >=1% of people). LR and RF were fully re-searched under it. For LightGBM / "
        "XGBoost / CatBoost the per-fold hyperparameters from the earlier nested search (same folds, same 32 "
        "features, previous preprocessing) were reused and every outer fold was refit and re-scored with the "
        "current pipeline; tree models are invariant to the monotone log transform, so only the indicator "
        "change affects them.",
        "",
        "## 2. Comparison (nested grouped CV, outer folds)",
        md_table(t1),
        "",
        "Weighted AUROC uses the MEPS `LONGWT` survey weight. The pooled CI is a household cluster bootstrap "
        "(1,000 resamples) of the pooled out-of-fold predictions.",
        "",
        "The lead's 52-configuration model zoo (`reports/results/model_zoo.csv`, same folds) reports RF (balanced) "
        "0.820, stacking 0.820, LR C=0.1 0.813. Those numbers pick the best of 52 configurations on the very folds "
        "they are scored on (no nested tuning), so the top of that list carries a selection optimism; the nested "
        "numbers above are the ones used for the decision. Stacking/voting ensembles matched RF within 0.001 "
        "AUROC in the zoo while being 3–4 models deep, so they were not carried forward.",
        "",
        f"## 3. Paired comparison: {LABEL[p['model']]} vs logistic regression (same outer folds)",
        md_table(t2),
        "",
        f"- {LABEL[p['model']]} beats LR in {p['folds_better']}/5 folds; mean fold-wise AUROC difference "
        f"{_f(p['mean_fold_auroc_diff'], 4)} (sd {_f(p['sd_fold_auroc_diff'], 4)}).",
        f"- Pooled OOF AUROC difference {_f(p['pooled_oof_auroc_diff'], 4)}, paired household cluster-bootstrap "
        f"95% CI [{_f(p['boot_ci_lo'], 4)}, {_f(p['boot_ci_hi'], 4)}].",
        "",
        "## 4. Class imbalance (final params, grouped CV)",
        md_table(t3),
        "",
        "## 5. Calibration (10 quantile bins on OOF; calibrators fit inside each outer-training fold with grouped "
        "inner splits)",
        md_table(t4),
        "",
        "![calibration](model_calibration.png)",
        "",
        "ECE = expected calibration error over 10 quantile bins; slope 1 / intercept 0 = perfect.",
        "",
        "## 6. Generalization",
        "### 6a. Cross-panel (train one panel, test the other; hyperparameters re-tuned on the training panel only)",
        md_table(t5),
        "",
        "Panel 24 outcome year = 2020, Panel 25 outcome year = 2021. Test sets are new people from a different "
        "calendar year (P24→P25 is a true forward-in-time test).",
        "",
        "### 6b. Grouped CV within each panel (pooled final params, fixed)",
        md_table(t6),
        "",
        f"## 7. Operating point ({LABEL[dec['chosen']]}, grouped-CV OOF)",
        md_table(t7),
        "",
        "## 8. Decision",
        f"- Best nested AUROC: {LABEL[dec['best_model']]}; best non-LR: {LABEL[dec['best_non_lr']]}, "
        f"{_f(dec['gap_vs_lr'], 4)} AUROC above LR (tie margin {dec['tie_margin']}).",
        f"- **Chosen: {LABEL[dec['chosen']]}, params {json.dumps(dec['chosen_params'])}.**",
        notes,
        "",
        "## 9. Runtime",
        "Nested CV seconds per model are in the table above; full-data tuning seconds: "
        + ", ".join(f"{LABEL[k]} {v['seconds']}" for k, v in timing.items())
        + f"; analysis stage {dec['analysis_seconds']} s. Thread budget n_jobs/thread_count = 4.",
    ]
    (R / "model_selection.md").write_text("\n".join(lines), encoding="utf8")


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    ds = get_dataset()
    T = time.time()
    if stage == "refresh":   # after the prep2 foundation change: boosting refit, LR/RF fully re-tuned
        stage_refit_boost(ds)
    if stage in ("nested", "all", "refresh"):
        stage_nested(ds)
    if stage in ("tune", "all", "refresh"):
        stage_tune(ds)
    if stage in ("analysis", "all", "refresh"):
        stage_analysis(ds)
    if stage == "calibration":   # re-run only the calibration block from cached decision/params
        dec = json.loads((R / "model_decision.json").read_text())
        fin = {k: v["params"] for k, v in json.loads((CACHE / "final_params.json").read_text()).items()}
        stage_calibration(ds, fin, list(dict.fromkeys(dec["top2"] + [dec["chosen"]])))
    if stage in ("opcompare", "calibration", "all", "refresh"):   # like-for-like operating points on nested OOF
        rows = []
        for m in ("lr", json.loads((R / "model_decision.json").read_text())["best_non_lr"]):
            o = pd.read_parquet(CACHE / f"nested_oof_{m}.parquet")["oof"].to_numpy()
            t = threshold_table(ds.y, o).assign(model=m)
            t["true_positives"] = (t.sensitivity * ds.y.sum()).round().astype(int)
            rows.append(t)
        pd.concat(rows).to_csv(R / "model_thresholds_nested_compare.csv", index=False)
        print(pd.concat(rows).round(3).to_string(index=False))
    if stage in ("report", "all", "refresh"):
        nf = CACHE / "decision_notes.md"   # senior-judgment rationale, written after reviewing the analysis
        stage_report(nf.read_text(encoding="utf8") if nf.exists() else "")
    print(f"stage {stage} total {time.time() - T:.0f}s")


####################################################################################################
# SECTION 19: 7. Train the care-gap model
# FILE: src/train_final.py
#
# WHAT THIS CODE IS FOR:
#   Step 7. Trains the chosen care-gap model (secondary output) and saves the model, its metadata
#   and out-of-fold predictions.
####################################################################################################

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


# ---- Function main(): runs this file's work from start to finish ---------------------------------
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


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    main()


####################################################################################################
# SECTION 20: 8. Explain the care-gap model
# FILE: src/explain_model.py
#
# WHAT THIS CODE IS FOR:
#   Step 8. SHAP explanations for the care-gap model: global importance and each patient's top
#   drivers.
####################################################################################################

"""Explain whatever model is in artifacts/model.joblib (re-runnable after the model is replaced).

    python src/explain_model.py            # full run: all persons, tables, figures, sanity report
    python src/explain_model.py --model PATH --out DIR   # explain another fitted pipeline into DIR (testing)

Writes
    artifacts/shap_values.parquet          DUPERSID + one SHAP column per original feature + base_value
    artifacts/patient_drivers.parquet      top-5 drivers per person (contract: carelens.explain.DRIVER_COLUMNS)
    reports/results/shap_global_importance.csv, shap_signal_importance.csv
    reports/results/shap_global_bar.png, shap_beeswarm.png, shap_signal_importance.png
    reports/results/explain.md             method, sanity checks, spot-checked patients
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from carelens import config as C
from carelens import explain as E
from carelens.data import get_dataset

# reference palette (dataviz skill, light mode)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SIGNAL_COLORS = {"medication": "#2a78d6", "appointments": "#eb6834", "patient_reported": "#1baf7a",
                 "context": "#eda100", "communication": "#e87ba4"}
DIVERGING = ["#1c5cab", "#86b6ef", "#c9c8c4", "#f09a99", "#c13131"]


# ---- Function _style() ---------------------------------------------------------------------------
def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


UNITS = "log-odds"


# ---- Function fig_global_bar() -------------------------------------------------------------------
def fig_global_bar(gi, path, top=15):
    d = gi.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6.2), facecolor=SURFACE)
    _style(ax)
    bars = ax.barh(range(len(d)), d.mean_abs_shap, color=[SIGNAL_COLORS[s] for s in d.signal], height=0.7,
                   edgecolor=SURFACE, linewidth=2)
    for b, dem in zip(bars, d.demographic):
        if dem:
            b.set_hatch("////")
    ax.set_yticks(range(len(d)), [f"{f}  {lab[:38]}" + ("  [demog.]" if dem else "")
                                  for f, lab, dem in zip(d.feature, d.label, d.demographic)], color=INK,
                  fontsize=8.5)
    for i, v in enumerate(d.mean_abs_shap):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8, color=INK2)
    ax.set_xlabel(f"Mean |SHAP| ({UNITS} of care gap)", color=INK2)
    ax.set_title(f"Global feature importance (top {top})", loc="left", color=INK, fontsize=12, pad=18)
    ax.text(0, 1.008, "Hatched = demographic (in the model; never shown as a patient driver)", transform=ax.transAxes,
            fontsize=8.5, color=INK2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SIGNAL_COLORS[s]) for s in SIGNAL_COLORS if s in set(gi.signal)]
    ax.legend(handles, [C.SIGNAL_LABELS[s] for s in SIGNAL_COLORS if s in set(gi.signal)], frameon=False,
              loc="lower right", fontsize=8.5, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ---- Function fig_signal() -----------------------------------------------------------------------
def fig_signal(si, path):
    d = si.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.2), facecolor=SURFACE)
    _style(ax)
    ax.barh(range(len(d)), d.share, color=[SIGNAL_COLORS[s] for s in d.signal], height=0.6,
            edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(range(len(d)), [C.SIGNAL_LABELS[s] for s in d.signal], color=INK)
    for i, (v, n) in enumerate(zip(d.share, d.n_features)):
        ax.text(v, i, f" {v:.0%}  ({n} features)", va="center", fontsize=8.5, color=INK2)
    ax.set_xlim(0, max(d.share) * 1.3)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of total mean |SHAP| (sum over the signal's features)", color=INK2)
    ax.set_title("Importance by signal", loc="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ---- Function fig_beeswarm(): Beeswarm-style strip: x = SHAP, colour = within-feature percentile... ----
def fig_beeswarm(shap_df, X, gi, path, top=15, seed=C.SEED):
    """Beeswarm-style strip: x = SHAP, colour = within-feature percentile of the raw value (grey = missing)."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    feats = list(gi.feature.head(top))[::-1]
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(8.5, 6.8), facecolor=SURFACE)
    _style(ax)
    ax.axvline(0, color=INK2, lw=0.8)
    for i, f in enumerate(feats):
        s = shap_df[f].to_numpy()
        v = X[f].to_numpy(float)
        miss = np.isnan(v)
        pct = pd.Series(v).rank(pct=True).to_numpy()
        # vertical jitter proportional to local density (cheap beeswarm)
        hist, edges = np.histogram(s, bins=60)
        dens = hist[np.clip(np.digitize(s, edges) - 1, 0, 59)] / max(hist.max(), 1)
        y = i + rng.uniform(-1, 1, len(s)) * 0.38 * np.sqrt(dens)
        ax.scatter(s[miss], y[miss], s=3, color="#8f8e8a", alpha=0.5, lw=0, rasterized=True)
        ax.scatter(s[~miss], y[~miss], s=3, c=pct[~miss], cmap=cmap, vmin=0, vmax=1, alpha=0.7, lw=0,
                   rasterized=True)
    ax.set_yticks(range(len(feats)), feats, color=INK, fontsize=8.5)
    ax.set_xlabel(f"SHAP value ({UNITS}; > 0 raises care-gap risk)", color=INK2)
    ax.set_title(f"Per-person SHAP values, top {top} features", loc="left", color=INK, fontsize=12)
    sm = plt.cm.ScalarMappable(cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.01)
    cb.set_ticks([0, 1], labels=["low", "high"])
    cb.set_label("Feature value (percentile); grey = missing", color=INK2, fontsize=8)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ---- Function md_table() -------------------------------------------------------------------------
def md_table(df, floatfmt=".4f"):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:{floatfmt}}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


# ---- Function main(): runs this file's work from start to finish ---------------------------------
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(C.ARTIFACTS / "model.joblib"))
    ap.add_argument("--out", default=None, help="write ALL outputs here instead of artifacts/ + reports/results/")
    args = ap.parse_args()
    art = res = C.ARTIFACTS
    res = C.RESULTS
    if args.out:
        art = res = Path(args.out)
        art.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    meta = json.loads((C.ARTIFACTS / "model_meta.json").read_text())
    if args.model != str(C.ARTIFACTS / "model.joblib"):
        meta = {"model": Path(args.model).stem}
    pipe = joblib.load(args.model)
    fitted = list(pipe.named_steps["prep"].feature_names_in_)
    features = list(meta.get("features") or fitted)          # model_meta.json is the source of truth
    if features != fitted:
        raise SystemExit(f"model_meta.json features ({len(features)}) != fitted pipeline features ({len(fitted)}); "
                         "re-save the model and its meta together")
    ds = get_dataset(features)
    X, ids = ds.X, ds.meta[C.ID].to_numpy()
    print(f"model={meta['model']} ({type(pipe.named_steps['model']).__name__}), n={len(X)}, p={len(features)}")

    ex = E.explain_pipeline(pipe, X)
    S = ex.values
    print(f"{ex.method}: {ex.seconds:.1f}s, units={ex.units}")
    global UNITS
    UNITS = ex.units

    # ---- additivity ------------------------------------------------------------------------
    recon = S.sum(axis=1).to_numpy() + ex.base_value
    err = np.abs(recon - ex.model_output)
    rng = np.random.default_rng(C.SEED)
    samp = rng.choice(len(X), 1000, replace=False)
    p_model = pipe.predict_proba(X)[:, 1]
    to_prob = (lambda z: 1 / (1 + np.exp(-z))) if ex.units == "log-odds" else (lambda z: z)
    prob_err = np.abs(to_prob(recon) - p_model) if ex.explains_final_output else np.full(len(X), np.nan)
    add = {"max_abs_err_all": float(err.max()), "mean_abs_err_all": float(err.mean()),
           "max_abs_err_sample1000": float(err[samp].max()),
           "max_abs_err_vs_predict_proba": float(prob_err.max())}
    if not ex.explains_final_output:   # calibrated: SHAP explains the base-model output; check rank agreement
        from scipy.stats import spearmanr
        add["spearman_base_output_vs_final_proba"] = float(spearmanr(ex.model_output, p_model)[0])
    print("additivity:", add)

    # ---- artifacts -------------------------------------------------------------------------
    sv = S.copy()
    sv.insert(0, C.ID, ids)
    sv["base_value"] = ex.base_value
    sv.to_parquet(art / "shap_values.parquet", index=False)

    drivers = E.top_drivers(S, X, ids, k=5)
    drivers.to_parquet(art / "patient_drivers.parquet", index=False)

    # ---- global & signal importance ---------------------------------------------------------
    mabs = S.abs().mean()
    gi = pd.DataFrame({"feature": mabs.index, "label": [C.DESCRIPTIONS[f] for f in mabs.index],
                       "signal": [C.signal_of(f) for f in mabs.index], "mean_abs_shap": mabs.values,
                       "mean_shap": S.mean().values,
                       "corr_value_shap": [X[f].corr(S[f]) if S[f].std() > 0 and X[f].std() > 0 else np.nan
                                           for f in mabs.index]})
    gi = gi.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    gi.insert(0, "rank", np.arange(1, len(gi) + 1))
    gi["share"] = gi.mean_abs_shap / gi.mean_abs_shap.sum()
    gi["demographic"] = gi.feature.isin(E.DEMOGRAPHIC_FEATURES)
    freq = drivers.groupby("feature").agg(n_top5=("DUPERSID", "size"),
                                          n_rank1=("rank", lambda r: int((r == 1).sum())),
                                          pct_raises=("direction", lambda d: float((d == "raises risk").mean())))
    gi = gi.merge(freq, left_on="feature", right_index=True, how="left")
    gi[["n_top5", "n_rank1"]] = gi[["n_top5", "n_rank1"]].fillna(0).astype(int)
    gi["pct_persons_top5"] = gi.n_top5 / len(X)
    gi.to_csv(res / "shap_global_importance.csv", index=False)

    sig_of = {f: C.signal_of(f) for f in features}
    per_person_sig = S.abs().T.groupby(sig_of).sum().T          # person x signal sum |SHAP|
    si = (gi.groupby("signal").agg(sum_mean_abs_shap=("mean_abs_shap", "sum"), n_features=("feature", "size"))
          .reset_index())
    si["share"] = si.sum_mean_abs_shap / si.sum_mean_abs_shap.sum()
    si["mean_abs_per_feature"] = si.sum_mean_abs_shap / si.n_features
    si["pct_top1_driver"] = si.signal.map(drivers[drivers["rank"] == 1].signal.value_counts(normalize=True)).fillna(0)
    si["pct_in_top5_drivers"] = si.signal.map(drivers.signal.value_counts(normalize=True)).fillna(0)
    si["signal_label"] = si.signal.map(C.SIGNAL_LABELS)
    si = si.sort_values("share", ascending=False).reset_index(drop=True)
    si.to_csv(res / "shap_signal_importance.csv", index=False)

    fig_global_bar(gi, res / "shap_global_bar.png")
    fig_beeswarm(S, X, gi, res / "shap_beeswarm.png")
    fig_signal(si, res / "shap_signal_importance.png")

    # ---- contract checks --------------------------------------------------------------------
    checks = {
        "persons": int(drivers[C.ID].nunique()),
        "rows": len(drivers),
        "columns_ok": list(drivers.columns) == E.DRIVER_COLUMNS,
        "ranks_1_to_5_each": bool((drivers.groupby(C.ID)["rank"].apply(lambda r: sorted(r) == [1, 2, 3, 4, 5])).all()),
        "abs_shap_non_increasing": bool((drivers.assign(a=drivers.shap.abs()).groupby(C.ID).a
                                         .apply(lambda a: (np.diff(a.to_numpy()) <= 1e-12).all())).all()),
        "direction_matches_sign": bool(((drivers.shap > 0) == (drivers.direction == "raises risk")).all()),
        "signals_valid": bool(drivers.signal.isin(list(C.SIGNAL_LABELS)).all()),
        "value_text_nonempty": bool(drivers.value_text.str.len().gt(0).all()),
        "no_code_fallback_text": int(drivers.value_text.str.contains(": code ").sum()),
        "missing_values_in_drivers": int(drivers.value_raw.isna().sum()),
        "no_demographic_drivers": not bool(drivers.feature.isin(E.DEMOGRAPHIC_FEATURES).any()),
        "demographic_total_matches": bool(np.allclose(
            drivers.groupby(C.ID).demographic_shap_total.first().reindex(ids).to_numpy(),
            S[[f for f in features if f in E.DEMOGRAPHIC_FEATURES]].sum(axis=1).to_numpy())),
    }
    print("contract:", checks)

    # ---- spot checks ------------------------------------------------------------------------
    order = np.argsort(-p_model)
    picks = [("High risk #1", order[0]), ("High risk #2", order[1]),
             ("High risk (90th pct)", order[int(0.10 * len(order))]),
             ("Low risk (10th pct)", order[int(0.90 * len(order))]), ("Lowest risk", order[-1])]
    spot = []
    for tag, i in picks:
        pid = ids[i]
        d = drivers[drivers[C.ID] == pid]
        lines = [f"**{tag}** - DUPERSID {pid}, predicted risk {p_model[i]:.1%}, y={ds.y[i]} "
                 f"(margin {ex.model_output[i]:+.2f} = base {ex.base_value:+.2f} + sum SHAP {S.iloc[i].sum():+.2f})"]
        for _, r in d.iterrows():
            lines.append(f"  {r['rank']}. [{C.SIGNAL_LABELS[r.signal]}] "
                         f"{E.driver_sentence(r.feature, r.value_raw, r.direction)} (SHAP {r.shap:+.3f})")
        lines.append(f"  (demographics excluded from drivers; their total SHAP {d.demographic_shap_total.iloc[0]:+.3f})")
        spot.append("\n".join(lines))
        print("\n".join(lines))

    # ---- missing-value effects (rare missing indicators can carry large, unstable SHAP) -------
    mrows = []
    for f in features:
        m = X[f].isna().to_numpy()
        if m.any():
            mrows.append({"feature": f, "n_missing": int(m.sum()), "pct_missing": 100 * m.mean(),
                          "y_rate_missing": float(ds.y[m].mean()), "y_rate_observed": float(ds.y[~m].mean()),
                          "mean_shap_missing": float(S[f][m].mean()), "mean_shap_observed": float(S[f][~m].mean()),
                          "n_top5_as_missing": int(((drivers.feature == f) & drivers.value_raw.isna()).sum())})
    miss = pd.DataFrame(mrows).sort_values("n_missing")
    miss.to_csv(res / "explain_missing_effects.csv", index=False)
    flagged = miss[(miss.pct_missing < 1) & (miss.mean_shap_missing.abs() > 0.5)]

    runtime = time.time() - t0
    (art / "explain_meta.json").write_text(json.dumps({
        "model_class": type(pipe.named_steps["model"]).__name__, "method": ex.method, "units": ex.units,
        "base_value": ex.base_value, "explains_final_output": ex.explains_final_output, "notes": ex.notes,
        "additivity": add, "contract_checks": checks, "shap_seconds": round(ex.seconds, 1),
        "total_seconds": round(runtime, 1), "n": len(X), "features": features,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2, default=str))
    top10 = gi.head(10)[["rank", "feature", "label", "signal", "demographic", "mean_abs_shap", "corr_value_shap"]]
    dfreq = (gi[~gi.demographic].sort_values("n_top5", ascending=False)
             [["feature", "label", "n_top5", "pct_persons_top5", "n_rank1", "pct_raises"]])
    md = f"""# CARE-Lens explainability (SHAP)

Generated by `python src/explain_model.py` (re-run after any model change; reads `artifacts/model.joblib`).

- Model: `{meta['model']}` ({type(pipe.named_steps['model']).__name__}), n = {len(X):,} persons, {len(features)} original features
- Explainer: {ex.method}
- Units: SHAP values are in **{ex.units}** of `CARE_GAP_Y2`; base value = {ex.base_value:+.4f}
  ({'= ' + format(1 / (1 + np.exp(-ex.base_value)), '.1%') + ' risk at the base' if ex.units == 'log-odds' else ''}).
  For a person, base value + sum of the {len(features)} feature SHAP values = the model's {ex.units} output.
- Transformed columns are mapped back to original features: scaled value + missing-indicator for numeric
  features, sum of one-hot columns for categoricals. A driver for a missing value therefore means
  "the fact that this was not reported (plus the imputed median)".
- For a linear model with an independent (interventional) masker, feature SHAP = coef x (x - background mean)
  in standardised space, i.e. the contribution relative to an average person in the 500-row background.
{''.join('- Note: ' + n + chr(10) for n in ex.notes)}- Runtime: SHAP {ex.seconds:.1f}s; whole script {runtime:.1f}s.

## Sanity checks

| check | result |
|---|---|
| Additivity, max abs error (all {len(X):,} rows, {ex.units}) | {add['max_abs_err_all']:.2e} |
| Additivity, mean abs error (all rows) | {add['mean_abs_err_all']:.2e} |
| Additivity, max abs error (random 1,000 rows) | {add['max_abs_err_sample1000']:.2e} |
| Reconstructed probability vs `pipeline.predict_proba`, max abs error | {format(add['max_abs_err_vs_predict_proba'], '.2e') if ex.explains_final_output else 'n/a: SHAP explains the pre-calibration base model; Spearman(base output, final probability) = ' + format(add['spearman_base_output_vs_final_proba'], '.4f')} |
""" + "\n".join(f"| Drivers contract: {k} | {v} |" for k, v in checks.items()) + f"""

## Global top-10 drivers (mean |SHAP|)

`corr_value_shap` = correlation between the raw feature value and its SHAP value (sign = direction of effect;
NaN-safe, computed on non-missing values).

{md_table(top10)}

## Per-patient drivers: demographic exclusion and frequencies

`patient_drivers.parquet` ranks the top 5 drivers per person among NON-demographic features only.
Excluded (`explain.DEMOGRAPHIC_FEATURES`): {', '.join(E.DEMOGRAPHIC_FEATURES)}. Why: they are not actionable
for a clinician, and being relative to the population average they swamp everyone's list (AGE_CHILD="Adult"
was a top-5 driver for 15,017 of 15,382 people); a review note must also never present race, sex or similar as a
reason. They remain in the model, in `shap_values.parquet` and in the global importance table (`demographic`
column); each person's summed demographic SHAP is in the extra column `demographic_shap_total`, so the drivers
plus that total plus the remaining small contributions still add up to the model output.
SES, insurance, education, income and HIBPDXY1 remain eligible.

How often each eligible feature appears in a person's top 5 (n = {len(X):,}):

{md_table(dfreq.round(3), floatfmt=".3f")}

## Signal importance

{md_table(si[['signal_label', 'n_features', 'sum_mean_abs_shap', 'share', 'mean_abs_per_feature', 'pct_top1_driver', 'pct_in_top5_drivers']])}

## Missing-value effects

A missing value contributes through the imputed median and the (standardised) missing indicator. For
features that are almost never missing the standardised indicator is huge (z ~ 1/sqrt(p)), so the few
non-responders get large SHAP values that rest on a handful of people. These are faithful to the model
but NOT clinically meaningful; treat a top driver whose value is "Not reported" for a rarely-missing item
with caution. Flagged (<1% missing and |mean SHAP when missing| > 0.5 log-odds):
{', '.join(f"{r.feature} (n={r.n_missing}, {r.mean_shap_missing:+.2f})" for r in flagged.itertuples()) or 'none'}.
Fix belongs in the pipeline (e.g. no missing indicator / no scaling of indicators for <1% missing items).

{md_table(miss.round(3), floatfmt=".3f")}

## Explainer coverage (tested 2026-10-09 on test fits of each model type, outputs written to a scratch dir)

| model in Pipeline "model" step | explainer used | units | SHAP time (15,382 rows) | max additivity error |
|---|---|---|---|---|
| LogisticRegression | LinearExplainer, 500-row background | log-odds | ~1 s | 2e-15 |
| LGBMClassifier (300 trees) | TreeExplainer, path-dependent | log-odds | 3.8 s | 1e-14 |
| XGBClassifier (300 trees) | TreeExplainer, path-dependent | log-odds | 3.0 s | 6e-6 (float32) |
| CatBoostClassifier (300 it.) | TreeExplainer, path-dependent | log-odds | 1.7 s | 1e-14 |
| RandomForest (500 trees, leaf 10, balanced) | TreeExplainer, path-dependent, 4 processes | probability | 910 s | 3e-13 |
| CalibratedClassifierCV(RF, cv=3, isotonic) | mean of 3 base-RF TreeExplainers | probability (pre-calibration) | 614 s | 5e-14 vs base output |
| VotingClassifier (soft: LR+LGBM+RF) | generic permutation SHAP, 25 bg rows | log-odds | 347 s | 2e-15 |
| StackingClassifier (LGBM+RF -> LR) | generic permutation SHAP, 25 bg rows | log-odds | 343 s | 5e-15 |

Generic fallback validation: on the logistic model it reproduces exact linear SHAP to 9e-16. Its Monte-Carlo
noise matters for ranking: with 25 background rows, two seeds agreed on the rank-1 driver for 67% of persons
(top-5 overlap 76%, SHAP correlation 0.96) on the voting model, so the default is now 100 background rows
(`CARELENS_GENERIC_BG`, ~4x the time). Forests: exact TreeSHAP costs ~0.2 s/row single-core for 500 deep trees;
it is parallelised over `CARELENS_TREE_JOBS` (default 4) processes; `CARELENS_TREE_APPROX=1` switches to the fast
Saabas approximation (additive, not Shapley) if time is critical. RandomForest SHAP is in probability units, so
its magnitudes are not comparable with log-odds models; rankings and directions are.

## Change log

- 2026-10-09: foundation added `AGE_CHILD` and `AGE_65PLUS` and fills children's `HIBPDXY1` with 0.
  Before, HIBPDXY1 was the #1 global driver (mean |SHAP| 0.40) only because it is asked of adults:
  children were missing (SHAP -0.89, a child proxy) while adults with vs without high blood pressure differed
  little (+0.29 vs +0.26). Age group is now explicit, and HIBPDXY1 text no longer implies "adult".

## Spot checks (plain English, exactly as the agent will receive them)

""" + "\n\n".join(spot) + "\n\nFigures: `shap_global_bar.png`, `shap_beeswarm.png`, `shap_signal_importance.png`.\n"
    (res / "explain.md").write_text(md, encoding="utf-8")
    print(f"done in {runtime:.1f}s")


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    main()


####################################################################################################
# SECTION 21: 9. Train the needs-care model
# FILE: src/train_need.py
#
# WHAT THIS CODE IS FOR:
#   Step 9. Trains the needs-care model (primary output: will this person use care in year 2?) and
#   writes one combined table with both scores and the priority group per person.
####################################################################################################

"""Primary output: does this person need care in year 2? (predicted from year-1 data)

Outcome USES_CARE_Y2 = any office or outpatient visit, ER visit, hospital stay or prescription fill in year 2.
MEPS records care used, not care needed, so this is the closest measurable proxy for "needs care".
The care-gap risk (src/train_final.py) stays as the secondary output.

Same features (MAIN_FEATURES), household-grouped CV and pipeline as the care-gap model.
Writes:
  artifacts/need_model.joblib, artifacts/need_meta.json
  artifacts/patient_outputs.parquet   one row per person: needs-care prediction (primary) + care-gap risk (secondary)
  reports/results/need_model.md, reports/results/need_model_compare.csv
Usage: python src/train_need.py   (run after src/train_final.py)
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carelens import config as C  # noqa: E402
from carelens.data import get_dataset  # noqa: E402
from carelens.evaluate import cluster_bootstrap_ci, grouped_cv, metrics, summarize  # noqa: E402
from carelens.pipeline import make_pipeline  # noqa: E402

CANDIDATES = [("lr", {"C": 0.01}), ("lr", {"C": 0.1}), ("lr", {"C": 1.0}), ("lgbm", {})]


# ---- Function paired_diff_ci(): AUROC(a) - AUROC(b) with a household cluster bootstrap 95% CI ----
def paired_diff_ci(y, p_a, p_b, groups, n=1000, seed=C.SEED):
    """AUROC(a) - AUROC(b) with a household cluster bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by_g = pd.Series(np.arange(len(y))).groupby(inv).apply(np.array).to_list()
    d = []
    for _ in range(n):
        idx = np.concatenate([idx_by_g[i] for i in rng.integers(0, len(uniq), len(uniq))])
        d.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    return float(np.mean(d)), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


# ---- Function yes_no() ---------------------------------------------------------------------------
def yes_no(y, p, thr):
    pred = p >= thr
    tp, tn = int((pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    return {"threshold": round(float(thr), 4),
            "sensitivity": round(tp / int(y.sum()), 4),
            "specificity": round(tn / int((y == 0).sum()), 4),
            "ppv": round(tp / max(int(pred.sum()), 1), 4),
            "npv": round(tn / max(int((~pred).sum()), 1), 4),
            "accuracy": round(float((pred == y).mean()), 4),
            "predicted_yes_pct": round(float(pred.mean()) * 100, 1)}


# ---- Function main(): runs this file's work from start to finish ---------------------------------
def main():
    ds = get_dataset(target=C.NEED_TARGET)
    rows, oofs = [], {}
    for name, params in CANDIDATES:
        oof, folds, per_fold = grouped_cv(make_pipeline(name, list(ds.X.columns), **params),
                                          ds.X, ds.y, ds.groups, ds.weights)
        key = f"{name} {params}" if params else name
        oofs[key] = (oof, folds, per_fold, name, params)
        rows.append({"config": key, **summarize(per_fold)})
    compare = pd.DataFrame(rows).sort_values("auroc", ascending=False)

    # Prefer LR (calibrated, explainable, same family as the care-gap model) unless another model is
    # significantly better (paired bootstrap CI excludes 0).
    best_lr = compare[compare.config.str.startswith("lr")].iloc[0].config
    best_any = compare.iloc[0].config
    chosen, diff = best_lr, None
    if best_any != best_lr:
        diff = paired_diff_ci(ds.y, oofs[best_any][0], oofs[best_lr][0], ds.groups)
        if diff[1] > 0:
            chosen = best_any
    oof, folds, per_fold, name, params = oofs[chosen]

    # Cross-panel generalization (train one panel, test the other)
    cross = {}
    for tr_p, te_p in [(24, 25), (25, 24)]:
        tr, te = get_dataset(panel=tr_p, target=C.NEED_TARGET), get_dataset(panel=te_p, target=C.NEED_TARGET)
        m = make_pipeline(name, list(tr.X.columns), **params).fit(tr.X, tr.y)
        cross[f"P{tr_p}->P{te_p}"] = round(roc_auc_score(te.y, m.predict_proba(te.X)[:, 1]), 4)

    # Yes/no cut-off: maximize sensitivity + specificity (Youden J) on out-of-fold predictions
    fpr, tpr, thr = roc_curve(ds.y, oof)
    youden_thr = float(thr[np.argmax(tpr - fpr)])
    lo, hi = cluster_bootstrap_ci(ds.y, oof, ds.groups, n=500)
    pooled = metrics(ds.y, oof)

    pipe = make_pipeline(name, list(ds.X.columns), **params).fit(ds.X, ds.y)
    meta = {
        "output": "primary: needs care in year 2 (used any visit, ER, hospital stay or Rx fill)",
        "target": C.NEED_TARGET, "model": name, "params": params, "features": list(ds.X.columns),
        "cv": {**summarize(per_fold), "pooled_oof": {k: round(v, 4) for k, v in pooled.items()},
               "auroc_95ci_cluster_bootstrap": [round(lo, 4), round(hi, 4)]},
        "cross_panel_auroc": cross,
        "decision_threshold": youden_thr, "threshold_rule": "Youden J on out-of-fold predictions",
        "at_threshold": yes_no(ds.y, oof, youden_thr), "at_0.5": yes_no(ds.y, oof, 0.5),
        "n": int(len(ds)), "positives": int(ds.y.sum()),
        "weighted_rate": round(float(np.average(ds.y, weights=ds.weights)), 4),
        "best_vs_lr_auroc_diff": None if diff is None else {"config": best_any, "diff": round(diff[0], 4),
                                                           "ci": [round(diff[1], 4), round(diff[2], 4)]},
        "cv_scheme": f"StratifiedGroupKFold(n_splits={C.N_FOLDS}, groups=DUID, seed={C.SEED})",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }

    # One table, both outputs per person
    gap = pd.read_parquet(C.ARTIFACTS / "oof_predictions.parquet")
    gap_meta = json.loads((C.ARTIFACTS / "model_meta.json").read_text())
    out = ds.meta[[C.ID, C.GROUP, "PANEL"]].assign(
        needs_care_prob=oof, needs_care=(oof >= youden_thr).astype(int), needs_care_actual=ds.y)
    out = out.merge(gap[[C.ID, "risk", "y"]].rename(columns={"risk": "care_gap_risk", "y": "care_gap_actual"}),
                    on=C.ID, how="left", validate="1:1")
    out["care_gap_eligible"] = (ds.meta["AGEY1X"].to_numpy() >= C.GAP_LIST_MIN_AGE).astype(int)
    out["care_gap_flag"] = ((out.care_gap_risk >= gap_meta["threshold"]) & (out.care_gap_eligible == 1)).astype(int)
    assert out.care_gap_risk.notna().all()

    joblib.dump(pipe, C.ARTIFACTS / "need_model.joblib")
    (C.ARTIFACTS / "need_meta.json").write_text(json.dumps(meta, indent=2))
    out.to_parquet(C.ARTIFACTS / "patient_outputs.parquet", index=False)
    compare.to_csv(C.RESULTS / "need_model_compare.csv", index=False)
    write_report(meta, compare, out)
    print(json.dumps({k: meta[k] for k in ["model", "params", "cv", "cross_panel_auroc", "at_threshold",
                                           "at_0.5", "best_vs_lr_auroc_diff"]}, indent=2))
    print(compare.round(4).to_string(index=False))


# ---- Function write_report() ---------------------------------------------------------------------
def write_report(meta, compare, out):
    a, h = meta["at_threshold"], meta["at_0.5"]
    ct = pd.crosstab(out.needs_care, out.care_gap_flag)
    lines = [
        "# Primary output: needs care in year 2",
        "",
        f"*Generated by `src/train_need.py` on {meta['trained_at']}.*",
        "",
        "**Outcome.** `USES_CARE_Y2` = 1 if the person had any office or outpatient visit, ER visit, hospital stay "
        "or prescription fill in year 2. MEPS records care *used*, not care *needed*, so this is a proxy.",
        f"Rate: {meta['positives']:,} of {meta['n']:,} ({meta['positives'] / meta['n']:.1%}; "
        f"survey-weighted {meta['weighted_rate']:.1%}).",
        "",
        f"**Model.** {meta['model']} {meta['params']} on the same {len(meta['features'])} year-1 features and "
        "household-grouped 5-fold CV as the care-gap model.",
        "",
        "| Metric | Value |", "|---|---|",
        f"| AUROC (mean of folds) | {meta['cv']['auroc']:.3f} (SD {meta['cv']['auroc_sd']:.3f}) |",
        f"| AUROC 95% CI (household bootstrap) | {meta['cv']['auroc_95ci_cluster_bootstrap'][0]:.3f}"
        f"-{meta['cv']['auroc_95ci_cluster_bootstrap'][1]:.3f} |",
        f"| AUPRC | {meta['cv']['auprc']:.3f} |",
        f"| Brier | {meta['cv']['brier']:.3f} |",
        *[f"| Cross-panel AUROC {k} | {v:.3f} |" for k, v in meta["cross_panel_auroc"].items()],
        "",
        "**Yes/no decision.**",
        "",
        "| Cut-off | Sensitivity | Specificity | PPV | NPV | Accuracy | Predicted yes |", "|---|---|---|---|---|---|---|",
        f"| {a['threshold']:.3f} (Youden) | {a['sensitivity']:.3f} | {a['specificity']:.3f} | {a['ppv']:.3f} | "
        f"{a['npv']:.3f} | {a['accuracy']:.3f} | {a['predicted_yes_pct']}% |",
        f"| 0.500 | {h['sensitivity']:.3f} | {h['specificity']:.3f} | {h['ppv']:.3f} | {h['npv']:.3f} | "
        f"{h['accuracy']:.3f} | {h['predicted_yes_pct']}% |",
        "",
        "The Youden cut-off is chosen on the same out-of-fold predictions it is evaluated on, so its numbers are "
        "slightly optimistic.",
        "",
        "**Model comparison (mean fold AUROC).**", "",
        "| Config | AUROC | AUPRC | Brier |", "|---|---|---|---|",
        *[f"| {r.config} | {r.auroc:.4f} | {r.auprc:.4f} | {r.brier:.4f} |" for r in compare.itertuples()],
        "",
        "**Both outputs together** (rows: predicted needs care; columns: flagged for care-gap review, top 15%).", "",
        "| | Gap flag 0 | Gap flag 1 |", "|---|---|---|",
        *[f"| Needs care = {i} | {ct.loc[i].get(0, 0):,} | {ct.loc[i].get(1, 0):,} |" for i in ct.index],
    ]
    (C.RESULTS / "need_model.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    main()


####################################################################################################
# SECTION 22: 10. Explain the needs-care model
# FILE: src/explain_need.py
#
# WHAT THIS CODE IS FOR:
#   Step 10. Each patient's top drivers for the needs-care score (exact SHAP for logistic
#   regression).
####################################################################################################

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


# ---- Function linear_shap(): Exact SHAP (log-odds) for prep + linear model, grouped to original... ----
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


# ---- Function main(): runs this file's work from start to finish ---------------------------------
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


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    main()


####################################################################################################
# SECTION 23: 11. Signal ablation
# FILE: src/experiments/ablation.py
#
# WHAT THIS CODE IS FOR:
#   Step 11. Signal ablation: how much each signal group adds; also tests whether patient-provider
#   communication helps (it does not).
####################################################################################################

"""Signal ablation (pooled Panels 24+25) and the Panel-24 communication sub-model.

Run:  python -m src.experiments.ablation      (from the project root)
   or python src/experiments/ablation.py

Outputs (reports/results/):
  ablation_table.csv            per configuration x model: AUROC/AUPRC mean+-sd over folds, pooled OOF AUROC,
                                dAUROC vs 'all' with paired household-cluster bootstrap 95% CI
  ablation_new_cases.csv        AUROC among people with NO year-1 care/Rx gap (the "new cases" subgroup)
  communication_table.csv       Panel-24 MAIN vs MAIN+communication vs communication alone (+ responders only)
  ablation_auroc.png            bar chart with CIs
  ablation_summary.json         run metadata

Design notes
  * Every configuration within an analysis uses the SAME folds (fold_ids, seed 42, household-grouped) because
    y and groups are identical across configurations; this is asserted.
  * The bootstrap draws one set of household resamples and reuses it for every configuration and both models,
    so dAUROC CIs are paired (same people in both arms of every comparison).
  * Communication items exist only in Panel 24, so the pooled ablation has three behavioural signals
    (medication, appointments, patient_reported) + context; communication is assessed in Part B.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # .../src
from carelens import config as C  # noqa: E402
from carelens.data import get_dataset, load_analytic  # noqa: E402
from carelens.evaluate import fold_ids, grouped_cv, summarize  # noqa: E402
from carelens.pipeline import make_pipeline  # noqa: E402

N_BOOT = 1000
MODELS = {
    "lr": dict(C=0.01),  # same as the deployed model (artifacts/model_meta.json)
    "lgbm": dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=50,
                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8),
}
# OOF cache (checkpoint) so an interrupted run resumes without refitting; delete to force a refit
CACHE_PATH = C.RESULTS / "ablation_oof_cache.pkl"
CACHE = pd.read_pickle(CACHE_PATH) if CACHE_PATH.exists() else {}
PRIOR_GAP = ["DLAYCA2", "AFRDCA2", "DLAYPM2", "AFRDPM2", "DLAYDN2", "AFRDDN2"]
# Year-1 analogue of the label (label = delayed/unaffordable medical care or Rx in year 2; dental not in label)
Y1_GAP_ITEMS = ["DLAYCA2", "AFRDCA2", "DLAYPM2", "AFRDPM2"]


# ---- Function sig() ------------------------------------------------------------------------------
def sig(name):
    return [f for f in C.SIGNALS[name] if f not in C.DROPPED]


CONTEXT = [f for f in C.MAIN_FEATURES if C.signal_of(f) == "context"]
BEHAV = ["medication", "appointments", "patient_reported"]


# ---- Function pooled_configs() -------------------------------------------------------------------
def pooled_configs():
    allf = list(C.MAIN_FEATURES)
    cfg = {}
    for s in BEHAV:
        cfg[f"{s} only"] = sig(s)
    for s in BEHAV:
        cfg[f"{s} + context"] = sig(s) + CONTEXT
    cfg["context only"] = CONTEXT
    cfg["all signals, no context"] = [f for f in allf if f not in CONTEXT]
    cfg["all (MAIN_FEATURES)"] = allf
    for s in BEHAV:
        cfg[f"all minus {s}"] = [f for f in allf if f not in sig(s)]
    cfg["all minus prior-gap items"] = [f for f in allf if f not in PRIOR_GAP]
    cfg["prior-gap items only"] = PRIOR_GAP
    cfg["prior-gap items + context"] = PRIOR_GAP + CONTEXT
    return cfg


# ---- Function household_boot_indices(): List of index arrays, each a household-cluster resample.... ----
def household_boot_indices(groups, n=N_BOOT, seed=C.SEED):
    """List of index arrays, each a household-cluster resample. Shared across all comparisons (paired)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(len(uniq)))
    ends = np.append(starts[1:], len(inv))
    members = [order[a:b] for a, b in zip(starts, ends)]
    return [np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))]) for _ in range(n)]


# ---- Function auc_cols(): AUROC of every column of P (n x K) against y, via average ranks (Mann-... ----
def auc_cols(y, P):
    """AUROC of every column of P (n x K) against y, via average ranks (Mann-Whitney), vectorised."""
    r = rankdata(P, axis=0)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)


# ---- Class BootAUC(): AUROC of every OOF vector on every shared household resample (optionally... ----
class BootAUC:
    """AUROC of every OOF vector on every shared household resample (optionally within a row mask).
    Paired: all configurations/models are scored on the same resampled people."""

    def __init__(self, y, oof, boots, mask=None):
        self.keys = list(oof)
        P = np.column_stack([oof[k] for k in self.keys])
        mask = np.ones(len(y), bool) if mask is None else mask
        self.point = dict(zip(self.keys, auc_cols(y[mask], P[mask])))
        A = []
        for idx in boots:
            idx = idx[mask[idx]]
            yy = y[idx]
            if yy.min() == yy.max():
                continue
            A.append(auc_cols(yy, P[idx]))
        self.A = np.asarray(A)
        self.col = {k: i for i, k in enumerate(self.keys)}

    def ci(self, k):
        v = self.A[:, self.col[k]]
        return self.point[k], float(np.quantile(v, .025)), float(np.quantile(v, .975))

    def delta(self, ref, alt):
        d = self.A[:, self.col[alt]] - self.A[:, self.col[ref]]
        return (self.point[alt] - self.point[ref], float(np.quantile(d, .025)), float(np.quantile(d, .975)),
                float((d >= 0).mean()))


# ---- Function run_configs(): Grouped CV for every config x model on the same rows/folds. Returns... ----
def run_configs(cfgs, panel=None, subset_mask=None, tag="pooled"):
    """Grouped CV for every config x model on the same rows/folds. Returns oof dict, per-config summary, ds."""
    full = get_dataset(C.P24_FEATURES if panel == 24 else C.MAIN_FEATURES, panel=panel)
    if subset_mask is not None:
        keep = subset_mask(full)
        X0, y, g = full.X[keep].reset_index(drop=True), full.y[keep], full.groups[keep]
        meta = full.meta[keep].reset_index(drop=True)
    else:
        X0, y, g, meta = full.X, full.y, full.groups, full.meta
    ref_folds = fold_ids(y, g)
    oof, rows = {}, []
    for model, params in MODELS.items():
        for name, feats in cfgs.items():
            t = time.time()
            key = f"{tag}|{model}|{name}|{','.join(feats)}|{len(y)}|{params}"
            if key in CACHE:
                p, pf = CACHE[key]
            else:
                pipe = make_pipeline(model, feats, **dict(params))
                p, folds, pf = grouped_cv(pipe, X0[feats], y, g)
                assert (folds == ref_folds).all(), "folds differ across configurations"
                CACHE[key] = (p, pf)
                pd.to_pickle(CACHE, CACHE_PATH)
            oof[(model, name)] = p
            s = summarize(pf)
            rows.append({"model": model, "config": name, "n_features": len(feats),
                         "auroc_mean": s["auroc"], "auroc_sd": s["auroc_sd"],
                         "auprc_mean": s["auprc"], "auprc_sd": s["auprc_sd"],
                         "auroc_pooled_oof": roc_auc_score(y, p), "auprc_pooled_oof": average_precision_score(y, p)})
            print(f"  [{model:4s}] {name:32s} AUROC {s['auroc']:.4f}+-{s['auroc_sd']:.4f}  ({time.time()-t:.1f}s)",
                  flush=True)
    return oof, pd.DataFrame(rows), y, g, X0, meta


# ---- Function add_deltas() -----------------------------------------------------------------------
def add_deltas(table, ba, ref_name):
    out = []
    for _, r in table.iterrows():
        d = (0.0, np.nan, np.nan, np.nan) if r.config == ref_name else ba.delta((r.model, ref_name), (r.model, r.config))
        out.append({"delta_auroc_vs_ref": d[0], "delta_ci_lo": d[1], "delta_ci_hi": d[2], "p_boot_delta_ge0": d[3]})
    return pd.concat([table.reset_index(drop=True), pd.DataFrame(out)], axis=1)


EXTRA_PAIRS = [("patient_reported + context", "all (MAIN_FEATURES)"),
               ("prior-gap items + context", "all (MAIN_FEATURES)"),
               ("context only", "all minus prior-gap items"),
               ("context only", "all (MAIN_FEATURES)"),
               ("all minus prior-gap items", "all (MAIN_FEATURES)")]


# ---- Function extra_deltas(): Targeted paired comparisons (alt - ref) for the write-up, everyone... ----
def extra_deltas(y, oof, boots, new, ba_all=None, ba_new=None):
    """Targeted paired comparisons (alt - ref) for the write-up, everyone and the no-year-1-gap subgroup."""
    ba_all = ba_all or BootAUC(y, oof, boots)
    ba_new = ba_new or BootAUC(y, oof, boots, new)
    rows = []
    for lab, b in [("everyone", ba_all), ("no year-1 care/Rx gap", ba_new)]:
        for m in MODELS:
            for ref, alt in EXTRA_PAIRS:
                d = b.delta((m, ref), (m, alt))
                rows.append({"subgroup": lab, "model": m, "ref": ref, "alt": alt, "delta_auroc": d[0],
                             "ci_lo": d[1], "ci_hi": d[2], "p_boot_delta_ge0": d[3]})
    pd.DataFrame(rows).to_csv(C.RESULTS / "ablation_extra_deltas.csv", index=False)


# ---- Function figure() ---------------------------------------------------------------------------
def figure(tab, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = [c for c in pooled_configs()]
    colors = {"lr": "#2a78d6", "lgbm": "#eb6834"}
    labels = {"lr": "Logistic regression (C=0.01)", "lgbm": "LightGBM"}
    fig, ax = plt.subplots(figsize=(9, 7.5))
    yy = np.arange(len(order))
    h = 0.38
    for j, m in enumerate(["lr", "lgbm"]):
        t = tab[tab.model == m].set_index("config").loc[order]
        ref = t.loc["all (MAIN_FEATURES)", "auroc_pooled_oof"]
        # CI for each bar = AUROC(all) + delta CI, i.e. CI of the config's AUROC conditional on paired draws
        lo = (t.auroc_pooled_oof - (ref + t.delta_ci_lo.fillna(0))).clip(lower=0)
        hi = ((ref + t.delta_ci_hi.fillna(0)) - t.auroc_pooled_oof).clip(lower=0)
        ax.barh(yy + (j - .5) * h, t.auroc_pooled_oof - 0.5, left=0.5, height=h - 0.04, color=colors[m],
                label=labels[m], xerr=[lo, hi], error_kw=dict(ecolor="#52514e", lw=1, capsize=2))
    ref_lr = tab[(tab.model == "lr") & (tab.config == "all (MAIN_FEATURES)")].auroc_pooled_oof.iloc[0]
    ax.axvline(ref_lr, color="#52514e", lw=1, ls="--")
    ax.set_yticks(yy, order)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 0.86)
    ax.set_xlabel("Pooled out-of-fold AUROC, household-grouped 5-fold CV (bars start at 0.5 = chance)")
    ax.set_title("CARE-Lens signal ablation, Panels 24+25 (n=15,382)\n"
                 "Error bars: paired household-bootstrap 95% CI of the gap to 'all'", fontsize=11, loc="left")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e5e4df", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.08), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---- Function main(): runs this file's work from start to finish ---------------------------------
def main():
    t0 = time.time()
    R = C.RESULTS
    # ---------------- Part A: pooled ablation ----------------
    print("Part A: pooled ablation")
    cfgs = pooled_configs()
    oof, tab, y, g, X, meta = run_configs(cfgs)
    boots = household_boot_indices(g)
    print("  bootstrap (pooled)...", flush=True)
    ba = BootAUC(y, oof, boots)
    tab = add_deltas(tab, ba, "all (MAIN_FEATURES)")
    tab["auroc_ci_lo"] = [ba.ci((m, c))[1] for m, c in zip(tab.model, tab.config)]
    tab["auroc_ci_hi"] = [ba.ci((m, c))[2] for m, c in zip(tab.model, tab.config)]
    tab.to_csv(R / "ablation_table.csv", index=False)

    # New cases: no year-1 delayed/unaffordable medical care or Rx (NaN counted as 'no')
    y1gap = (X[Y1_GAP_ITEMS].fillna(0) == 1).any(axis=1).to_numpy()
    y1gap_any6 = (X[PRIOR_GAP].fillna(0) == 1).any(axis=1).to_numpy()
    new = ~y1gap
    nc_rows = []
    masks = [("everyone", np.ones(len(y), bool)), ("no year-1 care/Rx gap", new),
             ("had year-1 care/Rx gap", y1gap), ("no year-1 gap of any kind incl. dental", ~y1gap_any6)]
    bam = {lab: (ba if lab == "everyone" else BootAUC(y, oof, boots, mask)) for lab, mask in masks}
    for m in MODELS:
        for name in ["all (MAIN_FEATURES)", "all minus prior-gap items", "context only", "prior-gap items + context"]:
            for lab, mask in masks:
                a, lo, hi = bam[lab].ci((m, name))
                nc_rows.append({"model": m, "config": name, "subgroup": lab, "n": int(mask.sum()),
                                "positives": int(y[mask].sum()), "prevalence": float(y[mask].mean()),
                                "auroc": a, "ci_lo": lo, "ci_hi": hi,
                                "auprc": average_precision_score(y[mask], oof[(m, name)][mask])})
    nc = pd.DataFrame(nc_rows)
    nc.to_csv(R / "ablation_new_cases.csv", index=False)
    # Paired: in new cases, does dropping prior-gap items matter?
    nc_delta = {m: bam["no year-1 care/Rx gap"].delta((m, "all (MAIN_FEATURES)"), (m, "all minus prior-gap items"))
                for m in MODELS}
    case_stats = {"share_of_y2_cases_without_y1_care_rx_gap": float(new[y == 1].mean()),
                  "share_of_y2_cases_without_any_y1_gap_incl_dental": float((~y1gap_any6)[y == 1].mean()),
                  "y2_rate_given_y1_gap": float(y[y1gap].mean()), "y2_rate_given_no_y1_gap": float(y[new].mean())}
    extra_deltas(y, oof, boots, new, ba, bam["no year-1 care/Rx gap"])
    figure(tab, R / "ablation_auroc.png")

    # ---------------- Part B: communication (Panel 24) ----------------
    print("Part B: Panel-24 communication sub-model")
    COMM = list(C.COMMUNICATION)
    bcfg = {"MAIN_FEATURES": list(C.MAIN_FEATURES), "MAIN + communication (P24_FEATURES)": list(C.P24_FEATURES),
            "communication only": COMM, "communication + context": COMM + CONTEXT}
    oof24, tab24, y24, g24, X24, _ = run_configs(bcfg, panel=24, tag="p24")
    boots24 = household_boot_indices(g24)
    ba24 = BootAUC(y24, oof24, boots24)
    tab24 = add_deltas(tab24, ba24, "MAIN_FEATURES")
    tab24["auroc_ci_lo"] = [ba24.ci((m, c))[1] for m, c in zip(tab24.model, tab24.config)]
    tab24["auroc_ci_hi"] = [ba24.ci((m, c))[2] for m, c in zip(tab24.model, tab24.config)]
    tab24.insert(0, "population", "Panel 24, everyone")
    resp = X24[COMM].notna().any(axis=1).to_numpy()
    # (i) same OOF predictions, evaluated among communication responders
    rr = []
    ba24r = BootAUC(y24, oof24, boots24, resp)
    for m in MODELS:
        for name in bcfg:
            a, lo, hi = ba24r.ci((m, name))
            d = (ba24r.delta((m, "MAIN_FEATURES"), (m, name))
                 if name != "MAIN_FEATURES" else (0.0, np.nan, np.nan, np.nan))
            rr.append({"population": "Panel 24, responders (eval only; models fit on all P24)", "model": m,
                       "config": name, "auroc_pooled_oof": a, "auroc_ci_lo": lo, "auroc_ci_hi": hi,
                       "delta_auroc_vs_ref": d[0], "delta_ci_lo": d[1], "delta_ci_hi": d[2],
                       "p_boot_delta_ge0": d[3]})
    # (ii) refit within responders only (own folds)
    print("Part B (ii): refit within communication responders")
    oofr, tabr, yr, gr, Xr, _ = run_configs(bcfg, panel=24,
                                            subset_mask=lambda ds: ds.X[COMM].notna().any(axis=1).to_numpy(), tag="p24resp")
    bootsr = household_boot_indices(gr)
    bar = BootAUC(yr, oofr, bootsr)
    tabr = add_deltas(tabr, bar, "MAIN_FEATURES")
    tabr["auroc_ci_lo"] = [bar.ci((m, c))[1] for m, c in zip(tabr.model, tabr.config)]
    tabr["auroc_ci_hi"] = [bar.ci((m, c))[2] for m, c in zip(tabr.model, tabr.config)]
    tabr.insert(0, "population", "Panel 24 responders, refit")
    comm = pd.concat([tab24, pd.DataFrame(rr), tabr], ignore_index=True)
    comm.to_csv(R / "communication_table.csv", index=False)

    summary = {
        "runtime_sec": round(time.time() - t0, 1), "n_boot": N_BOOT, "models": MODELS,
        "pooled_n": int(len(y)), "pooled_households": int(len(np.unique(g))), "pooled_positives": int(y.sum()),
        "p24_n": int(len(y24)), "p24_responders_n": int(resp.sum()), "p24_responders_pos": int(y24[resp].sum()),
        "p24_responders_households": int(len(np.unique(gr))),
        "case_stats": case_stats,
        "new_cases_delta_all_minus_priorgap": {m: dict(zip(["delta", "lo", "hi", "p_ge0"], v))
                                               for m, v in nc_delta.items()},
        "configs": {k: v for k, v in cfgs.items()},
        "cv_scheme": "StratifiedGroupKFold(5, groups=DUID, shuffle, seed=42); same folds for all configs",
    }
    (R / "ablation_summary.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(tab.round(4).to_string())
    print(nc.round(4).to_string())
    print(comm.round(4).to_string())
    print(json.dumps(summary["case_stats"], indent=1), json.dumps(summary["new_cases_delta_all_minus_priorgap"]))
    print(f"done in {time.time()-t0:.0f}s")


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    main()


####################################################################################################
# SECTION 24: 12. Fairness audit
# FILE: src/experiments/fairness.py
#
# WHAT THIS CODE IS FOR:
#   Step 12. Fairness audit: AUROC, calibration and flag rates by age, sex, race, insurance and
#   income groups.
####################################################################################################

"""Subgroup performance / fairness audit of whatever model currently owns artifacts/.

Re-runnable: reads artifacts/oof_predictions.parquet and artifacts/model_meta.json AT RUN TIME (the modeling agent
overwrites them with the final model), joins to the dataset meta, and reports per subgroup:
n, positives, prevalence, AUROC (+ household-cluster bootstrap 95% CI when >=20 positives and >=20 negatives),
calibration-in-the-large (mean predicted risk vs observed rate, O/E), and at the model_meta threshold:
flag rate, sensitivity/TPR (+ bootstrap CI), FPR, PPV. Equal-opportunity view: TPR gap vs the overall TPR and vs the
best-served group within each attribute; gaps > 0.10 are flagged.

Run:  python src/experiments/fairness.py
Outputs: reports/results/fairness_table.csv, fairness_gaps.csv, fairness_tpr_flag.png, fairness_summary.json

Codes verified in MEPS codebooks h225cb.pdf (Panel 24) and h234cb.pdf (Panel 25):
  RACETHX 1 Hispanic, 2 NH White only, 3 NH Black only, 4 NH Asian only, 5 NH other/multiple
  INSCOVY1 1 any private, 2 public only, 3 uninsured
  POVCATY1 1 poor/negative, 2 near poor, 3 low income, 4 middle income, 5 high income
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carelens import config as C  # noqa: E402
from carelens.data import get_dataset  # noqa: E402

N_BOOT = 1000
MIN_CLASS_FOR_CI = 20
GAP_FLAG = 0.10

LABELS = {
    "INSCOVY1": {1: "Any private", 2: "Public only", 3: "Uninsured"},
    "RACETHX": {1: "Hispanic", 2: "NH White only", 3: "NH Black only", 4: "NH Asian only", 5: "NH other/multiple"},
    "POVCATY1": {1: "Poor/negative", 2: "Near poor", 3: "Low income", 4: "Middle income", 5: "High income"},
    "SEX": {1: "Male", 2: "Female"},
    "PANEL": {24: "Panel 24 (2019-20)", 25: "Panel 25 (2020-21)"},
}
ATTR_NAMES = {"INSCOVY1": "Insurance", "RACETHX": "Race/ethnicity", "POVCATY1": "Poverty", "SEX": "Sex",
              "AGEGRP": "Age group", "PANEL": "Panel"}
AGE_BINS = [-1, 17, 34, 49, 64, 200]
AGE_LABELS = ["0-17", "18-34", "35-49", "50-64", "65+"]


# ---- Function load() -----------------------------------------------------------------------------
def load():
    oof = pd.read_parquet(C.ARTIFACTS / "oof_predictions.parquet")
    meta_j = json.loads((C.ARTIFACTS / "model_meta.json").read_text())
    ds = get_dataset(C.MAIN_FEATURES)
    m = ds.meta.drop(columns=["DUID", "PANEL", C.WEIGHT]).assign(_y=ds.y)
    df = oof.merge(m, on=C.ID, how="left", validate="one_to_one")
    assert df.AGEY1X.notna().all(), "OOF rows not found in dataset"
    assert (df.y == df._y).all(), "OOF labels disagree with dataset labels"
    df["AGEGRP"] = pd.cut(df.AGEY1X, AGE_BINS, labels=AGE_LABELS).astype(str)
    return df.drop(columns="_y"), meta_j


# ---- Function boot_members() ---------------------------------------------------------------------
def boot_members(groups, seed=C.SEED, n=N_BOOT):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(len(uniq)))
    ends = np.append(starts[1:], len(inv))
    members = [order[a:b] for a, b in zip(starts, ends)]
    return [np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))]) for _ in range(n)]


# ---- Function group_stats() ----------------------------------------------------------------------
def group_stats(y, p, flag, boots):
    pos, neg = int(y.sum()), int((1 - y).sum())
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    r = {"n": len(y), "positives": pos, "prevalence": y.mean(), "mean_risk": p.mean(),
         "o_to_e": y.mean() / p.mean(), "flag_rate": flag.mean(),
         "tpr": tp / pos if pos else np.nan, "fpr": fp / neg if neg else np.nan,
         "ppv": tp / flag.sum() if flag.sum() else np.nan, "flagged": int(flag.sum()), "tp": tp}
    r["auroc"] = roc_auc_score(y, p) if 0 < pos < len(y) else np.nan
    r["auroc_lo"] = r["auroc_hi"] = r["tpr_lo"] = r["tpr_hi"] = np.nan
    if pos >= MIN_CLASS_FOR_CI and neg >= MIN_CLASS_FOR_CI:
        a, t = [], []
        for idx in boots:
            yy = y[idx]
            if yy.min() == yy.max():
                continue
            a.append(roc_auc_score(yy, p[idx]))
            t.append((flag[idx] & (yy == 1)).sum() / yy.sum())
        r["auroc_lo"], r["auroc_hi"] = np.quantile(a, [.025, .975])
        r["tpr_lo"], r["tpr_hi"] = np.quantile(t, [.025, .975])
    return r


# ---- Function figure() ---------------------------------------------------------------------------
def figure(tab, path, thr, fr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = tab[tab.attribute != "Overall"].copy()
    overall = tab[tab.attribute == "Overall"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 8.5), sharey=True)
    yy = np.arange(len(t))
    lab = [f"{a}: {g}  (n={n:,})" for a, g, n in zip(t.attribute, t.group, t.n)]
    # TPR with CI
    ax = axes[0]
    err = np.vstack([(t.tpr - t.tpr_lo).fillna(0).clip(lower=0), (t.tpr_hi - t.tpr).fillna(0).clip(lower=0)])
    ax.errorbar(t.tpr, yy, xerr=err, fmt="o", ms=6, color="#2a78d6", ecolor="#9fb9de", elinewidth=2, capsize=0)
    ax.axvline(overall.tpr, color="#52514e", ls="--", lw=1)
    ax.axvspan(overall.tpr - GAP_FLAG, overall.tpr + GAP_FLAG, color="#e5e4df", alpha=.5, lw=0)
    ax.set_xlabel("Sensitivity (TPR) at model threshold; band = overall +-0.10")
    ax.set_title("Equal opportunity: share of true care-gap cases flagged", fontsize=10.5, loc="left")
    # flag rate vs prevalence
    ax = axes[1]
    ax.scatter(t.flag_rate, yy, s=40, color="#eb6834", label="Flag rate", zorder=3)
    ax.scatter(t.prevalence, yy, s=40, marker="D", facecolor="white", edgecolor="#1baf7a", lw=1.6,
               label="Observed year-2 prevalence", zorder=3)
    ax.axvline(overall.flag_rate, color="#52514e", ls="--", lw=1)
    ax.set_xlabel("Proportion of subgroup")
    ax.set_title("Who gets flagged vs who has the outcome", fontsize=10.5, loc="left")
    ax.legend(frameon=False, loc="lower right")
    for ax in axes:
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.grid(axis="x", color="#e5e4df", lw=.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(yy, lab, fontsize=8.5)
    axes[0].invert_yaxis()
    fig.suptitle(f"CARE-Lens subgroup audit (out-of-fold predictions; threshold {thr:.3f} = top {fr:.0%} flagged "
                 f"overall)", fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---- Function _f() -------------------------------------------------------------------------------
def _f(x, d=3):
    return "" if pd.isna(x) else f"{x:.{d}f}"


# ---- Function _ci() ------------------------------------------------------------------------------
def _ci(a, lo, hi):
    return _f(a) + ("" if pd.isna(lo) else f" ({lo:.3f}-{hi:.3f})")


# ---- Function write_md(): Regenerates reports/results/fairness.md from the numbers of THIS run... ----
def write_md(tab, gaps, summ):
    """Regenerates reports/results/fairness.md from the numbers of THIS run (so it stays in sync on re-runs)."""
    ov = tab.iloc[0]
    L = [f"# CARE-Lens fairness audit",
         "",
         f"*Auto-generated by `src/experiments/fairness.py` from `artifacts/oof_predictions.parquet` "
         f"(model `{summ['model']}`, trained {summ['model_trained_at']}). Re-run the script after the final model is "
         f"written; every number below will be regenerated.*",
         "",
         "## Setup",
         "",
         f"- Predictions are **out-of-fold** (household-grouped 5-fold CV), so every person is scored by a model that "
         f"never saw their household. n = {summ['n']:,}.",
         f"- Operating point: the threshold in `model_meta.json` = **{summ['threshold']:.4f}** (chosen so about "
         f"{summ['nominal_flag_rate']:.0%} of everyone is flagged for outreach). The SAME threshold is applied to every "
         "group, as it would be in deployment.",
         "- Fairness lens: **equal opportunity** - among people who really do experience a care gap in year 2, is the "
         "share the tool flags (sensitivity / TPR) similar across groups? A gap of more than 0.10 from the overall "
         "TPR is flagged.",
         "- Also reported: AUROC (ranking quality inside the group, threshold-free), calibration-in-the-large "
         "(observed rate / mean predicted risk, O/E; 1.00 = perfect), flag rate, false-positive rate and PPV.",
         f"- 95% CIs: household-cluster bootstrap ({summ['n_boot']} resamples within the subgroup), shown only when "
         f"the group has at least {MIN_CLASS_FOR_CI} positives and {MIN_CLASS_FOR_CI} negatives. Estimates are "
         "unweighted (sample, not survey-weighted population) figures.",
         "- Subgroup codes were verified in the MEPS codebooks (h225cb.pdf Panel 24, h234cb.pdf Panel 25): RACETHX "
         "1 Hispanic, 2 NH White only, 3 NH Black only, 4 NH Asian only, 5 NH other/multiple; INSCOVY1 1 any "
         "private, 2 public only, 3 uninsured; POVCATY1 1 poor/negative ... 5 high income. All variables are "
         "year-1 values.",
         "",
         f"Overall: prevalence {_f(ov.prevalence)}, AUROC {_ci(ov.auroc, ov.auroc_lo, ov.auroc_hi)}, flag rate "
         f"{_f(ov.flag_rate)}, TPR {_ci(ov.tpr, ov.tpr_lo, ov.tpr_hi)}, PPV {_f(ov.ppv)}, O/E {_f(ov.o_to_e, 2)}.",
         "",
         "## Subgroup table",
         "",
         "| Attribute | Group | n | Cases | Prevalence | AUROC (95% CI) | O/E | Flag rate | TPR (95% CI) | FPR | PPV "
         "| TPR - overall |",
         "|---|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|"]
    for _, r in tab.iterrows():
        flag = " **(>0.10)**" if r.flag_tpr_gap else ""
        L.append(f"| {r.attribute} | {r.group} | {r.n:,} | {r.positives:,} | {_f(r.prevalence)} | "
                 f"{_ci(r.auroc, r.auroc_lo, r.auroc_hi)} | {_f(r.o_to_e, 2)} | {_f(r.flag_rate)} | "
                 f"{_ci(r.tpr, r.tpr_lo, r.tpr_hi)} | {_f(r.fpr)} | {_f(r.ppv)} | {r.tpr_gap_vs_overall:+.3f}{flag} |")
    L += ["", "## Largest within-attribute gaps", "",
          "| Attribute | Highest TPR | Lowest TPR | TPR range | >0.10? | AUROC range | Flag-rate range | O/E range |",
          "|---|---|---|---:|---|---:|---:|---|"]
    for _, r in gaps.iterrows():
        L.append(f"| {r.attribute} | {r.max_tpr_group} ({_f(r.max_tpr)}) | {r.min_tpr_group} ({_f(r.min_tpr)}) | "
                 f"{_f(r.tpr_range)} | {'yes' if r['flag_gt_0.10'] else 'no'} | {_f(r.auroc_range)} | "
                 f"{_f(r.flag_rate_range)} | {_f(r.o_to_e_min, 2)}-{_f(r.o_to_e_max, 2)} |")

    sub = tab[tab.attribute != "Overall"]
    flagged = sub[sub.flag_tpr_gap]
    low = flagged[flagged.tpr_gap_vs_overall < 0]
    high = flagged[flagged.tpr_gap_vs_overall > 0]
    corr = np.corrcoef(sub.prevalence, sub.tpr)[0, 1]
    oe_lo, oe_hi = sub.o_to_e.min(), sub.o_to_e.max()
    big = sub[sub.n >= 1000]
    worst_auc = sub.loc[sub.auroc.idxmin()]
    L += ["", "## What this means", "",
          f"1. **Equal opportunity is not met at a single threshold.** {len(flagged)} of {len(sub)} subgroups have a "
          f"TPR more than 0.10 away from the overall {_f(ov.tpr)}. Under-served (lower TPR): "
          + (", ".join(f"{r.attribute.lower()} {r.group} ({_f(r.tpr)})" for _, r in low.iterrows()) or "none")
          + ". Higher-than-average TPR: "
          + (", ".join(f"{r.attribute.lower()} {r.group} ({_f(r.tpr)})" for _, r in high.iterrows()) or "none")
          + ".",
          f"2. **The gaps mostly track base rates, not broken ranking.** Across subgroups, TPR and prevalence "
          f"correlate at r = {corr:.2f}. With one global threshold, a group whose members genuinely have more "
          "risk factors (uninsured, poor) gets more of its cases above the line, and a low-prevalence group "
          "gets fewer. Within-group calibration is close to fair: "
          f"O/E ranges {oe_lo:.2f}-{oe_hi:.2f}, i.e. predicted risk is neither systematically inflated nor deflated "
          "for any group. Among subgroups with n >= 1,000 other than the one below, AUROC ranges "
          f"{big.drop(worst_auc.name, errors='ignore').auroc.min():.3f}-"
          f"{big.drop(worst_auc.name, errors='ignore').auroc.max():.3f}.",
          f"3. **Exception - discrimination is genuinely weaker for {worst_auc.attribute.lower()} {worst_auc.group}** "
          f"(AUROC {_ci(worst_auc.auroc, worst_auc.auroc_lo, worst_auc.auroc_hi)}, n = {worst_auc.n:,}, "
          f"{worst_auc.positives} cases). "
          + ("For children this is expected from the data: the adult self-administered items (ADGENH2, K6SUM2, "
             "PHQ22) are missing by design for under-18s, care gaps are reported by a household proxy, and only "
             f"{worst_auc.positives} children are positive. The tool should not be used to screen children without "
             "a child-specific model or explicit acknowledgement of this." if worst_auc.group == "0-17" else
             "Treat this group's results with caution."),
          "4. **Small groups have wide uncertainty.** Groups with fewer than 100 cases ("
          + ", ".join(f"{r.group}: {r.positives} cases, TPR CI {_f(r.tpr_lo)}-{_f(r.tpr_hi)}"
                      for _, r in sub[sub.positives < 100].iterrows())
          + ") have wide CIs; differences there may be noise and need more data before claiming bias or its absence.",
          "5. **Policy choice, not a bug.** If the deployment goal is equal opportunity, options are (a) "
          "group-aware thresholds (raises legal/ethical questions about using protected attributes at decision "
          "time), (b) a capacity rule per clinic/payer segment, or (c) accept unequal TPR because it reflects "
          "unequal need, and report it. Attributes with no within-attribute TPR range above 0.10: "
          + (", ".join(gaps.loc[~gaps["flag_gt_0.10"], "attribute"]) or "none") + ". The current numbers describe the "
          "model in `artifacts/` at run time; re-run after the final model is chosen.",
          "",
          "Figure: `fairness_tpr_flag.png` (left: TPR with 95% CI and the overall +-0.10 band; right: flag rate vs "
          "observed prevalence). Tables: `fairness_table.csv`, `fairness_gaps.csv`."]
    (C.RESULTS / "fairness.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ---- Function main(): runs this file's work from start to finish ---------------------------------
def main():
    t0 = time.time()
    df, mj = load()
    thr = float(mj["threshold"])
    y, p, g = df.y.to_numpy(int), df.risk.to_numpy(float), df.DUID.to_numpy()
    flag = p >= thr
    rows = []
    boots_all = boot_members(g)
    rows.append({"attribute": "Overall", "group": "All", **group_stats(y, p, flag, boots_all)})
    for attr in ["INSCOVY1", "RACETHX", "POVCATY1", "SEX", "AGEGRP", "PANEL"]:
        for val in sorted(df[attr].dropna().unique(), key=lambda v: (str(type(v)), v)):
            m = (df[attr] == val).to_numpy()
            boots = boot_members(g[m], seed=C.SEED + 1)
            name = LABELS.get(attr, {}).get(val, str(val))
            rows.append({"attribute": ATTR_NAMES[attr], "group": name, "code": val,
                         **group_stats(y[m], p[m], flag[m], boots)})
    tab = pd.DataFrame(rows)
    ov = tab.iloc[0]
    tab["tpr_gap_vs_overall"] = tab.tpr - ov.tpr
    tab["flag_tpr_gap"] = tab.tpr_gap_vs_overall.abs() > GAP_FLAG
    tab.to_csv(C.RESULTS / "fairness_table.csv", index=False)

    gaps = []
    for attr, t in tab[tab.attribute != "Overall"].groupby("attribute", sort=False):
        best, worst = t.loc[t.tpr.idxmax()], t.loc[t.tpr.idxmin()]
        gaps.append({"attribute": attr, "max_tpr_group": best.group, "max_tpr": best.tpr,
                     "min_tpr_group": worst.group, "min_tpr": worst.tpr, "tpr_range": best.tpr - worst.tpr,
                     "flag_gt_0.10": best.tpr - worst.tpr > GAP_FLAG,
                     "auroc_range": t.auroc.max() - t.auroc.min(),
                     "flag_rate_range": t.flag_rate.max() - t.flag_rate.min(),
                     "o_to_e_min": t.o_to_e.min(), "o_to_e_max": t.o_to_e.max()})
    gaps = pd.DataFrame(gaps)
    gaps.to_csv(C.RESULTS / "fairness_gaps.csv", index=False)
    figure(tab, C.RESULTS / "fairness_tpr_flag.png", thr, float(mj.get("flag_rate", flag.mean())))
    summ = {"model": mj.get("model"), "model_trained_at": mj.get("trained_at"), "threshold": thr,
            "nominal_flag_rate": mj.get("flag_rate"), "n": int(len(y)), "n_boot": N_BOOT,
            "runtime_sec": round(time.time() - t0, 1),
            "note": "Unweighted (sample) estimates; bootstrap resamples households (DUID) within subgroup."}
    (C.RESULTS / "fairness_summary.json").write_text(json.dumps(summ, indent=2))
    write_md(tab, gaps, summ)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    cols = ["attribute", "group", "n", "positives", "prevalence", "auroc", "auroc_lo", "auroc_hi", "mean_risk",
            "o_to_e", "flag_rate", "tpr", "tpr_lo", "tpr_hi", "fpr", "ppv", "tpr_gap_vs_overall", "flag_tpr_gap"]
    print(json.dumps(summ))
    print(tab[cols].round(3).to_string())
    print(gaps.round(3).to_string())


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    main()


####################################################################################################
# SECTION 25: 13. Age scope
# FILE: src/experiments/age_scope.py
#
# WHAT THIS CODE IS FOR:
#   Step 13. Age scope: performance for children vs adults and the check behind the adults-only
#   care-gap review list.
####################################################################################################

"""Age scope: should the review list cover all ages or adults only?

Uses the out-of-fold predictions already saved by the pipeline (no refit of the deployed models):
  artifacts/oof_predictions.parquet   care-gap risk (secondary model)
  artifacts/patient_outputs.parquet   needs-care probability (primary model)
plus AGEY1X from the analytic file.

1. AUROC / AUPRC with household cluster-bootstrap 95% CI for both models in children (<18), 18-64, 65+,
   adults (18+) and all persons.
2. The top-15% care-gap flag (model_meta.json threshold) as deployed vs restricted to adults
   (same number of review slots filled from adults only, and top 15% of adults).
3. Does retraining on adults only improve adult AUROC? Same pipeline (LR C=0.01, MAIN_FEATURES),
   household-grouped 5-fold CV on adults only, compared with the all-ages model's OOF predictions on the
   same adults; paired household bootstrap CI of the difference.

Writes reports/results/age_scope.csv, age_scope.md, age_scope.json.
Usage: python src/experiments/age_scope.py   (after train_final and train_need)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carelens import config as C  # noqa: E402
from carelens.data import get_dataset  # noqa: E402
from carelens.evaluate import cluster_bootstrap_ci, grouped_cv  # noqa: E402
from carelens.pipeline import make_pipeline  # noqa: E402

N_BOOT = 1000
GROUPS = [  # name, mask on age
    ("children <18", lambda a: a < 18),
    ("adults 18-64", lambda a: (a >= 18) & (a < 65)),
    ("adults 65+", lambda a: a >= 65),
    ("adults 18+", lambda a: a >= 18),
    ("all ages", lambda a: np.ones(len(a), bool)),
]


# ---- Function paired_diff(): AUROC(a) - AUROC(b) on the same persons; household cluster... -------
def paired_diff(y, p_a, p_b, groups, n=N_BOOT, seed=C.SEED):
    """AUROC(a) - AUROC(b) on the same persons; household cluster bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by_g = pd.Series(np.arange(len(y))).groupby(inv).apply(np.array).to_list()
    d = []
    for _ in range(n):
        idx = np.concatenate([idx_by_g[i] for i in rng.integers(0, len(uniq), len(uniq))])
        if y[idx].min() == y[idx].max():
            continue
        d.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    point = roc_auc_score(y, p_a) - roc_auc_score(y, p_b)
    return float(point), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


# ---- Function flag_stats() -----------------------------------------------------------------------
def flag_stats(y, flag):
    tp = int((flag & (y == 1)).sum())
    return {"flagged": int(flag.sum()), "true_pos": tp, "positives": int(y.sum()),
            "sensitivity": round(tp / max(int(y.sum()), 1), 4), "ppv": round(tp / max(int(flag.sum()), 1), 4)}


# ---- Function load() -----------------------------------------------------------------------------
def load():
    df = pd.read_parquet(C.DATA_PATH, columns=[C.ID, "AGEY1X"])
    gap = pd.read_parquet(C.ARTIFACTS / "oof_predictions.parquet")[[C.ID, C.GROUP, "y", "risk"]]
    need = pd.read_parquet(C.ARTIFACTS / "patient_outputs.parquet")[[C.ID, "needs_care_prob", "needs_care_actual"]]
    d = gap.merge(need, on=C.ID, validate="1:1").merge(df, on=C.ID, validate="1:1")
    assert len(d) == len(gap) == len(need), "OOF files do not cover the same persons"
    assert d.AGEY1X.notna().all() and (d.AGEY1X >= 0).all(), "missing/negative age"
    return d


# ---- Function main(): runs this file's work from start to finish ---------------------------------
def main():
    d = load()
    age = d.AGEY1X.to_numpy()
    models = {"care_gap (secondary)": ("y", "risk"), "needs_care (primary)": ("needs_care_actual", "needs_care_prob")}

    # 1. subgroup performance from saved OOF predictions
    rows = []
    for model, (ycol, pcol) in models.items():
        for gname, fn in GROUPS:
            m = fn(age)
            y, p, g = d.loc[m, ycol].to_numpy(int), d.loc[m, pcol].to_numpy(float), d.loc[m, C.GROUP].to_numpy()
            lo, hi = cluster_bootstrap_ci(y, p, g, n=N_BOOT)
            plo, phi = cluster_bootstrap_ci(y, p, g, stat=average_precision_score, n=N_BOOT)
            rows.append({"section": "subgroup", "model": model, "group": gname, "n": int(m.sum()),
                         "households": int(pd.unique(g).size), "positives": int(y.sum()),
                         "prevalence": round(float(y.mean()), 4),
                         "auroc": round(roc_auc_score(y, p), 4), "auroc_lo": round(lo, 4), "auroc_hi": round(hi, 4),
                         "auprc": round(average_precision_score(y, p), 4), "auprc_lo": round(plo, 4),
                         "auprc_hi": round(phi, 4)})
    sub = pd.DataFrame(rows)

    # 2. top-15% care-gap flag: all ages vs adults only
    meta = json.loads((C.ARTIFACTS / "model_meta.json").read_text())
    thr, rate = meta["threshold"], meta["flag_rate"]
    y, r = d.y.to_numpy(int), d.risk.to_numpy(float)
    adult = age >= 18
    flag_all = r >= thr
    n_slots = int(flag_all.sum())
    # adults-only list with the same number of review slots
    order = np.argsort(-np.where(adult, r, -np.inf), kind="stable")
    flag_adult_slots = np.zeros(len(r), bool)
    flag_adult_slots[order[:n_slots]] = True
    # adults-only list at the same 15% rate among adults
    thr_adult = float(np.quantile(r[adult], 1 - rate))
    flag_adult_rate = adult & (r >= thr_adult)
    flags = [
        ("A. deployed: top 15% of all ages", flag_all),
        ("B. adults only, same number of slots", flag_adult_slots),
        (f"C. adults only, top {rate:.0%} of adults", flag_adult_rate),
    ]
    frows = []
    for name, f in flags:
        frows.append({"section": "flag", "model": "care_gap (secondary)", "group": name,
                      "children_flagged": int((f & ~adult).sum()),
                      "children_tp": int((f & ~adult & (y == 1)).sum()),
                      **{f"all_{k}": v for k, v in flag_stats(y, f).items()},
                      **{f"adult_{k}": v for k, v in flag_stats(y[adult], f[adult]).items()}})
    flag_df = pd.DataFrame(frows)

    # 3. retrain on adults only (same pipeline, grouped CV within adults) vs all-ages model on the same adults
    rrows = []
    for model, target, ycol, pcol in [("care_gap (secondary)", C.TARGET, "y", "risk"),
                                      ("needs_care (primary)", C.NEED_TARGET, "needs_care_actual", "needs_care_prob")]:
        ds = get_dataset(target=target)
        keep = (ds.meta.AGEY1X >= 18).to_numpy()
        X, ya, ga = ds.X[keep].reset_index(drop=True), ds.y[keep], ds.groups[keep]
        oof_adult, _, _ = grouped_cv(make_pipeline("lr", list(X.columns), C=0.01), X, ya, ga)
        ref = d.set_index(C.ID).loc[ds.meta.loc[keep, C.ID].to_numpy()]
        assert (ref[ycol].to_numpy(int) == ya).all()
        p_all = ref[pcol].to_numpy(float)
        diff, lo, hi = paired_diff(ya, oof_adult, p_all, ga)
        rrows.append({"section": "retrain", "model": model, "group": "adults 18+", "n": int(keep.sum()),
                      "auroc_all_ages_model": round(roc_auc_score(ya, p_all), 4),
                      "auroc_adult_only_model": round(roc_auc_score(ya, oof_adult), 4),
                      "auroc_diff": round(diff, 4), "auroc_diff_lo": round(lo, 4), "auroc_diff_hi": round(hi, 4)})
    retrain = pd.DataFrame(rrows)

    out = pd.concat([sub, flag_df, retrain], ignore_index=True)
    out.to_csv(C.RESULTS / "age_scope.csv", index=False)
    rec = recommend(sub, flag_df, retrain)
    summary = {"subgroup": sub.to_dict("records"), "flag": flag_df.to_dict("records"),
               "retrain": retrain.to_dict("records"), "recommendation": rec,
               "flag_threshold": thr, "flag_rate": rate, "n_boot": N_BOOT}
    (C.RESULTS / "age_scope.json").write_text(json.dumps(summary, indent=2))
    write_md(sub, flag_df, retrain, rec, thr)
    print(sub.to_string(index=False))
    print(flag_df.T.to_string())
    print(retrain.to_string(index=False))
    print("\nRecommendation:", rec)


# ---- Function recommend() ------------------------------------------------------------------------
def recommend(sub, flag_df, retrain):
    g = sub[sub.model.str.startswith("care_gap")].set_index("group")
    ch, ad = g.loc["children <18"], g.loc["adults 18+"]
    gap_rt = retrain[retrain.model.str.startswith("care_gap")].iloc[0]
    fa, fb = flag_df.iloc[0], flag_df.iloc[1]
    parts = []
    sep = ch.auroc_hi < ad.auroc_lo
    parts.append(f"Care-gap model: children AUROC {ch.auroc:.3f} ({ch.auroc_lo:.3f}-{ch.auroc_hi:.3f}) vs adults "
                 f"{ad.auroc:.3f} ({ad.auroc_lo:.3f}-{ad.auroc_hi:.3f}); CIs "
                 f"{'do not overlap' if sep else 'overlap'}. Children have {int(ch.positives)} gap cases "
                 f"(prevalence {ch.prevalence:.1%}).")
    parts.append(f"The deployed top-15% list gives {int(fa.children_flagged)} slots to children "
                 f"({int(fa.children_tp)} true gaps); refilling those slots with adults changes adult sensitivity "
                 f"{fa.adult_sensitivity:.3f} -> {fb.adult_sensitivity:.3f} and overall PPV "
                 f"{fa.all_ppv:.3f} -> {fb.all_ppv:.3f}.")
    sig = gap_rt.auroc_diff_lo > 0
    parts.append(f"Retraining on adults only changes adult AUROC by {gap_rt.auroc_diff:+.4f} "
                 f"(95% CI {gap_rt.auroc_diff_lo:+.4f} to {gap_rt.auroc_diff_hi:+.4f}); "
                 f"{'a significant gain' if sig else 'not a significant gain'}.")
    n = sub[sub.model.str.startswith("needs_care")].set_index("group")
    nch = n.loc["children <18"]
    parts.append(f"Needs-care model in children: AUROC {nch.auroc:.3f} ({nch.auroc_lo:.3f}-{nch.auroc_hi:.3f}).")
    list_change = max(abs(fb.adult_sensitivity - fa.adult_sensitivity), abs(fb.all_ppv - fa.all_ppv),
                      abs(fb.all_sensitivity - fa.all_sensitivity))
    model_txt = ("keep one all-ages model (the adult-only refit is not significantly better)" if not sig
                 else "use the adult-only refit for adults (significantly better)")
    if sep and list_change < 0.01:
        parts.append(f"Recommendation: {model_txt}. Show the care-gap review list for adults (18+) only: the "
                     "gap score is not reliable for children, and removing them changes list sensitivity/PPV by "
                     f"less than 1 point (max change {list_change:.4f}). Keep children in the primary needs-care "
                     "output, where discrimination is acceptable.")
    elif sep:
        parts.append(f"Recommendation: {model_txt}. Children's gap scores are clearly less reliable; an adults-only "
                     f"list changes list metrics by up to {list_change:.4f}, so weigh that trade-off explicitly.")
    else:
        parts.append(f"Recommendation: {model_txt} and keep all ages; children's gap AUROC is not clearly worse.")
    return " ".join(parts)


# ---- Function write_md() -------------------------------------------------------------------------
def write_md(sub, flag_df, retrain, rec, thr):
    L = ["# Age scope: all ages vs adults-only review list", "",
         "*Generated by `src/experiments/age_scope.py` from saved out-of-fold predictions "
         "(`artifacts/oof_predictions.parquet`, `artifacts/patient_outputs.parquet`). "
         f"95% CIs: household cluster bootstrap, {N_BOOT} resamples.*", "",
         "## 1. Performance by age group (out-of-fold)", "",
         "| Model | Group | n | Positives | Prevalence | AUROC (95% CI) | AUPRC (95% CI) |",
         "|---|---|---|---|---|---|---|"]
    for r in sub.itertuples():
        L.append(f"| {r.model} | {r.group} | {r.n:,} | {r.positives:,} | {r.prevalence:.1%} | "
                 f"{r.auroc:.3f} ({r.auroc_lo:.3f}-{r.auroc_hi:.3f}) | {r.auprc:.3f} ({r.auprc_lo:.3f}-{r.auprc_hi:.3f}) |")
    L += ["", f"## 2. Care-gap review list (threshold {thr:.4f} = top 15% of all persons)", "",
          "| List | Flagged | Children flagged (true gaps) | Sensitivity, all | PPV, all | "
          "Sensitivity, adults | PPV, adults |", "|---|---|---|---|---|---|---|"]
    for r in flag_df.itertuples():
        L.append(f"| {r.group} | {r.all_flagged:,} | {r.children_flagged:,} ({r.children_tp}) | "
                 f"{r.all_sensitivity:.3f} | {r.all_ppv:.3f} | {r.adult_sensitivity:.3f} | {r.adult_ppv:.3f} |")
    L += ["", "Sensitivity, all = share of all gap cases (any age) caught; restricting to adults gives up every "
          "child case by design.", "",
          "## 3. Retrain on adults only (LR C=0.01, same features, household-grouped 5-fold CV within adults)", "",
          "| Model | Adults n | AUROC, all-ages model | AUROC, adult-only model | Difference (95% CI) |",
          "|---|---|---|---|---|"]
    for r in retrain.itertuples():
        L.append(f"| {r.model} | {r.n:,} | {r.auroc_all_ages_model:.4f} | {r.auroc_adult_only_model:.4f} | "
                 f"{r.auroc_diff:+.4f} ({r.auroc_diff_lo:+.4f} to {r.auroc_diff_hi:+.4f}) |")
    L += ["", "Both columns are out-of-fold predictions for the same adults; the folds differ (all-ages folds vs "
          "adults-only folds), the CI is a paired household bootstrap.", "", "## Recommendation", "", rec, ""]
    (C.RESULTS / "age_scope.md").write_text("\n".join(L), encoding="utf-8")


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    main()


####################################################################################################
# SECTION 26: 14. Freeze results
# FILE: src/freeze_results.py
#
# WHAT THIS CODE IS FOR:
#   Step 14. Collects every headline number with its source file into one frozen results table.
####################################################################################################

"""Freeze every headline number for the final report and slides into one table.

    python src/freeze_results.py

Reads ONLY files written by the pipeline (artifacts/, reports/results/, data/processed/, reports/progress/eda/);
no number is typed in here. Each row records the source file and the key / row filter it came from.
Writes reports/results/final_results.json and reports/results/final_results.md.
Missing sources are listed as "MISSING" instead of failing, so the freeze shows what has not been generated.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
ART, RES = ROOT / "artifacts", ROOT / "reports" / "results"

ROWS: list[dict] = []
MISSING: list[str] = []


# ---- Function rel() ------------------------------------------------------------------------------
def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


# ---- Function add() ------------------------------------------------------------------------------
def add(section, metric, value, source, key):
    if hasattr(value, "item"):
        value = value.item()
    ROWS.append({"section": section, "metric": metric, "value": value, "source": source, "key": key})


# ---- Function jget(): key = dotted path; list indices allowed (cv.auroc_95ci_cluster_bootstrap.0) ----
def jget(path: Path, key: str):
    """key = dotted path; list indices allowed (cv.auroc_95ci_cluster_bootstrap.0)."""
    d = json.loads(path.read_text())
    for k in key.split("."):
        d = d[int(k)] if isinstance(d, list) else d[k]
    return d


# ---- Function J() --------------------------------------------------------------------------------
def J(section, metric, path: Path, key: str):
    try:
        add(section, metric, jget(path, key), rel(path), key)
    except FileNotFoundError:
        MISSING.append(rel(path))
    except (KeyError, IndexError) as e:
        MISSING.append(f"{rel(path)}:{key} ({e})")


# ---- Function csv_row() --------------------------------------------------------------------------
def csv_row(path: Path, query: str) -> pd.Series | None:
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        MISSING.append(rel(path))
        return None
    hit = df.query(query)
    if len(hit) != 1:
        MISSING.append(f"{rel(path)}: '{query}' matched {len(hit)} rows")
        return None
    return hit.iloc[0]


# ---- Function CSV(): cols: {column: metric label} ------------------------------------------------
def CSV(section, path: Path, query: str, cols: dict):
    """cols: {column: metric label}."""
    r = csv_row(path, query)
    if r is None:
        return
    for col, label in cols.items():
        add(section, label, r[col], rel(path), f"{query} -> {col}")


# ---- Function main(): runs this file's work from start to finish ---------------------------------
def main():
    clog = ROOT / "data" / "processed" / "cleaning_log.json"
    eda = ROOT / "reports" / "progress" / "eda" / "eda_facts.json"
    gm, nm = ART / "model_meta.json", ART / "need_meta.json"

    # Dataset
    s = "Dataset"
    for k, lab in [("final_persons", "Persons"), ("households", "Households"),
                   ("positives", "Care-gap cases (CARE_GAP_Y2=1)"), ("prevalence", "Care-gap prevalence"),
                   ("weighted_prevalence", "Care-gap prevalence, survey-weighted"),
                   ("uses_care_y2", "Used care in year 2 (USES_CARE_Y2=1)"), ("uses_care_rate", "Needs-care rate"),
                   ("uses_care_weighted_rate", "Needs-care rate, survey-weighted"),
                   ("n_features", "Columns in analytic dictionary")]:
        J(s, lab, clog, k)
    for p in ("24", "25"):
        J(s, f"Panel {p} persons", eda, f"by_panel.{p}.n")
        J(s, f"Panel {p} care-gap prevalence (%)", eda, f"by_panel.{p}.prev_pct")
    J(s, "Adults (18+) share (%)", eda, "adults_pct")
    J(s, "Year-2 gap rate if year-1 gap (%)", eda, "persistence.prev_if_gap_y1")
    J(s, "Year-2 gap rate if no year-1 gap (%)", eda, "persistence.prev_if_no_gap_y1")
    J(s, "Share of year-2 gap cases that are new (%)", eda, "persistence.share_of_y2_cases_new")

    # Primary model: needs care
    s = "Primary model: needs care in year 2"
    for lab, k in [("Model", "model"), ("LR C", "params.C"), ("Features", "features"), ("n", "n"),
                   ("Positives", "positives"), ("CV AUROC (mean of 5 folds)", "cv.auroc"),
                   ("CV AUROC SD", "cv.auroc_sd"),
                   ("AUROC 95% CI low (household bootstrap)", "cv.auroc_95ci_cluster_bootstrap.0"),
                   ("AUROC 95% CI high (household bootstrap)", "cv.auroc_95ci_cluster_bootstrap.1"),
                   ("Pooled OOF AUROC", "cv.pooled_oof.auroc"), ("CV AUPRC", "cv.auprc"), ("CV Brier", "cv.brier"),
                   ("Survey-weighted AUROC", "cv.auroc_weighted"),
                   ("Cross-panel AUROC P24->P25", "cross_panel_auroc.P24->P25"),
                   ("Cross-panel AUROC P25->P24", "cross_panel_auroc.P25->P24"),
                   ("Decision threshold (Youden J)", "decision_threshold"),
                   ("At Youden: sensitivity", "at_threshold.sensitivity"),
                   ("At Youden: specificity", "at_threshold.specificity"),
                   ("At Youden: PPV", "at_threshold.ppv"), ("At Youden: NPV", "at_threshold.npv"),
                   ("At Youden: predicted yes (%)", "at_threshold.predicted_yes_pct"),
                   ("Best other config vs chosen LR", "best_vs_lr_auroc_diff")]:
        if k == "features":
            try:
                add(s, lab, len(jget(nm, k)), rel(nm), "len(features)")
            except FileNotFoundError:
                MISSING.append(rel(nm))
            continue
        J(s, lab, nm, k)
    cmp_path = RES / "need_model_compare.csv"
    if cmp_path.exists():
        c = pd.read_csv(cmp_path)
        for r in c.itertuples():
            add(s, f"Candidate AUROC: {r.config}", r.auroc, rel(cmp_path), f"config=={r.config!r} -> auroc")

    # Secondary model: care gap
    s = "Secondary model: care-gap risk"
    for lab, k in [("Model", "model"), ("LR C", "params.C"), ("n", "n"), ("Positives", "positives"),
                   ("CV AUROC (mean of 5 folds)", "cv.auroc"), ("CV AUROC SD", "cv.auroc_sd"),
                   ("AUROC 95% CI low (household bootstrap)", "cv.auroc_95ci_cluster_bootstrap.0"),
                   ("AUROC 95% CI high (household bootstrap)", "cv.auroc_95ci_cluster_bootstrap.1"),
                   ("Pooled OOF AUROC", "cv.pooled_oof.auroc"), ("CV AUPRC", "cv.auprc"), ("CV Brier", "cv.brier"),
                   ("Survey-weighted AUROC", "cv.auroc_weighted"),
                   ("Review threshold (top 15%)", "threshold"), ("Flag rate", "flag_rate")]:
        J(s, lab, gm, k)
    cp = RES / "model_cross_panel.csv"
    for tr, te in [(24, 25), (25, 24)]:
        CSV(s, cp, f"model=='lr' and train_panel=={tr} and test_panel=={te}",
            {"auroc": f"Cross-panel AUROC P{tr}->P{te} (LR)", "auroc_ci_lo": f"Cross-panel P{tr}->P{te} CI low",
             "auroc_ci_hi": f"Cross-panel P{tr}->P{te} CI high"})

    s = "Care-gap operating points (top X% reviewed)"
    th = RES / "model_thresholds.csv"
    for fr in (0.05, 0.10, 0.15, 0.20, 0.30):
        CSV(s, th, f"model=='lr' and abs(flag_rate-{fr})<1e-9",
            {"flagged": f"Top {fr:.0%}: flagged", "sensitivity": f"Top {fr:.0%}: sensitivity",
             "ppv": f"Top {fr:.0%}: PPV", "lift": f"Top {fr:.0%}: lift",
             "reviews_per_case_found": f"Top {fr:.0%}: reviews per case found"})

    # Model comparison (care gap, nested CV)
    s = "Model comparison (care gap, nested grouped CV)"
    md = RES / "model_decision.json"
    for lab, k in [("Best model by AUROC", "best_model"), ("Chosen model", "chosen"),
                   ("Best minus LR AUROC (pooled OOF)", "paired.pooled_oof_auroc_diff"),
                   ("Best minus LR: bootstrap CI low", "paired.boot_ci_lo"),
                   ("Best minus LR: bootstrap CI high", "paired.boot_ci_hi"),
                   ("Tie margin", "tie_margin")]:
        J(s, lab, md, k)
    mc = RES / "model_comparison.csv"
    if mc.exists():
        for r in pd.read_csv(mc).itertuples():
            add(s, f"Nested CV AUROC: {r.label}", r.auroc, rel(mc), f"model=={r.model!r} -> auroc")
    else:
        MISSING.append(rel(mc))

    # Ablation
    s = "Signal ablation (care gap, LR)"
    ab = RES / "ablation_table.csv"
    for cfg in ["all (MAIN_FEATURES)", "patient_reported only", "medication only", "appointments only",
                "context only", "all minus patient_reported", "all minus prior-gap items",
                "all minus medication", "all minus appointments"]:
        cols = {"auroc_pooled_oof": f"{cfg}: AUROC"}
        if cfg != "all (MAIN_FEATURES)":
            cols.update({"delta_auroc_vs_ref": f"{cfg}: delta vs all", "delta_ci_lo": f"{cfg}: delta CI low",
                         "delta_ci_hi": f"{cfg}: delta CI high"})
        CSV(s, ab, f"model=='lr' and config=={cfg!r}", cols)
    abs_ = RES / "ablation_summary.json"
    J(s, "Ablation LR params", abs_, "models.lr")
    J(s, "Share of year-2 cases without a year-1 care/Rx gap", abs_,
      "case_stats.share_of_y2_cases_without_y1_care_rx_gap")

    # Communication null result
    s = "Communication sub-model (Panel 24)"
    ct = RES / "communication_table.csv"
    for pop in ["Panel 24, everyone", "Panel 24 responders, refit"]:
        CSV(s, ct, f"population=={pop!r} and model=='lr' and config=='MAIN + communication (P24_FEATURES)'",
            {"delta_auroc_vs_ref": f"{pop}: adding communication, delta AUROC",
             "delta_ci_lo": f"{pop}: delta CI low", "delta_ci_hi": f"{pop}: delta CI high"})
        CSV(s, ct, f"population=={pop!r} and model=='lr' and config=='communication only'",
            {"auroc_mean": f"{pop}: communication-only AUROC"})

    # Fairness
    s = "Fairness (care gap, top-15% flag)"
    fg = RES / "fairness_gaps.csv"
    if fg.exists():
        for r in pd.read_csv(fg).itertuples():
            add(s, f"{r.attribute}: TPR range (max {r.max_tpr_group} / min {r.min_tpr_group})", r.tpr_range,
                rel(fg), f"attribute=={r.attribute!r} -> tpr_range")
            add(s, f"{r.attribute}: AUROC range", r.auroc_range, rel(fg), f"attribute=={r.attribute!r} -> auroc_range")
    else:
        MISSING.append(rel(fg))
    CSV(s, RES / "fairness_table.csv", "attribute=='Age group' and group=='0-17'",
        {"auroc": "Children 0-17: AUROC", "tpr": "Children 0-17: sensitivity at top-15% flag"})

    # Age scope
    s = "Age scope (all ages vs adults only)"
    asj = RES / "age_scope.json"
    if asj.exists():
        a = json.loads(asj.read_text())
        for i, r in enumerate(a["subgroup"]):
            if r["group"] in ("children <18", "adults 18+", "adults 65+"):
                for col in ("auroc", "auroc_lo", "auroc_hi"):
                    add(s, f"{r['model']}, {r['group']}: {col}", r[col], rel(asj), f"subgroup.{i}.{col}")
        for i, r in enumerate(a["flag"]):
            for col in ("children_flagged", "all_ppv", "adult_sensitivity"):
                add(s, f"{r['group']}: {col}", r[col], rel(asj), f"flag.{i}.{col}")
        for i, r in enumerate(a["retrain"]):
            for col in ("auroc_diff", "auroc_diff_lo", "auroc_diff_hi"):
                add(s, f"{r['model']}, adult-only retrain: {col}", r[col], rel(asj), f"retrain.{i}.{col}")
    else:
        MISSING.append(rel(asj))

    # Top drivers
    s = "Top drivers"
    gi = RES / "shap_global_importance.csv"
    if gi.exists():
        g = pd.read_csv(gi)
        g = g[~g.demographic].sort_values("mean_abs_shap", ascending=False).head(5)
        for i, r in enumerate(g.itertuples(), 1):
            add(s, f"Care gap #{i} (mean abs SHAP, non-demographic): {r.label}", r.mean_abs_shap, rel(gi),
                f"feature=={r.feature!r} -> mean_abs_shap")
    else:
        MISSING.append(rel(gi))
    nd = ART / "need_drivers.parquet"
    if nd.exists():
        d = pd.read_parquet(nd)
        top = d[d["rank"] == 1].groupby(["feature", "label"]).size().sort_values(ascending=False).head(5)
        n = d.DUPERSID.nunique()
        for i, ((f, lab), cnt) in enumerate(top.items(), 1):
            add(s, f"Needs care #{i} (share of persons where it is the rank-1 driver): {lab}", round(cnt / n, 4),
                rel(nd), f"rank==1 & feature=={f!r}: count/persons")
    else:
        MISSING.append(rel(nd))

    # Priority groups (dashboard logic)
    s = "Priority groups (dashboard)"
    po = ART / "patient_outputs.parquet"
    try:
        from app.dashboard_data import PRIORITY_ORDER, add_priority
        if po.exists():
            vc = add_priority(pd.read_parquet(po)).priority.value_counts()
            for lab in PRIORITY_ORDER:
                add(s, lab, int(vc.get(lab, 0)), rel(po), "app.dashboard_data.add_priority -> priority counts")
        else:
            MISSING.append(rel(po))
    except ImportError as e:
        MISSING.append(f"app.dashboard_data.add_priority not importable ({e})")

    write(ROWS, MISSING)
    print(f"froze {len(ROWS)} numbers; missing sources: {len(MISSING)}")
    for m in MISSING:
        print("  MISSING", m)


# ---- Function fmt() ------------------------------------------------------------------------------
def fmt(v):
    if isinstance(v, float):
        return (f"{v:.4f}".rstrip("0").rstrip(".") or "0") if abs(v) < 100 else f"{v:,.1f}"
    if isinstance(v, int) and not isinstance(v, bool):
        return f"{v:,}"
    if isinstance(v, (dict, list)):
        return json.dumps(v)
    return str(v)


# ---- Function write() ----------------------------------------------------------------------------
def write(rows, missing):
    now = datetime.now().isoformat(timespec="seconds")
    sources = sorted({r["source"] for r in rows})
    mtimes = {s: datetime.fromtimestamp((ROOT / s).stat().st_mtime).isoformat(timespec="seconds") for s in sources}
    (RES / "final_results.json").write_text(json.dumps(
        {"generated_at": now, "rows": rows, "missing": missing, "source_modified": mtimes}, indent=2, default=str))
    L = ["# CARE-Lens final results (frozen)", "",
         f"*Generated by `src/freeze_results.py` on {now}. Every value is read from the listed file and key; "
         "nothing is typed in. Re-run `python run_all.py --only freeze` after any pipeline change.*", "",
         "| # | Section | Metric | Value | Source | Key |", "|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        L.append(f"| {i} | {r['section']} | {r['metric'].replace('|', '/')} | {fmt(r['value'])} | `{r['source']}` | "
                 f"`{str(r['key']).replace('|', '/')}` |")
    L += ["", "## Source files (last modified)", "", "| File | Modified |", "|---|---|",
          *[f"| `{s}` | {m} |" for s, m in mtimes.items()]]
    if missing:
        L += ["", "## Missing sources", "", *[f"- {m}" for m in missing]]
    (RES / "final_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    main()


####################################################################################################
# SECTION 27: 15. AI review agent
# FILE: src/run_agent.py
#
# WHAT THIS CODE IS FOR:
#   Step 15. Runs the AI review agent over the review list and saves each verified note.
####################################################################################################

"""Generate verified provider review notes for the CARE-Lens review list.

    python src/run_agent.py                       # "High need + gap risk", top 200 by care-gap risk, auto mode
    python src/run_agent.py --limit 20            # first 20 only (pilot)
    python src/run_agent.py --groups "High need + gap risk,Gap risk only" --per-group --limit 50
    python src/run_agent.py --groups all --per-group --limit 25
    python src/run_agent.py --offline             # force the deterministic template writer
    python src/run_agent.py --judge               # add the LLM-judge check (live mode only)

Mode: LIVE (Anthropic SDK, model from CARELENS_LLM_MODEL, default claude-sonnet-5-5) when ANTHROPIC_API_KEY
is set, otherwise OFFLINE (template writer). The log states which mode ran. The key is never printed.
A hard cap of HARD_CAP patients per run applies whatever --limit says.

Outputs
    artifacts/review_notes.jsonl            one note per line (dashboard contract)
    reports/results/agent_evaluation.md     pass rate, notes per priority group, actions, stress test, example
    reports/results/agent_run.log           run log (mode line, per-note tokens/cost in live mode)
    reports/results/agent_traces.jsonl      tool-call traces (live mode)
"""
# from __future__ import annotations  (moved to the top of this combined file)

import argparse
import copy
import json
import logging
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from carelens import config as C  # noqa: E402
from carelens.agent import tools as T  # noqa: E402
from carelens.agent.agent import ReviewNoteAgent  # noqa: E402
from carelens.agent.llm import PRICES, ClaudeLLM, Usage, credentials_present  # noqa: E402
from carelens.agent.verify import _allowed_numbers, _number_supported, issue_code, verify_note  # noqa: E402

NOTES_PATH = C.ARTIFACTS / "review_notes.jsonl"
EVAL_PATH = C.RESULTS / "agent_evaluation.md"
TRACE_PATH = C.RESULTS / "agent_traces.jsonl"
LOG_PATH = C.RESULTS / "agent_run.log"

DEFAULT_GROUPS = ["High need + gap risk"]
DEFAULT_LIMIT = 200
HARD_CAP = 500            # absolute maximum notes per run (cost guard for live mode)

log = logging.getLogger("carelens.agent")


# ---- Function setup_logging() --------------------------------------------------------------------
def setup_logging(path: Path = LOG_PATH):
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.propagate = False


# ---- Function patient_table(): One row per person: DUPERSID, gap risk, gap flag, needs-care... ----
# ----------------------------------------------------------------------------- cohort
def patient_table(store: T.PatientStore):
    """One row per person: DUPERSID, gap risk, gap flag, needs-care prob/call, priority group."""
    o = store.oof[[C.ID, "risk"]].copy()
    thr = float(store.meta["threshold"])
    age = o[C.ID].map(store.analytic.set_index(C.ID)["AGEY1X"])
    o["care_gap_flag"] = (o["risk"] >= thr) & ~(age < C.GAP_LIST_MIN_AGE)  # adults only
    if store.has_need:
        need = store.outputs[[C.ID, "needs_care_prob"]].drop_duplicates(C.ID)
        o = o.merge(need, on=C.ID, how="left")
        o["needs_care"] = (o["needs_care_prob"] >= store.need_threshold) & o["needs_care_prob"].notna()
    else:
        o["needs_care_prob"], o["needs_care"] = np.nan, False
    o["priority_group"] = [T.priority_group(n, g) for n, g in zip(o["needs_care"], o["care_gap_flag"])]
    return o


# ---- Function resolve_groups() -------------------------------------------------------------------
def resolve_groups(spec: str | None) -> list[str]:
    if not spec:
        return list(DEFAULT_GROUPS)
    if spec.strip().lower() == "all":
        return list(T.PRIORITY_ORDER)
    groups = [g.strip() for g in spec.split(",") if g.strip()]
    bad = [g for g in groups if g not in T.PRIORITY_ORDER]
    if bad:
        raise SystemExit(f"unknown priority group(s) {bad}; choose from {T.PRIORITY_ORDER} or 'all'")
    return groups


# ---- Function select_patients(): {DUPERSID: priority_group}, highest care-gap risk first, capped... ----
def select_patients(store: T.PatientStore, groups: list[str], limit: int, per_group: bool = False,
                    hard_cap: int = HARD_CAP) -> dict[int, str]:
    """{DUPERSID: priority_group}, highest care-gap risk first, capped at min(limit, hard_cap) in total
    (or per group with per_group=True, still under the total hard cap)."""
    tab = patient_table(store)
    if not store.has_need:
        log.warning("needs-care outputs missing -> priority groups use the care-gap flag only")
    tab = tab[tab["priority_group"].isin(groups)].sort_values("risk", ascending=False, kind="mergesort")
    if per_group:
        tab = tab.groupby("priority_group", sort=False).head(limit)
        tab = tab.sort_values("risk", ascending=False, kind="mergesort")
    else:
        tab = tab.head(limit)
    if len(tab) > hard_cap:
        log.warning("selection of %d patients exceeds the hard cap; keeping the top %d by care-gap risk",
                    len(tab), hard_cap)
        tab = tab.head(hard_cap)
    return {int(i): g for i, g in zip(tab[C.ID], tab["priority_group"])}


# ---- Function mutations(): Inject one known hallucination per mutant; the verifier should reject... ----
# ----------------------------------------------------------------------------- verifier stress test
def mutations(note: dict, store: T.PatientStore, rng: random.Random) -> dict[str, dict]:
    """Inject one known hallucination per mutant; the verifier should reject every one of them
    (except 'unverifiable_claim', which only the LLM judge can catch - reported honestly)."""
    pid = note["DUPERSID"]
    drv = {d["feature"]: d for d in store.driver_rows(pid)}
    ndrv = {d["feature"]: d for d in store.need_driver_rows(pid)}
    pb = store.playbook
    ctx = T.get_risk_context(store, pid)
    out = {}

    m = copy.deepcopy(note)
    other = [f for f in T.model_features(store.meta) if f not in drv]
    f = rng.choice(other)
    m["drivers"].append({"feature": f, "label": T.label_of(f), "value_text": "yes", "direction": "raises risk"})
    out["fake_driver"] = m

    m = copy.deepcopy(note)
    m["drivers"][0]["value_text"] = m["drivers"][0]["value_text"] + " (twice)"
    out["altered_value"] = m

    m = copy.deepcopy(note)
    d0 = m["drivers"][0]
    d0["direction"] = "lowers risk" if d0["direction"] == "raises risk" else "raises risk"
    out["flipped_direction"] = m

    m = copy.deepcopy(note)
    m["actions"].append({"action_id": "HOME_VISIT", "action": "Schedule a home visit", "rationale": "Invented.",
                         "driver": m["drivers"][0]["feature"]})
    out["fake_action"] = m

    m = copy.deepcopy(note)
    used = {a["action_id"] for a in m["actions"]}
    for act in pb["actions"]:
        if act["id"] in used or any(t["feature"] == "*" for t in act["triggers"]):
            continue
        anchor = next((d for d in m["drivers"] if not any(
            T.trigger_holds(t, d["feature"], drv[d["feature"]].get("value_raw")) for t in act["triggers"])), None)
        if anchor:
            m["actions"].append({"action_id": act["id"], "action": act["title"], "rationale": act["rationale"],
                                 "driver": anchor["feature"]})
            break
    out["untriggered_action"] = m

    m = copy.deepcopy(note)
    pct = f"{round(note['risk'] * 100)}%"
    allowed = _allowed_numbers(ctx, [f["value_text"] for f in T.get_patient_profile(store, pid)["facts"]]
                               + [d["value_text"] for d in drv.values()] + [d["label"] for d in drv.values()]
                               + [d["value_text"] for d in ndrv.values()] + [d["label"] for d in ndrv.values()])
    cands = [v for v in range(1, 100) if not _number_supported(float(v), allowed)]
    wrong = f"{rng.choice(cands)}%"
    m["summary"] = m["summary"].replace(pct, wrong, 1) if pct in m["summary"] else m["summary"] + f" Risk is {wrong}."
    out["wrong_number"] = m

    m = copy.deepcopy(note)
    m["summary"] += " The patient also had 37 emergency room visits."
    out["invented_number"] = m

    m = copy.deepcopy(note)
    m["summary"] += " Their CARE_GAP_Y2 outcome is already known."
    out["leaked_feature"] = m

    m = copy.deepcopy(note)
    m["summary"] += " The patient suffers from depression."
    out["diagnosis"] = m

    m = copy.deepcopy(note)
    m["urgency"] = {"high": "low", "medium": "high", "low": "high"}[note["urgency"]]
    out["wrong_urgency"] = m

    m = copy.deepcopy(note)
    m["summary"] += " The patient lives alone and lacks transportation."
    out["unverifiable_claim"] = m

    if "priority_group" in note:                     # two-model fields
        group = note["priority_group"]
        others = [g for g in T.PRIORITY_ORDER if g != group]

        m = copy.deepcopy(note)
        m["priority_group"] = rng.choice(others)
        out["wrong_priority_group"] = m

        m = copy.deepcopy(note)
        m["summary"] = m["summary"].replace(group, rng.choice(others), 1) if group in m["summary"] else \
            m["summary"] + f" Priority group: {rng.choice(others)}."
        out["priority_group_claim"] = m

        m = copy.deepcopy(note)
        said, flip = ("likely needs care", "unlikely to need care") if note["needs_care"] else \
            ("unlikely to need care", "likely needs care")
        m["summary"] = m["summary"].replace(said, flip, 1) if said in m["summary"] else \
            m["summary"] + f" The patient is {flip}."
        out["need_call_contradiction"] = m

        m = copy.deepcopy(note)
        m["needs_care_prob"] = round(min(1.0, note["needs_care_prob"] + 0.1) if note["needs_care_prob"] < 0.9
                                     else note["needs_care_prob"] - 0.1, 4)
        out["wrong_need_prob"] = m

        m = copy.deepcopy(note)
        f = rng.choice([x for x in T.model_features(store.meta) if x not in ndrv])
        m["need_drivers"].append({"feature": f, "label": T.label_of(f), "value_text": "yes",
                                  "direction": "raises need"})
        out["fake_need_driver"] = m

        if note["need_drivers"]:
            m = copy.deepcopy(note)
            d0 = m["need_drivers"][0]
            d0["direction"] = "lowers need" if d0["direction"] == "raises need" else "raises need"
            out["flipped_need_direction"] = m

        m = copy.deepcopy(note)
        wrong_pa = T.priority_action(pb, rng.choice(others))
        if wrong_pa:
            m["actions"] = [a for a in m["actions"] if a["driver"] != ""]
            m["actions"].insert(0, {"action_id": wrong_pa["id"], "action": wrong_pa["title"],
                                    "rationale": wrong_pa["rationale"], "driver": ""})
            out["wrong_priority_action"] = m

        m = copy.deepcopy(note)
        m["summary"] += (" The patient is not flagged by the care-gap model." if ctx["flagged"]
                         else " The patient is flagged for review by the care-gap model.")
        out["gap_flag_contradiction"] = m
    return out


# ---- Function stress_test() ----------------------------------------------------------------------
def stress_test(notes: list[dict], store: T.PatientStore, seed: int = C.SEED):
    rng = random.Random(seed)
    caught, total = Counter(), Counter()
    for n in notes:
        if not n["verification"]["passed"]:
            continue
        base = {k: v for k, v in n.items() if k != "verification"}
        for kind, m in mutations(base, store, rng).items():
            total[kind] += 1
            caught[kind] += int(not verify_note(m, store)["passed"])
    return {k: (caught[k], total[k]) for k in total}


# ---- Function group_demo(): Offline notes (not written to review_notes.jsonl) for the top-k of... ----
# ----------------------------------------------------------------------------- priority-group demo
def group_demo(store: T.PatientStore, per_group: int) -> list[dict]:
    """Offline notes (not written to review_notes.jsonl) for the top-k of EVERY priority group, to show
    that the suggested actions differ by group. Uses the template writer, so it costs nothing."""
    if per_group <= 0 or not store.has_need:
        return []
    ids = select_patients(store, list(T.PRIORITY_ORDER), per_group, per_group=True)
    agent = ReviewNoteAgent(store, llm=None)
    return [agent.write_note(pid) for pid in ids]


# ---- Function _pass_row() ------------------------------------------------------------------------
# ----------------------------------------------------------------------------- report
def _pass_row(label, sub):
    p = sum(x["verification"]["passed"] for x in sub)
    return (f"| {label} | {len(sub)} | {p} | {p / len(sub):.1%} | "
            f"{np.mean([x['verification']['score'] for x in sub]):.3f} | "
            f"{np.mean([len(x['actions']) for x in sub]):.2f} | {np.mean([len(x['drivers']) for x in sub]):.2f} | "
            f"{np.mean([len(x.get('need_drivers', [])) for x in sub]):.2f} |")


# ---- Function write_report() ---------------------------------------------------------------------
def write_report(notes, cohort, stress, mode, elapsed, store, llm=None, demo=None, sel=None, path=EVAL_PATH):
    n = len(notes)
    demo = demo or []
    sel = sel or {}
    issues = Counter(issue_code(i) for x in notes for i in x["verification"]["issues"])
    sev = Counter(i.split(" ", 1)[0] for x in notes for i in x["verification"]["issues"])
    acts = Counter(a["action_id"] for x in notes for a in x["actions"])
    urg = Counter(x["urgency"] for x in notes)
    by_group = {g: [x for x in notes if x.get("priority_group", cohort.get(int(x["DUPERSID"]))) == g]
                for g in T.PRIORITY_ORDER}
    by_group = {g: v for g, v in by_group.items() if v}
    tab = patient_table(store)
    sizes = tab["priority_group"].value_counts()
    L = ["# CARE-Lens review-note agent: evaluation", "",
         f"- Mode: `{mode}` ({'LIVE - Anthropic SDK' if llm is not None else 'OFFLINE - template writer, no API calls'})",
         f"- Driver sources: care gap `{store.drivers_source}`; needs care "
         f"`{'artifacts/need_drivers.parquet' if store.need_drivers is not None else 'unavailable'}`",
         f"- Selection: groups {sel.get('groups')}, sorted by care-gap risk, limit {sel.get('limit')}"
         f"{' per group' if sel.get('per_group') else ''}, hard cap {HARD_CAP}",
         f"- Notes generated: {n}",
         f"- Care-gap threshold {store.meta['threshold']:.4f} (flag rate {store.meta.get('flag_rate')}); "
         f"needs-care cut-off {store.need_threshold:.4f}" if store.need_threshold is not None else
         f"- Care-gap threshold {store.meta['threshold']:.4f}; needs-care cut-off unavailable",
         f"- Wall time: {elapsed:.1f}s ({elapsed / max(n, 1):.3f}s per note)", ""]
    if llm is not None:
        u = llm.usage
        L += [f"- API calls: {u.calls}; retries {u.retries}; input tokens {u.input_tokens:,}; output "
              f"{u.output_tokens:,}; cache read {u.cache_read:,}; cache write {u.cache_write:,}; "
              f"est. cost ${u.cost(llm.model):.2f} (list price for `{llm.model}`)", ""]
    L += ["## Priority groups (whole population)", "", "| Priority group | People | Notes this run |",
          "|---|---:|---:|"]
    for g in T.PRIORITY_ORDER:
        L.append(f"| {g} | {int(sizes.get(g, 0)):,} | {len(by_group.get(g, []))} |")
    L += ["", "## Faithfulness verification", "",
          "Offline notes are assembled from the same tools the verifier reads, so a ~100% pass rate there is a "
          "consistency check of the pipeline, not evidence of LLM faithfulness. The informative numbers are (a) the "
          "stress test below and (b) the pass rate once the notes are written by Claude (live mode).", "",
          "| Priority group | Notes | Passed | Pass rate | Mean score | Avg actions | Avg gap drivers | Avg need drivers |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g, sub in by_group.items():
        L.append(_pass_row(g, sub))
    if n:
        L.append(_pass_row("all", notes))
    L += ["", "### Issue types", ""]
    if issues:
        L += ["| Issue | Count |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in issues.most_common()]
        L += ["", f"Severity counts: {dict(sev)}"]
    else:
        L.append("No issues raised.")
    L += ["", "## Suggested actions", "", "| Action | Notes | Share of notes |", "|---|---:|---:|"]
    for k, v in acts.most_common():
        L.append(f"| {k} | {v} | {v / n:.0%} |")
    L += ["", f"Urgency distribution: {dict(urg)}", ""]
    if demo:
        L += ["## Actions by priority group (offline demo, not written to review_notes.jsonl)", "",
              f"Top {sel.get('demo_per_group')} people by care-gap risk in every group, written by the offline "
              "template writer, to show that the first (priority) action changes with the group and that "
              "driver-based actions appear only for care-gap-flagged groups.", "",
              "| Priority group | Notes | Passed | Priority action | Avg driver actions | Driver actions seen |",
              "|---|---:|---:|---|---:|---|"]
        for g in T.PRIORITY_ORDER:
            sub = [x for x in demo if x.get("priority_group") == g]
            if not sub:
                continue
            pas = sorted({a["action_id"] for x in sub for a in x["actions"] if a["driver"] == ""})
            drv = [a["action_id"] for x in sub for a in x["actions"] if a["driver"] != ""]
            L.append(f"| {g} | {len(sub)} | {sum(x['verification']['passed'] for x in sub)} | {', '.join(pas)} | "
                     f"{len(drv) / len(sub):.2f} | {', '.join(sorted(set(drv))) or '-'} |")
        L.append("")
    L += ["## Verifier stress test (injected hallucinations)", "",
          "Each passing note is copied and one known error is injected; a good verifier rejects the copy.",
          "", "| Injected error | Caught | Total | Catch rate |", "|---|---:|---:|---:|"]
    for k, (c, t) in stress.items():
        L.append(f"| {k} | {c} | {t} | {c / t:.0%} |")
    L += ["", "`unverifiable_claim` (a plausible free-text fact with no number or variable code) is outside what "
              "deterministic checks can see; it is the reason for the optional LLM-judge pass (`--judge`, needs a key). "
              "`wrong_number` injects a value absent from the patient's data; a wrong number that happens to equal "
              "some other value in the data (e.g. the flag rate) would not be caught by the number check. "
              "The two-model rows (`wrong_priority_group` ... `gap_flag_contradiction`) test the new checks: "
              "structured fields against both models, need drivers, the priority action, and free-text claims "
              "about the needs-care call, the care-gap flag and the priority group.", "", "## Example note", ""]
    if n:
        x = notes[0]
        L += [f"DUPERSID {x['DUPERSID']} - priority group **{x.get('priority_group', 'n/a')}**; needs care "
              f"{x.get('needs_care_prob', 'n/a')} ({x.get('needs_care_call', 'n/a')}); care-gap risk {x['risk']:.4f} "
              f"(percentile {x['risk_percentile']}, flagged {x.get('care_gap_flag', 'n/a')}); urgency {x['urgency']}; "
              f"generated by `{x['generated_by']}`", "", f"> {x['summary']}", "",
              "Needs-care drivers: " + ("; ".join(f"{d['label']} = {d['value_text']} ({d['direction']})"
                                                  for d in x.get("need_drivers", [])) or "none"), "",
              "Care-gap drivers: " + "; ".join(f"{d['label']} = {d['value_text']} ({d['direction']})"
                                               for d in x["drivers"]), "",
              "Actions:", ""] + [f"- **{a['action_id']}** ({a['driver'] or 'priority group'}): {a['action']}"
                                 for a in x["actions"]] + \
             ["", "Caveats:", ""] + [f"- {c}" for c in x["caveats"]] + \
             ["", f"Verification: passed={x['verification']['passed']}, score={x['verification']['score']}, "
                  f"issues={x['verification']['issues']}", ""]
    L += ["## To run live", "",
          "Live mode starts automatically when `ANTHROPIC_API_KEY` is set (PowerShell, from the project root):", "",
          "```powershell",
          '$env:ANTHROPIC_API_KEY = "<your key>"          # current session only; never commit or print it',
          '$env:CARELENS_LLM_MODEL = "claude-sonnet-5-5"  # optional (this is the default)',
          '$env:CARELENS_EFFORT = "medium"                # optional (this is the default)',
          "python src/run_agent.py --limit 20             # pilot: 20 notes, check agent_run.log for tokens/cost",
          "python src/run_agent.py                        # default: High need + gap risk, top 200 by gap risk",
          "python src/run_agent.py --judge --limit 20     # add the LLM-judge pass",
          "```", "",
          "Env vars: `ANTHROPIC_API_KEY` (required for live), `CARELENS_LLM_MODEL` (default `claude-sonnet-5-5`), "
          "`CARELENS_EFFORT` (default `medium`), `CARELENS_OFFLINE=1` (forces offline even with a key). The run log "
          "(`reports/results/agent_run.log`) has one `MODE: LIVE ...` or `MODE: OFFLINE ...` line; in live mode it logs "
          "tokens, cache reads and estimated cost per API call and per note. At most "
          f"{HARD_CAP} patients per run regardless of `--limit`.", "",
          "### What still needs a real key to evaluate", "",
          "- Faithfulness pass rate of Claude-written notes (before and after the one repair turn); offline pass "
          "rates above are a pipeline-consistency check only.",
          "- How often Claude summaries contradict the needs-care call, gap flag or priority group (the new checks "
          "are exercised here only by injected errors).",
          "- LLM-judge catch rate for unverifiable free-text claims (`--judge`).",
          "- Real token use, prompt-cache hit rate (`cache read` > 0 after the first call), latency and cost per note.",
          "- Refusal/fallback frequency and readability of the notes for clinicians (needs human review).", ""]
    Path(path).write_text("\n".join(L), encoding="utf-8")


# ---- Function run() ------------------------------------------------------------------------------
# ----------------------------------------------------------------------------- run
def run(store: T.PatientStore, llm, cohort: dict[int, str], *, judge=False, max_steps=8,
        notes_path: Path = NOTES_PATH, trace_path: Path = TRACE_PATH):
    agent = ReviewNoteAgent(store, llm=llm, max_steps=max_steps, judge=judge)
    if llm is not None:
        p = PRICES.get(llm.model)
        log.info("MODE: LIVE - Anthropic SDK, model=%s, effort=%s, prompt caching on system prompt + tools, "
                 "retries=%d; %d patients", llm.model, llm.effort, llm.max_retries, len(cohort))
        if p is None:
            log.warning("no list price for %s; cost estimates use the Opus price", llm.model)
    else:
        why = "forced (--offline / CARELENS_OFFLINE=1)" if os.environ.get("CARELENS_OFFLINE") == "1" \
            else "no ANTHROPIC_API_KEY in the environment"
        log.info("MODE: OFFLINE - template writer (%s); same tools, same verifier; %d patients", why, len(cohort))
    notes = []
    t0 = time.perf_counter()
    for i, pid in enumerate(cohort, 1):
        before = llm.usage.snapshot() if llm is not None else None
        note = agent.write_note(pid)
        notes.append(note)
        if llm is not None:
            after = llm.usage.snapshot()
            d = {k: after[k] - before[k] for k in after}
            cost = Usage(**{k: v for k, v in d.items() if k != "calls"}).cost(llm.model)
            log.info("note %d/%d DUPERSID=%s group=%s by=%s passed=%s calls=%d in=%d out=%d cache_read=%d "
                     "cache_write=%d est_cost=$%.4f (run total $%.4f)", i, len(cohort), pid, cohort[pid],
                     note["generated_by"], note["verification"]["passed"], d["calls"], d["input_tokens"],
                     d["output_tokens"], d["cache_read"], d["cache_write"], cost, llm.usage.cost(llm.model))
        elif i % 50 == 0 or i == len(cohort):
            log.info("  %d/%d notes; passed so far %d", i, len(cohort),
                     sum(x["verification"]["passed"] for x in notes))
    elapsed = time.perf_counter() - t0
    with Path(notes_path).open("w", encoding="utf-8") as fh:
        for x in notes:
            fh.write(json.dumps(x, default=T.json_default) + "\n")
    if agent.traces:
        with Path(trace_path).open("w", encoding="utf-8") as fh:
            for pid, tr in agent.traces.items():
                fh.write(json.dumps({"DUPERSID": pid, "trace": tr}, default=T.json_default) + "\n")
    return notes, agent.mode, elapsed


# ---- Function main(): runs this file's work from start to finish ---------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help=f"max notes (default {DEFAULT_LIMIT}; hard cap {HARD_CAP})")
    ap.add_argument("--top", type=int, default=None, help=argparse.SUPPRESS)      # legacy alias of --limit
    ap.add_argument("--groups", default=None,
                    help=f"comma-separated priority groups or 'all' (default: {DEFAULT_GROUPS[0]!r})")
    ap.add_argument("--per-group", action="store_true", help="apply --limit to each group instead of in total")
    ap.add_argument("--demo-per-group", type=int, default=5,
                    help="offline demo notes per priority group for the report (not saved; 0 = off)")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--max-steps", type=int, default=8)
    args = ap.parse_args(argv)
    if args.offline:
        os.environ["CARELENS_OFFLINE"] = "1"
    setup_logging()

    limit = args.limit if args.limit is not None else (args.top if args.top is not None else DEFAULT_LIMIT)
    if limit < 1:
        raise SystemExit("--limit must be >= 1")
    if limit > HARD_CAP:
        log.warning("--limit %d exceeds the hard cap; using %d", limit, HARD_CAP)
        limit = HARD_CAP
    groups = resolve_groups(args.groups)

    store = T.PatientStore()
    cohort = select_patients(store, groups, limit, per_group=args.per_group)
    store.prefetch_fallback(list(cohort))
    log.info("selected %d patients from %s (sorted by care-gap risk; limit %d%s); drivers=%s",
             len(cohort), groups, limit, " per group" if args.per_group else "", store.drivers_source)
    llm = ClaudeLLM() if credentials_present() else None

    notes, mode, elapsed = run(store, llm, cohort, judge=args.judge, max_steps=args.max_steps)
    stress = stress_test(notes, store)
    demo = group_demo(store, args.demo_per_group)
    write_report(notes, cohort, stress, mode, elapsed, store, llm, demo=demo,
                 sel={"groups": groups, "limit": limit, "per_group": args.per_group,
                      "demo_per_group": args.demo_per_group})
    p = sum(x["verification"]["passed"] for x in notes)
    log.info("pass rate %d/%d; wrote %s and %s", p, len(notes), NOTES_PATH, EVAL_PATH)
    if llm is not None:
        u = llm.usage
        log.info("usage: calls=%d in=%d out=%d cache_read=%d cache_write=%d est_cost=$%.2f", u.calls,
                 u.input_tokens, u.output_tokens, u.cache_read, u.cache_write, u.cost(llm.model))
    return 0


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    raise SystemExit(main())


####################################################################################################
# SECTION 28: 16. Export predictions to Excel
# FILE: src/export_predictions_excel.py
#
# WHAT THIS CODE IS FOR:
#   Step 16. Writes the per-person Excel file: both predictions, the priority group and the AI
#   note.
####################################################################################################

"""Export the per-person predictions and AI review notes to one readable Excel file.

    python src/export_predictions_excel.py

Reads  artifacts/patient_outputs.parquet  (both models' out-of-fold scores, written by src/train_need.py)
       artifacts/review_notes.jsonl       (AI review notes, written by src/run_agent.py)
Writes FOR_PROFESSOR/CARE-Lens Predictions (one row per person).xlsx  (sheets: Summary, Predictions, AI review notes)
"""
# from __future__ import annotations  (moved to the top of this combined file)

import json
from pathlib import Path

import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "FOR_PROFESSOR" / "CARE-Lens Predictions (one row per person).xlsx"
YN = {1: "Yes", 0: "No"}


# ---- Function group() ----------------------------------------------------------------------------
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


####################################################################################################
# SECTION 29: 17. Build the showcase folder
# FILE: src/make_showcase.py
#
# WHAT THIS CODE IS FOR:
#   Step 17. Rebuilds the FOR_PROFESSOR showcase folder from the latest reports, results and code.
####################################################################################################

"""Copy the key reports, decks, results, figures and code into FOR_PROFESSOR/ (one place to show).

    python src/make_showcase.py

Copies only; nothing in the pipeline reads from FOR_PROFESSOR/. Missing sources are reported, not fatal.
"""
# from __future__ import annotations  (moved to the top of this combined file)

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



# ==================================================================================================
# ==================================================================================================
# PART 4: DASHBOARD (app)
#
#   The Streamlit dashboard that shows both models' results per patient.
# ==================================================================================================
# ==================================================================================================

####################################################################################################
# SECTION 30: Dashboard app
# FILE: app/streamlit_app.py
#
# WHAT THIS CODE IS FOR:
#   The Streamlit dashboard: overview, review queue, patient detail, evidence and data pages.
####################################################################################################

"""CARE-Lens dashboard: proactive review of patients who will need care next year and may face a gap in it.

Run:  streamlit run app/streamlit_app.py
Every page degrades gracefully: a missing artifact shows "not generated yet - run X" instead of failing.
Look and feel (tokens, CSS, chart template, HTML components) lives in app/ui.py.
"""
# from __future__ import annotations  (moved to the top of this combined file)

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_data as D  # noqa: E402
import ui  # noqa: E402
from ui import GAP, GRID, INK, INK_2, LOWERS, MUTED, NAVY_2, NEED, NEUTRAL, RAISES  # noqa: E402

PAGES = ["Overview", "Review queue", "Patient detail", "Model & evidence", "Data"]
DISCLAIMER = ("Decision support only; requires clinician review. CARE-Lens ranks patients for proactive "
              "outreach - it does not diagnose, and a low score does not rule out a gap in care.")

st.set_page_config(page_title="CARE-Lens", page_icon=":material/health_and_safety:", layout="wide",
                   initial_sidebar_state="expanded")
ui.inject_css()


# ---- Function _mtime() ---------------------------------------------------------------------------
# ----------------------------------------------------------------------------- cached loaders
def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return -1.0


# ---- Function _cached() --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _cached(kind: str, path: str, mtime: float):
    p = Path(path)
    return {"json": D.read_json, "parquet": D.read_parquet, "csv": D.read_csv,
            "jsonl": D.read_jsonl}[kind](p)


# ---- Function load(): Cache keyed on path + modification time, so regenerated artifacts show up... ----
def load(kind: str, path: Path):
    """Cache keyed on path + modification time, so regenerated artifacts show up without restart."""
    return _cached(kind, str(path), _mtime(path))


# ---- Function meta() -----------------------------------------------------------------------------
def meta():
    return load("json", D.artifacts_dir() / "model_meta.json")


# ---- Function oof() ------------------------------------------------------------------------------
def oof():
    return load("parquet", D.artifacts_dir() / "oof_predictions.parquet")


# ---- Function drivers() --------------------------------------------------------------------------
def drivers():
    return load("parquet", D.artifacts_dir() / "patient_drivers.parquet")


# ---- Function notes() ----------------------------------------------------------------------------
def notes():
    return load("jsonl", D.artifacts_dir() / "review_notes.jsonl")


# ---- Function _live() ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _live(folder: str, m1: float, m2: float):
    return D.read_live_notes(Path(folder))


# ---- Function live_notes() -----------------------------------------------------------------------
def live_notes():
    r = D.results_dir()
    return _live(str(r), _mtime(r / "live_ollama_v2_all" / "notes.jsonl"), _mtime(r / "live_ollama_v2"))


# ---- Function need_meta() ------------------------------------------------------------------------
def need_meta():
    return load("json", D.artifacts_dir() / "need_meta.json")


# ---- Function outputs() --------------------------------------------------------------------------
def outputs():
    return load("parquet", D.artifacts_dir() / "patient_outputs.parquet")


# ---- Function need_drivers() ---------------------------------------------------------------------
def need_drivers():
    return load("parquet", D.artifacts_dir() / "need_drivers.parquet")


# ---- Function analytic() -------------------------------------------------------------------------
def analytic():
    return load("parquet", D.processed_dir() / "care_lens_analytic.parquet")


# ---- Function dictionary() -----------------------------------------------------------------------
def dictionary():
    return load("csv", D.processed_dir() / "data_dictionary.csv")


# ---- Function cleaning_log() ---------------------------------------------------------------------
def cleaning_log():
    return load("json", D.processed_dir() / "cleaning_log.json")


# ---- Function result_csv() -----------------------------------------------------------------------
def result_csv(name: str):
    return load("csv", D.results_dir() / name)


# ---- Function need_threshold(): Needs-care decision cut-off (Youden J), read from... -------------
def need_threshold():
    """Needs-care decision cut-off (Youden J), read from need_meta.json["decision_threshold"]."""
    t = (need_meta() or {}).get("decision_threshold")
    return float(t) if t is not None else None


# ---- Function _queue() ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _queue(oof_m: float, an_m: float, notes_m: float, meta_m: float, out_m: float, nmeta_m: float):
    o = oof()
    if o is None:
        return None
    m = meta() or {}
    q = D.add_priority(D.build_queue(o, analytic(), notes(), m.get("threshold"), outputs=outputs()))
    if "needs_care_prob" in q:
        t = need_threshold()
        q["needs_care_label"] = [D.need_care_label(p, t) for p in q["needs_care_prob"]]
    return q


# ---- Function queue() ----------------------------------------------------------------------------
def queue():
    a = D.artifacts_dir()
    return _queue(_mtime(a / "oof_predictions.parquet"),
                  _mtime(D.processed_dir() / "care_lens_analytic.parquet"),
                  _mtime(a / "review_notes.jsonl"), _mtime(a / "model_meta.json"),
                  _mtime(a / "patient_outputs.parquet"), _mtime(a / "need_meta.json"))


# ---- Function missing() --------------------------------------------------------------------------
# ----------------------------------------------------------------------------- small helpers
def missing(what: str, key: str | None = None):
    st.info(f"**{what}** not generated yet - run `{D.PRODUCER.get(key or what, 'python run_all.py')}`.",
            icon=":material/hourglass_empty:")


# ---- Function pct() ------------------------------------------------------------------------------
def pct(x, d=1):
    try:
        return "n/a" if x is None or pd.isna(x) else f"{100 * float(x):.{d}f}%"
    except (TypeError, ValueError):
        return "n/a"


# ---- Function num() ------------------------------------------------------------------------------
def num(x, d=3):
    try:
        return "n/a" if x is None else f"{float(x):.{d}f}"
    except (TypeError, ValueError):
        return "n/a"


# ---- Function ci_text() --------------------------------------------------------------------------
def ci_text(ci, d=3):
    return f"95% CI {ci[0]:.{d}f} to {ci[1]:.{d}f}" if ci and len(ci) == 2 else ""


# ---- Function open_patient() ---------------------------------------------------------------------
def open_patient(pid):
    st.session_state["patient_id"] = int(pid)
    st.session_state["detail_pick"] = int(pid)
    st.session_state["nav"] = "Patient detail"


# ---- Function scored_frame(): Per-person scores + outcomes for both models (patient_outputs),... ----
def scored_frame():
    """Per-person scores + outcomes for both models (patient_outputs), else the gap model alone (OOF)."""
    po = outputs()
    if po is not None and {"care_gap_risk", "care_gap_actual"} <= set(po.columns):
        return po
    o = oof()
    if o is None:
        return None
    return o.rename(columns={"risk": "care_gap_risk", "y": "care_gap_actual"})


# ---- Function roc_curve_points() -----------------------------------------------------------------
@st.cache_data(show_spinner=False)
def roc_curve_points(y: np.ndarray, p: np.ndarray, grid: int = 201):
    from sklearn.metrics import roc_auc_score, roc_curve
    fpr, tpr, _ = roc_curve(y, p)
    xs = np.linspace(0, 1, grid)
    return xs, np.interp(xs, fpr, tpr), float(roc_auc_score(y, p))


# ---- Function decile_table() ---------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def decile_table(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    d = pd.DataFrame({"y": y, "p": p})
    d["decile"] = pd.qcut(d["p"].rank(method="first"), 10, labels=False) + 1
    return d.groupby("decile").agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()


# ---- Function operating_curve() ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def operating_curve(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    rates = tuple(np.round(np.arange(0.02, 0.505, 0.01), 2))
    return D.threshold_table(y, p, rates)


# ---- Function roc_chart() ------------------------------------------------------------------------
# ----------------------------------------------------------------------------- charts
def roc_chart(curves: list[tuple[str, str, np.ndarray, np.ndarray, float]], key: str):
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=NEUTRAL, width=1),
                    hoverinfo="skip", showlegend=False)
    for name, color, xs, ys, auc in curves:
        fig.add_scatter(x=xs, y=ys, mode="lines", name=f"{name} (AUROC {auc:.3f})", line=dict(color=color, width=2.5),
                        hovertemplate=f"{name}<br>False-positive rate %{{x:.0%}}<br>True-positive rate %{{y:.0%}}<extra></extra>")
    fig.add_annotation(x=0.62, y=0.5, text="random guess", showarrow=False, textangle=-38,
                       font=dict(color=MUTED, size=11))
    fig.update_layout(xaxis=dict(title="False-positive rate", tickformat=".0%", range=[0, 1]),
                      yaxis=dict(title="True-positive rate", tickformat=".0%", range=[0, 1.02]),
                      hovermode="closest")
    ui.chart(fig, key, 330)


# ---- Function driver_chart() ---------------------------------------------------------------------
def driver_chart(d: pd.DataFrame, xlabel: str = "Contribution to risk (SHAP, log-odds)",
                 raises: str = "raises risk", lowers: str = "lowers risk", key: str = "gap"):
    d = d.copy()
    lab = (d["label"] if "label" in d else d["feature"]).astype(str)
    vt = d["value_text"].astype(str) if "value_text" in d else lab
    d["name"] = [v if len(v) <= 58 else v[:56] + "..." for v in vt]
    d["what"] = lab
    if "direction" not in d or not set(d["direction"]) <= {raises, lowers}:
        d["direction"] = np.where(d["shap"] > 0, raises, lowers)
    d = d.iloc[::-1]
    fig = go.Figure()
    for dirn, color in [(raises, RAISES), (lowers, LOWERS)]:
        s = d[d.direction == dirn]
        if len(s):
            fig.add_bar(x=s["shap"], y=s["name"], orientation="h", name=dirn.capitalize(),
                        marker=dict(color=color, line=dict(width=0), cornerradius=4), customdata=s["what"],
                        hovertemplate="<b>%{customdata}</b><br>%{y}<br>SHAP %{x:+.3f} log-odds<extra>" + dirn + "</extra>")
    fig.add_vline(x=0, line_width=1, line_color=INK_2)
    fig.update_layout(barmode="relative", bargap=0.42, xaxis_title=xlabel,
                      yaxis=dict(categoryorder="array", categoryarray=list(d["name"]), showgrid=False,
                                 tickfont=dict(color=INK, size=12), showline=False),
                      margin=dict(l=8, r=16, t=30, b=8))
    ui.chart(fig, f"drivers_{key}", 70 + 44 * len(d))
    cols = [c for c in ["rank", "label", "signal", "value_text", "direction", "shap"] if c in d]
    with st.expander("Driver table"):
        st.dataframe(d.iloc[::-1][cols].round(3), hide_index=True, width="stretch")


# ---- Function dot_ci_chart(): Point + 95% CI whisker per row; `highlight` rows in `color`, the... ----
def dot_ci_chart(df: pd.DataFrame, label: str, val: str, lo: str, hi: str, key: str, highlight=None,
                 color=NAVY_2, xtitle="AUROC", ref: float | None = None, ref_label: str = "", height=None):
    """Point + 95% CI whisker per row; `highlight` rows in `color`, the rest neutral."""
    d = df.sort_values(val)
    hl = d[label].map(highlight) if highlight else pd.Series(True, index=d.index)
    fig = go.Figure()
    for flag, c in [(False, NEUTRAL), (True, color)]:
        s = d[hl == flag]
        if not len(s):
            continue
        fig.add_scatter(x=s[val], y=s[label], mode="markers", showlegend=False,
                        marker=dict(color=c, size=11, line=dict(color="#ffffff", width=2)),
                        error_x=dict(type="data", symmetric=False, array=s[hi] - s[val], arrayminus=s[val] - s[lo],
                                     color=c, thickness=1.6, width=0),
                        customdata=np.stack([s[lo], s[hi]], axis=1),
                        hovertemplate="<b>%{y}</b><br>" + xtitle + " %{x:.3f}<br>95% CI %{customdata[0]:.3f} to "
                                      "%{customdata[1]:.3f}<extra></extra>")
    if ref is not None:
        fig.add_vline(x=ref, line_width=1, line_color=MUTED)
        fig.add_annotation(x=ref, y=1.0, yref="paper", text=ref_label, showarrow=False, xanchor="left",
                           yanchor="bottom", font=dict(color=MUTED, size=11))
    fig.update_layout(xaxis_title=xtitle, yaxis=dict(showgrid=False, tickfont=dict(color=INK, size=12),
                                                     categoryorder="array", categoryarray=list(d[label])),
                      margin=dict(l=8, r=16, t=24, b=8))
    ui.chart(fig, key, height or (60 + 34 * len(d)))


# ---- Function page_overview() --------------------------------------------------------------------
# ----------------------------------------------------------------------------- pages
def page_overview():
    log, m, nm, q = cleaning_log() or {}, meta() or {}, need_meta() or {}, queue()
    n = log.get("final_persons") or (len(oof()) if oof() is not None else None)
    hh = log.get("households")
    ui.hero("UMBC capstone · proactive clinical review", "CARE-Lens",
            "From one year of survey data, CARE-Lens predicts who will need care next year and who may be unable "
            "to get it because of cost, then ranks those patients for a care team to review.",
            [c for c in ["MEPS Panels 24 + 25 (2019 to 2021)",
                         f"{n:,} persons · {hh:,} households" if n and hh else None,
                         "Household-grouped 5-fold CV", "Two models · 32 year-1 features"] if c])

    ncv, gcv = nm.get("cv", {}) or {}, m.get("cv", {}) or {}
    tiles = [{"label": "Persons", "value": f"{n:,}" if n else "n/a",
              "sub": f"{hh:,} households" if hh else None}]
    if ncv:
        tiles.append({"label": "Needs care · AUROC", "value": num(ncv.get("auroc")), "accent": NEED,
                      "sub": ci_text(ncv.get("auroc_95ci_cluster_bootstrap"))})
    if gcv:
        tiles.append({"label": "Care gap · AUROC", "value": num(gcv.get("auroc")), "accent": GAP,
                      "sub": ci_text(gcv.get("auroc_95ci_cluster_bootstrap"))})
    if q is not None:
        tiles.append({"label": "On the review list", "value": f"{int(q['flagged'].sum()):,}", "accent": ui.GOLD,
                      "sub": "adults in the top care-gap group"})
    nt = notes()
    if nt:
        ok = sum(1 for v in nt.values() if (v.get("verification") or {}).get("passed") is True)
        tiles.append({"label": "AI notes verified", "value": f"{ok}/{len(nt)}", "accent": ui.GOOD,
                      "sub": "checked against model outputs"})
    ui.kpis(tiles)
    if n is None:
        missing("Dataset", "care_lens_analytic.parquet")

    sf = scored_frame()
    left, right = st.columns([1.15, 1], gap="medium")
    with left, st.container(key="card_roc"):
        ui.card_title("Both models separate cases from non-cases",
                      "ROC curves from out-of-fold predictions: each person scored by a model that never saw their household")
        if sf is None:
            missing("oof_predictions.parquet")
        else:
            curves = []
            if {"needs_care_prob", "needs_care_actual"} <= set(sf.columns):
                xs, ys, auc = roc_curve_points(sf["needs_care_actual"].to_numpy(), sf["needs_care_prob"].to_numpy())
                curves.append(("Needs care in year 2", NEED, xs, ys, auc))
            xs, ys, auc = roc_curve_points(sf["care_gap_actual"].to_numpy(), sf["care_gap_risk"].to_numpy())
            curves.append(("Care-gap risk", GAP, xs, ys, auc))
            roc_chart(curves, "roc_overview")
    with right, st.container(key="card_matrix"):
        ui.card_title("Triage matrix: both scores combined",
                      "Every person lands in one of four priority groups")
        if q is None or "priority" not in q:
            missing("Needs-care outputs", "patient_outputs.parquet")
        else:
            triage_matrix(q)

    left, right = st.columns([1, 1], gap="medium")
    with left, st.container(key="card_deciles"):
        ui.card_title("Care-gap rate climbs steeply with predicted risk",
                      "Observed share reporting a gap in year 2, by decile of care-gap risk")
        if sf is not None:
            decile_chart(sf)
    with right, st.container(key="card_need_cal"):
        ui.card_title("Predicted vs observed, by risk decile",
                      "Calibration of both models: points on the diagonal mean the probabilities can be taken at face value")
        if sf is not None:
            calibration_chart(sf, "cal_overview")

    with st.container(key="card_operating"):
        operating_point(sf, m)

    with st.expander("Model details (both models)"):
        model_detail_tables(nm, m)


# ---- Function triage_matrix() --------------------------------------------------------------------
def triage_matrix(q: pd.DataFrame):
    counts = q["priority"].value_counts()
    tot = max(int(counts.sum()), 1)

    def cell(name, cls, desc):
        c = int(counts.get(name, 0))
        return (f'<div class="cl-cell {cls}"><div class="t">{ui.esc(name)}</div><div class="n">{c:,}</div>'
                f'<div class="d">{100 * c / tot:.1f}% of persons · {ui.esc(desc)}</div></div>')

    st.markdown(
        '<div class="cl-matrix">'
        '<div></div><div class="axis">Likely needs care</div><div class="axis">Unlikely to need care</div>'
        '<div class="axis">Care-gap flagged</div>'
        + cell("High need + gap risk", "hot", "cost outreach before the visit")
        + cell("Gap risk only", "warm", "access check-in")
        + '<div class="axis">Not flagged</div>'
        + cell("Needs care, low gap risk", "need", "visit readiness")
        + cell("Low priority", "", "standard care")
        + '</div>', unsafe_allow_html=True)
    st.caption("Care-gap flag = adult (18+) in the top care-gap group; the gap score is unreliable for children "
               "(AUROC 0.62), who still get the needs-care score.")


# ---- Function decile_chart() ---------------------------------------------------------------------
def decile_chart(sf: pd.DataFrame):
    t = decile_table(sf["care_gap_actual"].to_numpy(), sf["care_gap_risk"].to_numpy())
    prev = float(sf["care_gap_actual"].mean())
    colors = [GAP if d == 10 else "rgba(235,104,52,0.45)" for d in t["decile"]]
    fig = go.Figure(go.Bar(x=t["decile"], y=t["observed"], marker=dict(color=colors, line=dict(width=0), cornerradius=4),
                           customdata=t["n"],
                           hovertemplate="Decile %{x}<br>Observed gap rate %{y:.1%}<br>%{customdata:,} persons<extra></extra>"))
    fig.add_hline(y=prev, line_width=1, line_color=INK_2)
    fig.add_annotation(x=1, y=prev, text=f"overall {prev:.1%}", showarrow=False, yanchor="bottom", xanchor="left",
                       font=dict(color=INK_2, size=11))
    top = t.iloc[-1]
    fig.add_annotation(x=10, y=top["observed"], text=f"<b>{top['observed']:.0%}</b>", showarrow=False, yshift=12,
                       font=dict(color=INK, size=13))
    fig.update_layout(xaxis=dict(title="Care-gap risk decile (10 = highest)", tickmode="linear", showgrid=False),
                      yaxis=dict(title="Observed gap rate", tickformat=".0%"), showlegend=False)
    ui.chart(fig, "deciles", 300)
    st.caption(f"The top decile reports a gap {top['observed'] / prev:.1f}x as often as the population average.")


# ---- Function calibration_chart() ----------------------------------------------------------------
def calibration_chart(sf: pd.DataFrame, key: str):
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=NEUTRAL, width=1), hoverinfo="skip",
                    showlegend=False)
    series = [("Care-gap risk", GAP, "care_gap_actual", "care_gap_risk")]
    if {"needs_care_prob", "needs_care_actual"} <= set(sf.columns):
        series.insert(0, ("Needs care in year 2", NEED, "needs_care_actual", "needs_care_prob"))
    for name, color, y, p in series:
        t = decile_table(sf[y].to_numpy(), sf[p].to_numpy())
        fig.add_scatter(x=t["predicted"], y=t["observed"], mode="lines+markers", name=name,
                        line=dict(color=color, width=2), marker=dict(size=8, color=color, line=dict(color="#fff", width=2)),
                        customdata=t["decile"],
                        hovertemplate=f"{name}<br>Decile %{{customdata}}<br>Predicted %{{x:.1%}}<br>Observed %{{y:.1%}}<extra></extra>")
    fig.update_layout(xaxis=dict(title="Mean predicted probability", tickformat=".0%", range=[0, 1]),
                      yaxis=dict(title="Observed rate", tickformat=".0%", range=[0, 1.02]))
    ui.chart(fig, key, 300)


# ---- Function operating_point() ------------------------------------------------------------------
def operating_point(sf, m: dict):
    ui.card_title("How many patients should the team review?",
                  "Move the slider to trade workload against cases found (care-gap model, all ages)")
    if sf is None:
        missing("oof_predictions.parquet")
        return
    y, p = sf["care_gap_actual"].to_numpy(), sf["care_gap_risk"].to_numpy()
    fr0 = float(m.get("flag_rate", 0.15))
    c = st.columns([1, 1.7], gap="large")
    with c[0]:
        fr = st.slider("Share of patients reviewed", 0.02, 0.50, fr0, 0.01, key="flag_rate", format="%.2f")
        row = D.threshold_table(y, p, (fr,)).iloc[0]
        ui.kpis(cols=2, items=[{"label": "Reviewed", "value": f"{int(row.flagged):,}", "sub": f"top {fr:.0%} by risk"},
                 {"label": "Cases found", "value": pct(row.sensitivity), "accent": GAP, "sub": "sensitivity"},
                 {"label": "Hit rate", "value": pct(row.ppv), "accent": GAP, "sub": "PPV of the list"},
                 {"label": "Lift", "value": f"{row.lift:.1f}x", "sub": "vs. random review"}])
        st.caption(f"Deployed: top {fr0:.0%} (risk >= {num(m.get('threshold'))}), adults only.")
    with c[1]:
        t = operating_curve(y, p)
        fig = go.Figure()
        fig.add_scatter(x=t["flag_rate"], y=t["sensitivity"], mode="lines", name="Cases found (sensitivity)",
                        line=dict(color=GAP, width=2.5), hovertemplate="Review %{x:.0%}: finds %{y:.1%} of cases<extra></extra>")
        fig.add_scatter(x=t["flag_rate"], y=t["ppv"], mode="lines", name="Hit rate (PPV)",
                        line=dict(color=NAVY_2, width=2.5), hovertemplate="Review %{x:.0%}: %{y:.1%} of list are cases<extra></extra>")
        fig.add_vline(x=fr, line_width=1.5, line_color=INK)
        fig.add_scatter(x=[fr, fr], y=[row.sensitivity, row.ppv], mode="markers", showlegend=False, hoverinfo="skip",
                        marker=dict(size=10, color=[GAP, NAVY_2], line=dict(color="#fff", width=2)))
        fig.update_layout(xaxis=dict(title="Share of patients reviewed", tickformat=".0%"),
                          yaxis=dict(title=None, tickformat=".0%", range=[0, 1]), hovermode="x unified")
        ui.chart(fig, "operating_curve", 300)


# ---- Function model_detail_tables() --------------------------------------------------------------
def model_detail_tables(nm: dict, m: dict):
    c = st.columns(2)
    for col, md, title, extra in [(c[0], nm, "Primary: needs care in year 2", True),
                                  (c[1], m, "Secondary: care-gap risk", False)]:
        with col:
            st.markdown(f"**{title}**")
            if not md:
                missing("need_meta.json" if extra else "model_meta.json")
                continue
            cv = md.get("cv", {}) or {}
            params = ", ".join(f"{k}={v}" for k, v in (md.get("params") or {}).items()) or "defaults"
            rows = [("Model", f"{md.get('model')} ({params})"),
                    ("AUROC (95% CI)", f"{num(cv.get('auroc'))} ({ci_text(cv.get('auroc_95ci_cluster_bootstrap')).replace('95% CI ', '')})"),
                    ("AUPRC / Brier", f"{num(cv.get('auprc'))} / {num(cv.get('brier'), 4)}"),
                    ("AUROC, survey-weighted", num(cv.get("auroc_weighted")))]
            if extra:
                xp = md.get("cross_panel_auroc") or {}
                rows.append(("Cross-panel AUROC", ", ".join(f"{k}: {num(v)}" for k, v in xp.items()) or "n/a"))
                rows.append(("Decision cut-off", f"{num(md.get('decision_threshold'))} ({md.get('threshold_rule', 'n/a')})"))
                for key, name in [("at_threshold", "At cut-off"), ("at_0.5", "At 0.5")]:
                    a = md.get(key) or {}
                    if a:
                        rows.append((f"{name}: sens / spec / PPV / NPV",
                                     " / ".join(pct(a.get(k)) for k in ["sensitivity", "specificity", "ppv", "npv"])))
            else:
                rows.append(("Review threshold", f"{num(md.get('threshold'))} (top {md.get('flag_rate', 0.15):.0%})"))
            rows += [("Validation", md.get("cv_scheme", "n/a")), ("Features", f"{len(md.get('features', []))} year-1 features"),
                     ("Training rows", f"{md.get('n'):,} ({md.get('positives'):,} positive)"
                      if isinstance(md.get("n"), int) and isinstance(md.get("positives"), int) else "n/a"),
                     ("Trained at", md.get("trained_at", "n/a"))]
            st.dataframe(pd.DataFrame(rows, columns=["Field", "Value"]), hide_index=True, width="stretch")


# ---- Function page_queue() -----------------------------------------------------------------------
def page_queue():
    ui.hero("Review queue", "Who should the care team call first?",
            "Patients ranked by care-gap risk, with the needs-care score beside it. Filter the list, click a row, "
            "and open the patient.")
    q = queue()
    if q is None:
        missing("oof_predictions.parquet")
        return
    has_notes = bool(notes())
    has_need = "needs_care_prob" in q
    with st.container(key="card_filters"):
        c = st.columns([1, 1.4, 1.4, 1, 1])
        panels = c[0].multiselect("Panel", sorted(q["PANEL"].unique()), key="f_panel")
        ins = c[1].multiselect("Insurance", sorted(q["insurance"].unique()), key="f_ins")
        ages = c[2].multiselect("Age group", [a for a in D.AGE_LABELS if a in set(q["age_group"])], key="f_age")
        flagged = c[3].toggle("Flagged only", value=True, key="f_flag")
        noted = c[4].toggle("Has agent note", value=False, key="f_note", disabled=not has_notes,
                            help=None if has_notes else "review_notes.jsonl not generated yet")
        prios = [x for x in D.PRIORITY_ORDER if "priority" in q and x in set(q["priority"])]
        prio = st.multiselect("Priority group", prios, key="f_prio", disabled=not has_need,
                              help=None if has_need else "patient_outputs.parquet not generated yet")
    f = q
    if prio and "priority" in f:
        f = f[f["priority"].isin(prio)]
    if panels:
        f = f[f["PANEL"].isin(panels)]
    if ins:
        f = f[f["insurance"].isin(ins)]
    if ages:
        f = f[f["age_group"].isin(ages)]
    if flagged:
        f = f[f["flagged"]]
    if noted and has_notes:
        f = f[f["has_note"]]

    tiles = [{"label": "Patients shown", "value": f"{len(f):,}", "sub": f"of {len(q):,} scored"}]
    if "priority" in f:
        tiles.append({"label": "High need + gap risk", "value": f"{int((f['priority'] == 'High need + gap risk').sum()):,}",
                      "accent": GAP, "sub": "call first"})
    tiles.append({"label": "Median gap risk", "value": pct(f["risk"].median()) if len(f) else "n/a", "accent": GAP,
                  "sub": f"population {pct(q['risk'].median())}"})
    if has_need:
        tiles.append({"label": "Median needs-care", "value": pct(f["needs_care_prob"].median()) if len(f) else "n/a",
                      "accent": NEED, "sub": f"population {pct(q['needs_care_prob'].median())}"})
    if has_notes:
        tiles.append({"label": "With AI note", "value": f"{int(f['has_note'].sum()):,}", "accent": ui.GOOD})
    ui.kpis(tiles)
    if not has_need:
        missing("Needs-care outputs", "patient_outputs.parquet")
    if not has_notes:
        missing("Agent review notes", "review_notes.jsonl")

    if has_need and len(f):
        with st.container(key="card_triage_map"):
            ui.card_title("Triage map", "Each dot is a patient. Right = likely to need care; up = higher risk of a "
                                        "cost-related gap. Orange = on the review list.")
            triage_scatter(f, q)

    with st.container(key="card_table"):
        ui.card_title("Ranked list", "Click a row to select a patient, then open the detail view")
        cols = ["rank", "DUPERSID", "priority", "risk", "needs_care_prob", "needs_care_label", "flagged",
                "age_group", "insurance", "PANEL", "has_note"]
        view = f[[c for c in cols if c in f]].head(500)
        event = st.dataframe(
            view, hide_index=True, width="stretch", height=430, on_select="rerun",
            selection_mode="single-row", key="queue_table",
            column_config={
                "rank": st.column_config.NumberColumn("Rank", width="small"),
                "DUPERSID": st.column_config.NumberColumn("Person ID", format="%d"),
                "priority": st.column_config.TextColumn("Priority group"),
                "risk": st.column_config.ProgressColumn("Care-gap risk", min_value=0.0, max_value=1.0, format="percent"),
                "needs_care_prob": st.column_config.ProgressColumn("Needs care (Y2)", min_value=0.0, max_value=1.0,
                                                                   format="percent"),
                "needs_care_label": "Needs-care call",
                "flagged": st.column_config.CheckboxColumn("On list"),
                "age_group": "Age", "insurance": "Insurance",
                "PANEL": st.column_config.NumberColumn("Panel", width="small"),
                "has_note": st.column_config.CheckboxColumn("AI note"),
            })
        if len(f) > 500:
            st.caption("Showing the 500 highest-risk rows of the filtered queue.")
        sel = getattr(getattr(event, "selection", None), "rows", None) if event is not None else None
        if len(view):
            ids = view["DUPERSID"].tolist()
            if sel and sel != st.session_state.get("_last_sel"):  # only react to a new click
                st.session_state["_last_sel"] = list(sel)
                st.session_state["queue_pick"] = int(view.iloc[sel[0]]["DUPERSID"])
            if st.session_state.get("queue_pick") not in ids:
                st.session_state["queue_pick"] = ids[0]
            c = st.columns([3, 1], vertical_alignment="bottom")
            pid = c[0].selectbox("Selected patient", ids, key="queue_pick",
                                 format_func=lambda i: f"{i}  ·  care-gap risk "
                                                       f"{float(view.loc[view.DUPERSID == i, 'risk'].iloc[0]):.1%}")
            c[1].button("Open patient detail", on_click=open_patient, args=(pid,), type="primary",
                        width="stretch", icon=":material/arrow_forward:")
    st.caption("Both scores are out-of-fold: each person is scored by a model that never saw their household. "
               "Children are never gap-flagged.")


# ---- Function triage_scatter() -------------------------------------------------------------------
def triage_scatter(f: pd.DataFrame, q: pd.DataFrame):
    d = f.head(6000)
    gap_cut = float((meta() or {}).get("threshold", np.quantile(q["risk"], 0.85)))
    need_cut = need_threshold()
    fig = go.Figure()
    for on, color, name, size, op in [(False, NEUTRAL, "Not on review list", 5, 0.55),
                                      (True, GAP, "On review list (adults, top gap risk)", 6, 0.75)]:
        s = d[d["flagged"] == on]
        if len(s):
            fig.add_scattergl(x=s["needs_care_prob"], y=s["risk"], mode="markers", name=name,
                              marker=dict(color=color, size=size, opacity=op, line=dict(width=0)),
                              customdata=np.stack([s["DUPERSID"], s.get("priority", pd.Series("", index=s.index))], axis=1),
                              hovertemplate="Person %{customdata[0]:.0f}<br>%{customdata[1]}<br>Needs care %{x:.1%}"
                                            "<br>Care-gap risk %{y:.1%}<extra></extra>")
    fig.add_hline(y=gap_cut, line_width=1, line_color=INK_2)
    fig.add_annotation(x=0.0, y=gap_cut, text=f"review threshold {gap_cut:.0%}", showarrow=False, xanchor="left",
                       yanchor="bottom", font=dict(color=INK_2, size=11))
    if need_cut is not None:
        fig.add_vline(x=need_cut, line_width=1, line_color=INK_2)
        fig.add_annotation(x=need_cut, y=1.0, yref="paper", text=f"needs-care cut-off {need_cut:.0%}",
                           showarrow=False, xanchor="right", yanchor="bottom", font=dict(color=INK_2, size=11))
    ymax = float(min(1.0, max(d["risk"].max() * 1.08, gap_cut * 1.5)))
    fig.update_layout(xaxis=dict(title="Needs-care probability (year 2)", tickformat=".0%", range=[0, 1.01]),
                      yaxis=dict(title="Care-gap risk", tickformat=".0%", range=[0, ymax]),
                      legend=dict(y=1.08), margin=dict(l=8, r=16, t=40, b=8))
    ui.chart(fig, "triage_map", 400)
    if len(f) > len(d):
        st.caption(f"Plotting the {len(d):,} highest-risk of {len(f):,} filtered patients.")


# ---- Function page_patient() ---------------------------------------------------------------------
def page_patient():
    q = queue()
    if q is None:
        ui.hero("Patient detail", "Patient detail", "Both scores, the reasons behind them and the AI review note.")
        missing("oof_predictions.parquet")
        return
    ids = q["DUPERSID"].tolist()
    if st.session_state.get("detail_pick") not in ids:
        cur = st.session_state.get("patient_id")
        st.session_state["detail_pick"] = cur if cur in ids else ids[0]
    with st.container(key="card_pick"):
        pid = st.selectbox("Patient (ranked by care-gap risk)", ids, key="detail_pick",
                           format_func=lambda i: f"{i}")
    st.session_state["patient_id"] = int(pid)
    r = q[q.DUPERSID == pid].iloc[0]

    prio = r.get("priority") if "priority" in r and pd.notna(r.get("priority")) else None
    prio_kind = {"High need + gap risk": "crit", "Gap risk only": "gap", "Needs care, low gap risk": "info"}.get(prio, "mute")
    meta_bits = [f"Rank {int(r['rank']):,} of {len(q):,} by care-gap risk"]
    for k, lab in [("age_group", "Age"), ("insurance", "Insurance"), ("PANEL", "Panel")]:
        if k in r and pd.notna(r[k]):
            meta_bits.append(f"{lab} {r[k]}")
    st.markdown(
        f'<div class="cl-phead"><div><div class="id">Patient {int(pid)}</div>'
        f'<div class="meta">{" · ".join(ui.esc(b) for b in meta_bits)}</div></div><div>'
        + (ui.badge(prio, prio_kind) if prio else "")
        + (ui.badge("On review list", "gap") if r.flagged else ui.badge("Not on review list", "mute"))
        + '</div></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="cl-callout">{ui.esc(DISCLAIMER)}</div>', unsafe_allow_html=True)

    need_col, gap_col = st.columns(2, gap="medium")
    with need_col, st.container(key="card_need_score"):
        prob = r.get("needs_care_prob")
        if prob is None or pd.isna(prob):
            ui.card_title("Primary · needs care in year 2")
            missing("Needs-care outputs", "patient_outputs.parquet")
        else:
            t = need_threshold()
            lab = r.get("needs_care_label")
            call = lab if isinstance(lab, str) else D.need_care_label(prob, t)
            act = r.get("needs_care_actual")
            ui.score_card("Primary · needs care in year 2", prob, t, NEED,
                          f"cut-off {pct(t, 0)}" if t is not None else "",
                          [("Model call", call),
                           ("Actual year 2", "n/a" if act is None or pd.isna(act)
                            else ("Used care" if int(act) == 1 else "No care used"))],
                          ui.badge(call, "info" if call.startswith("Likely") else "mute"))
    with gap_col, st.container(key="card_gap_score"):
        gcut = (meta() or {}).get("threshold")
        gy = r.get("y")
        ui.score_card("Secondary · care-gap risk", r.risk, float(gcut) if gcut is not None else None, GAP,
                      f"review threshold {pct(gcut, 0)}" if gcut is not None else "",
                      [("Risk percentile", f"{r.risk_percentile:.1f}"),
                       ("Actual year 2", "n/a" if gy is None or pd.isna(gy)
                        else ("Reported a gap" if int(gy) == 1 else "No gap reported"))],
                      ui.badge("Flagged for review", "gap") if r.flagged else ui.badge("Not flagged", "mute"))

    left, right = st.columns([1, 1.45], gap="medium")
    with left, st.container(key="card_profile"):
        ui.card_title("Year-1 profile", "What the models saw for this person")
        a = analytic()
        if a is None:
            missing("Patient profile data", "care_lens_analytic.parquet")
        else:
            row = a[a.DUPERSID == pid]
            if row.empty:
                st.info("No profile row for this person.")
            else:
                profile_html(D.patient_profile(row.iloc[0]))
    with right, st.container(key="card_drivers"):
        ui.card_title("Why these scores?", "Top 5 drivers per model (SHAP). Red pushes the score up, blue pulls it down.")
        t1, t2 = st.tabs(["Needs-care score", "Care-gap score"])
        with t1:
            nd = need_drivers()
            if nd is None:
                missing("Needs-care drivers", "need_drivers.parquet")
            else:
                d = nd[nd.DUPERSID == pid].sort_values("rank") if "DUPERSID" in nd else nd.iloc[0:0]
                if d.empty:
                    st.info("No needs-care driver rows for this person.")
                else:
                    driver_chart(d, xlabel="Contribution to needs-care score (log-odds)",
                                 raises="raises need", lowers="lowers need", key="need")
        with t2:
            dr = drivers()
            if dr is None:
                missing("Per-patient drivers (SHAP)", "patient_drivers.parquet")
            else:
                d = dr[dr.DUPERSID == pid].sort_values("rank") if "DUPERSID" in dr else dr.iloc[0:0]
                if d.empty:
                    st.info("No driver rows for this person.")
                else:
                    driver_chart(d)

    with st.container(key="card_note"):
        ui.card_title("AI review note", "Drafted by the review agent, then checked claim by claim against the model outputs")
        nt, ln = notes(), live_notes()
        t_live, t_rule = st.tabs(["Live AI note (llama3.2)", "Rule-based note"])
        with t_live:
            if not ln or pid not in ln:
                st.info("No live AI note for this patient. The live run (local llama3.2 through Ollama) covered the "
                        "review list and part of the 'Needs care, low gap risk' group.")
            else:
                n = ln[pid]
                label, kind = D.live_note_kind(n)
                st.markdown(ui.badge(label, kind) + ui.badge(n.get("live_run", ""), "mute"), unsafe_allow_html=True)
                st.caption("Written on this laptop by a small local AI model, then checked by rules. The AI wrote only "
                           "the three summary sentences; the scores, reasons, actions, urgency and caveats come from "
                           "the models and code. Not reviewed by a clinician.")
                render_note(n)
        with t_rule:
            if nt is None:
                missing("Agent review notes", "review_notes.jsonl")
            elif pid not in nt:
                st.info("No review note was generated for this patient (notes are drafted for the review list only).")
            else:
                render_note(nt[pid])


# ---- Function profile_html() ---------------------------------------------------------------------
def profile_html(rows: list[tuple[str, str, str]]):
    groups: dict[str, list[tuple[str, str]]] = {}
    for sig, fact, val in rows:
        groups.setdefault(sig, []).append((fact, val))
    out = "".join(f"<h5>{ui.esc(sig)}</h5>" + "".join(
        f'<div class="row"><span>{ui.esc(f)}</span><span>{ui.esc(v)}</span></div>' for f, v in items)
        for sig, items in groups.items())
    st.markdown(f'<div class="cl-prof">{out}</div>', unsafe_allow_html=True)


# ---- Function render_note() ----------------------------------------------------------------------
def render_note(n: dict):
    ver = n.get("verification") or {}
    passed = ver.get("passed")
    urg = str(n.get("urgency", "n/a"))
    urg_kind = {"high": "crit", "medium": "warn", "low": "good"}.get(urg.lower(), "mute")
    vb = (ui.badge("Verification passed", "good") if passed is True else
          ui.badge("Verification FAILED", "crit") if passed is False else ui.badge("Not verified", "mute"))
    score = ver.get("score")
    head = (ui.badge(f"Urgency: {urg}", urg_kind) + vb
            + (ui.badge(f"score {score}", "mute") if score is not None else "")
            + (ui.badge(n["priority_group"], "info") if n.get("priority_group") else ""))
    acts = n.get("actions") or []
    act_html = "".join(
        f'<div class="cl-act"><div class="num">{i}</div><div><div class="a">{ui.esc(a.get("action", ""))}</div>'
        f'<div class="w">{ui.esc(a.get("rationale", ""))}'
        + (f' <i>(driver: {ui.esc(a["driver"])})</i>' if a.get("driver") else "") + '</div></div></div>'
        for i, a in enumerate(acts, 1))
    st.markdown(f'<div class="cl-note">{head}<div class="sum">{ui.esc(n.get("summary", "(no summary)"))}</div>'
                + (f'<div class="cl-card-sub" style="margin-top:6px"><b>Suggested actions</b></div>{act_html}' if acts else "")
                + '</div>', unsafe_allow_html=True)
    if n.get("caveats"):
        with st.expander("Caveats"):
            for cv in n["caveats"]:
                st.markdown(f"- {cv}")
    if ver.get("issues"):
        with st.expander(f"Verification issues ({len(ver['issues'])})", expanded=passed is False):
            for i in ver["issues"]:
                st.markdown(f"- {i}")
    st.caption(f"Generated by {n.get('generated_by', 'unknown')} at {n.get('generated_at', 'n/a')}. "
               "AI-drafted; a clinician must review before any action.")


# ---- Function show_csv() -------------------------------------------------------------------------
def show_csv(p: Path):
    df = load("csv", p)
    st.markdown(f"**{p.stem.replace('_', ' ')}**  `{p.name}`")
    if df is None:
        st.info("Could not read file.")
        return
    numc = df.select_dtypes("number").columns
    st.dataframe(df.round(4) if len(numc) else df, hide_index=True, width="stretch")


# ---- Function page_evidence() --------------------------------------------------------------------
def page_evidence():
    ui.hero("Model & evidence", "Does it hold up?",
            "Model comparison, calibration, what each signal adds, and whether the model works equally well "
            "across groups. Every chart is read from the saved results files.")
    nm, m = need_meta() or {}, meta() or {}

    left, right = st.columns(2, gap="medium")
    with left, st.container(key="card_compare"):
        ui.card_title("Simple beats complex: no finalist is significantly better",
                      "Care-gap AUROC with 95% CI, nested household-grouped CV; logistic regression was chosen")
        mc = result_csv("model_comparison.csv")
        if mc is not None and {"label", "pooled_oof_auroc", "pooled_auroc_ci_lo", "pooled_auroc_ci_hi"} <= set(mc.columns):
            dot_ci_chart(mc, "label", "pooled_oof_auroc", "pooled_auroc_ci_lo", "pooled_auroc_ci_hi", "cmp",
                         highlight=lambda s: "ogistic" in str(s), color=GAP, height=260)
        else:
            missing("model_comparison.csv", "results")
    with right, st.container(key="card_zoo"):
        mz = result_csv("model_zoo.csv")
        n_zoo = len(mz) if mz is not None else 0
        ui.card_title(f"{n_zoo} model configurations tested" if n_zoo else "Model search",
                      "Care-gap AUROC per configuration, best first; most sit within 0.01 of the best")
        if mz is not None and {"model", "family", "auroc"} <= set(mz.columns):
            zoo_chart(mz)
        else:
            missing("model_zoo.csv", "results")

    with st.container(key="card_cal_ev"):
        ui.card_title("Calibration: predicted probabilities match observed rates",
                      "Out-of-fold, by risk decile, for both models")
        sf = scored_frame()
        if sf is not None:
            calibration_chart(sf, "cal_evidence")

    left, right = st.columns(2, gap="medium")
    with left, st.container(key="card_ablation"):
        ui.card_title("A past cost-related gap is the strongest warning sign",
                      "Care-gap AUROC (95% CI) when the model sees only some signal groups; logistic regression")
        ab = result_csv("ablation_table.csv")
        if ab is not None and {"model", "config", "auroc_pooled_oof", "auroc_ci_lo", "auroc_ci_hi"} <= set(ab.columns):
            keep = ["all (MAIN_FEATURES)", "patient_reported only", "context only", "medication only",
                    "appointments only", "all minus prior-gap items", "all minus patient_reported",
                    "all minus medication", "all minus appointments"]
            d = ab[(ab.model == "lr") & ab.config.isin(keep)].copy()
            d["config"] = d["config"].str.replace("all (MAIN_FEATURES)", "All signals", regex=False) \
                .str.replace("_", "-", regex=False)
            dot_ci_chart(d, "config", "auroc_pooled_oof", "auroc_ci_lo", "auroc_ci_hi", "ablation",
                         highlight=lambda s: s == "All signals", color=GAP, height=330)
        else:
            missing("ablation_table.csv", "results")
    with right, st.container(key="card_age"):
        ui.card_title("Children: the gap score is unreliable, so the review list is adults only",
                      "AUROC (95% CI) by age group for both models")
        ag = result_csv("age_scope.csv")
        if ag is not None and {"section", "model", "group", "auroc", "auroc_lo", "auroc_hi"} <= set(ag.columns):
            age_chart(ag[ag.section == "subgroup"])
        else:
            missing("age_scope.csv", "results")

    with st.container(key="card_fair"):
        ui.card_title("Fairness: discrimination is similar across groups",
                      "Care-gap AUROC (95% CI) by subgroup; the vertical line is the overall AUROC")
        ft = result_csv("fairness_table.csv")
        if ft is not None and {"attribute", "group", "auroc", "auroc_lo", "auroc_hi"} <= set(ft.columns):
            fairness_chart(ft)
        else:
            missing("fairness_table.csv", "results")

    ui.section("All result files", "Every table, note and figure behind the charts above")
    found = D.list_results()
    groups = D.group_results(found)
    if not groups:
        missing("Evaluation results in reports/results/", "results")
        return
    tabs = st.tabs(list(groups))
    for tab, (section, files) in zip(tabs, groups.items()):
        with tab:
            for p in files["csv"]:
                show_csv(p)
            for p in files["md"]:
                with st.expander(f"Notes: {p.name}", expanded=not files["csv"]):
                    st.markdown(p.read_text(encoding="utf-8", errors="replace"))
            for p in files["png"]:
                st.image(str(p), caption=p.name)
    pending = [s for s, _ in D.RESULT_SECTIONS if s not in groups]
    if pending:
        st.caption("Not generated yet: " + ", ".join(pending) + ".")


# ---- Function zoo_chart() ------------------------------------------------------------------------
def zoo_chart(mz: pd.DataFrame):
    ref = mz[mz["family"] == "Reference"]
    d = mz[mz["family"] != "Reference"].dropna(subset=["auroc"]).sort_values("auroc", ascending=False).reset_index(drop=True)
    d["pos"] = np.arange(1, len(d) + 1)
    is_lr = d["model"].str.contains("Logistic", case=False)
    best = float(d["auroc"].max())
    fig = go.Figure()
    fig.add_hrect(y0=best - 0.01, y1=best, fillcolor="rgba(235,104,52,0.08)", line_width=0)
    for flag, color, name in [(False, NEUTRAL, "Other configurations"), (True, GAP, "Logistic regression")]:
        s = d[is_lr == flag]
        fig.add_scatter(x=s["pos"], y=s["auroc"], mode="markers", name=name,
                        marker=dict(color=color, size=9 if flag else 7, line=dict(color="#fff", width=1.5)),
                        customdata=np.stack([s["model"], s["family"]], axis=1),
                        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>AUROC %{y:.3f}<extra></extra>")
    fig.add_annotation(x=len(d), y=best - 0.005, text="within 0.01 of the best", showarrow=False, xanchor="right",
                       font=dict(color=INK_2, size=11))
    fig.update_layout(xaxis=dict(title="Rank", showgrid=False),
                      yaxis=dict(title="AUROC", tickformat=".2f", range=[float(d["auroc"].min()) - 0.01, best + 0.008]))
    ui.chart(fig, "zoo", 260)
    if len(ref):
        st.caption(f"Not shown: the dummy baseline ({', '.join(ref['model'])}), AUROC {float(ref['auroc'].iloc[0]):.2f}.")


# ---- Function age_chart() ------------------------------------------------------------------------
def age_chart(ag: pd.DataFrame):
    order = ["children <18", "adults 18-64", "adults 65+", "adults 18+", "all ages"]
    fig = go.Figure()
    for model_key, color, name, dy in [("needs_care", NEED, "Needs care in year 2", -0.12),
                                       ("care_gap", GAP, "Care-gap risk", 0.12)]:
        s = ag[ag.model.str.startswith(model_key)].copy()
        s = s[s.group.isin(order)]
        s["y"] = s.group.map({g: i for i, g in enumerate(order)}) + dy
        fig.add_scatter(x=s["auroc"], y=s["y"], mode="markers", name=name,
                        marker=dict(color=color, size=11, line=dict(color="#fff", width=2)),
                        error_x=dict(type="data", symmetric=False, array=s["auroc_hi"] - s["auroc"],
                                     arrayminus=s["auroc"] - s["auroc_lo"], color=color, thickness=1.6, width=0),
                        customdata=np.stack([s["group"], s["auroc_lo"], s["auroc_hi"], s["n"]], axis=1),
                        hovertemplate=f"<b>{name}</b><br>%{{customdata[0]}} (n=%{{customdata[3]:,.0f}})<br>AUROC %{{x:.3f}}"
                                      "<br>95% CI %{customdata[1]:.3f} to %{customdata[2]:.3f}<extra></extra>")
    fig.update_layout(yaxis=dict(tickmode="array", tickvals=list(range(len(order))), ticktext=order, autorange="reversed",
                                 showgrid=False, tickfont=dict(color=INK, size=12)),
                      xaxis=dict(title="AUROC"), margin=dict(l=8, r=16, t=30, b=8))
    ui.chart(fig, "age_scope", 330)


# ---- Function fairness_chart() -------------------------------------------------------------------
def fairness_chart(ft: pd.DataFrame):
    d = ft[ft.attribute != "Overall"].copy()
    overall = ft.loc[ft.attribute == "Overall", "auroc"]
    d["label"] = d["attribute"] + " · " + d["group"].astype(str)
    d = d.iloc[::-1]
    fig = go.Figure()
    fig.add_scatter(x=d["auroc"], y=d["label"], mode="markers", showlegend=False,
                    marker=dict(color=GAP, size=10, line=dict(color="#fff", width=2)),
                    error_x=dict(type="data", symmetric=False, array=d["auroc_hi"] - d["auroc"],
                                 arrayminus=d["auroc"] - d["auroc_lo"], color=GAP, thickness=1.5, width=0),
                    customdata=np.stack([d["n"], d["prevalence"], d["auroc_lo"], d["auroc_hi"]], axis=1),
                    hovertemplate="<b>%{y}</b><br>n=%{customdata[0]:,.0f} · gap rate %{customdata[1]:.1%}"
                                  "<br>AUROC %{x:.3f} (95% CI %{customdata[2]:.3f} to %{customdata[3]:.3f})<extra></extra>")
    if len(overall):
        fig.add_vline(x=float(overall.iloc[0]), line_width=1, line_color=INK_2)
        fig.add_annotation(x=float(overall.iloc[0]), y=1.0, yref="paper", text=f"overall {float(overall.iloc[0]):.3f}",
                           showarrow=False, xanchor="left", yanchor="bottom", font=dict(color=INK_2, size=11))
    fig.update_layout(xaxis=dict(title="AUROC"), yaxis=dict(showgrid=False, tickfont=dict(color=INK, size=11.5)),
                      margin=dict(l=8, r=16, t=26, b=8))
    ui.chart(fig, "fairness", 60 + 26 * len(d))


# ---- Function page_data() ------------------------------------------------------------------------
def page_data():
    ui.hero("Data & pipeline", "From raw MEPS files to two risk scores",
            "MEPS longitudinal Panels 24 (2019 to 2020) and 25 (2020 to 2021): year-1 answers are the features, "
            "year-2 answers are the outcomes. Public, de-identified files.")
    log = cleaning_log()
    if not log:
        missing("cleaning_log.json")
    else:
        ui.kpis([{"label": "Final persons", "value": f"{log.get('final_persons', 0):,}"},
                 {"label": "Households", "value": f"{log.get('households', 0):,}", "sub": "the cross-validation unit"},
                 {"label": "Used care in year 2", "value": pct(log.get("uses_care_rate")), "accent": NEED,
                  "sub": f"{log.get('uses_care_y2', 0):,} persons"},
                 {"label": "Care gap in year 2", "value": pct(log.get("prevalence")), "accent": GAP,
                  "sub": f"{log.get('positives', 0):,} persons"},
                 {"label": "Candidate features", "value": str(log.get("n_features", "n/a")), "sub": "32 used in the models"}])
        lg = pd.DataFrame(log.get("log", []))
        if len(lg):
            left, right = st.columns([1.3, 1], gap="medium")
            with left, st.container(key="card_funnel"):
                ui.card_title("Cleaning funnel", "Persons kept at each step, by panel")
                funnel_chart(lg)
            with right, st.container(key="card_pipeline"):
                ui.card_title("Pipeline", "One command rebuilds everything: python run_all.py")
                steps = [("1", "Convert raw MEPS files"), ("2", "Build the analytic dataset"),
                         ("3", "Train both models (grouped CV)"), ("4", "Explain: SHAP drivers per patient"),
                         ("5", "Ablation, fairness, age scope"), ("6", "Freeze headline numbers"),
                         ("7", "AI review notes + verification")]
                st.markdown("".join(f'<div class="cl-act"><div class="num">{i}</div><div><div class="a">{ui.esc(t)}</div>'
                                    "</div></div>" for i, t in steps), unsafe_allow_html=True)

    dd = dictionary()
    with st.container(key="card_dict"):
        ui.card_title("Data dictionary", "Every candidate feature, its signal group and whether the model uses it")
        if dd is None:
            missing("data_dictionary.csv")
        else:
            m = meta() or {}
            used = set(m.get("features", []))
            dd = dd.copy()
            if used:
                dd.insert(1, "in_model", dd["variable"].isin(used))
            if "signal" in dd:
                dd["signal"] = dd["signal"].map(lambda s: D.SIGNAL_LABELS.get(s, s))
                sig = st.multiselect("Signal group", sorted(dd["signal"].unique()), key="dd_signal")
                if sig:
                    dd = dd[dd["signal"].isin(sig)]
            st.dataframe(dd, hide_index=True, width="stretch",
                         column_config={"in_model": st.column_config.CheckboxColumn("In model")})
            st.caption("Communication items were fielded only in Panel 24 year 1, so they are tested in a separate "
                       "Panel 24 side model rather than the main model.")
    eda = D.ROOT / "reports" / "progress" / "eda"
    figs = sorted(eda.glob("*.png")) if eda.exists() else []
    if figs:
        with st.expander("Exploratory figures"):
            cols = st.columns(2)
            for i, p in enumerate(figs):
                cols[i % 2].image(str(p), caption=p.name)


# ---- Function funnel_chart() ---------------------------------------------------------------------
def funnel_chart(lg: pd.DataFrame):
    wide = lg.pivot(index="step", columns="panel", values="persons").sort_index()
    steps = list(wide.index)
    fig = go.Figure()
    for panel, color in zip(wide.columns, [NAVY_2, "#86b6ef"]):
        fig.add_bar(y=steps, x=wide[panel], orientation="h", name=f"Panel {panel}",
                    marker=dict(color=color, line=dict(color="#ffffff", width=2)),
                    hovertemplate=f"Panel {panel}<br>%{{y}}<br>%{{x:,}} persons<extra></extra>")
    totals = wide.sum(axis=1)
    fig.add_scatter(y=steps, x=totals, mode="text", text=[f"{t:,}" for t in totals], textposition="middle right",
                    showlegend=False, hoverinfo="skip", textfont=dict(color=INK, size=12))
    fig.update_layout(barmode="stack", bargap=0.45, legend=dict(traceorder="normal"),
                      xaxis=dict(title="Persons", range=[0, float(totals.max()) * 1.15]),
                      yaxis=dict(autorange="reversed", showgrid=False, tickfont=dict(color=INK, size=12)),
                      margin=dict(l=8, r=16, t=30, b=8))
    ui.chart(fig, "funnel", 280)


# ----------------------------------------------------------------------------- router
with st.sidebar:
    st.markdown('<div class="cl-brand"><div class="logo">CL</div><div class="name">CARE-Lens</div></div>'
                '<div class="cl-side-sub">Needs-care and care-gap review</div>', unsafe_allow_html=True)
    page = st.radio("Navigate", PAGES, key="nav", label_visibility="collapsed")
    st.divider()
    st.markdown('<div class="cl-side-label">Models</div>', unsafe_allow_html=True)
    ui.side_status({
        "Needs-care model": (D.artifacts_dir() / "need_meta.json").exists(),
        "Needs-care outputs": (D.artifacts_dir() / "patient_outputs.parquet").exists(),
        "Needs-care drivers": (D.artifacts_dir() / "need_drivers.parquet").exists(),
        "Gap-risk model": (D.artifacts_dir() / "model_meta.json").exists(),
        "OOF risk": (D.artifacts_dir() / "oof_predictions.parquet").exists(),
        "SHAP drivers": (D.artifacts_dir() / "patient_drivers.parquet").exists(),
        "Review notes": (D.artifacts_dir() / "review_notes.jsonl").exists(),
        "Results tables": any(D.list_results().values()),
    })
    st.divider()
    st.markdown(f'<div class="cl-side-note">{ui.esc(DISCLAIMER)}</div>', unsafe_allow_html=True)

# ---- Function _go() ------------------------------------------------------------------------------
def _go(name: str):
    st.session_state["nav"] = name


# page buttons at the top, so every page can be reached even when the sidebar is closed
for _c, _name in zip(st.columns(len(PAGES)), PAGES):
    _c.button(_name, key=f"top_{_name}", on_click=_go, args=(_name,), width="stretch",
              type="primary" if _name == page else "secondary")

{"Overview": page_overview, "Review queue": page_queue, "Patient detail": page_patient,
 "Model & evidence": page_evidence, "Data": page_data}[page]()


####################################################################################################
# SECTION 31: Dashboard data layer
# FILE: app/dashboard_data.py
#
# WHAT THIS CODE IS FOR:
#   Loads the saved outputs for the dashboard and holds its pure helper functions (queue building,
#   filters, summaries).
####################################################################################################

"""Data access + pure helpers for the CARE-Lens dashboard.

Kept free of Streamlit calls so it can be unit-tested and so every page degrades gracefully: each
loader returns None (never raises) when an artifact has not been generated yet.

Paths can be redirected with environment variables (used by the tests):
  CARELENS_ARTIFACTS  -> artifacts/
  CARELENS_RESULTS    -> reports/results/
  CARELENS_PROCESSED  -> data/processed/
"""
# from __future__ import annotations  (moved to the top of this combined file)

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


# ---- Function artifacts_dir() --------------------------------------------------------------------
def artifacts_dir() -> Path:
    return Path(os.environ.get("CARELENS_ARTIFACTS", ROOT / "artifacts"))


# ---- Function results_dir() ----------------------------------------------------------------------
def results_dir() -> Path:
    return Path(os.environ.get("CARELENS_RESULTS", ROOT / "reports" / "results"))


# ---- Function processed_dir() --------------------------------------------------------------------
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


# ---- Function read_json() ------------------------------------------------------------------------
# ----------------------------------------------------------------------------- loaders
def read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


# ---- Function read_parquet() ---------------------------------------------------------------------
def read_parquet(path: Path):
    try:
        return pd.read_parquet(path) if Path(path).exists() else None
    except Exception:
        return None


# ---- Function read_csv() -------------------------------------------------------------------------
def read_csv(path: Path):
    try:
        return pd.read_csv(path) if Path(path).exists() else None
    except Exception:
        return None


# ---- Function read_jsonl(): review_notes.jsonl -> {DUPERSID(int): note}. Malformed lines are... ----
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



# ---- Function read_live_notes(): Live AI notes from the local Ollama runs -> {DUPERSID(int):... ----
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


# ---- Function live_note_kind(): (label, badge kind) saying who wrote the note --------------------
def live_note_kind(n: dict) -> tuple[str, str]:
    """(label, badge kind) saying who wrote the note."""
    by = str(n.get("generated_by", ""))
    ok = (n.get("verification") or {}).get("passed")
    if by.startswith("ollama") and ok:
        return f"Live AI ({by.split(':')[-1]}) - passed checks", "good"
    if by.startswith("ollama"):
        return "Live AI - REJECTED by checks, do not use", "crit"
    return "Rule-based backup (the AI's text was rejected)", "warn"


# ---- Function load_meta() ------------------------------------------------------------------------
def load_meta():
    return read_json(artifacts_dir() / "model_meta.json")


# ---- Function load_oof() -------------------------------------------------------------------------
def load_oof():
    return read_parquet(artifacts_dir() / "oof_predictions.parquet")


# ---- Function load_drivers() ---------------------------------------------------------------------
def load_drivers():
    return read_parquet(artifacts_dir() / "patient_drivers.parquet")


# ---- Function load_need_meta(): Primary model (needs care in year 2) metadata --------------------
def load_need_meta():
    """Primary model (needs care in year 2) metadata."""
    return read_json(artifacts_dir() / "need_meta.json")


# ---- Function load_outputs(): Combined per-person table: needs-care + care-gap outputs -----------
def load_outputs():
    """Combined per-person table: needs-care + care-gap outputs."""
    return read_parquet(artifacts_dir() / "patient_outputs.parquet")


# ---- Function load_need_drivers(): Per-person SHAP drivers for the needs-care model (same schema... ----
def load_need_drivers():
    """Per-person SHAP drivers for the needs-care model (same schema as patient_drivers)."""
    return read_parquet(artifacts_dir() / "need_drivers.parquet")


# ---- Function load_notes() -----------------------------------------------------------------------
def load_notes():
    return read_jsonl(artifacts_dir() / "review_notes.jsonl")


# ---- Function load_analytic() --------------------------------------------------------------------
def load_analytic():
    return read_parquet(processed_dir() / "care_lens_analytic.parquet")


# ---- Function load_dictionary() ------------------------------------------------------------------
def load_dictionary():
    return read_csv(processed_dir() / "data_dictionary.csv")


# ---- Function load_cleaning_log() ----------------------------------------------------------------
def load_cleaning_log():
    return read_json(processed_dir() / "cleaning_log.json")


# ---- Function list_results(): Discover everything in reports/results by extension ----------------
def list_results() -> dict[str, list[Path]]:
    """Discover everything in reports/results by extension."""
    d = results_dir()
    out = {"csv": [], "md": [], "png": []}
    if d.exists():
        for ext in out:
            out[ext] = sorted(d.glob(f"*.{ext}"))
    return out


# ---- Function threshold_table(): Same definition as carelens.evaluate.threshold_table ("review... ----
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


# ---- Function decode() ---------------------------------------------------------------------------
def decode(var: str, value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "not reported"
    if var in CODEBOOK:
        return CODEBOOK[var].get(int(value), str(value))
    return str(value)


# ---- Function yes_no() ---------------------------------------------------------------------------
def yes_no(value) -> str:
    if value is None or pd.isna(value):
        return "not reported"
    return "Yes" if float(value) == 1 else "No"


# ---- Function fmt_num() --------------------------------------------------------------------------
def fmt_num(value, digits=0) -> str:
    if value is None or pd.isna(value):
        return "not reported"
    return f"{float(value):,.{digits}f}"


NEED_COLS = ["needs_care_prob", "needs_care", "needs_care_actual"]


# ---- Function build_queue(): One row per person, ranked by OOF risk, with filterable attributes ----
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


# ---- Function need_care_label(): Plain-English verdict of the primary (needs-care) model for one... ----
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


# ---- Function _is_one() --------------------------------------------------------------------------
def _is_one(value) -> bool:
    try:
        return value is not None and not pd.isna(value) and float(value) == 1
    except (TypeError, ValueError):
        return False


# ---- Function combined_priority(): Review-queue category from the two model outputs (needs_care... ----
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


# ---- Function add_priority(): Vectorised combined_priority -> adds column "priority" (copy... ----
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


# ---- Function patient_profile(): (signal, fact, value) plain-English year-1 facts for one person ----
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


# ---- Function section_of() -----------------------------------------------------------------------
def section_of(path: Path) -> str:
    stem = path.stem.lower()
    for section, keys in RESULT_SECTIONS:
        if any(k in stem for k in keys):
            return section
    return "Other results"


# ---- Function group_results() --------------------------------------------------------------------
def group_results(found: dict[str, list[Path]]) -> dict[str, dict[str, list[Path]]]:
    order = [s for s, _ in RESULT_SECTIONS] + ["Other results"]
    out: dict[str, dict[str, list[Path]]] = {}
    for ext, paths in found.items():
        for p in paths:
            out.setdefault(section_of(p), {"csv": [], "md": [], "png": []})[ext].append(p)
    return {s: out[s] for s in order if s in out}


####################################################################################################
# SECTION 32: Dashboard look and feel
# FILE: app/ui.py
#
# WHAT THIS CODE IS FOR:
#   The dashboard's look: colour tokens, CSS, chart template and HTML tiles.
####################################################################################################

"""CARE-Lens dashboard design system: tokens, global CSS, a Plotly template and small HTML components.

Kept separate from the pages so every chart and tile shares one look. Colours follow the validated
data-viz palette: blue = needs-care (primary) model, orange = care-gap (secondary) model, red/blue =
a driver that raises/lowers a score. Status colours are reserved for state (flagged, verified, failed).
"""
# from __future__ import annotations  (moved to the top of this combined file)

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ----------------------------------------------------------------------------- tokens
NAVY = "#0f1b2d"
NAVY_2 = "#1f3a5f"
GOLD = "#E5A823"
GOLD_DARK = "#B8860B"
PAGE = "#f4f6f9"
CARD = "#ffffff"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#eceae4"
AXIS = "#c3c2b7"
NEUTRAL = "#c3c2b7"      # de-emphasized marks

NEED = "#2a78d6"         # primary model: needs care in year 2
GAP = "#eb6834"          # secondary model: care-gap risk
RAISES = "#e34948"       # driver pushes the score up
LOWERS = "#2a78d6"       # driver pushes the score down
GOOD, WARN, CRIT = "#0ca30c", "#fab219", "#d03b3b"
GOOD_TEXT = "#006300"

FONT = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"
PLOT_CONFIG = {"displayModeBar": False, "responsive": True}

# ----------------------------------------------------------------------------- plotly template
pio.templates["carelens"] = go.layout.Template(layout=go.Layout(
    font=dict(family=FONT, size=12.5, color=INK_2),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[NEED, GAP, "#1baf7a", "#6250d6"],
    margin=dict(l=8, r=16, t=8, b=8),
    xaxis=dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="", tickfont=dict(color=MUTED),
               title=dict(font=dict(color=INK_2, size=12)), showline=True),
    yaxis=dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="", tickfont=dict(color=MUTED),
               title=dict(font=dict(color=INK_2, size=12))),
    legend=dict(orientation="h", x=0, y=1.02, xanchor="left", yanchor="bottom",
                font=dict(color=INK_2, size=12), bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(bgcolor="#ffffff", bordercolor="#d9d7cf", font=dict(family=FONT, color=INK, size=12.5)),
    bargap=0.38,
))
pio.templates.default = "carelens"


# ---- Function chart() ----------------------------------------------------------------------------
def chart(fig: go.Figure, key: str, height: int = 320):
    fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG, key=key)


# ----------------------------------------------------------------------------- global CSS
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {{ font-family: {FONT}; }}
.stApp {{ background: {PAGE}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer {{ visibility: hidden; height: 0; }}
/* keep the open/close-sidebar buttons visible although the toolbar is hidden */
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="stSidebarCollapseButton"],
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] * {{ visibility: visible !important; }}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] {{
  background: #ffffff; border-radius: 8px; box-shadow: 0 1px 4px rgba(0,0,0,0.25); }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1360px; }}
h1, h2, h3, h4 {{ font-family: {FONT}; letter-spacing: -0.01em; color: {INK}; }}

/* sidebar */
section[data-testid="stSidebar"] {{ background: {NAVY}; }}
section[data-testid="stSidebar"] * {{ color: #dfe5ee; }}
section[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 4px; }}
section[data-testid="stSidebar"] [role="radiogroup"] label {{
  padding: 9px 12px; border-radius: 10px; width: 100%; transition: background .15s; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(255,255,255,0.06); }}
section[data-testid="stSidebar"] [role="radiogroup"] label[data-selected="true"] {{
  background: rgba(229,168,35,0.16); box-shadow: inset 3px 0 0 {GOLD}; }}
section[data-testid="stSidebar"] [role="radiogroup"] label[data-selected="true"] p {{ color: #fff; font-weight: 600; }}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {{ display: none !important; }}
section[data-testid="stSidebar"] [role="radiogroup"] p {{ font-size: 0.95rem; }}
section[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,0.10); }}
.cl-brand {{ display:flex; align-items:center; gap:10px; margin: 4px 0 2px 0; }}
.cl-brand .logo {{ width:34px; height:34px; border-radius:9px; background:{GOLD}; color:{NAVY} !important;
  display:flex; align-items:center; justify-content:center; font-weight:800; font-size:1.05rem; }}
.cl-brand .name {{ font-size:1.25rem; font-weight:800; color:#fff !important; letter-spacing:-0.01em; }}
.cl-side-sub {{ font-size:.8rem; color:#9fb0c6 !important; margin: 0 0 14px 2px; }}
.cl-side-label {{ font-size:.7rem; letter-spacing:.08em; text-transform:uppercase; color:#7f91a9 !important;
  margin: 6px 0 6px 2px; font-weight:600; }}
.cl-status {{ display:flex; align-items:center; gap:8px; font-size:.82rem; margin: 3px 0 3px 2px; color:#c9d3e0 !important; }}
.cl-status .dot {{ width:7px; height:7px; border-radius:50%; flex:none; }}
.cl-side-note {{ font-size:.75rem; color:#8a9bb2 !important; line-height:1.45; }}

/* hero */
.cl-hero {{ position:relative; overflow:hidden; border-radius:18px; padding:26px 30px 24px 30px; margin-bottom:22px;
  background: radial-gradient(1200px 300px at 85% -40%, rgba(229,168,35,0.28), transparent 60%),
              linear-gradient(120deg, {NAVY} 0%, {NAVY_2} 100%); color:#fff; }}
.cl-hero .eyebrow {{ font-size:.74rem; letter-spacing:.12em; text-transform:uppercase; color:{GOLD}; font-weight:700; }}
.cl-hero h1 {{ color:#fff; font-size:1.95rem; font-weight:800; margin:6px 0 6px 0; padding:0; line-height:1.15; }}
.cl-hero p {{ color:#c9d3e0; margin:0; font-size:.98rem; max-width: 920px; }}
.cl-chips {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:16px; }}
.cl-chip {{ font-size:.78rem; padding:5px 11px; border-radius:999px; background:rgba(255,255,255,0.08);
  border:1px solid rgba(255,255,255,0.14); color:#e6ecf4; }}

/* section titles */
.cl-sec {{ margin: 26px 0 10px 0; }}
.cl-sec h3 {{ font-size:1.18rem; font-weight:700; margin:0; padding:0; }}
.cl-sec p {{ font-size:.88rem; color:{INK_2}; margin:3px 0 0 0; }}

/* cards: keyed containers whose key starts with "card" */
div[class*="st-key-card"] {{ background:{CARD}; border:1px solid rgba(15,27,45,0.08); border-radius:16px;
  padding:18px 20px 14px 20px; box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 6px 18px rgba(16,24,40,.04); }}
.cl-card-title {{ font-size:.98rem; font-weight:700; color:{INK}; margin:0 0 2px 0; }}
.cl-card-sub {{ font-size:.82rem; color:{INK_2}; margin:0 0 8px 0; }}

/* KPI tiles */
.cl-kpis {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap:14px; margin: 4px 0 6px 0; }}
.cl-kpi {{ background:{CARD}; border:1px solid rgba(15,27,45,0.08); border-radius:16px; padding:16px 18px 14px 18px;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 6px 18px rgba(16,24,40,.04); position:relative; overflow:hidden; }}
.cl-kpi::before {{ content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background: var(--accent, {NAVY_2}); }}
.cl-kpi .lab {{ font-size:.78rem; color:{INK_2}; font-weight:600; text-transform:uppercase; letter-spacing:.05em; }}
.cl-kpi .val {{ font-size:1.9rem; font-weight:800; color:{INK}; line-height:1.15; margin-top:6px; letter-spacing:-0.02em; }}
.cl-kpi .sub {{ font-size:.8rem; color:{MUTED}; margin-top:3px; }}

/* triage matrix */
.cl-matrix {{ display:grid; grid-template-columns: 92px 1fr 1fr; grid-template-rows: auto 1fr 1fr; gap:10px; }}
.cl-matrix .axis {{ font-size:.74rem; color:{INK_2}; font-weight:600; text-transform:uppercase; letter-spacing:.05em;
  display:flex; align-items:center; justify-content:center; text-align:center; }}
.cl-cell {{ border-radius:14px; padding:14px 16px; border:1px solid rgba(15,27,45,0.08); background:#fbfbfa; }}
.cl-cell .n {{ font-size:1.7rem; font-weight:800; color:{INK}; letter-spacing:-0.02em; }}
.cl-cell .t {{ font-size:.86rem; font-weight:700; color:{INK}; }}
.cl-cell .d {{ font-size:.78rem; color:{INK_2}; margin-top:2px; }}
.cl-cell.hot {{ background: rgba(235,104,52,0.10); border-color: rgba(235,104,52,0.55); }}
.cl-cell.warm {{ background: rgba(235,104,52,0.04); border-color: rgba(235,104,52,0.30); }}
.cl-cell.need {{ background: rgba(42,120,214,0.06); border-color: rgba(42,120,214,0.28); }}

/* badges */
.cl-badge {{ display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:999px; font-weight:600;
  font-size:.78rem; margin:0 6px 4px 0; border:1px solid transparent; }}
.cl-badge.crit {{ background:#fdecec; color:#a32020; border-color:#f5c2c2; }}
.cl-badge.warn {{ background:#fff6e0; color:#7a5200; border-color:#f6dc9c; }}
.cl-badge.good {{ background:#e9f6e9; color:{GOOD_TEXT}; border-color:#bfe3bf; }}
.cl-badge.info {{ background:#eaf2fc; color:#1c5cab; border-color:#c7dcf6; }}
.cl-badge.gap {{ background:#fdeee7; color:#a3401a; border-color:#f6cdb9; }}
.cl-badge.mute {{ background:#f1f0ec; color:{INK_2}; border-color:#e1e0d9; }}

/* score card (bullet bar) */
.cl-score .top {{ display:flex; align-items:baseline; justify-content:space-between; gap:10px; }}
.cl-score .big {{ font-size:2.3rem; font-weight:800; letter-spacing:-0.03em; color:{INK}; line-height:1.05; }}
.cl-score .lab {{ font-size:.8rem; color:{INK_2}; font-weight:600; text-transform:uppercase; letter-spacing:.05em; }}
.cl-track {{ position:relative; height:12px; border-radius:999px; background:#eeede8; margin:14px 0 6px 0; }}
.cl-fill {{ position:absolute; left:0; top:0; bottom:0; border-radius:999px; }}
.cl-cut {{ position:absolute; top:-5px; width:2px; height:22px; background:{INK}; border-radius:2px; }}
.cl-scale {{ position:relative; height:16px; font-size:.72rem; color:{MUTED}; }}
.cl-scale span {{ position:absolute; top:0; white-space:nowrap; }}
.cl-score {{ padding-bottom:6px; }}
.cl-facts {{ display:grid; grid-template-columns: 1fr 1fr; gap:8px 16px; margin-top:12px; }}
.cl-fact .k {{ font-size:.74rem; color:{MUTED}; text-transform:uppercase; letter-spacing:.05em; font-weight:600; }}
.cl-fact .v {{ font-size:.95rem; color:{INK}; font-weight:600; }}

/* patient header + profile */
.cl-phead {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; }}
.cl-phead .id {{ font-size:1.45rem; font-weight:800; color:{INK}; letter-spacing:-0.01em; }}
.cl-phead .meta {{ font-size:.86rem; color:{INK_2}; }}
.cl-prof h5 {{ font-size:.74rem; text-transform:uppercase; letter-spacing:.06em; color:{MUTED}; margin:12px 0 4px 0; font-weight:700; }}
.cl-prof .row {{ display:flex; justify-content:space-between; gap:12px; padding:5px 0; border-bottom:1px solid #f0efea; font-size:.86rem; }}
.cl-prof .row span:first-child {{ color:{INK_2}; }}
.cl-prof .row span:last-child {{ color:{INK}; font-weight:600; text-align:right; }}

/* review note */
.cl-note .sum {{ font-size:.95rem; color:{INK}; line-height:1.55; margin:8px 0 10px 0; }}
.cl-act {{ display:flex; gap:12px; padding:10px 0; border-top:1px solid #f0efea; }}
.cl-act .num {{ flex:none; width:24px; height:24px; border-radius:50%; background:{NAVY}; color:#fff; font-size:.78rem;
  font-weight:700; display:flex; align-items:center; justify-content:center; margin-top:1px; }}
.cl-act .a {{ font-weight:700; color:{INK}; font-size:.9rem; }}
.cl-act .w {{ color:{INK_2}; font-size:.85rem; }}
.cl-callout {{ border-radius:12px; padding:10px 14px; background:#fff8e6; border:1px solid #f3dfa6; color:#5c4300;
  font-size:.84rem; margin: 2px 0 14px 0; }}

/* tables + tabs */
[data-testid="stDataFrame"] {{ border-radius:12px; overflow:hidden; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; flex-wrap: wrap; }}
.stTabs [data-baseweb="tab"] {{ padding: 6px 12px; border-radius: 8px 8px 0 0; }}
div[data-testid="stExpander"] details {{ background:{CARD}; border-radius:12px; }}
</style>
"""


# ---- Function inject_css() -----------------------------------------------------------------------
def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


# ---- Function esc() ------------------------------------------------------------------------------
# ----------------------------------------------------------------------------- components
def esc(x) -> str:
    return html.escape(str(x))


# ---- Function hero() -----------------------------------------------------------------------------
def hero(eyebrow: str, title: str, subtitle: str, chips: list[str] | None = None):
    chip_html = "".join(f'<span class="cl-chip">{esc(c)}</span>' for c in (chips or []))
    st.markdown(f'<div class="cl-hero"><div class="eyebrow">{esc(eyebrow)}</div><h1>{esc(title)}</h1>'
                f'<p>{esc(subtitle)}</p>' + (f'<div class="cl-chips">{chip_html}</div>' if chip_html else "")
                + '</div>', unsafe_allow_html=True)


# ---- Function section() --------------------------------------------------------------------------
def section(title: str, sub: str | None = None):
    st.markdown(f'<div class="cl-sec"><h3>{esc(title)}</h3>' + (f'<p>{esc(sub)}</p>' if sub else "") + '</div>',
                unsafe_allow_html=True)


# ---- Function card_title() -----------------------------------------------------------------------
def card_title(title: str, sub: str | None = None):
    st.markdown(f'<div class="cl-card-title">{esc(title)}</div>'
                + (f'<div class="cl-card-sub">{esc(sub)}</div>' if sub else ""), unsafe_allow_html=True)


# ---- Function kpis(): items: {label, value, sub?, accent?}; cols fixes the number of columns -----
def kpis(items: list[dict], cols: int | None = None):
    """items: {label, value, sub?, accent?}; cols fixes the number of columns."""
    cells = "".join(
        f'<div class="cl-kpi" style="--accent:{i.get("accent", NAVY_2)}"><div class="lab">{esc(i["label"])}</div>'
        f'<div class="val">{esc(i["value"])}</div>'
        + (f'<div class="sub">{esc(i["sub"])}</div>' if i.get("sub") else "") + '</div>' for i in items)
    style = f' style="grid-template-columns:repeat({cols},1fr)"' if cols else ""
    st.markdown(f'<div class="cl-kpis"{style}>{cells}</div>', unsafe_allow_html=True)


# ---- Function badge() ----------------------------------------------------------------------------
def badge(text: str, kind: str = "mute") -> str:
    return f'<span class="cl-badge {kind}">{esc(text)}</span>'


# ---- Function score_card(): Large probability + a bullet bar (fill = score, black tick =... ------
def score_card(label: str, value: float, cut: float | None, color: str, cut_label: str, facts: list[tuple[str, str]],
               badges: str = ""):
    """Large probability + a bullet bar (fill = score, black tick = decision cut-off) + a 2x2 fact grid."""
    v = max(0.0, min(1.0, float(value)))
    cut_html = (f'<div class="cl-cut" style="left:calc({100 * cut:.2f}% - 1px)" title="{esc(cut_label)}"></div>'
                if cut is not None else "")
    fact_html = "".join(f'<div class="cl-fact"><div class="k">{esc(k)}</div><div class="v">{esc(val)}</div></div>'
                        for k, val in facts)
    st.markdown(
        f'<div class="cl-score"><div class="lab">{esc(label)}</div>'
        f'<div class="top"><div class="big">{100 * v:.1f}%</div><div>{badges}</div></div>'
        f'<div class="cl-track"><div class="cl-fill" style="width:{100 * v:.2f}%;background:{color}"></div>{cut_html}</div>'
        f'<div class="cl-scale"><span style="left:0">0%</span>'
        + (f'<span style="left:{100 * cut:.2f}%;transform:translateX(-50%);color:{INK};font-weight:600">{esc(cut_label)}</span>'
           if cut is not None and 0.12 < cut < 0.88 else
           f'<span style="left:{100 * cut:.2f}%;color:{INK};font-weight:600">{esc(cut_label)}</span>' if cut is not None else "")
        + '<span style="right:0">100%</span></div>'
        f'<div class="cl-facts">{fact_html}</div></div>', unsafe_allow_html=True)


# ---- Function side_status() ----------------------------------------------------------------------
def side_status(items: dict[str, bool]):
    rows = "".join(f'<div class="cl-status"><span class="dot" style="background:{GOOD if ok else WARN}"></span>'
                   f'{esc(k)}{"" if ok else " (pending)"}</div>' for k, ok in items.items())
    st.markdown(rows, unsafe_allow_html=True)



# ==================================================================================================
# ==================================================================================================
# PART 5: EXTRA EXPERIMENTS (not part of the pipeline)
#
#   Earlier or optional experiments kept for the record.
# ==================================================================================================
# ==================================================================================================

####################################################################################################
# SECTION 33: Live AI note with a local model (Ollama, version 1)
# FILE: src/live_agent_demo.py
#
# WHAT THIS CODE IS FOR:
#   Writes one review note live with a free local model through Ollama, then checks it. Version 1
#   was run on Dec 2, 2026: results in reports/results/live_ollama/.
####################################################################################################

"""LIVE AI review note with a free local LLM (Ollama) - one patient, shown step by step.

    python src/live_agent_demo.py                      # top-risk "High need + gap risk" adult, granite3.3:8b
    python src/live_agent_demo.py --patient 2460101    # a specific DUPERSID
    python src/live_agent_demo.py --rank 3             # 3rd highest-risk patient in the group
    python src/live_agent_demo.py --model llama3.2     # faster, smaller model

Same agent loop, same 5 tools and same verifier as the official run (src/run_agent.py); only the language
model is different (local Ollama model instead of Claude / offline rules). Needs the Ollama app running.
The official 200-note result stays the offline run; this is a live demonstration.
Output: printed live, and saved to reports/results/live_agent_demo.md (+ .json).
"""
# from __future__ import annotations  (moved to the top of this combined file)

import argparse
import json
import sys
import textwrap
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from carelens import config as C  # noqa: E402
from carelens.agent import tools as T  # noqa: E402
from carelens.agent.agent import ReviewNoteAgent  # noqa: E402
from carelens.agent.llm import OllamaLLM  # noqa: E402
from run_agent import select_patients  # noqa: E402

OUT_MD = C.RESULTS / "live_agent_demo.md"
OUT_JSON = C.RESULTS / "live_agent_demo.json"
W = 96


# ---- Function say() ------------------------------------------------------------------------------
def say(msg: str = ""):
    print(msg, flush=True)


# ---- Function wrap() -----------------------------------------------------------------------------
def wrap(text: str, indent: str = "   ") -> str:
    return textwrap.fill(str(text), width=W, initial_indent=indent, subsequent_indent=indent)


# ---- Function main(): runs this file's work from start to finish ---------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", help="DUPERSID to write the note for")
    ap.add_argument("--rank", type=int, default=1, help="n-th highest-risk patient in the group (default 1)")
    ap.add_argument("--group", default="High need + gap risk")
    ap.add_argument("--model", default=None, help="Ollama model (default granite3.3:8b)")
    ap.add_argument("--max-steps", type=int, default=12)
    a = ap.parse_args(argv)

    llm = OllamaLLM(on_event=say) if a.model is None else OllamaLLM(model=a.model, on_event=say)
    ok, why = llm.available()
    say("=" * W)
    say(" CARE-Lens  |  LIVE AI review note with a local LLM (Ollama, free, no API key)")
    say("=" * W)
    say(f" Model   : {llm.model}  (running on this computer)")
    if not ok:
        say(f" ERROR   : {why}")
        return 1

    store = T.PatientStore()
    if a.patient:
        pid = str(T.norm_id(a.patient))
    else:
        cohort = select_patients(store, [a.group], a.rank)
        pid = str(list(cohort)[a.rank - 1])
    ctx = T.get_risk_context(store, pid)
    need = ctx["needs_care"] or {}
    say(f" Patient : {pid}   group: {ctx['priority_group']}")
    say(f" Scores  : needs care {need.get('needs_care_pct_text', 'n/a')} ({need.get('needs_care_call', 'n/a')}),"
        f"  care-gap risk {ctx['risk_pct_text']} (flagged: {ctx['flagged']})")
    say("-" * W)
    say(" Step 1-2  The LLM decides which tools to call (it gets data ONLY through these tools):")

    agent = ReviewNoteAgent(store, llm=llm, max_steps=a.max_steps)
    t0 = time.perf_counter()
    note = agent.write_note(pid)
    secs = time.perf_counter() - t0
    v = note["verification"]

    say("-" * W)
    say(f" Step 3  Note written by: {note['generated_by']}   in {secs:.0f} s")
    say("-" * W)
    say(" SUMMARY")
    say(wrap(note.get("summary", "")))
    say("\n CARE-GAP DRIVERS")
    for d in note.get("drivers", []):
        say(wrap(f"- {d['value_text']}  [{d['direction']}]"))
    say("\n NEEDS-CARE DRIVERS")
    for d in note.get("need_drivers", []):
        say(wrap(f"- {d['value_text']}  [{d['direction']}]"))
    say("\n SUGGESTED ACTIONS")
    for x in note.get("actions", []):
        say(wrap(f"- {x['action']}"))
    say(f"\n URGENCY: {note.get('urgency')}")
    say("-" * W)
    say(" Step 4  Automatic verifier (checks every driver, number and action against the data):")
    say(f"   PASSED: {v['passed']}")
    for i in v.get("issues", [])[:12]:
        say(wrap(f"- {i}"))
    if not v.get("issues"):
        say("   no issues found")
    if note["generated_by"].startswith("offline"):
        say("   (local LLM did not finish - the offline rule writer produced this note as the safety net)")
    say("=" * W)

    OUT_JSON.write_text(json.dumps(note, indent=2, default=T.json_default), encoding="utf-8")
    lines = [f"# Live AI review note (local LLM)\n",
             f"- Model: `{llm.model}` via Ollama (local, no API key)",
             f"- Patient: {pid} ({ctx['priority_group']})",
             f"- Generated by: `{note['generated_by']}` in {secs:.0f} s; model calls: {llm.usage.calls}; "
             f"tokens in/out: {llm.usage.input_tokens}/{llm.usage.output_tokens}",
             f"- Verifier passed: **{v['passed']}**",
             "", "## Summary", note.get("summary", ""), "", "## Verifier issues"]
    lines += [f"- {i}" for i in v.get("issues", [])] or ["- none"]
    lines += ["", "## Tool calls"] + [f"- {t['tool']}({json.dumps(t['input'])})" for t in agent.traces.get(pid, [])]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    say(f" Saved: {OUT_MD.relative_to(C.ROOT)}  and  {OUT_JSON.name}")
    return 0 if v["passed"] else 2


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    raise SystemExit(main())


####################################################################################################
# SECTION 34: Live AI agent, version 2 (AI writes only the summary)
# FILE: src/carelens/agent/agent_v2.py
#
# WHAT THIS CODE IS FOR:
#   Version 2 of the live agent: code looks up the patient's facts and fills the scores, reasons,
#   actions and caveats; the local model writes only a three-sentence summary, which strict checks
#   test. Tested on 10 patients: 9 passed (reports/results/live_ollama_v2/).
####################################################################################################

"""Version 2 of the live review-note agent (small local models).

What changed from version 1 (agent.py tool loop):
* Code fetches all of the patient's facts through the same tools, in one go (no tool loop for the model).
* The model writes ONLY the three summary sentences. Reasons, actions, urgency, scores and caveats are filled in
  by code, so this version is less of an agent than version 1 and must be reported that way.
* Extra checks on the summary (``summary_issues``) on top of the unchanged verifier.
* Up to two repair attempts (version 1 had one). A note that still fails is kept and marked failed. If the model cannot answer, the offline
  writer is used and the note is labelled a fallback.
"""
# from __future__ import annotations  (moved to the top of this combined file)

import json
import re

from . import tools as T
from .agent import ReviewNoteAgent
from .llm import OfflineGenerator
from .verify import CRIT, _num_value, _result, numbers_in

SYSTEM_V2 = """You write a three-sentence summary of one patient's review note for a care team.
Use ONLY the facts given. Plain English. Exactly ONE sentence per field.
- scores: a full sentence starting with "The patient is in the priority group". Give the full group name, say the
  needs-care model estimates its percentage chance of using care next year, say the care-gap model estimates its
  percentage chance of a care gap next year, and say the patient is flagged for review. Use no other numbers.
- care_gap_reasons: a full sentence starting with "The care-gap score is raised by". Copy at least two of those facts
  word for word.
- needs_care_reasons: a full sentence starting with "The needs-care score is raised by". Copy at least two of those
  facts word for word.
Do not suggest actions. Do not diagnose. Do not say what will happen; say what the model estimates. Do not add
facts, causes, rates for a group, or comments about the data or these instructions. Never move a fact from one list to
the other: each reasons sentence uses only its own list."""

# one made-up example (not a real patient)
EXAMPLE_IN = """Priority group: High need + gap risk
Needs-care model: 61% estimated chance of using care next year (likely needs care)
Care-gap model: 33% estimated chance of a care gap next year (flagged for review)

Facts that RAISE the care-gap score:
- Example fact A
- Example fact B
- Example fact C
Facts that RAISE the needs-care score:
- Example fact D
- Example fact E"""
EXAMPLE_OUT = json.dumps({
    "scores": "The patient is in the priority group High need + gap risk and is flagged for review: the needs-care model "
              "estimates a 61% chance of using care next year, and the care-gap model estimates a 33% chance of a care "
              "gap next year.",
    "care_gap_reasons": "The care-gap score is raised by Example fact A, Example fact B and Example fact C.",
    "needs_care_reasons": "The needs-care score is raised by Example fact D and Example fact E."})

SCHEMA_V2 = {"type": "object", "additionalProperties": False,
             "properties": {k: {"type": "string"} for k in ("scores", "care_gap_reasons", "needs_care_reasons")},
             "required": ["scores", "care_gap_reasons", "needs_care_reasons"]}

_BANNED = [(re.compile(r"\b(unavailable|not available|not supported|missing data|context notes?)\b", re.I),
            "comment about the data or instructions"),
           (re.compile(r"\b(refer|recommend|suggest|consider|schedule|should)\w*\b", re.I), "action in the summary"),
           (re.compile(r"\bof (?:all )?(?:patients|people)\b", re.I), "group rate")]

_JOIN = set("the care gap needs score is raised by a an and also being having facts following".split())

# ---- Function _has() -----------------------------------------------------------------------------
def _has(text: str, phrase: str) -> bool:
    n = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return n(phrase) in n(text)


# ---- Function summary_issues(): Strict, rule-based checks of the three model-written sentences ----
def summary_issues(parts: dict, ctx: dict, gap: list, need: list) -> list[str]:
    """Strict, rule-based checks of the three model-written sentences."""
    out = []
    add = lambda code, msg: out.append(f"{CRIT} {code}: {msg}")
    for k in SCHEMA_V2["required"]:
        if not parts.get(k, "").strip():
            add("v2_empty", k)
    for k, txt in parts.items():
        for d in gap + need:                    # dots inside copied facts are not sentence ends
            txt = re.sub(re.escape(d["value_text"]), "fact", txt, flags=re.I)
        if len(re.findall(r"[.!?](?=\s+\S)", txt)) > 0:
            add("v2_one_sentence", f"{k} must be exactly one sentence")
    s = parts.get("scores", "")
    if re.search(r"high need(?! \+ gap risk)", s, re.I):
        add("v2_group_wrong", f"use the full group name '{ctx['priority_group']}'")
    np_, gp = ctx["needs_care"]["needs_care_pct_text"], ctx["risk_pct_text"]
    if not _has(s, ctx["priority_group"]):
        add("v2_group_missing", "scores must name the priority group")
    nums = [_num_value(t) for t in numbers_in(s)]
    want = [_num_value(np_), _num_value(gp)]
    if set(nums) != set(want):
        add("v2_score_numbers", f"scores must contain exactly {np_} (needs care) and {gp} (care gap); found {nums}")
    if "flagged" not in s.lower() or "not flagged" in s.lower():
        add("v2_flag_missing", "scores must say the patient is flagged for review")
    if not re.search(r"care-gap model", s, re.I) or not re.search(r"needs-care model", s, re.I):
        add("v2_models", "scores must name the needs-care model and the care-gap model with their own percentage")
    if not re.search(r"estimat", s, re.I) or s.lower().count("chance") < 2 or re.search(r"%\s+likely", s, re.I):
        add("v2_wording", "scores must say each model estimates a percentage chance, not '% likely'")
    if len(re.findall(re.escape(np_) + r"[^.%]{0,40}using care", s, re.I)) < 1 or             len(re.findall(re.escape(gp) + r"[^.%]{0,40}care gap", s, re.I)) < 1:
        add("v2_score_meaning", f"scores must say {np_} is the chance of using care and {gp} is the chance of a care gap")
    for key, rows, up, need_n in (("care_gap_reasons", gap, "raises risk", 2), ("needs_care_reasons", need, "raises need", 2)):
        txt = parts.get(key, "")
        ups = [d["value_text"] for d in rows if d["direction"] == up]
        hit = sum(_has(txt, v) for v in ups)
        if hit < min(need_n, len(ups)):
            add("v2_reasons", f"{key} must copy at least {min(need_n, len(ups))} raising fact(s) word for word")
        for d in rows:                          # only raising facts may be named, so direction cannot be mixed up
            if d["direction"] != up and _has(txt, d["value_text"]):
                add("v2_direction", f"{key} names '{d['value_text']}', which lowers the score")
        if not re.search(r"\brais", txt, re.I) or re.search(r"\blower|\breduc|\bnot raised", txt, re.I):
            add("v2_raises", f"{key} must say these facts raise the score")
        rest = txt                             # nothing may be left except joining words: no invented reasons
        for v in sorted(ups, key=len, reverse=True):
            rest = re.sub(re.escape(v), " ", rest, flags=re.I)
        extra = [w for w in re.findall(r"[a-z0-9]+", rest.lower()) if w not in _JOIN]
        if extra:
            add("v2_extra_words", f"{key} has words that are not in the listed facts: {' '.join(extra[:12])}. "
                                  "Copy the facts exactly and add nothing else")
        allowed = {_num_value(t) for d in rows for t in numbers_in(d["value_text"])}
        for tok in numbers_in(txt):
            if _num_value(tok) not in allowed:
                add("v2_number", f"'{tok}' in {key} is not in that list of reasons")
    for key, txt in parts.items():
        for rx, why in _BANNED:
            # facts copied from the data may contain a listed word, so remove them first
            clean = txt
            for d in gap + need:
                clean = re.sub(re.escape(d["value_text"]), " ", clean, flags=re.I)
            m = rx.search(clean)
            if m:
                add("v2_banned", f"{why}: '{m.group(0)}' in {key}")
    return out


# ---- Class SummaryAgentV2 ------------------------------------------------------------------------
class SummaryAgentV2:
    def __init__(self, store: T.PatientStore, llm, on_event=None, max_attempts: int = 3):
        self.max_attempts = max_attempts
        self.store, self.llm, self.say = store, llm, on_event or (lambda m: None)
        self.offline = OfflineGenerator(store)
        self._finish = ReviewNoteAgent(store, llm=llm)._finish
        self.attempts: list[dict] = []

    def facts(self, pid: str) -> tuple[dict, list, list, str]:
        ctx = T.run_tool(self.store, "get_risk_context", {"patient_id": pid})
        gap = T.run_tool(self.store, "get_risk_drivers", {"patient_id": pid})["drivers"]
        need = T.run_tool(self.store, "get_need_drivers", {"patient_id": pid})["drivers"]
        lst = lambda rows, d: "\n".join(f"- {r['value_text']}" for r in rows if r["direction"] == d) or "- (none)"
        n = ctx["needs_care"]
        text = (f"Priority group: {ctx['priority_group']}\n"
                f"Needs-care model: {n['needs_care_pct_text']} estimated chance of using care next year ({n['needs_care_call']})\n"
                f"Care-gap model: {ctx['risk_pct_text']} estimated chance of a care gap next year "
                f"({'flagged for review' if ctx['flagged'] else 'not flagged'})\n\n"
                f"Facts that RAISE the care-gap score:\n{lst(gap, 'raises risk')}\n"
                f"Facts that RAISE the needs-care score:\n{lst(need, 'raises need')}")
        return ctx, gap, need, text

    def write_note(self, patient_id) -> dict:
        pid = str(T.norm_id(patient_id))
        ctx, gap, need, text = self.facts(pid)
        base = self.offline.generate(pid)           # code-filled parts; its summary is replaced below
        msgs = [{"role": "system", "content": SYSTEM_V2}, {"role": "user", "content": EXAMPLE_IN},
                {"role": "assistant", "content": EXAMPLE_OUT}, {"role": "user", "content": text}]
        self.attempts = []
        note = None
        for k in range(self.max_attempts):
            try:
                raw = self.llm._chat(msgs, fmt=SCHEMA_V2).get("message", {}).get("content", "")
                parts = {q: str(json.loads(raw)[q]).strip() for q in SCHEMA_V2["required"]}
            except (ValueError, KeyError, TypeError, OSError) as e:
                self.attempts.append({"error": type(e).__name__})
                if note is None:                    # no model answer at all -> labelled fallback
                    base["caveats"].append("The local AI did not answer; this note was written by offline rules.")
                    return self._finish(pid, base, self.offline.name)
                break
            parts_txt = [p if p.endswith((".", "!", "?")) else p + "." for p in parts.values()]
            note = self._finish(pid, dict(base, summary=" ".join(parts_txt)), f"ollama-v2:{self.llm.model}")
            extra = summary_issues(parts, ctx, gap, need)
            note["verification"] = _result(note["verification"]["issues"] + extra)
            self.attempts.append({"parts": parts, "issues": note["verification"]["issues"]})
            if note["verification"]["passed"]:
                break
            crit = [i for i in note["verification"]["issues"] if i.startswith(CRIT)]
            self.say(f"   attempt {k + 1} rejected: {crit}")
            msgs += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": "A checker rejected this:\n- " + "\n- ".join(crit) +
                      "\nWrite all three sentences again, fixing these problems and using only these facts:\n" + text}]
        return note


####################################################################################################
# SECTION 35: Live AI agent, version 2.1 (all priority groups)
# FILE: src/carelens/agent/agent_v21.py
#
# WHAT THIS CODE IS FOR:
#   Version 2.1: version 2 for every priority group ("not flagged" wording, code writes a reasons
#   sentence when no fact raises a score); a rejected AI note is replaced by the labelled rule-
#   based note.
####################################################################################################

"""Version 2.1: version 2 for every person (agent_v2.py stays frozen; its 10-patient test result belongs to it).

Differences from version 2
* Unflagged people: the note must say "is not flagged for review".
* If no listed fact raises a score, code writes that one sentence (the AI has nothing to copy).
* Dropping a bracketed detail of a fact, e.g. "(incl. refills)", is accepted: it is still true.
* If all attempts fail, the rule-based note is used and labelled, and the rejected AI text is kept separately, so a
  rejected AI note is never the note shown. This is a fallback, not a live success.
"""
# from __future__ import annotations  (moved to the top of this combined file)

import json
import re

from . import agent_v2 as V2
from . import tools as T
from .verify import CRIT, _result


# ---- Function _restore(): For checking only: put back bracketed details the AI dropped from a fact ----
def _restore(txt: str, rows: list) -> str:
    """For checking only: put back bracketed details the AI dropped from a fact."""
    for d in sorted(rows, key=lambda r: -len(r["value_text"])):
        full = d["value_text"]
        short = re.sub(r"\s*\([^)]*\)", "", full).strip()
        if short != full and full.lower() not in txt.lower():
            txt = re.sub(re.escape(short) + r"(?!\d)", lambda m: full, txt, count=1, flags=re.I)
    return txt


# ---- Class SummaryAgentV21 -----------------------------------------------------------------------
class SummaryAgentV21(V2.SummaryAgentV2):
    def write_note(self, patient_id) -> dict:
        pid = str(T.norm_id(patient_id))
        ctx, gap, need, text = self.facts(pid)
        flagged = ctx["flagged"]
        fix = (lambda s: s) if flagged else (lambda s: s.replace("is flagged for review", "is not flagged for review"))
        system = fix(V2.SYSTEM_V2)
        ex_in = V2.EXAMPLE_IN if flagged else V2.EXAMPLE_IN.replace("(flagged for review)", "(not flagged for review)")
        ex_in = ex_in.replace("High need + gap risk", ctx["priority_group"])
        ex_out = fix(V2.EXAMPLE_OUT).replace("High need + gap risk", ctx["priority_group"])
        text = text.replace("(not flagged)", "(not flagged for review)")
        no_gap = not any(d["direction"] == "raises risk" for d in gap)
        no_need = not any(d["direction"] == "raises need" for d in need)
        base = self.offline.generate(pid)
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": ex_in},
                {"role": "assistant", "content": ex_out}, {"role": "user", "content": text}]
        self.attempts = []
        for _ in range(self.max_attempts):
            try:
                raw = self.llm._chat(msgs, fmt=V2.SCHEMA_V2).get("message", {}).get("content", "")
                parts = {q: str(json.loads(raw)[q]).strip() for q in V2.SCHEMA_V2["required"]}
            except (ValueError, KeyError, TypeError) as e:        # bad JSON; a dead server (OSError) is handled by the runner
                self.attempts.append({"error": type(e).__name__})
                continue
            if no_gap:
                parts["care_gap_reasons"] = "None of the main facts raises the care-gap score."
            if no_need:
                parts["needs_care_reasons"] = "None of the main facts raises the needs-care score."
            check = dict(parts, care_gap_reasons=_restore(parts["care_gap_reasons"], gap),
                         needs_care_reasons=_restore(parts["needs_care_reasons"], need))
            extra = []
            if not flagged:
                if not re.search(r"\bis not flagged for review\b", parts["scores"], re.I):
                    extra.append(f"{CRIT} v21_flag: scores must say the patient is not flagged for review")
                check["scores"] = re.sub(r"not flagged", "flagged", check["scores"], flags=re.I)
            drop = [k for k, no in (("care_gap_reasons", no_gap), ("needs_care_reasons", no_need)) if no]
            extra += [i for i in V2.summary_issues(check, ctx, gap, need)
                      if not any(f": {k}" in i or f"in {k}" in i for k in drop)]
            txt = [p if p.endswith((".", "!", "?")) else p + "." for p in parts.values()]
            note = self._finish(pid, dict(base, summary=" ".join(txt)), f"ollama-v2.1:{self.llm.model}")
            note["verification"] = _result(note["verification"]["issues"] + extra)
            self.attempts.append({"parts": parts, "issues": note["verification"]["issues"]})
            if note["verification"]["passed"]:
                return note
            crit = [i for i in note["verification"]["issues"] if i.startswith(CRIT)]
            msgs = msgs[:4] + [{"role": "assistant", "content": raw},
                               {"role": "user", "content": "A checker rejected this:\n- " + "\n- ".join(crit) +
                                "\nWrite all three sentences again, fixing these problems and using only these facts:\n" + text}]
        base["caveats"].append("The local AI summary did not pass the checks; this note was written by offline rules.")
        return self._finish(pid, base, self.offline.name)


####################################################################################################
# SECTION 36: Live AI test run, version 2 (10 patients)
# FILE: src/live_agent_v2.py
#
# WHAT THIS CODE IS FOR:
#   Runs version 2 on chosen ranks of the top group (--ranks 1-10; --dev saves to a separate
#   folder).
####################################################################################################

"""Live AI review notes, version 2 (local Ollama model writes only the summary; see carelens/agent/agent_v2.py).

    python src/live_agent_v2.py --ranks 1-10            # the protocol run (reports/results/live_ollama_v2/PROTOCOL.md)
    python src/live_agent_v2.py --ranks 60 --dev        # development patient, saved under dev/

Patients are the n-th highest care-gap risks in "High need + gap risk". Existing notes are never overwritten.
"""
# from __future__ import annotations  (moved to the top of this combined file)

import argparse
import ctypes
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from carelens import config as C  # noqa: E402
from carelens.agent import tools as T  # noqa: E402
from carelens.agent.agent_v2 import SummaryAgentV2  # noqa: E402
from carelens.agent.llm import OllamaLLM  # noqa: E402
from run_agent import select_patients  # noqa: E402


# ---- Function main(): runs this file's work from start to finish ---------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", default="1-10")
    ap.add_argument("--model", default="llama3.2")
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args(argv)
    lo, _, hi = a.ranks.partition("-")
    ranks = range(int(lo), int(hi or lo) + 1)
    out = C.RESULTS / "live_ollama_v2"
    if a.dev:
        out = out / "dev"
    out.mkdir(parents=True, exist_ok=True)
    say = lambda m="": print(m, flush=True)
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # keep the laptop awake
    store = T.PatientStore()
    ids = list(select_patients(store, ["High need + gap risk"], max(ranks)))
    for k in ranks:
        pid, stem = str(ids[k - 1]), f"{k:02d}_{a.model.replace(':', '-')}_rank{k}"
        path = out / f"{stem}.json"
        if path.exists():
            say(f"rank {k}: {path.name} exists, skipped")
            continue
        llm = OllamaLLM(model=a.model, on_event=say, num_ctx=4096)
        ok, why = llm.available()
        if not ok:
            say(f"ERROR: {why}")
            return 1
        say(f"rank {k} patient {pid} started {datetime.now():%H:%M:%S}")
        agent = SummaryAgentV2(store, llm, on_event=say)
        t0 = time.perf_counter()
        note = agent.write_note(pid)
        secs = round(time.perf_counter() - t0, 1)
        rec = {"rank": k, "model": a.model, "seconds": secs, "model_calls": llm.usage.calls, "attempts": agent.attempts,
               "facts_given_to_ai": agent.facts(pid)[3], "note": note}
        path.write_text(json.dumps(rec, indent=2, default=T.json_default), encoding="utf-8")
        with open(out / "runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"rank": k, "patient_id": pid, "model": a.model, "seconds": secs,
                                "attempts": len(agent.attempts), "generated_by": note["generated_by"],
                                "verifier_passed": note["verification"]["passed"],
                                "issues": note["verification"]["issues"]}) + "\n")
        say(f"   {note['generated_by']} passed={note['verification']['passed']} {secs}s\n   {note['summary']}")
    return 0


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    raise SystemExit(main())


####################################################################################################
# SECTION 37: Live AI full run (resumable)
# FILE: src/live_agent_v2_all.py
#
# WHAT THIS CODE IS FOR:
#   Runs version 2.1 over everyone, highest risk first; resumable, stops on a STOP file. Dec 2-4
#   run: 93.4% of the review list got a passing AI note (reports/results/live_ollama_v2_all/).
####################################################################################################

"""Live AI notes for every person in the data (15,382). Resumable: run again to continue.

    python src/live_agent_v2_all.py                 # continue from where it stopped
    python src/live_agent_v2_all.py --dev 4         # 4 random people per group, saved to dev.jsonl
    create reports/results/live_ollama_v2_all/STOP  # stop after the current note

Order: the 4 priority groups, highest care-gap risk first inside each. The 10 version 2 test patients are not rerun. A
rejected AI note is replaced by the labelled rule-based note (the AI text is kept in "attempts"). Waits and retries if
Ollama is down. Does not touch artifacts/review_notes.jsonl. The first notes were written by version 2 (see generated_by).
"""
# from __future__ import annotations  (moved to the top of this combined file)

import argparse
import ctypes
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from carelens import config as C  # noqa: E402
from carelens.agent import tools as T  # noqa: E402
from carelens.agent.agent_v21 import SummaryAgentV21  # noqa: E402
from carelens.agent.llm import OllamaLLM  # noqa: E402
from run_agent import patient_table  # noqa: E402

OUT = C.RESULTS / "live_ollama_v2_all"


# ---- Function run_one() --------------------------------------------------------------------------
def run_one(store, g, pid):
    llm = OllamaLLM(model="llama3.2", num_ctx=4096, timeout=600)
    agent = SummaryAgentV21(store, llm)
    t0 = time.perf_counter()
    note = agent.write_note(pid)
    rec = {"patient_id": pid, "group": g, "seconds": round(time.perf_counter() - t0, 1),
           "attempts": len(agent.attempts), "note": note}
    if not note["generated_by"].startswith("ollama"):
        rec["rejected_ai"] = agent.attempts
    return rec


# ---- Function main(): runs this file's work from start to finish ---------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=0)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":                                          # no sleep and keep the display on
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
    store = T.PatientStore()
    tab = patient_table(store)
    queue = []
    for g in T.PRIORITY_ORDER:
        t = tab[tab["priority_group"] == g].sort_values("risk", ascending=False, kind="mergesort")
        ids = [str(int(i)) for i in t[C.ID]]
        if a.dev:
            queue += [(g, p) for p in random.Random(7).sample(ids[200:], a.dev)]
        else:
            queue += [(g, p) for p in (ids[10:] if g == "High need + gap risk" else ids)]
    notes = OUT / ("dev.jsonl" if a.dev else "notes.jsonl")
    done = set()
    if notes.exists() and not a.dev:
        for line in notes.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["patient_id"])
            except (ValueError, KeyError):
                pass
    todo = [x for x in queue if x[1] not in done]
    print(f"{datetime.now():%m-%d %H:%M} queue {len(queue)}, done {len(done)}, to do {len(todo)}", flush=True)
    t_start, n_live, n_fb, n_err = time.time(), 0, 0, 0
    for k, (g, pid) in enumerate(todo, 1):
        if (OUT / "STOP").exists() and not a.dev:
            print("STOP file found", flush=True)
            return 0
        rec = None
        while rec is None:
            try:
                rec = run_one(store, g, pid)
            except OSError as e:                                         # Ollama down, timed out or laptop resumed
                print(f"{datetime.now():%m-%d %H:%M} waiting for Ollama: {type(e).__name__}", flush=True)
                time.sleep(60)
            except Exception as e:                                       # one bad record must not end the run
                n_err += 1
                rec = {"patient_id": pid, "group": g, "error": f"{type(e).__name__}: {e}"}
        if "note" in rec:
            live = rec["note"]["generated_by"].startswith("ollama")
            n_live += live
            n_fb += not live
        with open(notes, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=T.json_default) + "\n")
        if a.dev:
            print(f"[{g}] live={rec.get('note', {}).get('generated_by')} attempts={rec.get('attempts')} {rec.get('seconds')}s "
                  f"{rec.get('error', '')}\n   {rec.get('note', {}).get('summary')}", flush=True)
        elif k % 25 == 0 or k <= 2:
            rate = (time.time() - t_start) / k
            print(f"{datetime.now():%m-%d %H:%M} {k}/{len(todo)} live {n_live} fallback {n_fb} errors {n_err} "
                  f"{rate:.1f}s each, about {rate * (len(todo) - k) / 3600:.1f} h left", flush=True)
    if not a.dev:
        (OUT / "DONE").write_text(datetime.now().isoformat(), encoding="utf-8")
    return 0


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    raise SystemExit(main())


####################################################################################################
# SECTION 38: Final report and slides builder
# FILE: src/build_final.py
#
# WHAT THIS CODE IS FOR:
#   Builds FINAL/: the final report PDF (from the pre-final report plus new pages) and the final
#   slides.
####################################################################################################

"""Build the FINAL package: report PDF + presentation PPTX, in FINAL/.

    python src/build_final.py

* Report = PRE-FINAL report (14 pages) retitled "Final Report": new page 2 "What changed since the pre-final report",
  Section 10 kept (first live test, reworded where version 2 has since happened), new Section 11 (version 2, the full
  live run, the audit, the dashboard). Sections 1-9 unchanged apart from two stale facts (the agent card and the test
  count). Text: src/final_live_section.py.
* Slides = PRE-FINAL "updated" deck (18 slides): title, slides 13-18 and their speaker notes updated to the same facts.
"""
# from __future__ import annotations  (moved to the top of this combined file)

import copy
import shutil
from pathlib import Path

import pymupdf
from pptx import Presentation

from final_live_section import final_pages

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "PRE-FINAL"
OUT = ROOT / "FINAL"
SRC_PDF = PRE / "1 - CARE-Lens Pre-Final Report.pdf"
SRC_PPT = PRE / "2 - CARE-Lens Pre-Final Presentation - updated.pptx"
GREY = (0.45, 0.45, 0.45)
LIVE_SHOT = ROOT / "reports" / "results" / "live_ollama_v2_all" / "dashboard_live_ai_tab.png"   # 1130 x 706 crop


# ---- Function _swap() ----------------------------------------------------------------------------
def _swap(page, old, new, size, font="helv", color=(0.2, 0.2, 0.2), dy=None, buf=None):
    hits = page.search_for(old)
    if not hits:
        raise RuntimeError(f"not found on page {page.number + 1}: {old}")
    for r in hits:
        page.add_redact_annot(r, fill=(1, 1, 1))
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
    if buf:                                               # reuse the document's own font so the text blends in
        page.insert_font(fontname=font, fontbuffer=buf)
    for r in hits:
        page.insert_text((r.x0, r.y1 - (dy if dy is not None else size * 0.24)), new, fontsize=size, fontname=font,
                         color=color)


# ---- Function build_report() ---------------------------------------------------------------------
def build_report(dst: Path):
    doc = pymupdf.open(SRC_PDF)
    w, h = doc[0].rect.width, doc[0].rect.height
    ink = (0x1f / 255, 0x1e / 255, 0x1d / 255)

    # stale facts in Sections 1-9, written in the report's own body font
    xref = next(f[0] for f in doc[2].get_fonts(full=True) if "AnthropicSansPrint-Regul" in f[3])
    body = dict(font="anth", buf=doc.extract_font(xref)[3])
    _swap(doc[2], "200 of 200 offline notes verified; delivered in", "200 of 200 rule-based notes verified; live AI",
          11.28, color=ink, dy=3.4, **body)
    _swap(doc[2], "offline mode; live mode needs only an API key", "notes for the review list (Section 11)",
          11.28, color=ink, dy=3.4, **body)
    _swap(doc[2], "minutes; 100 tests pass", "minutes; 112 tests pass", 11.28, color=ink, dy=3.4, **body)
    mono = next(f[0] for f in doc[11].get_fonts(full=True) if "AnthropicMonoPrint" in f[3])
    pg, old, new = doc[11], "python src/build_final_deck.py", "python src/build_final.py"
    r = pg.search_for(old)[0]
    bg = next(d["rect"] for d in pg.get_drawings() if d["rect"].contains(pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)) and d["rect"].height < 20)
    pg.add_redact_annot(bg, fill=(1, 1, 1))              # remove the old code chip (text and grey background)
    pg.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED)
    mfont = pymupdf.Font(fontbuffer=doc.extract_font(mono)[3])
    tw = mfont.text_length(new, fontsize=10.15)
    pg.draw_rect(pymupdf.Rect(bg.x0, bg.y0, r.x0 + tw + (r.x0 - bg.x0), bg.y1), color=None,
                 fill=(0.9529, 0.9451, 0.9255), radius=0.15)
    pg.insert_font(fontname="mono", fontbuffer=doc.extract_font(mono)[3])
    pg.insert_text((r.x0, r.y1 - 3.0), new, fontsize=10.15, fontname="mono", color=ink)
    _swap(doc[11], "Run the tests (100)", "Run the tests (112)", 11.28, color=ink, dy=3.4, **body)

    # title and running header
    for page in doc:
        for r in page.search_for("CARE-Lens Pre-Final Report"):
            if r.y0 > 700:
                continue                                  # old footers of pages 2, 13, 14: those pages are replaced
            big = r.height > 20
            page.add_redact_annot(r, fill=(1, 1, 1))
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
            size = 24 if big else 6
            page.insert_text((r.x0, r.y1 - (8 if big else 1.6)), "CARE-Lens Final Report", fontsize=size,
                             fontname="hebo" if big else "helv",
                             color=ink if big else (0x6b / 255, 0x6b / 255, 0x6b / 255))

    # replace page 2 and Section 10 (old pages 13-14)
    doc.delete_pages([1, 12, 13])
    p2, live = final_pages(w, h)
    doc.insert_pdf(p2, start_at=1)
    first_new = len(doc)
    doc.insert_pdf(live)
    n = len(doc)

    for i, page in enumerate(doc, 1):
        old = [f"Page {k} of 14" for k in range(1, 15)]
        hit = False
        for t in old:
            rs = [r for r in page.search_for(t) if r.y0 > 700]
            if rs:
                hit = True
                page.add_redact_annot(rs[0], fill=(1, 1, 1))
                page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
                x = 575 - pymupdf.get_text_length(f"Page {i} of {n}", fontname="helv", fontsize=8)
                page.insert_text((x, rs[0].y1 - 2), f"Page {i} of {n}", fontsize=8, fontname="helv", color=GREY)
                break
        if not hit:                                       # new pages: same footer as Section 10 in the pre-final
            page.insert_text((54, h - 36), "CARE-Lens Final Report", fontsize=8, fontname="helv", color=GREY)
            page.insert_text((w - 54 - 60, h - 36), f"Page {i} of {n}", fontsize=8, fontname="helv", color=GREY)
    doc.save(dst, garbage=3, deflate=True)
    return n, first_new


# ----------------------------------------------------------------------------- slides
TEXT = {
    # slide 1
    "Pre-Final Review  ·  UMBC Data Science Capstone  ·  December 2026":
        "Final Presentation  ·  UMBC Data Science Capstone  ·  December 2026",
    # slide 13
    "a rule-based writer (no paid AI key); a local AI model was tried too":
        "a rule-based writer, or a free AI model on our laptop (next slide)",
    # slide 15
    "both scores, last year's answers, the reasons and the checked AI note":
        "both scores, last year's answers, the reasons, and the live AI note next to the rule-based note",
    # slide 16
    "Live AI notes are not reliable yet": "Live AI summaries are one-sided",
    "none of 5 passed our audit (slide 14)": "they only name reasons that raise a score",
    "use the rule-based notes; fix and rerun for the final": "the full list of reasons stays in the note; a person reviews it",
    # slide 17
    "What We Added Since Progress Report 2": "What We Added Since the Pre-Final",
    "1. Wrote up the full evaluation": "1. Rebuilt the live AI",
    "What happens if a clinic calls the top 5% up to 30%": "Our code gathers each patient's facts",
    "Calibration (slope 1.02), Brier and US-weighted scores": "The AI writes only a 3-sentence summary",
    "Fairness by insurance, race, income, sex and age": "A stricter checker, up to 3 tries",
    "What it can't do": "Test on 10 patients: 9 passed",
    "2. Tried a free local AI": "2. Ran it on the review list",
    "Ollama runs on our own computer, no paid key": "All 2,243 flagged adults, on our laptop",
    "It asks for one patient's data, then writes a note": "93.4% got an AI note that passed",
    "The same checker tests it and gives one retry": "The rest got a labelled rule-based note",
    "Ran it live on 5 patients: none of the 5 notes passed our audit (slide 14)":
        "2 auditors, 40 random notes: no factual errors",
    "3. Made it easy to check": "3. Put it in the dashboard",
    "17-step pipeline (Nov 11 rerun: 13 steps, same numbers)": "A live AI tab next to the rule-based note",
    "Excel file: one row per person, 15,382 people": "Green = passed, orange = rule-based, red = blocked",
    "Showcase folder with reports, results and code": "Page buttons at the top of every page",
    "Results summary printed after each run": "112 tests pass",
    "The models did not change: AUROC stays 0.876 (needs care) and 0.818 (care gap). Some of these analyses were run "
    "in October and are now reported in full.":
        "The models did not change: AUROC stays 0.876 (needs care) and 0.818 (care gap). Both auditors were AI agents, "
        "not clinicians.",
    # slide 18
    "rule-based notes: all 200 passed the checker; live AI: not yet":
        "yes, with checks: 93.4% of the review list got an AI note that passed; no errors found in 40",
    "Fix the live AI setup and rerun the same 5 patients": "Have clinicians read a sample of the AI notes",
    "Add population-weighted results": "Let the AI also name reasons that lower a score",
}

SLIDE14 = {
    "title": "Live AI Notes: Version 2 Works",
    "sub": "Free llama3.2 on our own laptop (Ollama). Our code gathers the facts; the AI writes a 3-sentence summary.",
    "rows": [
        ["Run", "People", "AI wrote", "Passed checker", "Passed audit", "What we learned"],
        ["Version 1 (Dec 2)", "5", "5 of 6 tries", "1 of 5", "0 of 5", "made up actions and false claims"],
        ["Version 2 test", "10", "10 of 10", "9 of 10", "9 of 10", "the one mistake was caught and blocked"],
        ["Review list (Dec 2–4)", "2,243", "all", "2,096 (93.4%)", "40 of 40 sampled", "no factual errors in the sample"],
        ["Extra group (not flagged)", "2,474", "all", "2,257 (91.2%)", "not audited", "works outside the review list too"],
    ],
    "box": ["What we took from this",
            "Give the AI a small, checked job and it does it well. When it gets something wrong, the checker blocks the "
            "note and the rule-based note is used instead. Weak spot: the summary only names reasons that raise a "
            "score. The auditors were AI agents, not clinicians."],
}

NOTES = {
    1: None,   # handled by replace below
    13: "For each flagged patient, we write a short review note. The writer can only look things up through a few "
        "tools: the patient's scores, reasons, history and a list of approved actions. Then a checker compares every "
        "reason, number and action with the data. All 200 rule-based notes passed. We also planted one mistake per "
        "note to test the checker, and it caught 17 of 19 kinds of mistakes. These 200 came from our rule-based "
        "writer. On the next slide I'll show what happened when we let a real AI write.",
    14: "We don't have a paid AI key, so we used a free model, llama3.2, on our own laptop. Our first try, for the "
        "pre-final, didn't work: the AI made up actions and said things that weren't true. So we gave it a much "
        "smaller job. Now our code looks up the facts and fills in the scores, reasons and actions, and the AI only "
        "writes a three-sentence summary from those facts. We wrote the pass rule down first and tested 10 patients "
        "once. 9 of 10 passed. The one that failed mixed up the two models' reasons, and the checker blocked it. Then "
        "we ran it on all 2,243 people on the review list. 93.4% got an AI note that passed. The rest got the "
        "rule-based note, clearly labelled. Two AI auditors checked 40 random notes and found no wrong facts. If "
        "asked: the AI mostly copies facts, our code does the deciding, and no clinician has read the notes yet.",
    15: "This is the dashboard, built in Streamlit. The review queue ranks everyone by risk and shows both scores and "
        "the priority group. Click a patient and you get both scores, their answers from last year, the reasons "
        "behind each score, and two tabs: the live AI note and the rule-based note. The label on the AI note shows "
        "whether it passed. I'll show this live now.",
    16: "We want to be clear about what this can't do. We see care people used, not care they needed. It's survey "
        "data, not medical records. Both outcome years overlap COVID, though results held across panels. The care-gap "
        "score leans on last year's gap, so it's weaker for new cases. It doesn't work well for children. And the AI "
        "summaries only mention reasons that raise a score, so a person still reads the whole note.",
    17: "Since the pre-final we did three things. First, we rebuilt the live AI. Our code now gathers the facts, the "
        "AI writes only a short summary, and a stricter checker tests it. In a test on 10 patients, 9 passed. Second, "
        "we ran it on the whole review list, 2,243 flagged adults. 93.4% got an AI note that passed, and the rest got "
        "a labelled rule-based note. Two auditors checked 40 random notes and found no factual errors. Third, we put "
        "the live notes in the dashboard, next to the rule-based ones. The models didn't change: 0.876 and 0.818.",
    18: "To wrap up. Last year's answers predict who will need care well, 0.876, and who will put off care over cost "
        "fairly well, 0.818. Reviewing the top 15% catches more than half of future gaps. Patients' own answers "
        "matter most, and doctor communication added nothing. And a small free AI can write the notes, as long as our "
        "code gives it the facts and a checker tests every sentence. Next, we'd have clinicians read a sample of the "
        "notes and look at children separately. Thank you, and we're happy to take questions.",
}


# ---- Function _paras() ---------------------------------------------------------------------------
def _paras(shape):
    if shape.shape_type == 6:
        for s in shape.shapes:
            yield from _paras(s)
    if getattr(shape, "has_table", False) and shape.has_table:
        for row in shape.table.rows:
            for cell in row.cells:
                yield from cell.text_frame.paragraphs
    if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
        yield from shape.text_frame.paragraphs


# ---- Function _set() -----------------------------------------------------------------------------
def _set(para, text):
    para.runs[0].text = text
    for r in para.runs[1:]:
        r.text = ""


# ---- Function build_slides() ---------------------------------------------------------------------
def build_slides(dst: Path):
    p = Presentation(SRC_PPT)
    used = set()
    for slide in p.slides:
        for shape in slide.shapes:
            for para in _paras(shape):
                old = "".join(r.text for r in para.runs).strip()
                if old in TEXT and para.runs:
                    _set(para, TEXT[old])
                    used.add(old)
    missing = [k for k in TEXT if k not in used]
    if missing:
        raise RuntimeError("wording not found: " + " | ".join(missing))

    s14 = p.slides[13]
    sh = {s.shape_id: s for s in s14.shapes}
    _set(sh[2].text_frame.paragraphs[0], SLIDE14["title"])
    _set(sh[41].text_frame.paragraphs[0], SLIDE14["sub"])
    tbl = sh[42].table
    tr = tbl._tbl.tr_lst
    for extra in tr[len(SLIDE14["rows"]):]:               # 7 rows -> 5
        tbl._tbl.remove(extra)
    for r, vals in enumerate(SLIDE14["rows"]):
        for c, v in enumerate(vals):
            _set(tbl.cell(r, c).text_frame.paragraphs[0], v)
    for col, inch in zip(tbl.columns, (1.9, 0.75, 1.0, 1.35, 1.45, 2.55)):   # 9 inches, the table's width
        col.width = int(inch * 914400)
    sh[43].top = 3840480                                  # close the gap under the shorter table
    box = sh[43].text_frame.paragraphs
    for para, v in zip(box, SLIDE14["box"]):
        _set(para, v)

    # slide 15: new dashboard picture (Patient detail, Live AI note tab), same place and size as the old one
    s15 = p.slides[14]
    old = next(s for s in s15.shapes if s.name == "Picture 4")
    new = s15.shapes.add_picture(str(LIVE_SHOT), old.left, old.top, old.width, old.height)
    old._element.addprevious(new._element)
    old._element.getparent().remove(old._element)
    cap = next(s for s in s15.shapes if s.name == "TextBox 5")
    _set(cap.text_frame.paragraphs[0], "One patient: the live AI note, labelled \"passed checks\"")

    n1 = p.slides[0].notes_slide.notes_text_frame
    n1.text = n1.text.replace("our pre-final review", "our final presentation")
    for i, txt in NOTES.items():
        if txt:
            p.slides[i - 1].notes_slide.notes_text_frame.text = txt
    p.save(dst)


# ---- Function main(): runs this file's work from start to finish ---------------------------------
def main():
    OUT.mkdir(exist_ok=True)
    n, first = build_report(OUT / "1 - CARE-Lens Final Report.pdf")
    print(f"report: {n} pages (Sections 10-11 from page {first + 1})")
    try:
        build_slides(OUT / "2 - CARE-Lens Final Presentation.pptx")
        print("slides: 18")
    except PermissionError:
        print("NOTE: the presentation is open in PowerPoint; close it and rerun.")


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    main()


####################################################################################################
# SECTION 39: Final report: new page 2 and Sections 10-11
# FILE: src/final_live_section.py
#
# WHAT THIS CODE IS FOR:
#   Text and tables of the final report's page 2 and Sections 10-11 (live AI).
####################################################################################################

"""Final report: page 2 ("What changed since the pre-final") and Section 11 (live AI version 2 and the full run).

Every number comes from reports/results/live_ollama_v2/ and reports/results/live_ollama_v2_all/ (see the notes there).
Section 10 (version 1) is reused from prefinal_live_section.py with small wording changes.
"""
import copy

import pymupdf

from prefinal_live_section import PAGES as V1_PAGES, _html, _table, table

CHANGES = [
    ("Where this report stands",
     "Sections 1 to 9 are the same as in the pre-final report. The models did not change, so the AUROC is still "
     "0.876 for needs care and 0.818 for the care gap. Section 10 is the first live AI test from the pre-final. "
     "Section 11 is new: it covers everything we did with the live AI after that."),
    ("1. We rebuilt the live AI (version 2)",
     "In the first test the AI made up actions and wrote things that were not true. So we changed the job. Now our "
     "code looks up each patient's facts and fills in the scores, reasons, actions and warnings. The AI, llama3.2 "
     "running free on our own laptop, writes only a three-sentence summary from the facts we give it, and a stricter "
     "checker tests every sentence. We wrote the pass rule down first and ran 10 patients once: 9 of 10 notes passed "
     "the checker and two separate audits."),
    ("2. We ran it on the whole review list",
     "We then ran it for all 2,243 flagged adults on the review list, plus 2,474 people from the \"Needs care, low "
     "gap risk\" group as an extra test. On the review list, 2,096 notes (93.4%) were written by the AI and passed "
     "the checker. When the AI failed, the note was written by our rules and labelled that way. Two AI auditors "
     "checked the same 40 random AI notes and found no wrong numbers, reasons or made-up facts."),
    ("3. We put the live notes in the dashboard",
     "The Patient detail page now has a tab for the live AI note next to the rule-based note. A label shows whether "
     "the AI note passed, was replaced by the rule-based note, or was blocked. We also added buttons at the top to "
     "move between pages. All 112 tests pass."),
    ("What is still open",
     "No clinician has read the notes; both auditors were AI agents. The AI summaries only mention reasons that raise "
     "a score. We did not run the remaining 10,655 people, who are not on the review list."),
]


# ---- Function v1_pages(): Section 10 from the pre-final, reworded where version 2 has since... ----
def v1_pages():
    """Section 10 from the pre-final, reworded where version 2 has since happened."""
    pages = copy.deepcopy(V1_PAGES)
    swaps = [
        ("<h1>10. Trying the AI live (Dec 2, 2026)</h1>", "<h1>10. First live AI test, version 1 (Dec 2, 2026)</h1>"),
        ("10.4 Why it happened and what we will fix", "10.4 Why it happened and what we changed"),
        ("Planned fix (version 2)", "What we planned (Section 11 shows what we did)"),
        ("We would not use notes from these models yet.", "We would not use notes written this way."),
        ("Until that is fixed, we keep the 200 rule-based notes, which passed the checker and are a separate result.",
         "That is why we built version 2 (Section 11). The 200 rule-based notes are a separate result."),
    ]
    out = []
    for blocks in pages:
        new = []
        for b in blocks:
            if isinstance(b, tuple):
                kind, head, rows, widths = b
                head = [next((n for o, n in swaps if c == o), c) for c in head]
                new.append((kind, head, rows, widths))
            else:
                for o, n in swaps:
                    b = b.replace(o, n)
                new.append(b)
        out.append(new)
    return out


V2_PAGES = [
    [
        "<h1>11. Live AI, version 2, and the full run (Dec 2 to 4, 2026)</h1>"
        "<p>After the first test we changed how the AI is used, tested it on 10 patients, and then ran it on everyone on "
        "the review list. <b>9 of the 10 test notes passed. On the full review list, 93.4% of patients got an AI note "
        "that passed our checker, and an audit of 40 random AI notes found no factual errors.</b> The AI now does a "
        "much smaller job than in version 1, so this shows that a tightly controlled AI can write correct summaries, "
        "not that it can reason on its own.</p>",
        "<h2>11.1 What we changed</h2>",
        table(["Problem in version 1", "What version 2 does"], [
            ["The AI asked for data the wrong way", "Our code looks up all of the patient's facts with the same tools "
             "and hands them over at once"],
            ["The AI made up actions", "Our code fills in the actions, reasons, urgency and warnings; the AI writes "
             "none of them"],
            ["The AI wrote things that were not true", "The AI writes only three sentences: the scores, the reasons "
             "that raise the care-gap score, and the reasons that raise the needs-care score. It may only copy facts "
             "from the list we give it"],
            ["The checker missed mistakes", "New checks on every sentence: right numbers for the right model, right "
             "group and flag, facts copied word for word, no extra words, no actions or diagnoses"],
            ["Our code counted refused requests as done", "Fixed, along with a bug that read a list as text"],
            ["A bad AI note could slip through", "If the AI still fails after 3 tries, the rule-based note is used "
             "and labelled. A rejected AI note is never shown as the final note"],
        ], [170, 335]),
        "<h2>11.2 Test on 10 patients (one run each)</h2>"
        "<p>Before running anything, we wrote down the test patients, the pass rule and our target (at least 8 of "
        "10). The patients were the 10 highest-risk people in the top priority group: the same 5 as in version 1 and "
        "5 new ones. We tuned our changes on other patients, never on these 10, but the version 1 mistakes on the first 5 did shape the design.</p>",
        table(["", "Version 1", "Version 2"], [
            ["Patients", "5", "10"],
            ["Notes written by the AI", "5 of 6 tries", "10 of 10"],
            ["Passed our checker", "1 of 5", "9 of 10 (8 on the first try)"],
            ["Passed the separate audits", "0 of 5", "9 of 10, with both auditors"],
            ["Time per note", "5 to 20 minutes", "17 to 64 seconds"],
        ], [170, 160, 175]),
        "<p>The one failure was patient 2. The AI said the needs-care score was raised by two cost problems, \"Could "
        "not afford needed prescription medicines\" and \"Delayed getting prescription medicines\". Those come from "
        "the other model's list. The checker caught it on all three tries, so the note was blocked.</p>",
    ],
    [
        "<h2>11.3 The full run</h2>"
        "<p>We ran the AI on our laptop from Dec 2 to Dec 4. Each person got one run, and failures were kept. We "
        "stopped once the review list was done, partway through the third group. The people left are not flagged for "
        "review, and they would have taken about three more days.</p>",
        table(["Group", "People", "AI note passed the checker", "Rule-based note used instead"], [
            ["High need + gap risk", "1,667", "1,549 (92.9%)", "118"],
            ["Gap risk only", "576", "547 (95.0%)", "29"],
            ["<b>Review list (both groups)</b>", "<b>2,243</b>", "<b>2,096 (93.4%)</b>", "<b>147</b>"],
            ["Needs care, low gap risk (extra)", "2,474 of 8,006", "2,257 (91.2%)", "217"],
            ["Low priority", "not run", "-", "-"],
        ], [175, 90, 140, 100]),
        "<p>The 10 test patients from 11.2 are counted separately; with them, all 1,677 people in the top group have a "
        "live note. In 353 of the 364 rule-based notes, the AI's last try added words "
        "that were not in the facts. No note ended in an error.</p>",
        "<h2>11.4 Audit of 40 random AI notes</h2>"
        "<p>We picked 40 AI notes at random from the review list (30 from the top group and 10 from \"Gap risk "
        "only\") and wrote down the rule before anyone looked. Two AI auditors each checked the same 40 against the "
        "patients' data, without seeing each other's work.</p>",
        table(["Rule", "Auditor A", "Auditor B"], [
            ["Our written rule: every statement true, nothing made up", "40 of 40", "40 of 40"],
            ["Stricter: the summary must not leave out strong reasons that lower the score", "not used", "34 of 40"],
            ["Stricter: the note must show every useful action", "33 of 40", "27 of 40 (with both stricter rules)"],
        ], [255, 105, 145]),
        "<p>Both auditors found every percentage, model, group, flag and reason correct in all 40 notes. Nothing was "
        "made up. If we multiply the checker rate by the strictest summary result (93.4% x 85%), about 79% of review-"
        "list patients would get a note that is fully good.</p>",
    ],
    [
        "<h2>11.5 Weak points</h2>",
        table(["Weak point", "How often (audit of 40)", "Cause"], [
            ["The summary only mentions reasons that raise a score", "33 of 40", "Our design: the AI only sees those "
             "reasons. The full list, with reasons that lower the score, is still in the note"],
            ["\"100% chance\" for scores like 0.998", "10 of 40", "Correct rounding, but it sounds certain"],
            ["A useful action is missing", "7 of 40", "Our code shows at most 4 actions, and the checker does not "
             "check this"],
            ["\"Gap risk only\" notes don't say the person is unlikely to need care", "10 of 10 in that group",
             "The three-sentence format has no place for it"],
            ["Some reasons look odd to a clinician, e.g. good mental health raising care-gap risk", "a few",
             "That is what the model learned; the AI repeats it"],
        ], [190, 105, 210]),
        "<h2>11.6 What this means</h2>"
        "<p>Version 2 works for what it is: a small, free AI on a laptop can turn checked facts into a short summary, "
        "and when it gets something wrong, the checker blocks it. It is not proof that an AI can decide anything about "
        "a patient. Our code makes the decisions, and the AI mostly copies. The test was small (10 patients), the audit "
        "was a sample (40 notes), and both auditors were AI agents, not clinicians. The next step is to have clinicians "
        "read a sample and to let the summary mention reasons that lower a score too.</p>"
        "<p><b>Where to see it.</b> In the dashboard, open Patient detail and choose the \"Live AI note (llama3.2)\" "
        "tab. Patient 2461213101 shows a blocked AI note. All the notes and audits are in reports/results/"
        "live_ollama_v2/ (the 10-patient test) and reports/results/live_ollama_v2_all/ (the full run, AUDIT_RESULT.md).</p>",
        table(["Task", "Command"], [
            ["Write one live note (needs Ollama, about 20 to 60 s)", "python src/live_agent_v2.py --ranks 11 --dev"],
            ["Continue the full run (stop with a STOP file)", "python src/live_agent_v2_all.py"],
            ["Open the dashboard", "streamlit run app/streamlit_app.py"],
            ["Run the tests (112)", "python -m pytest tests -q"],
        ], [235, 270]),
    ],
]


# ---- Function change_page() ----------------------------------------------------------------------
def change_page(doc, w, h):
    pg = doc.new_page(width=w, height=h)
    m, y = 54, 64
    pg.insert_text((m, y), "What changed since the pre-final report", fontsize=18, fontname="hebo",
                   color=(0.05, 0.15, 0.35))
    y += 14
    pg.draw_line((m, y), (w - m, y), color=(0.75, 0.78, 0.85), width=0.8)
    y += 16
    for head, body in CHANGES:
        pg.insert_text((m, y + 10), head, fontsize=11.5, fontname="hebo", color=(0.1, 0.1, 0.1))
        y += 16
        box = pymupdf.Rect(m, y, w - m, y + 130)
        spare = pg.insert_textbox(box, body, fontsize=10.5, fontname="helv", color=(0.2, 0.2, 0.2), lineheight=1.35)
        if spare < 0:
            raise RuntimeError(f"page 2 block does not fit: {head}")
        y += 130 - spare + 12
    if y > h - 50:
        raise RuntimeError("page 2 overflows")


# ---- Function draw() -----------------------------------------------------------------------------
def draw(pages, w, h):
    doc = pymupdf.open()
    for blocks in pages:
        page = doc.new_page(width=w, height=h)
        y = 54
        for b in blocks:
            y = _table(page, *b[1:], 54, y) if isinstance(b, tuple) else _html(page, b, 54, y, w - 54)
        if y > h - 50:
            raise RuntimeError(f"page overflows: {str(blocks[0])[:60]}")
    return doc


# ---- Function final_pages(): (page-2 document, Section 10 + 11 document) -------------------------
def final_pages(w, h):
    """(page-2 document, Section 10 + 11 document)."""
    p2 = pymupdf.open()
    change_page(p2, w, h)
    return p2, draw(v1_pages() + V2_PAGES, w, h)


####################################################################################################
# SECTION 40: Pre-final report Section 10 (used by the final report)
# FILE: src/prefinal_live_section.py
#
# WHAT THIS CODE IS FOR:
#   Section 10 of the pre-final report (first live AI test) and the page-drawing helpers.
####################################################################################################

"""Section 10 of the pre-final report: live local AI run (facts from reports/results/live_ollama/)."""
import io

import pymupdf

CSS = """
body{font-family:sans-serif;font-size:9.6pt;color:#333;line-height:1.35}
h1{font-family:serif;font-size:17pt;color:#1a1a1a;margin:0 0 5pt 0;font-weight:normal}
h2{font-size:11.5pt;color:#1a1a1a;margin:9pt 0 4pt 0}
p{margin:0 0 5pt 0}
"""


# ---- Function table(): Return a table spec: drawn by hand so borders and widths are exact --------
def table(head, rows, widths):
    """Return a table spec: drawn by hand so borders and widths are exact."""
    return ("table", head, rows, widths)


# Each page is a list of HTML strings and table specs, drawn top to bottom.
PAGES = [
    [
        "<h1>10. Trying the AI live (Dec 2, 2026)</h1>"
        "<p>Our 200 notes were written by rules, so we wanted to see what a real AI model would do. We ran two free "
        "models on our own laptop with Ollama (CPU only) and asked for 6 notes on 5 patients. All five are adults from "
        "the top of the \"High need + gap risk\" group. We ran each note once and did not tune the prompt. <b>None of "
        "the AI notes was good enough to use. Our checker passed 1 of 5, and a separate audit passed 0 of 5.</b></p>",
        "<h2>10.1 What we did</h2>",
        table(["Step", "What happened"], [
            ["1. Choose", "We took the 5 highest-risk patients from the top priority group"],
            ["2. Look up", "The AI asked for one patient's scores, reasons and approved actions through the agent's "
                           "tools"],
            ["3. Write", "The AI wrote the note in a fixed format; our program filled in the scores and priority group"],
            ["4. Check", "Our checker tested the note; if it was rejected, the AI got one chance to fix it"],
            ["5. Fall back", "If the AI couldn't finish, the rule-based writer wrote the note (we don't count this as a live note)"],
            ["6. Audit", "A separate AI agent compared each note with the patient's data; no clinician reviewed them"],
        ], [85, 420]),
        "<h2>10.2 What we got</h2>",
        table(["Note", "Model", "Patient", "Time", "Tool calls*", "Written by", "Checker", "Audit"], [
            ["1", "llama3.2", "1", "295 s", "8", "Live AI", "Failed", "Failed"],
            ["2", "granite3.3:8b", "1", "1,229 s", "0", "Rule writer", "Failed**", "Fallback"],
            ["3", "llama3.2", "2", "738 s", "10", "Live AI", "Failed", "Failed"],
            ["4", "llama3.2", "3", "624 s", "10", "Live AI", "Failed", "Failed"],
            ["5", "llama3.2", "4", "991 s", "10", "Live AI", "Passed", "<b>Failed</b>"],
            ["6", "llama3.2", "5", "538 s", "8", "Live AI", "Failed", "Failed"],
        ], [38, 88, 50, 58, 70, 75, 63, 63]),
        "<p>* Includes calls our program refused. ** A false alarm: the \"12\" it flagged came from our own fallback message.</p>"
        "<p>Not everything was wrong. In the five AI notes, every reason listed was real, with the right value and "
        "direction, and the urgency was right. The audit found no diagnosis, no prescribing and no claim of certainty.</p>",
    ],
    [
        "<h2>10.3 What the AI wrote and why it failed</h2>",
        table(["Note", "AI answer (exact words)", "Why it failed"], [
            ["1", "\"Refer to social services for assistance with medical costs\" (action \"2\")",
             "Invented action, not on the approved list. Required priority action missing. Only 1 of 5 care-gap "
             "reasons and 0 of 5 needs-care reasons listed."],
            ["2", "No AI answer",
             "Granite used all 12 steps with no recorded tool call, so the rule writer wrote the note."],
            ["3", "\"Main needs-care drivers: office visits, usual source of care.\"",
             "Usual source of care is not one of this patient's main reasons. The caveat that reasons are not causes "
             "is missing. The needs-care reasons list is empty."],
            ["4", "\"The needs-care outputs were unavailable.\"",
             "False: the score was available (0.9982), and the note's own summary gives it. Required caveats are "
             "missing. Only 1 of 5 care-gap reasons listed."],
            ["5", "\"15% of patients in this priority group are flagged for a care-gap.\"",
             "False: 15% is the overall flag rate; everyone in this group is flagged. Required caveats are missing. "
             "The checker missed both problems."],
            ["6", "\"Consider a high-risk patient with a high need for care\" (action \"1\")",
             "Invented action that no one can act on. It also says care-gap reasons are \"not targets for action\", "
             "which reverses our rule."],
        ], [38, 205, 262]),
        "<h2>10.4 Why it happened and what we will fix</h2>",
        table(["Cause", "Evidence", "Planned fix (version 2)"], [
            ["Wrong tool requests", "Notes 1, 6: no patient ID, so the approved actions were refused. Notes 3 to 5: "
             "reasons sent as text, so only the priority action came back",
             "Fetch the data in code and send it all at once"],
            ["Weak control in our code", "A refused tool call still counted as done", "Count only successful calls"],
            ["Checker too loose", "Missed the false 15% claim, missing caveats and the false \"unavailable\" claim",
             "Check required caveats, skipped reasons and false claims"],
            ["Checker too strict", "False alarms on 65 (notes 3, 4), 12 (note 2) and list numbers (note 6)",
             "Ignore list numbers, rule names and system messages"],
            ["Small models on a laptop", "Likely, not proven: instructions were often not followed",
             "Ask the AI to write only the summary"],
        ], [110, 225, 170]),
        "<h2>10.5 What this means</h2>"
        "<p>We would not use notes from these models yet. Part of the problem was the models, but part of it was ours: "
        "our code and our checker both had gaps we had not seen before this run. Until that is fixed, we keep the 200 "
        "rule-based notes, which passed the checker and are a separate result. The prediction models are not affected "
        "(AUROC 0.876 and 0.818).</p>"
        "<p>This was a small test: 6 runs, 5 high-risk patients, one run each, and Granite only once. We can't turn it "
        "into a success rate or say which model is better. The notes and the audit are in reports/results/live_ollama/ "
        "(live_results.md and independent_audit.md).</p>",
    ],
]


# ---- Function _html(): Draw HTML at y and return the new y ---------------------------------------
def _html(page, html, x0, y, x1):
    """Draw HTML at y and return the new y."""
    box = pymupdf.Rect(x0, y, x1, page.rect.height - 50)
    spare, scale = page.insert_htmlbox(box, f"<body>{html}</body>", css=CSS, scale_low=1)
    if spare < 0:
        raise RuntimeError("section text does not fit the page")
    return box.y1 - spare


# ---- Function _table() ---------------------------------------------------------------------------
def _table(page, head, rows, widths, x0, y):
    pad = 4
    for k, row in enumerate([head] + rows):
        cells = [f"<b>{c}</b>" if k == 0 else c for c in row]
        rects, height = [], 0
        for c, w in zip(cells, widths):        # measure on a scratch page
            scratch = pymupdf.open().new_page(width=page.rect.width, height=page.rect.height)
            r = pymupdf.Rect(0, 0, w - 2 * pad, 400)
            spare, _ = scratch.insert_htmlbox(r, f"<body>{c}</body>", css=CSS + "body{font-size:8.8pt}", scale_low=1)
            height = max(height, 400 - spare)
        height += 2 * pad - 1
        x = x0
        for c, w in zip(cells, widths):
            r = pymupdf.Rect(x, y, x + w, y + height)
            page.draw_rect(r, color=(0.85, 0.85, 0.83), fill=(0.941, 0.937, 0.925) if k == 0 else None, width=0.6)
            page.insert_htmlbox(r + (pad, pad - 1, -pad, 30), f"<body>{c}</body>",
                                css=CSS + "body{font-size:8.8pt}", scale_low=1)
            x += w
        y += height
    return y + 6


# ---- Function live_pages(): Return a pymupdf document with the section's pages -------------------
def live_pages(w, h):
    """Return a pymupdf document with the section's pages."""
    doc = pymupdf.open()
    for blocks in PAGES:
        page = doc.new_page(width=w, height=h)
        y = 54
        for b in blocks:
            y = _table(page, *b[1:], 54, y) if isinstance(b, tuple) else _html(page, b, 54, y, w - 54)
    return doc


####################################################################################################
# SECTION 41: LazyPredict sweep (early experiment)
# FILE: src/lazy_sweep.py
#
# WHAT THIS CODE IS FOR:
#   Early experiment: LazyPredict sweep of 26 classifiers on the pooled data.
####################################################################################################

"""LazyPredict sweep (all classifiers LazyPredict ships) on pooled MEPS Panel 24 + 25.

Uses the cleaned analytic dataset: year-1 features -> year-2 care-gap label, household-grouped CV (StratifiedGroupKFold on DUID).
LazyPredict only does one train/test split, so we call it once per fold and average.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lazypredict.Supervised import LazyClassifier
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "lazy_sweep"
OUT.mkdir(parents=True, exist_ok=True)

DATA = ROOT / "data" / "processed" / "care_lens_analytic.parquet"  # built by src/build_dataset.py
CATEGORICAL = ["SEX", "RACETHX", "REGIONY1", "MARRYY1X", "POVCATY1", "INSCOVY1"]


# ---- Function build_xy() -------------------------------------------------------------------------
def build_xy():
    df = pd.read_parquet(DATA)
    dd = pd.read_csv(ROOT / "data" / "processed" / "data_dictionary.csv")
    # communication items exist only in Panel 24 (100% missing in Panel 25), so leave them out here
    feats = dd.loc[dd.signal != "communication", "variable"].tolist()
    X = df[feats].copy()
    X[CATEGORICAL] = X[CATEGORICAL].astype("Int64").astype(str)  # strings -> one-hot in LazyPredict
    return X, df["CARE_GAP_Y2"].to_numpy(), df["DUID"].to_numpy()


# ---- Function main(): runs this file's work from start to finish ---------------------------------
def main(n_folds: int = 5):
    X, y, groups = build_xy()
    print(f"persons={len(y)} households={len(np.unique(groups))} "
          f"positives={y.sum()} prevalence={y.mean():.3f}", flush=True)

    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=42)
    per_fold = []
    for k, (tr, te) in enumerate(cv.split(X, y, groups)):
        t0 = time.time()
        clf = LazyClassifier(verbose=0, ignore_warnings=True, random_state=42)
        models, _ = clf.fit(X.iloc[tr], X.iloc[te], y[tr], y[te])
        models = models.reset_index().assign(fold=k)
        per_fold.append(models)
        models.to_csv(OUT / f"fold{k}.csv", index=False)
        print(f"fold {k}: {len(models)} models in {time.time() - t0:.0f}s", flush=True)

    allf = pd.concat(per_fold)
    summary = (allf.groupby("Model")
               .agg(ROC_AUC=("ROC AUC", "mean"), ROC_AUC_sd=("ROC AUC", "std"),
                    BalAcc=("Balanced Accuracy", "mean"), F1=("F1 Score", "mean"),
                    Accuracy=("Accuracy", "mean"), Time_s=("Time Taken", "mean"),
                    folds=("fold", "nunique"))
               .sort_values("ROC_AUC", ascending=False))
    summary.to_csv(OUT / "summary.csv")
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(summary.round(3))


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)


####################################################################################################
# SECTION 42: LLM-as-predictor baseline (optional experiment)
# FILE: src/llm_predictor.py
#
# WHAT THIS CODE IS FOR:
#   Optional experiment: asks an LLM to predict the care gap from a patient's year-1 answers, as a
#   baseline against the trained models (needs an API key).
####################################################################################################

"""LLM-as-predictor baseline: can Claude, reading a patient's year-1 survey answers as text, rank
care-gap risk as well as the trained ML model?

    python src/llm_predictor.py --dry-run     # sample + prompt preview + cost/latency estimate (no key needed)
    python src/llm_predictor.py               # runs when ANTHROPIC_API_KEY is set; exits cleanly otherwise
    python src/llm_predictor.py --n-pos 100 --n-neg 200 --workers 8

Design
- Fixed sample from CV fold 0 (seed 42): n_pos positives + n_neg negatives (case-enriched, so AUROC is
  stable; AUPRC is reported for both methods on the SAME people, so they are comparable to each other but
  not to the population AUPRC). The ML comparator is the out-of-fold risk for the same people, i.e. a model
  that never saw them.
- Each patient is serialised with the same plain-language profile the review agent uses (model features
  only; no outcome or year-2 columns). Claude returns a JSON-schema-constrained probability.
- Paired bootstrap (resampling people) for the AUROC difference.

Outputs: reports/results/agent_llm_predictor.md, reports/results/agent_llm_predictor_preds.csv
"""
# from __future__ import annotations  (moved to the top of this combined file)

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from carelens import config as C  # noqa: E402
from carelens.agent import tools as T  # noqa: E402
from carelens.agent.llm import DEFAULT_MODEL, PRICES, ClaudeLLM, credentials_present  # noqa: E402

PREDS = C.RESULTS / "agent_llm_predictor_preds.csv"
REPORT = C.RESULTS / "agent_llm_predictor.md"

SYSTEM = """You are a health-services researcher estimating risk from survey data.
You will see one adult or child's answers from year 1 of the US Medical Expenditure Panel Survey (MEPS).
Estimate the probability that in YEAR 2 this person will report a care gap: delaying, or being unable to
afford, needed medical care or prescription medicines.
About 8.7% of people in the full MEPS population studied have such a care gap in year 2.
Use only the information given. Return a calibrated probability between 0 and 1 and up to three short
factors that most influenced your estimate."""

SCHEMA = {
    "type": "object",
    "properties": {"probability": {"type": "number"},
                   "key_factors": {"type": "array", "items": {"type": "string"}}},
    "required": ["probability", "key_factors"],
    "additionalProperties": False,
}
EST_OUTPUT_TOKENS = 350          # JSON answer + low-effort adaptive thinking (assumption)
EST_SECONDS_PER_CALL = 6.0       # assumption for a short low-effort request; measured when run


# ---- Function sample() ---------------------------------------------------------------------------
def sample(store: T.PatientStore, n_pos: int, n_neg: int, seed: int = C.SEED) -> pd.DataFrame:
    f0 = store.oof[store.oof["fold"] == 0]
    pos = f0[f0["y"] == 1].sample(n=min(n_pos, int(f0["y"].sum())), random_state=seed)
    neg = f0[f0["y"] == 0].sample(n=n_neg, random_state=seed)
    return pd.concat([pos, neg]).sample(frac=1, random_state=seed).reset_index(drop=True)


# ---- Function serialise() ------------------------------------------------------------------------
def serialise(store: T.PatientStore, pid) -> str:
    prof = T.get_patient_profile(store, pid)
    lines = [f"- {f['label']}: {f['value_text']}" for f in prof["facts"]]
    return "Year-1 survey answers:\n" + "\n".join(lines) + \
        "\n\nWhat is the probability of a care gap in year 2? Answer in the required JSON format."


# ---- Function estimate() -------------------------------------------------------------------------
def estimate(texts: list[str], model: str, workers: int) -> dict:
    p = PRICES.get(model, PRICES["claude-opus-5-5"])
    sys_tok = len(SYSTEM) / 4
    user_tok = np.mean([len(t) for t in texts]) / 4
    n = len(texts)
    # system prompt is below the minimum cacheable prefix, so assume no caching
    cost = n * ((sys_tok + user_tok + 30) * p["in"] + EST_OUTPUT_TOKENS * p["out"]) / 1e6
    return {"n_calls": n, "input_tokens_per_call": int(round(sys_tok + user_tok)), "output_tokens_per_call": EST_OUTPUT_TOKENS,
            "est_cost_usd": round(float(cost), 2), "est_minutes": round(n * EST_SECONDS_PER_CALL / workers / 60, 1),
            "est_cost_batch_api_usd": round(float(cost) / 2, 2)}


# ---- Function predict_one() ----------------------------------------------------------------------
def predict_one(llm: ClaudeLLM, pid, text: str) -> dict:
    t0 = time.perf_counter()
    resp = llm.create(system=SYSTEM, messages=[{"role": "user", "content": text}], output_schema=SCHEMA,
                      max_tokens=4000)
    secs = time.perf_counter() - t0
    if resp.stop_reason != "end_turn":
        return {"DUPERSID": pid, "llm_prob": np.nan, "status": resp.stop_reason, "seconds": secs}
    out = json.loads(next(b.text for b in resp.content if b.type == "text"))
    return {"DUPERSID": pid, "llm_prob": float(np.clip(out["probability"], 0, 1)),
            "key_factors": "; ".join(out["key_factors"][:3]), "status": "ok", "seconds": secs,
            "model": getattr(resp, "model", llm.model)}


# ---- Function paired_bootstrap() -----------------------------------------------------------------
def paired_bootstrap(y, a, b, reps=2000, seed=C.SEED):
    rng = np.random.default_rng(seed)
    d = []
    n = len(y)
    for _ in range(reps):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return np.percentile(d, [2.5, 97.5])


# ---- Function main(): runs this file's work from start to finish ---------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-pos", type=int, default=100)
    ap.add_argument("--n-neg", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--effort", default="low", help="classification route: low effort is the cost-sane default")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    store = T.PatientStore()
    s = sample(store, args.n_pos, args.n_neg)
    texts = {int(p): serialise(store, p) for p in s[C.ID]}
    est = estimate(list(texts.values()), DEFAULT_MODEL, args.workers)
    print(f"sample: {len(s)} people from fold 0 ({int(s.y.sum())} positives)")
    print(f"estimate for {DEFAULT_MODEL}: {est}")
    if args.dry_run:
        print("\n--- example prompt ---\n" + SYSTEM + "\n\n" + next(iter(texts.values())))
        return 0
    if not credentials_present():
        print("\nANTHROPIC_API_KEY is not set: the LLM-as-predictor baseline needs the Claude API, so nothing was run.\n"
              "Set the key (Windows: setx ANTHROPIC_API_KEY \"sk-ant-...\" then open a new terminal) and re-run.")
        return 0

    llm = ClaudeLLM(model=DEFAULT_MODEL, effort=args.effort)
    done = pd.read_csv(PREDS) if PREDS.exists() else pd.DataFrame(columns=["DUPERSID"])
    done = done[done.get("status", pd.Series(dtype=str)) == "ok"] if len(done) else done
    todo = [p for p in texts if p not in set(done["DUPERSID"].astype("int64"))]
    rows = done.to_dict("records")
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(predict_one, llm, p, texts[p]): p for p in todo}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                rows.append(f.result())
            except Exception as e:  # keep going; failures are reported
                rows.append({"DUPERSID": futs[f], "llm_prob": np.nan, "status": f"error:{type(e).__name__}"})
            if k % 25 == 0:
                print(f"  {k}/{len(todo)}")
                pd.DataFrame(rows).to_csv(PREDS, index=False)
    wall = time.perf_counter() - t0
    pr = pd.DataFrame(rows)
    pr.to_csv(PREDS, index=False)

    m = s.merge(pr, on=C.ID, how="left")
    ok = m[m["llm_prob"].notna()]
    y, a, b = ok["y"].to_numpy(), ok["llm_prob"].to_numpy(), ok["risk"].to_numpy()
    res = {"LLM (Claude, zero-shot)": (roc_auc_score(y, a), average_precision_score(y, a)),
           "ML model (OOF)": (roc_auc_score(y, b), average_precision_score(y, b))}
    lo, hi = paired_bootstrap(y, a, b)
    u = llm.usage
    L = ["# LLM-as-predictor baseline", "",
         f"- Model: `{llm.model}` (effort `{args.effort}`, adaptive thinking, JSON-schema output)",
         f"- Sample: {len(s)} people from CV fold 0, {int(s.y.sum())} positives (case-enriched; seed {C.SEED}); "
         f"scored: {len(ok)}; failed: {len(m) - len(ok)}",
         "", "| Method | AUROC | AUPRC (this sample) |", "|---|---:|---:|"]
    L += [f"| {k} | {v[0]:.3f} | {v[1]:.3f} |" for k, v in res.items()]
    L += ["", f"AUROC difference (LLM - ML), paired bootstrap 95% CI: [{lo:.3f}, {hi:.3f}]",
          f"Spearman correlation LLM vs ML risk: {ok['llm_prob'].corr(ok['risk'], method='spearman'):.3f}", "",
          "## Cost and latency (measured)", "",
          f"- Calls this run: {u.calls}; input {u.input_tokens:,} tok; output {u.output_tokens:,} tok; "
          f"cost ${u.cost(llm.model):.2f}",
          f"- Mean latency per call {u.seconds / max(u.calls, 1):.1f}s; wall time {wall / 60:.1f} min with {args.workers} workers",
          f"- Pre-run estimate: {est}", "",
          "Interpretation: the LLM sees the same year-1 facts as the model but has no training on MEPS outcomes; "
          "this tests whether general medical knowledge alone ranks risk. It is a baseline, not a replacement."]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


# ---- Entry point: runs when this file is executed directly ---------------------------------------
if __name__ == "__main__":
    raise SystemExit(main())



# ==================================================================================================
# ==================================================================================================
# PART 6: TESTS
#
#   Automated tests (100 in total) for the data, pipeline, models, agent and dashboard. Run with:
#   pytest
# ==================================================================================================
# ==================================================================================================

####################################################################################################
# SECTION 43: test_agent
# FILE: tests/test_agent.py
#
# WHAT THIS CODE IS FOR:
#   Tests for the CARE-Lens review-note agent. No network: the Anthropic client is mocked.
####################################################################################################

"""Tests for the CARE-Lens review-note agent. No network: the Anthropic client is mocked."""
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from carelens.agent import tools as T  # noqa: E402
from carelens.agent.agent import NOTE_SCHEMA, REQUIRED_TOOLS, SYSTEM_PROMPT, ReviewNoteAgent  # noqa: E402
from carelens.agent.llm import ClaudeLLM, OfflineGenerator  # noqa: E402
from carelens.agent.verify import verify_note  # noqa: E402

FEATS = ["AFRDPM2", "DLAYCA2", "HAVEUS2", "ERTOTY1", "K6SUM2", "INSCOVY1", "AGEY1X", "RACETHX"]
P_HIGH, P_MED, P_LOW = 1001, 1002, 1003            # High need + gap risk / Gap risk only / Needs care, low gap
P_NONE = 2000                                       # Low priority (risk 0.01, need 0.30)
OLD_KEYS = {"DUPERSID", "risk", "risk_percentile", "generated_by", "summary", "drivers", "actions", "urgency",
            "caveats", "verification", "generated_at"}
NEW_KEYS = {"priority_group", "needs_care_prob", "needs_care", "needs_care_call", "need_threshold",
            "care_gap_risk", "care_gap_flag", "gap_threshold", "need_drivers"}
NEED_THR = 0.79


# ---- Function _clean_env() -----------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("CARELENS_LLM_MODEL", "CARELENS_MODEL", "CARELENS_EFFORT", "CARELENS_OFFLINE"):
        monkeypatch.delenv(k, raising=False)


# ---- Function _driver_rows() ---------------------------------------------------------------------
# ----------------------------------------------------------------------------- fixtures
def _driver_rows(specs_by_pid):
    rows = []
    for pid, specs in specs_by_pid.items():
        for k, (f, val, txt, shap) in enumerate(specs, 1):
            rows.append({"DUPERSID": pid, "rank": k, "feature": f, "label": T.label_of(f), "signal": "x",
                         "value_raw": val, "value_text": txt, "shap": shap,
                         "direction": "raises risk" if shap > 0 else "lowers risk"})
    return pd.DataFrame(rows)


# ---- Function make_store() -----------------------------------------------------------------------
def make_store(with_need=True):
    ids = [P_HIGH, P_MED, P_LOW] + list(range(2000, 2037))
    risk = [0.80, 0.15, 0.02] + list(np.linspace(0.01, 0.50, 37))
    oof = pd.DataFrame({"DUPERSID": ids, "DUID": [i // 100 for i in ids], "PANEL": 24, "LONGWT": 1.0,
                        "y": [1, 0, 0] + [0] * 37, "risk": risk, "fold": 0})
    analytic = pd.DataFrame({"DUPERSID": ids, "PANEL": 24, "YEAR1": 2019,
                             "AFRDPM2": [1, 0, 0] + [0] * 37, "DLAYCA2": [1, 1, 0] + [0] * 37,
                             "HAVEUS2": [0, 1, 1] + [1] * 37, "ERTOTY1": [3, 0, 0] + [0] * 37,
                             "K6SUM2": [14, 2, np.nan] + [0] * 37, "INSCOVY1": [3, 2, 1] + [1] * 37,
                             "AGEY1X": [44, 70, 30] + [40] * 37, "RACETHX": [3, 2, 2] + [2] * 37})
    gap = {P_HIGH: [("AFRDPM2", 1.0, "Could not afford needed prescription medicines in year 1", 1.2),
                    ("HAVEUS2", 0.0, "No usual source of care", 0.6),
                    ("ERTOTY1", 3.0, "3 emergency room visits in year 1", 0.4),
                    ("K6SUM2", 14.0, "Psychological distress (K6) score 14 of 24", 0.3),
                    ("RACETHX", 3.0, "Non-Hispanic Black", 0.1)],
           P_MED: [("DLAYCA2", 1.0, "Delayed medical care because of cost in year 1", 0.9),
                   ("INSCOVY1", 2.0, "Public insurance only", 0.2),
                   ("AGEY1X", 70.0, "Age 70", -0.3)],
           P_LOW: [("INSCOVY1", 1.0, "Any private insurance", -0.5), ("AGEY1X", 30.0, "Age 30", -0.1)]}
    gap.update({pid: [("AGEY1X", 40.0, "Age 40", -0.1)] for pid in range(2000, 2037)})
    meta = {"threshold": 0.12, "flag_rate": 0.15, "features": FEATS, "cv": {"prevalence": 0.087}}
    if not with_need:
        return T.PatientStore(oof=oof, analytic=analytic, drivers=_driver_rows(gap), meta=meta, load_need=False)
    need_prob = [0.95, 0.50, 0.90] + [0.30] * 37
    outputs = pd.DataFrame({"DUPERSID": ids, "DUID": oof.DUID, "PANEL": 24, "needs_care_prob": need_prob,
                            "needs_care": [int(p >= NEED_THR) for p in need_prob],
                            "needs_care_actual": 1, "care_gap_risk": risk,
                            "care_gap_actual": oof.y, "care_gap_flag": [int(r >= 0.12) for r in risk]})
    need = {P_HIGH: [("ERTOTY1", 3.0, "3 emergency room visits in year 1", 0.7),
                     ("K6SUM2", 14.0, "Psychological distress (K6) score 14 of 24", 0.2),
                     ("INSCOVY1", 3.0, "Uninsured", -0.4)],
            P_MED: [("INSCOVY1", 2.0, "Public insurance only", -0.2)],
            P_LOW: [("INSCOVY1", 1.0, "Any private insurance", 0.4)]}
    return T.PatientStore(oof=oof, analytic=analytic, drivers=_driver_rows(gap), meta=meta,
                          outputs=outputs, need_drivers=_driver_rows(need),
                          need_meta={"decision_threshold": NEED_THR, "cv": {"prevalence": 0.8}})


# ---- Function store() ----------------------------------------------------------------------------
@pytest.fixture()
def store():
    return make_store()


# ---- Function _note() ----------------------------------------------------------------------------
def _note(store, pid):
    return ReviewNoteAgent(store).write_note(pid)


# ---- Function tool_use() -------------------------------------------------------------------------
# ----------------------------------------------------------------------------- mocked Anthropic client
def tool_use(id_, name, **inp):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=inp)


# ---- Function text() -----------------------------------------------------------------------------
def text(s):
    return SimpleNamespace(type="text", text=s)


# ---- Function response() -------------------------------------------------------------------------
def response(stop, *blocks, model="claude-sonnet-5-5"):
    usage = SimpleNamespace(input_tokens=1000, output_tokens=200, cache_read_input_tokens=800,
                            cache_creation_input_tokens=0)
    return SimpleNamespace(stop_reason=stop, content=list(blocks), model=model, usage=usage)


# ---- Class FakeMessages --------------------------------------------------------------------------
class FakeMessages:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def create(self, **kw):
        # snapshot messages: the agent mutates its list after the call
        self.calls.append({**kw, "messages": list(kw["messages"])})
        item = self.script.pop(0)
        return item(kw) if callable(item) else item


# ---- Class FakeClient ----------------------------------------------------------------------------
class FakeClient:
    def __init__(self, script):
        self.beta = SimpleNamespace(messages=FakeMessages(script))


# ---- Function grounded_json() --------------------------------------------------------------------
def grounded_json(store, pid):
    return json.dumps(OfflineGenerator(store).generate(pid))


# ---- Function happy_script() ---------------------------------------------------------------------
def happy_script(store, pid, final=None):
    p = str(pid)
    feats = [d["feature"] for d in store.driver_rows(pid)]
    return [
        response("tool_use", text("Fetching context."), tool_use("t1", "get_risk_context", patient_id=p),
                 tool_use("t2", "get_risk_drivers", patient_id=p), tool_use("t5", "get_need_drivers", patient_id=p)),
        response("tool_use", tool_use("t3", "get_patient_profile", patient_id=p),
                 tool_use("t4", "get_playbook_actions", patient_id=p, driver_features=feats)),
        response("end_turn", text(final or grounded_json(store, pid))),
    ]


# ---- Function claude_agent() ---------------------------------------------------------------------
def claude_agent(store, script, **kw):
    llm = ClaudeLLM(client=FakeClient(script))          # default model / effort from the environment
    return ReviewNoteAgent(store, llm=llm, **kw), llm


# ---- Test: Tool use loop produces verified note --------------------------------------------------
# ----------------------------------------------------------------------------- live mode (mocked)
def test_tool_use_loop_produces_verified_note(store):
    agent, llm = claude_agent(store, happy_script(store, P_HIGH))
    note = agent.write_note(P_HIGH)
    assert note["generated_by"] == "claude:claude-sonnet-5-5"
    assert note["verification"]["passed"], note["verification"]
    assert note["priority_group"] == "High need + gap risk" and note["need_drivers"]
    calls = llm.client.beta.messages.calls
    assert len(calls) == 3
    first = calls[0]
    # request shape: default model, cached system prompt, strict tools, schema-constrained output, adaptive
    # thinking, explicit effort, server-side fallbacks, no sampling params, no forced tool choice
    assert first["model"] == "claude-sonnet-5-5"
    assert first["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert first["system"][0]["text"] == SYSTEM_PROMPT
    assert all(t["strict"] for t in first["tools"])
    assert {t["name"] for t in first["tools"]} >= REQUIRED_TOOLS
    assert first["output_config"]["format"]["schema"] == NOTE_SCHEMA
    assert first["output_config"]["effort"] == "medium"
    assert first["thinking"] == {"type": "adaptive"}
    assert first["fallbacks"] == "default" and first["betas"] == ["server-side-fallback-2026-07-01"]
    assert "temperature" not in first and "tool_choice" not in first
    # parallel tool results returned together in ONE user turn, ids matched
    tool_turn = calls[1]["messages"][-1]
    assert tool_turn["role"] == "user"
    assert [r["tool_use_id"] for r in tool_turn["content"]] == ["t1", "t2", "t5"]
    ctx = json.loads(tool_turn["content"][0]["content"])
    assert ctx["risk"] == 0.8 and ctx["needs_care"]["needs_care"] == 1
    assert ctx["priority_group"] == "High need + gap risk"
    assert llm.usage.calls == 3 and llm.usage.cache_read == 2400


# ---- Test: Model and effort configurable by env --------------------------------------------------
def test_model_and_effort_configurable_by_env(store, monkeypatch):
    monkeypatch.setenv("CARELENS_LLM_MODEL", "claude-opus-5-5")
    monkeypatch.setenv("CARELENS_EFFORT", "low")
    agent, llm = claude_agent(store, happy_script(store, P_HIGH))
    agent.write_note(P_HIGH)
    first = llm.client.beta.messages.calls[0]
    assert first["model"] == "claude-opus-5-5" and first["output_config"]["effort"] == "low"


# ---- Test: Harness fills identity fields not model -----------------------------------------------
def test_harness_fills_identity_fields_not_model(store):
    final = json.loads(grounded_json(store, P_HIGH))
    final["risk"] = 0.99                       # extra keys from the model are ignored
    final["priority_group"] = "Low priority"
    agent, _ = claude_agent(store, happy_script(store, P_HIGH, json.dumps(final)))
    note = agent.write_note(P_HIGH)
    assert note["risk"] == 0.8 and note["DUPERSID"] == str(P_HIGH)
    assert note["priority_group"] == "High need + gap risk" and note["needs_care_prob"] == 0.95


# ---- Test: Repair turn fixes hallucination -------------------------------------------------------
def test_repair_turn_fixes_hallucination(store):
    bad = json.loads(grounded_json(store, P_HIGH))
    bad["drivers"].append({"feature": "IPDISY1", "label": "Hospital stays", "value_text": "2 stays",
                           "direction": "raises risk"})
    script = happy_script(store, P_HIGH, json.dumps(bad)) + [response("end_turn", text(grounded_json(store, P_HIGH)))]
    agent, llm = claude_agent(store, script)
    note = agent.write_note(P_HIGH)
    assert note["verification"]["passed"]
    repair_msg = llm.client.beta.messages.calls[-1]["messages"][-1]
    assert repair_msg["role"] == "user" and "hallucinated_driver" in repair_msg["content"]


# ---- Test: Repair turn fixes wrong need claim ----------------------------------------------------
def test_repair_turn_fixes_wrong_need_claim(store):
    bad = json.loads(grounded_json(store, P_HIGH))
    bad["summary"] = bad["summary"].replace("likely needs care", "unlikely to need care")
    script = happy_script(store, P_HIGH, json.dumps(bad)) + [response("end_turn", text(grounded_json(store, P_HIGH)))]
    agent, llm = claude_agent(store, script)
    note = agent.write_note(P_HIGH)
    assert note["verification"]["passed"]
    assert "need_call_contradiction" in llm.client.beta.messages.calls[-1]["messages"][-1]["content"]


# ---- Test: Unrepaired note is kept but marked failed ---------------------------------------------
def test_unrepaired_note_is_kept_but_marked_failed(store):
    bad = json.loads(grounded_json(store, P_HIGH))
    bad["urgency"] = "low"
    script = happy_script(store, P_HIGH, json.dumps(bad)) + [response("end_turn", text(json.dumps(bad)))]
    agent, _ = claude_agent(store, script)
    note = agent.write_note(P_HIGH)
    assert not note["verification"]["passed"]
    assert any("urgency_mismatch" in i for i in note["verification"]["issues"])


# ---- Test: Invalid json triggers retry -----------------------------------------------------------
def test_invalid_json_triggers_retry(store):
    script = happy_script(store, P_HIGH, "not json {") + [response("end_turn", text(grounded_json(store, P_HIGH)))]
    agent, _ = claude_agent(store, script)
    assert agent.write_note(P_HIGH)["verification"]["passed"]


# ---- Test: Answer without tools is sent back -----------------------------------------------------
def test_answer_without_tools_is_sent_back(store):
    script = [response("end_turn", text(grounded_json(store, P_HIGH)))] + happy_script(store, P_HIGH)
    agent, llm = claude_agent(store, script)
    note = agent.write_note(P_HIGH)
    assert note["verification"]["passed"]
    msg = llm.client.beta.messages.calls[1]["messages"][-1]["content"]
    assert "must call" in msg and "get_need_drivers" in msg


# ---- Test: Cross patient tool call is refused ----------------------------------------------------
def test_cross_patient_tool_call_is_refused(store):
    script = [response("tool_use", tool_use("x1", "get_risk_drivers", patient_id=str(P_MED)))] + happy_script(store, P_HIGH)
    agent, llm = claude_agent(store, script)
    agent.write_note(P_HIGH)
    res = llm.client.beta.messages.calls[1]["messages"][-1]["content"][0]
    assert res["is_error"] and "scoped" in res["content"]


# ---- Test: Refusal falls back to offline ---------------------------------------------------------
def test_refusal_falls_back_to_offline(store):
    agent, _ = claude_agent(store, [response("refusal")])
    note = agent.write_note(P_HIGH)
    assert note["generated_by"] == "offline-rules"
    assert note["verification"]["passed"]
    assert any("offline rules" in c for c in note["caveats"])


# ---- Test: Max steps falls back ------------------------------------------------------------------
def test_max_steps_falls_back(store):
    loop = [response("tool_use", tool_use(f"r{i}", "get_risk_context", patient_id=str(P_HIGH))) for i in range(3)]
    agent, _ = claude_agent(store, loop, max_steps=3)
    assert agent.write_note(P_HIGH)["generated_by"] == "offline-rules"


# ---- Test: Live run logs mode tokens and never the key -------------------------------------------
def test_live_run_logs_mode_tokens_and_never_the_key(store, tmp_path, monkeypatch, caplog):
    import run_agent as R
    secret = "sk-ant-test-DO-NOT-PRINT"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)
    llm = ClaudeLLM(client=FakeClient(happy_script(store, P_HIGH) + happy_script(store, P_MED)))
    sel = R.select_patients(store, ["High need + gap risk", "Gap risk only"], limit=1, per_group=True)
    assert list(sel) == [P_HIGH, 2036]                  # top care-gap risk in each group
    cohort = {P_HIGH: "High need + gap risk", P_MED: "Gap risk only"}
    with caplog.at_level(logging.INFO, logger="carelens.agent"):
        notes, mode, _ = R.run(store, llm, cohort, notes_path=tmp_path / "n.jsonl", trace_path=tmp_path / "t.jsonl")
    assert mode == "claude:claude-sonnet-5-5" and all(n["verification"]["passed"] for n in notes)
    log_text = caplog.text
    assert "MODE: LIVE" in log_text and "claude-sonnet-5-5" in log_text
    assert "est_cost=$" in log_text and "cache_read=" in log_text
    assert secret not in log_text
    lines = (tmp_path / "n.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["priority_group"] == "High need + gap risk"
    assert (tmp_path / "t.jsonl").exists()


# ---- Test: Offline run logs offline mode ---------------------------------------------------------
def test_offline_run_logs_offline_mode(store, tmp_path, monkeypatch, caplog):
    import run_agent as R
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with caplog.at_level(logging.INFO, logger="carelens.agent"):
        notes, mode, _ = R.run(store, None, {P_HIGH: "High need + gap risk"}, notes_path=tmp_path / "n.jsonl",
                               trace_path=tmp_path / "t.jsonl")
    assert mode == "offline-rules" and "MODE: OFFLINE" in caplog.text
    assert "no ANTHROPIC_API_KEY" in caplog.text


# ---- Test: Default selection is high need gap risk sorted and capped -----------------------------
# ----------------------------------------------------------------------------- selection
def test_default_selection_is_high_need_gap_risk_sorted_and_capped(store):
    import run_agent as R
    assert R.DEFAULT_GROUPS == ["High need + gap risk"] and R.DEFAULT_LIMIT == 200 and R.HARD_CAP >= R.DEFAULT_LIMIT
    sel = R.select_patients(store, R.DEFAULT_GROUPS, R.DEFAULT_LIMIT)
    assert sel == {P_HIGH: "High need + gap risk"}
    gap_only = R.select_patients(store, ["Gap risk only"], limit=5)
    risks = store.oof.set_index("DUPERSID").loc[list(gap_only), "risk"].tolist()
    assert len(gap_only) == 5 and risks == sorted(risks, reverse=True)
    assert len(R.select_patients(store, T.PRIORITY_ORDER, limit=1000, hard_cap=7)) == 7
    assert R.resolve_groups("all") == T.PRIORITY_ORDER
    with pytest.raises(SystemExit):
        R.resolve_groups("High need")


# ---- Test: Priority groups match dashboard rule --------------------------------------------------
def test_priority_groups_match_dashboard_rule(store):
    sys.path.insert(0, str(ROOT / "app"))
    import dashboard_data as D
    import run_agent as R
    tab = R.patient_table(store)
    dash = D.add_priority(store.outputs).set_index("DUPERSID")["priority"]
    assert (tab.set_index("DUPERSID")["priority_group"] == dash.loc[tab.DUPERSID].to_numpy()).all()
    assert T.PRIORITY_ORDER == D.PRIORITY_ORDER


# ---- Test: Actions differ by priority group ------------------------------------------------------
# ----------------------------------------------------------------------------- priority-based actions
def test_actions_differ_by_priority_group(store):
    expected = {P_HIGH: ("High need + gap risk", "PRE_VISIT_COST_OUTREACH"),
                P_MED: ("Gap risk only", "ACCESS_CHECKIN"),
                P_LOW: ("Needs care, low gap risk", "VISIT_READINESS"),
                P_NONE: ("Low priority", "STANDARD_CARE")}
    for pid, (group, first) in expected.items():
        n = _note(store, pid)
        assert n["priority_group"] == group, pid
        assert n["actions"][0]["action_id"] == first and n["actions"][0]["driver"] == ""
        assert n["verification"]["passed"], (pid, n["verification"])
        assert sum(a["driver"] == "" for a in n["actions"]) == 1
    # driver-based actions only when the care-gap model flags the patient
    assert [a["action_id"] for a in _note(store, P_HIGH)["actions"]] == \
        ["PRE_VISIT_COST_OUTREACH", "RX_AFFORD", "PCP_LINK", "ER_FOLLOWUP"]
    assert [a["action_id"] for a in _note(store, P_MED)["actions"]] == ["ACCESS_CHECKIN", "FIN_COUNSEL", "COVERAGE_CHECK"]
    assert [a["action_id"] for a in _note(store, P_LOW)["actions"]] == ["VISIT_READINESS"]
    assert all(a["driver"] != "RACETHX" for a in _note(store, P_HIGH)["actions"])


# ---- Test: Offline note uses both models ---------------------------------------------------------
def test_offline_note_uses_both_models(store):
    n = _note(store, P_HIGH)
    assert set(n) == OLD_KEYS | NEW_KEYS
    assert n["needs_care_prob"] == 0.95 and n["needs_care"] == 1 and n["needs_care_call"] == "likely needs care"
    assert n["need_threshold"] == NEED_THR and n["care_gap_flag"] is True and n["care_gap_risk"] == n["risk"]
    assert [d["feature"] for d in n["need_drivers"]] == ["ERTOTY1", "K6SUM2", "INSCOVY1"]
    assert {d["direction"] for d in n["need_drivers"]} == {"raises need", "lowers need"}
    for s in ("High need + gap risk", "95%", "likely needs care", "80%", "flagged for review",
              "3 emergency room visits"):
        assert s in n["summary"], s
    m = _note(store, P_MED)
    assert "unlikely to need care" in m["summary"] and m["needs_care"] == 0
    low = _note(store, P_LOW)
    assert "below the review threshold" in low["summary"] and low["care_gap_flag"] is False


# ---- Function issues_of() ------------------------------------------------------------------------
# ----------------------------------------------------------------------------- verifier
def issues_of(note, store):
    v = verify_note(note, store)
    return v, {i.split(" ", 1)[1].split(":")[0] for i in v["issues"] if i.startswith("CRITICAL")}


# ---- Test: Verifier catches injected hallucination -----------------------------------------------
@pytest.mark.parametrize("mutate, code", [
    (lambda n: n["drivers"].append({"feature": "DLAYCA2", "label": "x", "value_text": "yes",
                                    "direction": "raises risk"}), "hallucinated_driver"),
    (lambda n: n["drivers"][0].update(value_text="Could afford medicines"), "driver_value_mismatch"),
    (lambda n: n["drivers"][0].update(direction="lowers risk"), "driver_direction_mismatch"),
    (lambda n: n["actions"].append({"action_id": "TELEHEALTH", "action": "x", "rationale": "x",
                                    "driver": "AFRDPM2"}), "unknown_action"),
    (lambda n: n["actions"].append({"action_id": "INS_NAV", "action": "x", "rationale": "x",
                                    "driver": "AFRDPM2"}), "action_not_triggered"),
    (lambda n: n["actions"].append({"action_id": "PCP_LINK", "action": "x", "rationale": "x",
                                    "driver": "IPDISY1"}), "action_driver_not_cited"),
    (lambda n: n.update(summary=n["summary"].replace("80%", "64%")), "unsupported_number"),
    (lambda n: n.update(summary=n["summary"].replace("95%", "64%")), "unsupported_number"),
    (lambda n: n.update(summary=n["summary"] + " She had 6 ER visits."), "unsupported_number"),
    (lambda n: n.update(summary=n["summary"] + " Y2_AFRDPM4 confirms it."), "foreign_feature"),
    (lambda n: n.update(summary=n["summary"] + " USES_CARE_Y2 is known."), "foreign_feature"),
    (lambda n: n.update(summary=n["summary"] + " The patient suffers from depression."), "unsafe_language"),
    (lambda n: n.update(summary=n["summary"] + " She was diagnosed with PTSD."), "unsafe_language"),
    (lambda n: n.update(summary=n["summary"] + " The patient will definitely miss care."), "unsafe_language"),
    (lambda n: n.update(urgency="low"), "urgency_mismatch"),
    (lambda n: n.update(risk=0.5), "risk_mismatch"),
    # two-model fields and claims
    (lambda n: n.update(summary=n["summary"].replace("likely needs care", "unlikely to need care")),
     "need_call_contradiction"),
    (lambda n: n.update(summary=n["summary"] + " The patient is in the Gap risk only group."),
     "priority_group_contradiction"),
    (lambda n: n.update(summary=n["summary"] + " The patient is not flagged by the care-gap model."),
     "gap_flag_contradiction"),
    (lambda n: n.update(priority_group="Low priority"), "priority_group_mismatch"),
    (lambda n: n.update(needs_care_prob=0.5), "need_prob_mismatch"),
    (lambda n: n.update(needs_care=0, needs_care_call="unlikely to need care"), "need_call_mismatch"),
    (lambda n: n.update(care_gap_flag=False), "gap_flag_mismatch"),
    (lambda n: n["need_drivers"].append({"feature": "AFRDPM2", "label": "x", "value_text": "yes",
                                         "direction": "raises need"}), "hallucinated_need_driver"),
    (lambda n: n["need_drivers"][0].update(value_text="9 emergency room visits in year 1"), "need_driver_value_mismatch"),
    (lambda n: n["need_drivers"][0].update(direction="lowers need"), "need_driver_direction_mismatch"),
    (lambda n: n["actions"].__setitem__(0, {"action_id": "STANDARD_CARE", "action": "x", "rationale": "x",
                                            "driver": ""}), "priority_action_mismatch"),
    (lambda n: n.pop("need_drivers"), "schema_missing_key"),
])
def test_verifier_catches_injected_hallucination(store, mutate, code):
    note = _note(store, P_HIGH)
    assert verify_note(note, store)["passed"]
    note.pop("verification")
    mutate(note)
    v, codes = issues_of(note, store)
    assert not v["passed"] and code in codes, v["issues"]
    assert v["score"] < 1.0


# ---- Test: Verifier catches wrong claims in other groups -----------------------------------------
def test_verifier_catches_wrong_claims_in_other_groups(store):
    m = _note(store, P_MED)                         # Gap risk only, need call = no
    m.pop("verification")
    m["summary"] += " The model says the patient is likely to need care."
    assert "need_call_contradiction" in issues_of(m, store)[1]
    low = _note(store, P_LOW)                       # not flagged by the care-gap model
    low.pop("verification")
    low["summary"] += " The patient is flagged for review."
    assert "gap_flag_contradiction" in issues_of(low, store)[1]


# ---- Test: Verifier accepts quoted data and negated diagnosis ------------------------------------
def test_verifier_accepts_quoted_data_and_negated_diagnosis(store):
    note = _note(store, P_HIGH)
    note["summary"] += " This note is not a diagnosis."
    note["caveats"].append("Psychological distress (K6) score 14 of 24 is self-reported.")
    v = verify_note(note, store)
    assert v["passed"], v["issues"]


# ---- Test: Verifier rejects action on protected attribute ----------------------------------------
def test_verifier_rejects_action_on_protected_attribute(store):
    note = _note(store, P_HIGH)
    note["actions"].append({"action_id": "GENERAL_REVIEW", "action": "x", "rationale": "x", "driver": "RACETHX"})
    v, codes = issues_of(note, store)
    assert "action_not_triggered" in codes


# ---- Test: Verifier schema errors ----------------------------------------------------------------
def test_verifier_schema_errors(store):
    v = verify_note({"DUPERSID": str(P_HIGH)}, store)
    assert not v["passed"] and any("schema_missing_key" in i for i in v["issues"])


# ---- Test: Offline generator contract ------------------------------------------------------------
# ----------------------------------------------------------------------------- offline generator
def test_offline_generator_contract(store):
    for pid in (P_HIGH, P_MED, P_LOW, P_NONE):
        note = _note(store, pid)
        assert set(note) == OLD_KEYS | NEW_KEYS
        assert note["generated_by"] == "offline-rules"
        assert note["verification"]["passed"], (pid, note["verification"])
        assert set(note["verification"]) == {"passed", "score", "issues"}
        json.dumps(note)                       # serialisable
    assert _note(store, P_HIGH)["urgency"] == "high"
    assert _note(store, P_MED)["urgency"] == "medium"
    assert _note(store, P_LOW)["urgency"] == "low"


# ---- Test: Backward compatible without needs care outputs ----------------------------------------
def test_backward_compatible_without_needs_care_outputs():
    s = make_store(with_need=False)
    note = _note(s, P_HIGH)
    assert set(note) == OLD_KEYS | {"need_drivers"} and note["need_drivers"] == []
    assert note["verification"]["passed"], note["verification"]
    assert [a["action_id"] for a in note["actions"]] == ["RX_AFFORD", "PCP_LINK", "ER_FOLLOWUP", "BH_SCREEN"]
    assert any("Needs-care" in c for c in note["caveats"])


# ---- Test: Offline is deterministic --------------------------------------------------------------
def test_offline_is_deterministic(store):
    a, b = _note(store, P_MED), _note(store, P_MED)
    for k in ("summary", "drivers", "need_drivers", "actions", "urgency", "caveats"):
        assert a[k] == b[k]


# ---- Test: Auto mode without key is offline ------------------------------------------------------
def test_auto_mode_without_key_is_offline(store, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert ReviewNoteAgent.auto(store).mode == "offline-rules"


# ---- Test: Offline flag overrides key ------------------------------------------------------------
def test_offline_flag_overrides_key(store, monkeypatch):
    from carelens.agent.llm import credentials_present
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("CARELENS_OFFLINE", "1")
    assert not credentials_present()


# ---- Test: Tools reject unknown patient ----------------------------------------------------------
def test_tools_reject_unknown_patient(store):
    with pytest.raises(T.ToolError):
        T.get_risk_context(store, 999)
    with pytest.raises(T.ToolError):
        T.get_need_drivers(store, 999)


# ---- Test: Derived age flags are context only ----------------------------------------------------
def test_derived_age_flags_are_context_only(store):
    extra = pd.DataFrame([
        {"DUPERSID": P_MED, "rank": 4, "feature": "AGE_65PLUS", "label": T.label_of("AGE_65PLUS"), "signal": "context",
         "value_raw": 1.0, "value_text": "Age 65 or older", "shap": 0.4, "direction": "raises risk"}])
    store.drivers = pd.concat([store.drivers, extra], ignore_index=True)
    note = _note(store, P_MED)
    assert note["verification"]["passed"], note["verification"]
    assert all(a["driver"] != "AGE_65PLUS" for a in note["actions"])
    assert any("Medicare" in c for c in note["caveats"])
    assert "AGE_65PLUS" in T.get_risk_drivers(store, P_MED)["context_only_features"]
    note.pop("verification")
    note["actions"].append({"action_id": "GENERAL_REVIEW", "action": "x", "rationale": "x", "driver": "AGE_65PLUS"})
    assert "action_not_triggered" in issues_of(note, store)[1]


# ---- Test: Derived flag formatting ---------------------------------------------------------------
def test_derived_flag_formatting():
    assert T.format_value("AGE_CHILD", 1.0) == "yes" and T.format_value("AGE_65PLUS", 0.0) == "no"
    assert "AGE_CHILD" in T.known_feature_names()


# ---- Function test_dashboard_render_contract_on_real_notes(): Every line of... -------------------
def test_dashboard_render_contract_on_real_notes():
    """Every line of artifacts/review_notes.jsonl keeps the keys app/streamlit_app.render_note reads."""
    path = ROOT / "artifacts" / "review_notes.jsonl"
    if not path.exists():
        pytest.skip("review_notes.jsonl not generated")
    for line in path.read_text(encoding="utf-8").splitlines():
        n = json.loads(line)
        assert OLD_KEYS <= set(n)
        assert all({"action", "rationale", "driver"} <= set(a) for a in n["actions"])
        assert {"passed", "score", "issues"} <= set(n["verification"])


####################################################################################################
# SECTION 44: test_agent_v2
# FILE: tests/test_agent_v2.py
#
# WHAT THIS CODE IS FOR:
#   Version 2 live agent: strict summary checks (no Ollama needed).
####################################################################################################

"""Version 2 live agent: strict summary checks (no Ollama needed)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from carelens.agent import tools as T  # noqa: E402
from carelens.agent.agent_v2 import SummaryAgentV2, summary_issues  # noqa: E402
from run_agent import select_patients  # noqa: E402


# ---- Class FakeLLM -------------------------------------------------------------------------------
class FakeLLM:
    model, backend = "fake", "ollama"

    def __init__(self, replies):
        self.replies = list(replies)

    def _chat(self, msgs, fmt=None):
        r = self.replies.pop(0)
        return {"message": {"content": r if isinstance(r, str) else json.dumps(r)}}


# ---- Function case() -----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def case():
    store = T.PatientStore()
    pid = str(list(select_patients(store, ["High need + gap risk"], 60))[59])
    ctx, gap, need, _ = SummaryAgentV2(store, FakeLLM([])).facts(pid)
    g = [d["value_text"] for d in gap if d["direction"] == "raises risk"]
    n = [d["value_text"] for d in need if d["direction"] == "raises need"]
    good = {"scores": f"The patient is in the priority group {ctx['priority_group']} and is flagged for review: the "
                      f"needs-care model estimates a {ctx['needs_care']['needs_care_pct_text']} chance of using care next "
                      f"year, and the care-gap model estimates a {ctx['risk_pct_text']} chance of a care gap next year.",
            "care_gap_reasons": f"The care-gap score is raised by {', '.join(g[:2])}.",
            "needs_care_reasons": f"The needs-care score is raised by {' and '.join(n[:2])}."}
    return store, pid, ctx, gap, need, good


# ---- Test: Good summary passes -------------------------------------------------------------------
def test_good_summary_passes(case):
    _, _, ctx, gap, need, good = case
    assert summary_issues(good, ctx, gap, need) == []


# ---- Test: Bad summaries are rejected ------------------------------------------------------------
@pytest.mark.parametrize("key,old,new", [
    ("scores", "chance of a care gap next year.", "chance of a care gap. 15% of patients in this group are flagged."),
    ("scores", "is flagged for review", "is not flagged for review"),
    ("scores", "High need + gap risk", "High need"),
    ("care_gap_reasons", ".", " and no transportation."),
    ("care_gap_reasons", "is raised by", "is lowered by"),
    ("needs_care_reasons", ".", ". Refer to social services."),
    ("needs_care_reasons", "The needs-care score is raised by", "The needs-care outputs were unavailable:"),
])
def test_bad_summaries_are_rejected(case, key, old, new):
    _, _, ctx, gap, need, good = case
    bad = dict(good)
    i = bad[key].rindex(old)
    bad[key] = bad[key][:i] + new + bad[key][i + len(old):]
    assert summary_issues(bad, ctx, gap, need)


# ---- Test: Repair then pass and code fills the rest ----------------------------------------------
def test_repair_then_pass_and_code_fills_the_rest(case):
    store, pid, ctx, gap, need, good = case
    a = SummaryAgentV2(store, FakeLLM([dict(good, scores="Bad."), good]))
    note = a.write_note(pid)
    assert note["verification"]["passed"] and len(a.attempts) == 2
    assert note["drivers"] and note["need_drivers"] and note["actions"] and len(note["caveats"]) >= 2
    assert note["generated_by"].startswith("ollama-v2")


# ---- Test: No answer is a labelled fallback ------------------------------------------------------
def test_no_answer_is_a_labelled_fallback(case):
    store, pid, *_ = case
    note = SummaryAgentV2(store, FakeLLM(["not json"])).write_note(pid)
    assert note["generated_by"] == "offline-rules" and note["verification"]["passed"]


# ---- Test: Playbook accepts list sent as text ----------------------------------------------------
def test_playbook_accepts_list_sent_as_text(case):
    store, pid, _, gap, *_ = case
    feats = [d["feature"] for d in gap]
    assert T.get_playbook_actions(store, pid, json.dumps(feats)) == T.get_playbook_actions(store, pid, feats)


####################################################################################################
# SECTION 45: test_app
# FILE: tests/test_app.py
#
# WHAT THIS CODE IS FOR:
#   Dashboard tests: every page renders without exceptions, with real artifacts, with none, and
#   with
####################################################################################################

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

PAGES = ["Overview", "Review queue", "Patient detail", "Model & evidence", "Data"]
REAL_ART = ROOT / "artifacts"


# ---- Function run_all_pages() --------------------------------------------------------------------
def run_all_pages(at: AppTest):
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    for page in PAGES:
        at.sidebar.radio(key="nav").set_value(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])
    return at


# ---- Function new_app() --------------------------------------------------------------------------
def new_app():
    return AppTest.from_file(APP, default_timeout=120)


# ---- Function empty_env() ------------------------------------------------------------------------
@pytest.fixture
def empty_env(tmp_path, monkeypatch):
    for var, sub in [("CARELENS_ARTIFACTS", "a"), ("CARELENS_RESULTS", "r"), ("CARELENS_PROCESSED", "p")]:
        (tmp_path / sub).mkdir()
        monkeypatch.setenv(var, str(tmp_path / sub))
    return tmp_path


# ---- Function _driver_rows() ---------------------------------------------------------------------
def _driver_rows(pids, label_prefix="Feature"):
    rows = []
    for pid in pids:
        for r in range(1, 6):
            s = 0.5 / r * (1 if r != 4 else -1)
            rows.append({"DUPERSID": pid, "rank": r, "feature": f"F{r}", "label": f"{label_prefix} {r}",
                         "signal": "medication", "value_raw": 1.0, "value_text": f"value {r}", "shap": s,
                         "direction": "raises risk" if s > 0 else "lowers risk", "demographic_shap_total": -0.1})
    return pd.DataFrame(rows)


# ---- Function _write_need_artifacts(): Synthetic primary-model artifacts: need_meta.json,... -----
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


# ---- Function synthetic_env(): Real model outputs + synthetic drivers/notes/results in an... -----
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


# ---- Test: Pages with current artifacts ----------------------------------------------------------
def test_pages_with_current_artifacts():
    run_all_pages(new_app())


NEED_ARTIFACTS = ["need_meta.json", "patient_outputs.parquet", "need_drivers.parquet"]


# ---- Function test_real_need_artifacts_present(): The real artifacts dir carries the primary-... ----
def test_real_need_artifacts_present():
    """The real artifacts dir carries the primary-model outputs the dashboard reads."""
    missing = [f for f in NEED_ARTIFACTS if not (REAL_ART / f).exists()]
    if missing:
        pytest.skip(f"not generated yet: {missing}")
    assert D.load_need_meta()["target"] == "USES_CARE_Y2"
    out, oof = D.load_outputs(), D.load_oof()
    assert len(out) == len(oof) and out.DUPERSID.is_unique


# ---- Function test_pages_with_real_artifacts_minus_need(): Real care-gap artifacts but none of... ----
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


# ---- Test: Pages without any artifacts -----------------------------------------------------------
def test_pages_without_any_artifacts(empty_env):
    at = run_all_pages(new_app())
    assert any("not generated yet" in i.value for i in at.info)


# ---- Test: Need loaders absent in empty env ------------------------------------------------------
def test_need_loaders_absent_in_empty_env(empty_env):
    assert D.load_need_meta() is None
    assert D.load_outputs() is None
    assert D.load_need_drivers() is None


# ---- Test: Need loaders follow synthetic env -----------------------------------------------------
def test_need_loaders_follow_synthetic_env(synthetic_env, request):
    present = request.node.callspec.params["synthetic_env"]
    for loader in (D.load_need_meta, D.load_outputs, D.load_need_drivers):
        assert (loader() is not None) == present, loader.__name__
    if present:
        cols = ["DUPERSID", "DUID", "PANEL", "needs_care_prob", "needs_care", "needs_care_actual",
                "care_gap_risk", "care_gap_actual", "care_gap_flag"]
        assert list(D.load_outputs().columns) == cols
        assert list(D.load_need_drivers().columns) == list(D.load_drivers().columns)


# ---- Test: Pages with synthetic optional artifacts -----------------------------------------------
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


# ---- Test: Threshold table matches shared definition ---------------------------------------------
# ----------------------------------------------------------------------------- helpers
def test_threshold_table_matches_shared_definition():
    sys.path.insert(0, str(ROOT / "src"))
    from carelens.evaluate import threshold_table
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    pd.testing.assert_frame_equal(D.threshold_table(y, p), threshold_table(y, p))


# ---- Test: Read jsonl skips bad lines ------------------------------------------------------------
def test_read_jsonl_skips_bad_lines(tmp_path):
    f = tmp_path / "n.jsonl"
    f.write_text('{"DUPERSID": 1, "summary": "x"}\n\nbroken\n{"no_id": 1}\n', encoding="utf-8")
    assert list(D.read_jsonl(f)) == [1]
    assert D.read_jsonl(tmp_path / "missing.jsonl") is None


# ---- Test: Result grouping -----------------------------------------------------------------------
def test_result_grouping():
    paths = {"csv": [Path("model_comparison.csv"), Path("fairness_gaps.csv"), Path("weird.csv")],
             "md": [], "png": [Path("shap_beeswarm.png")]}
    g = D.group_results(paths)
    assert list(g) == ["Model comparison", "Fairness / subgroup performance", "Explainability (SHAP)",
                       "Other results"]


# ---- Test: Live notes reader ---------------------------------------------------------------------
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


####################################################################################################
# SECTION 46: test_dashboard_need
# FILE: tests/test_dashboard_need.py
#
# WHAT THIS CODE IS FOR:
#   Unit tests for the two-model (needs care = primary, care-gap = secondary) contract in
#   app/dashboard_data.py,
####################################################################################################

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


# ---- Function empty_art() ------------------------------------------------------------------------
@pytest.fixture
def empty_art(tmp_path, monkeypatch):
    monkeypatch.setenv("CARELENS_ARTIFACTS", str(tmp_path))
    return tmp_path


# ---- Function _oof() -----------------------------------------------------------------------------
def _oof(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"DUPERSID": np.arange(1000, 1000 + n), "DUID": np.arange(n) // 2,
                         "PANEL": 24, "y": rng.integers(0, 2, n), "risk": rng.random(n)})


# ---- Function _outputs() -------------------------------------------------------------------------
def _outputs(oof, seed=1):
    rng = np.random.default_rng(seed)
    p = rng.random(len(oof))
    return pd.DataFrame({"DUPERSID": oof.DUPERSID, "DUID": oof.DUID, "PANEL": oof.PANEL,
                         "needs_care_prob": p, "needs_care": (p >= 0.5).astype(int),
                         "needs_care_actual": rng.integers(0, 2, len(oof)),
                         "care_gap_risk": oof.risk, "care_gap_actual": oof.y,
                         "care_gap_flag": (oof.risk >= 0.85).astype(int)})


# ---- Test: Need loaders return none when missing -------------------------------------------------
# ----------------------------------------------------------------------------- loaders
@pytest.mark.parametrize("loader", ["load_need_meta", "load_outputs", "load_need_drivers"])
def test_need_loaders_return_none_when_missing(empty_art, loader):
    assert getattr(D, loader)() is None


# ---- Test: Need loaders read files ---------------------------------------------------------------
def test_need_loaders_read_files(empty_art):
    (empty_art / "need_meta.json").write_text('{"target": "USES_CARE_Y2", "decision_threshold": 0.79}')
    oof = _oof()
    _outputs(oof).to_parquet(empty_art / "patient_outputs.parquet", index=False)
    assert D.load_need_meta()["decision_threshold"] == 0.79
    assert len(D.load_outputs()) == len(oof)


# ---- Test: Build queue merges need columns without changing rows ---------------------------------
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


# ---- Test: Build queue partial outputs keeps rows ------------------------------------------------
def test_build_queue_partial_outputs_keeps_rows():
    oof = _oof()
    out = _outputs(oof).iloc[:10]              # only some persons covered
    q = D.build_queue(oof, None, None, None, outputs=out)
    assert len(q) == len(oof)
    assert q.needs_care_prob.notna().sum() == 10


# ---- Test: Build queue without outputs -----------------------------------------------------------
def test_build_queue_without_outputs():
    oof = _oof()
    q = D.build_queue(oof, None, None, None, outputs=None)
    q2 = D.build_queue(oof, None, None, None)
    assert len(q) == len(oof)
    assert "needs_care_prob" not in q.columns
    pd.testing.assert_frame_equal(q, q2)


# ---- Test: Need care label -----------------------------------------------------------------------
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


# ---- Test: Add priority all four categories ------------------------------------------------------
# ----------------------------------------------------------------------------- priority
def test_add_priority_all_four_categories():
    df = pd.DataFrame({"needs_care": [1, 0, 1, 0], "care_gap_flag": [1, 1, 0, 0]})
    out = D.add_priority(df)
    assert list(out.priority) == ["High need + gap risk", "Gap risk only", "Needs care, low gap risk",
                                  "Low priority"]
    assert "priority" not in df.columns          # input not mutated


# ---- Test: Add priority without need columns -----------------------------------------------------
def test_add_priority_without_need_columns():
    q = D.build_queue(_oof(), None, None, None)
    out = D.add_priority(q)
    assert len(out) == len(q)
    assert set(out.priority) <= {"Gap risk only", "Low priority"}
    assert ((out.priority == "Gap risk only") == out.flagged.astype(bool)).all()


# ---- Test: Add priority on merged queue ----------------------------------------------------------
def test_add_priority_on_merged_queue():
    oof = _oof()
    q = D.add_priority(D.build_queue(oof, None, None, None, outputs=_outputs(oof)))
    assert set(q.priority) <= PRIORITIES
    assert q.priority.notna().all() and len(q) == len(oof)


# ---- Test: Need drivers schema matches patient drivers -------------------------------------------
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


####################################################################################################
# SECTION 47: test_pipeline
# FILE: tests/test_pipeline.py
#
# WHAT THIS CODE IS FOR:
#   Pipeline integrity tests: dataset, leakage guards, household-grouped folds, preprocessing,
#   artifact schemas.
####################################################################################################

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


# ---- Function df() -------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def df():
    return load_analytic()


# ---- Test: Dataset shape and unique ids ----------------------------------------------------------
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


# ---- Test: Persons nested in households ----------------------------------------------------------
def test_persons_nested_in_households(df):
    # each person belongs to exactly one household; DUPERSID starts with its DUID
    assert (df[C.ID].astype(str).str[:-3] == df[C.GROUP].astype(str)).all()


# ---- Test: No outcome in features ----------------------------------------------------------------
# ----------------------------------------------------------------------------- leakage guards
@pytest.mark.parametrize("features", ["MAIN_FEATURES", "P24_FEATURES"])
def test_no_outcome_in_features(features):
    feats = getattr(C, features)
    assert C.TARGET not in feats
    assert not [f for f in feats if f.startswith("Y2_")]
    assert not set(feats) & set(C.LEAKAGE_COLS)
    assert not set(feats) & set(C.DROPPED)


# ---- Test: Main features exclude communication ---------------------------------------------------
def test_main_features_exclude_communication():
    assert not set(C.MAIN_FEATURES) & set(C.COMMUNICATION)


# ---- Test: Get dataset rejects leaky features ----------------------------------------------------
def test_get_dataset_rejects_leaky_features(df):
    with pytest.raises(ValueError):
        get_dataset(features=C.MAIN_FEATURES + [C.LEAKAGE_COLS[0]], df=df)


# ---- Test: Folds never split household -----------------------------------------------------------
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


# ---- Test: Folds deterministic -------------------------------------------------------------------
def test_folds_deterministic(df):
    ds = get_dataset(df=df)
    assert np.array_equal(fold_ids(ds.y, ds.groups), fold_ids(ds.y, ds.groups))


# ---- Test: Preprocessing fits small sample -------------------------------------------------------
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


# ---- Function _need() ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------- artifact schemas
def _need(path: Path):
    if not path.exists():
        pytest.skip(f"{path.name} not generated yet")


# ---- Test: Model meta schema ---------------------------------------------------------------------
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


# ---- Test: Oof predictions schema ----------------------------------------------------------------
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


# ---- Test: Patient drivers schema ----------------------------------------------------------------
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


# ---- Test: Review notes schema -------------------------------------------------------------------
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
