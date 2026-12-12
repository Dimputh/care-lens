"""Add plain-English comments and section explanations to the complete-code notebook.

    python src/annotate_complete_code.py

Reads and rewrites "final_end project/3 - CARE-Lens Complete Code.ipynb" in place:
  * every section heading cell gets a "How it works" explanation (input, output, main steps);
  * every function/class divider that had no description gets one comment line under it:
        # What it does: ...
The code itself is never changed: only comment lines (starting with #) and markdown text are added, and
the saved outputs stay. Running the script twice adds nothing the second time.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "final_end project" / "3 - CARE-Lens Complete Code.ipynb"
TAG = "**How it works:**"
DIV = re.compile(r"^(\s*)# ---- (Function|Class|Method) ([^:]+?) -+\s*$")

# ------------------------------------------------------------------ section explanations (markdown)
SECTION = {
    "src/convert_meps.py": [
        "Looks in `datasets/meps/extracted/` for the four MEPS Excel files the project needs (two person files, "
        "two prescription files).",
        "Reads each one and saves it as a parquet file in `data/interim/`, which loads many times faster.",
        "Skips any file that is already converted, so running it again is quick.",
        "**Input:** raw MEPS .xlsx files. **Output:** `data/interim/*.parquet`."],
    "src/build_dataset.py": [
        "Builds one clean table with one row per person, for Panel 24 (2019 to 2020) and Panel 25 (2020 to 2021).",
        "Keeps people who were in the survey both years and answered the year-2 questions (15,875 to 15,382).",
        "Turns MEPS 'no answer' codes (-1, -7, -8) into blanks and adds up the prescription fills per person.",
        "Creates the two outcomes from year-2 answers: needs care (any visit or prescription) and care gap "
        "(delayed or couldn't afford care or medicine because of cost).",
        "**Input:** `data/interim/*.parquet`. **Output:** `data/processed/care_lens_analytic.parquet`, the data "
        "dictionary and the cleaning log. (Slides 3 and 4.)"],
    "src/eda.py": [
        "Exploratory data analysis: counts, rates and simple charts that describe the data before any modelling.",
        "Also gives a quick first check of how well each group of inputs ranks people, with households kept "
        "together.",
        "**Output:** EDA figures and `eda_facts.json` (numbers used in the report)."],
    "src/train_baseline.py": [
        "Trains a first, simple logistic regression for the care-gap outcome with 5-fold cross-validation "
        "(households kept together).",
        "Saves the trained model and its predictions in a fixed format that every later step reads.",
        "**Output:** baseline model and predictions in `artifacts/`."],
    "src/experiments/model_zoo.py": [
        "Tries 52 model set-ups from 13 families (linear, trees, boosting, kernel, neural networks, ensembles) on "
        "the same folds.",
        "Scores each one by AUROC so they can be compared fairly. Slow, so it is skipped unless RUN_SLOW = True.",
        "**Output:** `model_zoo` results table. (Slide 9: 52 models, 25 within 0.01 of the best.)"],
    "src/experiments/model_selection.py": [
        "Tunes the top 5 models with nested cross-validation, so the test fold is never used to pick settings.",
        "Compares them with confidence intervals and applies the rule set beforehand: keep logistic regression "
        "unless another model wins by more than 0.005 AUROC.",
        "Also checks calibration and tuning time. Slow, so it is skipped unless RUN_SLOW = True.",
        "**Output:** `model_comparison.csv` and `model_decision.json`. (Slides 6 and 9.)"],
    "src/train_final.py": [
        "Trains the final care-gap model (logistic regression) on all the data with the chosen settings.",
        "Sets the review cut-off at the top 15% of risk and saves out-of-fold predictions for every person.",
        "**Output:** `artifacts/model.joblib`, `model_meta.json`, `oof_predictions.parquet`. (Slide 8: AUROC 0.818.)"],
    "src/explain_model.py": [
        "Uses SHAP to split each person's care-gap score into a piece for each input (up or down).",
        "Builds the overall ranking of inputs and each patient's top reasons, in plain English; age, sex and race "
        "are never shown as reasons.",
        "**Output:** `patient_drivers.parquet`, importance tables and charts. (Slide 10.)"],
    "src/train_need.py": [
        "Trains the main model: will the person need care (any visit, ER, hospital stay or prescription) in year 2.",
        "Reports AUROC, panel-to-panel results and the yes/no cut-off (0.791), then combines both models into the "
        "four priority groups.",
        "**Output:** need model, `need_meta.json`, `patient_outputs.parquet`. (Slides 5 and 7: AUROC 0.876.)"],
    "src/explain_need.py": [
        "Same SHAP explanation as step 8, but for the needs-care model: each person's top reasons for needing care.",
        "**Output:** `need_drivers.parquet`. (Slide 10, needs-care reasons.)"],
    "src/experiments/ablation.py": [
        "Retrains the care-gap model using only some groups of inputs (appointments, medication, background, "
        "patients' answers), or all but one group.",
        "Compares each AUROC with confidence intervals to see which information matters most.",
        "Also tests the doctor-communication questions (Panel 24 only).",
        "**Output:** `ablation_summary.json` and tables. (Slide 11.)"],
    "src/experiments/fairness.py": [
        "Checks the care-gap model in each group (insurance, race/ethnicity, poverty, sex, age, panel) with the "
        "same top-15% cut-off.",
        "Reports AUROC, the share of real cases caught, and calibration per group, with household bootstrap "
        "confidence intervals.",
        "**Output:** `fairness.md` and `fairness_summary.json`. (Slide 12.)"],
    "src/experiments/age_scope.py": [
        "Compares children (under 18) with adults for both models.",
        "Tests whether an adults-only care-gap review list loses accuracy (it changes by less than 1 point).",
        "**Output:** `age_scope.md`. (Slide 12: children 0.620 vs adults 0.809, so only adults go on the list.)"],
    "src/freeze_results.py": [
        "Collects every headline number from the result files into one table, with the file it came from.",
        "This is the single source of truth for the report and the slides, so no number is typed by hand.",
        "**Output:** `reports/results/final_results.json` and `final_results.md`."],
    "src/run_agent.py": [
        "Writes a short review note for each flagged patient, using four tools that read only that patient's data.",
        "Every note is checked by the verifier (numbers, reasons, actions); a failing note gets one repair turn.",
        "Runs the planted-mistake stress test (a mistake is added to each note to see if the checker catches it).",
        "Works without an API key using the rule-based (offline) writer.",
        "**Output:** `artifacts/review_notes.jsonl` and `agent_evaluation.md`. (Slide 13: 200 of 200 passed.)"],
    "src/export_predictions_excel.py": [
        "Writes one Excel row per person: both scores, the priority group and the AI note.",
        "**Output:** an Excel file in `FOR_PROFESSOR/`."],
    "src/make_showcase.py": [
        "Copies the reports, slides, result files and code into one folder for review.",
        "**Output:** `FOR_PROFESSOR/`."],
    "src/carelens/config.py": [
        "Every other file imports its settings from here, so all steps use the same features, seed (42) and "
        "5 folds.",
        "Lists the columns that must never be used as inputs (they come from year 2), which prevents data leakage."],
    "src/carelens/data.py": [
        "Loads the clean table and returns the inputs (X), the outcome (y) and the household IDs (for grouped "
        "cross-validation).",
        "Adds the child and 65+ flags."],
    "src/carelens/pipeline.py": [
        "Builds the preprocessing: fill blanks, add 'was missing' flags (1% or more missing), shrink large counts "
        "with a log, and scale.",
        "`make_model()` creates the chosen model (logistic regression, random forest, LightGBM and others);",
        "`make_pipeline()` joins preprocessing and model, so the same steps are applied in training and testing."],
    "src/carelens/evaluate.py": [
        "Makes the 5 folds with whole households kept together (`fold_ids`).",
        "Computes AUROC, AUPRC and Brier score, the household bootstrap 95% confidence intervals, and the "
        "'review the top X%' table used on slide 8."],
    "src/carelens/explain.py": [
        "Runs SHAP for any model type and adds the pieces back up to the original 32 inputs.",
        "Turns raw values into plain English (for example 'OBTOTVY1 = 4' becomes '4 office visits in year 1') and "
        "writes one sentence per reason."],
    "src/carelens/agent/agent.py": [
        "The review-note agent: it calls the tools to look up one patient's facts, writes the note, sends it to "
        "the verifier, and gets one repair turn if the note fails."],
    "src/carelens/agent/tools.py": [
        "The four tools the note writer may use: risk context (scores, cut-offs, group), care-gap reasons, "
        "needs-care reasons and the patient profile.",
        "Also the fixed playbook of approved actions, and the priority-group rules."],
    "src/carelens/agent/verify.py": [
        "The checker: every number in a note must match the patient's data, every reason must be one of their "
        "real top reasons with the right direction, and every action must come from the playbook.",
        "Returns pass/fail with a list of issues. Vague claims with no number cannot be checked, so a person "
        "always reviews."],
    "src/carelens/agent/llm.py": [
        "Connects to a language model when an API key is set.",
        "Without a key, the OfflineGenerator writes the note from the same tool results with fixed rules, so the "
        "project runs for free."],
    "app/streamlit_app.py": [
        "The dashboard (run with `streamlit run app/streamlit_app.py`). Pages: Overview, Review queue, Patient "
        "detail, Model & evidence, and Data.",
        "It only reads saved results, so no model or AI needs to run during a demo. (Slide 15.)"],
    "app/dashboard_data.py": [
        "Finds and loads the saved files for the dashboard, and turns MEPS codes into readable text."],
    "app/ui.py": [
        "The dashboard's look: colours, cards, badges and chart settings."],
    "src/live_agent_demo.py": [
        "Version 1 of the live AI note: a free llama3.2 model on the laptop (Ollama) wrote the whole note.",
        "It made up actions and false claims (0 of 5 passed the audit), which led to version 2."],
    "src/carelens/agent/agent_v2.py": [
        "Version 2: our code gathers the facts and fills in scores, reasons and actions; the AI writes only a "
        "3-sentence summary.",
        "Strict rule checks on each sentence, up to 3 tries; if it still fails, the rule-based note is used and "
        "labelled. (Slide 14.)"],
    "src/carelens/agent/agent_v21.py": [
        "Version 2.1: the same as version 2, extended to all priority groups."],
    "src/live_agent_v2.py": [
        "The 10-patient test of version 2, with the pass rule written down first (9 of 10 passed)."],
    "src/live_agent_v2_all.py": [
        "Runs version 2.1 on the whole review list (2,243 adults; 93.4% passed). It can stop and resume."],
    "src/carelens/__init__.py": ["Marks `src/carelens` as a Python package so the steps can import it."],
    "src/carelens/agent/__init__.py": ["Marks the agent folder as a package and lists what it exports."],
    "src/build_final.py": [
        "Builds the final report PDF and slides from the pre-final versions by replacing text and adding pages.",
        "Not part of the analysis; it only produces documents."],
    "src/final_live_section.py": ["Draws the new report pages on the live AI (version 2) and what changed."],
    "src/prefinal_live_section.py": ["Draws the pre-final report's Section 10 (reused by the final report)."],
    "src/lazy_sweep.py": ["Early quick test of 26 classifiers with LazyPredict, before the full model zoo."],
    "src/llm_predictor.py": [
        "Optional experiment: asks a language model to predict the care gap directly from a patient's answers, "
        "and compares it with our model (paired bootstrap). Needs an API key and costs money, so it is optional."],
    "tests/test_agent.py": ["Automatic tests for the note writer, the tools and the checker, using fake data and "
                            "a fake model (no internet needed). Run all tests with `pytest`."],
    "tests/test_agent_v2.py": ["Tests for the version-2 live AI checks (the 3-sentence summary rules)."],
    "tests/test_app.py": ["Opens every dashboard page in a test runner and checks that none crashes, with and "
                          "without the result files."],
    "tests/test_dashboard_need.py": ["Tests the dashboard's needs-care parts and priority groups."],
    "tests/test_pipeline.py": ["Tests the data and preprocessing: no year-2 columns as inputs, households kept "
                               "together in folds, correct labels."],
    "run_all.py": ["Runs every step in order with one command (`python run_all.py`), about 12 minutes.",
                   "Can start or stop at a named step (for example `--to freeze`)."],
}

# ------------------------------------------------------------------ one-line function descriptions
FUNC = {
    ("convert_meps", "find_xlsx"): "finds the Excel file for one MEPS file name in the raw-data folder.",
    ("convert_meps", "read_xlsx"): "reads one Excel file, using the fast reader if it is installed.",
    ("build_dataset", "rx_features"): "adds up one panel's prescription fills per person (fills, drugs, days supply).",
    ("build_dataset", "build_panel"): "builds the clean one-row-per-person table for one panel.",
    ("eda", "grouped_auc"): "quick AUROC of a set of inputs with 5 folds, households kept together.",
    ("eda", "save"): "saves a chart to the EDA folder.",
    ("train_baseline", "save_artifacts"): "trains the model on all data and saves it with its predictions and "
                                          "settings.",
    ("model_zoo", "score"): "gets a risk score from any model (probability if it has one, otherwise its raw score).",
    ("model_zoo", "run_one"): "runs one model set-up through the 5 folds and returns its scores.",
    ("model_selection", "space"): "the range of settings to try when tuning each model.",
    ("model_selection", "inner_splits"): "makes the inner folds used for tuning (households kept together).",
    ("model_selection", "inner_score"): "average AUROC of one set of settings on the inner folds.",
    ("model_selection", "fit_predict"): "trains on one part of the data and scores the other part.",
    ("model_selection", "stage_nested"): "nested cross-validation: tune inside each fold, test on the held-out fold.",
    ("model_selection", "stage_tune"): "tunes each model once on all the data for its final settings.",
    ("model_selection", "unweighted"): "removes class-weight settings from a set of settings.",
    ("model_selection", "is_weighted"): "tells whether a set of settings uses class weights.",
    ("model_selection", "balanced"): "adds 'balanced' class weights to a model's settings.",
    ("model_selection", "paired_auc_diff"): "AUROC difference between two models with a household bootstrap 95% CI.",
    ("model_selection", "plot_calibration"): "draws predicted vs actual risk for the models.",
    ("model_selection", "stage_analysis"): "compares the tuned models (AUROC, CIs, calibration, time) and makes the "
                                           "decision.",
    ("model_selection", "_f"): "formats a number with a fixed number of decimals.",
    ("model_selection", "md_table"): "turns a table into Markdown for the report.",
    ("model_selection", "stage_report"): "writes the model-selection report from the saved results.",
    ("explain_model", "_style"): "applies the chart style (background, no extra borders).",
    ("explain_model", "fig_global_bar"): "bar chart of the most important inputs overall.",
    ("explain_model", "fig_signal"): "bar chart of importance by input group.",
    ("explain_model", "md_table"): "turns a table into Markdown for the report.",
    ("train_need", "yes_no"): "counts and rates for a yes/no cut-off (caught, correct yes, correct no).",
    ("train_need", "write_report"): "writes the needs-care model report.",
    ("ablation", "sig"): "the inputs that belong to one group (minus dropped ones).",
    ("ablation", "pooled_configs"): "lists the input sets to test (one group only, or all but one group).",
    ("ablation", "add_deltas"): "adds the AUROC change against the full model, with a CI.",
    ("ablation", "figure"): "draws the ablation chart.",
    ("fairness", "load"): "loads the saved predictions and the group columns.",
    ("fairness", "boot_members"): "draws household bootstrap samples for confidence intervals.",
    ("fairness", "group_stats"): "AUROC, share caught and calibration for one group.",
    ("fairness", "figure"): "draws the fairness chart.",
    ("fairness", "_f"): "formats a number (blank if missing).",
    ("fairness", "_ci"): "formats a value with its confidence interval.",
    ("age_scope", "flag_stats"): "how many flagged, real cases found, sensitivity and PPV for a review list.",
    ("age_scope", "load"): "loads ages and both models' predictions.",
    ("age_scope", "recommend"): "decides whether children should be on the care-gap list.",
    ("age_scope", "write_md"): "writes the age-scope report.",
    ("freeze_results", "rel"): "path relative to the project folder.",
    ("freeze_results", "add"): "adds one headline number (with its source file) to the list.",
    ("freeze_results", "J"): "reads one number from a JSON result file and adds it.",
    ("freeze_results", "csv_row"): "finds one row in a CSV result file.",
    ("freeze_results", "fmt"): "formats a number for the results table.",
    ("freeze_results", "write"): "writes final_results.json and final_results.md.",
    ("run_agent", "setup_logging"): "sets up the run log file.",
    ("run_agent", "resolve_groups"): "which priority groups get notes (default: the flagged groups).",
    ("run_agent", "stress_test"): "plants one mistake in each note and checks whether the verifier catches it.",
    ("run_agent", "_pass_row"): "one row of the pass-rate table.",
    ("run_agent", "write_report"): "writes the agent evaluation report.",
    ("run_agent", "run"): "writes and checks a note for every selected patient.",
    ("export_predictions_excel", "group"): "names the priority group from the two answers.",
    ("config", "signal_of"): "which input group a feature belongs to.",
    ("data", "Dataset"): "holds the inputs (X), outcome (y), household IDs and weights.",
    ("pipeline", "signed_log1p"): "shrinks large counts with a log (keeps the sign).",
    ("pipeline", "_missing_rates"): "share of blanks in each input.",
    ("pipeline", "_numeric_block"): "fill blanks, add missing flags, log large counts and scale numbers.",
    ("pipeline", "make_preprocessor"): "builds the full preprocessing for the given inputs.",
    ("pipeline", "make_model"): "creates a model by name with its settings.",
    ("pipeline", "make_pipeline"): "preprocessing + model in one object.",
    ("evaluate", "fold_ids"): "assigns each person to one of 5 folds, households kept together.",
    ("evaluate", "metrics"): "AUROC, AUPRC and Brier score.",
    ("evaluate", "summarize"): "mean of each metric over the folds.",
    ("explain", "Explanation"): "holds SHAP values, the base value and the units for one model.",
    ("explain", "_is_linear"): "tells whether a model is linear (like logistic regression).",
    ("explain", "_is_tree"): "tells whether a model is tree-based.",
    ("explain", "_tree_units"): "whether a tree model explains in probability or log-odds.",
    ("explain", "_logit"): "turns a probability into log-odds.",
    ("explain", "_shap_chunk"): "SHAP values for one chunk of rows.",
    ("explain", "_parallel_tree_shap"): "SHAP for tree models, split over several CPU cores.",
    ("explain", "_n"): "number with the right singular/plural word.",
    ("explain", "_k6"): "plain-English text for the K6 distress score.",
    ("explain", "_phq"): "plain-English text for the PHQ-2 depression screen.",
    ("explain", "_age"): "plain-English text for age.",
    ("explain", "_educ"): "plain-English text for years of education.",
    ("explain", "_income"): "plain-English text for personal income.",
    ("explain", "_isna"): "tells whether a value is missing.",
    ("explain", "direction_of"): "'raises risk' or 'lowers risk' from the sign of a SHAP value.",
    ("agent", "_driver_items"): "the expected shape of the reasons list in a note.",
    ("agent", "AgentError"): "error raised when the agent cannot finish a note.",
    ("agent", "_block_type"): "the type of one block in a model reply.",
    ("agent", "ReviewNoteAgent"): "writes one note per patient with the tools, then verifies and repairs it.",
    ("tools", "priority_group"): "one of the four priority groups from the two answers.",
    ("tools", "need_call_text"): "'likely needs care' or 'unlikely to need care'.",
    ("tools", "priority_action"): "the first action for a priority group, from the playbook.",
    ("tools", "_is_missing"): "tells whether a value is missing.",
    ("tools", "label_of"): "short readable name of an input.",
    ("tools", "norm_id"): "turns a patient ID into a whole number.",
    ("tools", "load_playbook"): "loads the list of approved actions.",
    ("tools", "trigger_holds"): "whether a playbook action applies to this patient's value.",
    ("tools", "_to_float"): "number from a value, or None.",
    ("tools", "ToolError"): "error for a bad tool call (unknown patient or tool).",
    ("tools", "get_patient_profile"): "tool: the patient's year-1 answers in plain English.",
    ("tools", "get_risk_drivers"): "tool: the patient's top care-gap reasons.",
    ("tools", "get_need_drivers"): "tool: the patient's top needs-care reasons.",
    ("tools", "get_risk_context"): "tool: both scores, cut-offs, percentile and priority group.",
    ("tools", "run_tool"): "runs a tool by name.",
    ("tools", "known_feature_names"): "every input name the checker knows.",
    ("tools", "json_default"): "lets numpy numbers be saved as JSON.",
    ("verify", "_num_value"): "number from text like '45%' or '$1,200'.",
    ("verify", "numbers_in"): "all numbers in a text (years removed).",
    ("verify", "_allowed_numbers"): "numbers a note may use for this patient.",
    ("verify", "_number_supported"): "whether a number matches an allowed one (small tolerance).",
    ("verify", "verify_note"): "checks one note against the data and lists every problem.",
    ("verify", "_result"): "pass/fail and score from the list of problems.",
    ("verify", "issue_code"): "short code of one problem.",
    ("verify", "llm_judge"): "optional: a second model reviews the note against the evidence.",
    ("verify", "merge_judge"): "adds the judge's findings to the checker's.",
    ("llm", "default_model"): "which model to use (from settings, or a default).",
    ("llm", "default_effort"): "effort setting for the model.",
    ("llm", "Usage"): "counts calls and tokens.",
    ("llm", "ClaudeLLM"): "client for an online language model (needs an API key).",
    ("llm", "_lc"): "lower-cases the first letter.",
    ("llm", "_pct_word"): "percentage as text without '.0'.",
    ("streamlit_app", "_mtime"): "last-changed time of a file (so the cache refreshes when it changes).",
    ("streamlit_app", "_cached"): "loads a file once and keeps it in memory.",
    ("streamlit_app", "meta"): "care-gap model settings and results.",
    ("streamlit_app", "oof"): "care-gap predictions for every person.",
    ("streamlit_app", "drivers"): "care-gap reasons for every person.",
    ("streamlit_app", "notes"): "rule-based review notes.",
    ("streamlit_app", "_live"): "reads the live AI notes from a folder.",
    ("streamlit_app", "live_notes"): "live AI notes (version 2), refreshed when the files change.",
    ("streamlit_app", "need_meta"): "needs-care model settings and results.",
    ("streamlit_app", "outputs"): "both scores and the priority group for every person.",
    ("streamlit_app", "need_drivers"): "needs-care reasons for every person.",
    ("streamlit_app", "analytic"): "the clean data table.",
    ("streamlit_app", "dictionary"): "the data dictionary.",
    ("streamlit_app", "cleaning_log"): "the cleaning steps and counts.",
    ("streamlit_app", "result_csv"): "loads one result table.",
    ("streamlit_app", "_queue"): "builds the ranked review list from both models.",
    ("streamlit_app", "queue"): "the ranked review list, refreshed when files change.",
    ("streamlit_app", "missing"): "message shown when a result file is not made yet.",
    ("streamlit_app", "pct"): "formats a share as a percentage.",
    ("streamlit_app", "num"): "formats a number.",
    ("streamlit_app", "ci_text"): "formats a 95% confidence interval.",
    ("streamlit_app", "open_patient"): "opens the Patient detail page for one patient.",
    ("streamlit_app", "roc_curve_points"): "points for an ROC curve.",
    ("streamlit_app", "decile_table"): "predicted vs actual risk in 10 risk groups.",
    ("streamlit_app", "operating_curve"): "'review the top X%' table from 2% to 50%.",
    ("streamlit_app", "roc_chart"): "draws ROC curves.",
    ("streamlit_app", "driver_chart"): "bar chart of one patient's reasons (up or down).",
    ("streamlit_app", "page_overview"): "the Overview page: main numbers and the four groups.",
    ("streamlit_app", "triage_matrix"): "the four priority groups as a 2 x 2 grid with counts.",
    ("streamlit_app", "decile_chart"): "chart of actual gap rate by risk group.",
    ("streamlit_app", "calibration_chart"): "predicted vs actual risk chart.",
    ("streamlit_app", "operating_point"): "slider: how many patients to review, and what that finds.",
    ("streamlit_app", "model_detail_tables"): "side-by-side result tables for both models.",
    ("streamlit_app", "page_queue"): "the Review queue page: ranked list with filters.",
    ("streamlit_app", "triage_scatter"): "scatter plot of both scores with the cut-off lines.",
    ("streamlit_app", "page_patient"): "the Patient detail page: scores, profile, reasons and notes.",
    ("streamlit_app", "profile_html"): "the patient's year-1 answers grouped by input group.",
    ("streamlit_app", "render_note"): "shows one review note with its check result.",
    ("streamlit_app", "show_csv"): "shows one result table.",
    ("streamlit_app", "page_evidence"): "the Model & evidence page: comparisons, calibration, ablation, fairness.",
    ("streamlit_app", "zoo_chart"): "chart of all models' AUROC.",
    ("streamlit_app", "age_chart"): "chart of AUROC by age group.",
    ("streamlit_app", "fairness_chart"): "chart of AUROC by subgroup.",
    ("streamlit_app", "page_data"): "the Data page: from raw files to the clean table.",
    ("streamlit_app", "funnel_chart"): "how many people were kept at each cleaning step.",
    ("streamlit_app", "_go"): "switches to another page.",
    ("dashboard_data", "artifacts_dir"): "folder with the trained models and predictions.",
    ("dashboard_data", "results_dir"): "folder with the result tables and charts.",
    ("dashboard_data", "processed_dir"): "folder with the clean data.",
    ("dashboard_data", "read_json"): "reads a JSON file (None if missing).",
    ("dashboard_data", "read_parquet"): "reads a parquet file (None if missing).",
    ("dashboard_data", "read_csv"): "reads a CSV file (None if missing).",
    ("dashboard_data", "load_meta"): "care-gap model settings and results.",
    ("dashboard_data", "load_oof"): "care-gap predictions for every person.",
    ("dashboard_data", "load_drivers"): "care-gap reasons for every person.",
    ("dashboard_data", "load_notes"): "rule-based review notes.",
    ("dashboard_data", "load_analytic"): "the clean data table.",
    ("dashboard_data", "load_dictionary"): "the data dictionary.",
    ("dashboard_data", "load_cleaning_log"): "the cleaning log.",
    ("dashboard_data", "decode"): "turns a MEPS code into readable text.",
    ("dashboard_data", "yes_no"): "'Yes', 'No' or 'not reported'.",
    ("dashboard_data", "fmt_num"): "formats a number (or 'not reported').",
    ("dashboard_data", "_is_one"): "tells whether a value equals 1.",
    ("dashboard_data", "section_of"): "which dashboard section a result file belongs to.",
    ("dashboard_data", "group_results"): "groups result files by section.",
    ("ui", "chart"): "shows a chart with the shared settings.",
    ("ui", "inject_css"): "adds the dashboard styles.",
    ("ui", "esc"): "makes text safe to show in HTML.",
    ("ui", "hero"): "the large heading block at the top of a page.",
    ("ui", "section"): "a section heading.",
    ("ui", "card_title"): "a card heading with an optional subtitle.",
    ("ui", "badge"): "a small coloured label.",
    ("ui", "side_status"): "sidebar list showing which results are ready.",
    ("live_agent_demo", "say"): "prints a line straight away.",
    ("live_agent_demo", "wrap"): "wraps long text for printing.",
    ("agent_v2", "_has"): "whether a text contains a phrase (ignoring case and punctuation).",
    ("agent_v2", "SummaryAgentV2"): "version 2: code gathers the facts, the AI writes 3 sentences, checked up to "
                                    "3 times.",
    ("agent_v21", "SummaryAgentV21"): "version 2.1: version 2 for all priority groups.",
    ("live_agent_v2_all", "run_one"): "writes and checks the live AI note for one patient.",
    ("build_final", "_swap"): "replaces one piece of text on a PDF page.",
    ("build_final", "build_report"): "builds the final report PDF.",
    ("build_final", "_paras"): "all paragraphs in a slide shape (including groups).",
    ("build_final", "_set"): "sets a paragraph's text and keeps its style.",
    ("build_final", "build_slides"): "builds the final slides.",
    ("final_live_section", "change_page"): "the 'What changed since the pre-final report' page.",
    ("final_live_section", "draw"): "draws the new report pages.",
    ("prefinal_live_section", "_table"): "draws a table on a PDF page.",
    ("lazy_sweep", "build_xy"): "inputs and outcome for the quick model sweep.",
    ("llm_predictor", "sample"): "picks a balanced sample of patients.",
    ("llm_predictor", "serialise"): "writes a patient's answers as text for the model.",
    ("llm_predictor", "estimate"): "estimated cost of the run before starting.",
    ("llm_predictor", "predict_one"): "asks the model for one patient's risk.",
    ("llm_predictor", "paired_bootstrap"): "bootstrap CI for the AUROC difference of two methods.",
    ("run_all", "log"): "prints a time-stamped message.",
    ("run_all", "resolve"): "turns a step name or number into its position.",
}


def test_desc(name):
    words = name.removeprefix("test_").replace("_", " ")
    return f"automatic test: checks {words}."


def annotate_code(src, stem, is_test):
    out, added = [], 0
    lines = src.split("\n")
    for i, ln in enumerate(lines):
        out.append(ln)
        m = DIV.match(ln)
        if not m or (i + 1 < len(lines) and lines[i + 1].lstrip().startswith("# What it does:")):
            continue
        name = m.group(3).strip().removesuffix("()")
        desc = FUNC.get((stem, name))
        if not desc and is_test:
            desc = test_desc(name) if name.startswith("test_") else                 "test helper: builds the small fake data or objects that the tests below use."
        if desc:
            out.append(f"{m.group(1)}# What it does: {desc}")
            added += 1
    return "\n".join(out), added


def main():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cells = nb["cells"]
    n_md = n_code = 0
    for i, c in enumerate(cells):
        src = "".join(c["source"])
        if c["cell_type"] == "code" and src.startswith(("%%step", "%%show")):
            rel = src.split("\n", 1)[0].split()[1]
            stem = Path(rel).stem
            new, k = annotate_code(src, stem, rel.startswith("tests/"))
            if k:
                c["source"] = new.splitlines(keepends=True)
                n_code += k
            md = cells[i - 1]
            md_src = "".join(md["source"])
            if md["cell_type"] == "markdown" and rel in SECTION and TAG not in md_src:
                md["source"] = (md_src.rstrip() + "\n\n" + TAG + "\n" +
                                "\n".join("- " + t for t in SECTION[rel])).splitlines(keepends=True)
                n_md += 1
    first = "".join(cells[0]["source"])
    guide = ("**How to read this notebook:** each section starts with a text cell that says what the file is for "
             "and **how it works** (input, output, main steps, and which slide shows the result). Inside the code, "
             "every function and class has a divider line, and a `# What it does:` comment under it in plain "
             "English. Only comments and text were added; the code is unchanged.")
    if "How to read this notebook" not in first:
        cells[0]["source"] = (first.rstrip() + "\n\n" + guide).splitlines(keepends=True)
    NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"sections explained: {n_md}, function comments added: {n_code}")


if __name__ == "__main__":
    main()
