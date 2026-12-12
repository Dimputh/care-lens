# CARE-Lens

**Predicting next-year gaps in care from year-1 survey signals, for proactive clinical review.**
UMBC capstone project.

CARE-Lens gives two outputs per person, predicted from year-1 information only (medication fills and
coverage, appointment use, patient-reported health and access problems, and background context):

1. **Primary - needs care in year 2** (`src/train_need.py`): will the person use any care next year
   (office/outpatient visit, ER visit, hospital stay or prescription fill)?
2. **Secondary - care-gap risk** (`src/train_final.py`): will they report a **gap in care** next year
   (delayed medical care or prescriptions, or unable to afford them)? Ranked so a care team can review
   the highest-risk group (top 15%) first.

Each person gets top SHAP drivers for both models and, if flagged, an AI-drafted review note that is
automatically checked against the data and must be reviewed by a clinician. Final headline numbers
(with their source file and key) are in `reports/results/final_results.md`.

> Decision support only. CARE-Lens does not diagnose, and every suggested action requires clinician review.

## Data

- **Source:** AHRQ Medical Expenditure Panel Survey (MEPS) public-use files. Longitudinal Panel 24
  (HC-225, 2019→2020) and Panel 25 (HC-234, 2020→2021), plus the year-1 Prescribed Medicines files
  (HC-213A, HC-220A). Free download, no DUA.
- **No PII.** MEPS public-use files are de-identified by AHRQ. `DUPERSID` / `DUID` are survey-assigned
  person and household IDs, not patient identifiers. The "patients" in the dashboard are survey
  respondents, used to show how the tool would work.
- **Analytic dataset:** 15,382 persons in 7,358 households; 1,338 (8.7%) report a gap in year 2.
  The full cleaning funnel is in `data/processed/cleaning_log.json` and on the dashboard's *Data* page.
- **Validation:** `StratifiedGroupKFold(5)` grouped on household (`DUID`), seed 42, so family members
  never sit on both sides of a split. All dashboard risk scores are **out-of-fold** predictions.

## Setup

```bash
python -m pip install -r requirements.txt     # Python 3.13; versions pinned to the tested set
```

Raw MEPS downloads go in `datasets/meps/` (see `datasets/DATASETS.md`); unzip the `.xlsx` files into
`datasets/meps/extracted/`. The first pipeline step (`src/convert_meps.py`) converts them to parquet in
`data/interim/` (skipped for files already converted), which `src/build_dataset.py` reads.

### Live LLM agent (optional)

The `agent` step (`src/run_agent.py`) drafts review notes. To use Claude, set an API key before running it:

```bash
export ANTHROPIC_API_KEY=sk-ant-...          # bash / Git Bash
$env:ANTHROPIC_API_KEY = "sk-ant-..."        # PowerShell
python run_all.py --only agent
```

Without the key (or with `CARELENS_OFFLINE=1`) the agent uses its offline fallback; the dashboard shows
which generator wrote each note (`generated_by`). Never commit the key.

### Live notes with a free local model (Ollama, experimental)

```
python src/live_agent_demo.py --rank 1 --model llama3.2
```

Version 1 result (Dec 2, 2026; 6 notes, 5 top-risk patients): llama3.2 wrote 5 of 5 notes, 1 passed the automatic
checker and 0 passed an independent AI-agent audit; granite3.3:8b fell back to the rule writer. Not reliable enough to
use. Details: `reports/results/live_ollama/live_results.md`. The 200 delivered notes come from the offline rule writer.

**Version 2 (Dec 2-4, 2026).** The local model writes only the three summary sentences from listed facts; code fills the
scores, reasons, actions, urgency and caveats, and strict checks reject anything else.

```
python src/live_agent_v2.py --ranks 11 --dev     # one live note, saved in reports/results/live_ollama_v2/dev/
python src/live_agent_v2_all.py                  # resumable run over everyone (create .../live_ollama_v2_all/STOP to stop)
```

- Test, 10 top-risk patients, one run: 9 of 10 passed the checker and two independent AI audits
  (`reports/results/live_ollama_v2/`).
- Review list (2,243 flagged adults): 93.4% got a live AI note that passed the checker; the rest got a labelled
  rule-based note. An audit of 40 random AI notes found no factual errors; summaries are one-sided (only raising facts).
  See `reports/results/live_ollama_v2_all/AUDIT_RESULT.md`.
- Final report, final slides, code notebook and all-in-one .py: `final_end project/`.
- The dashboard's Patient detail page shows these notes in the **Live AI note** tab (read from the saved files; Ollama
  does not need to run). The AI auditors are not clinicians.

## Run

One command, raw MEPS files to dashboard inputs (about 10 minutes on a laptop; standard steps):

```bash
python run_all.py                    # every standard step in order, then prints the dashboard command
streamlit run app/streamlit_app.py   # dashboard at http://localhost:8501
python -m pytest tests -q            # tests
```

Other options:

```bash
python run_all.py --list             # steps and whether each script exists
python run_all.py --to freeze        # everything except the LLM agent step
python run_all.py --from train_need  # resume from a step (name or number)
python run_all.py --only freeze      # one step
python run_all.py --keep-going       # do not stop at the first failing step
python run_all.py --full             # also the slow model search (model zoo + nested model selection)
```

| # | Step | Script | Output |
|---|---|---|---|
| 1 | `convert_raw` | `src/convert_meps.py` | `data/interim/*.parquet` from `datasets/meps/extracted/*.xlsx` |
| 2 | `build_dataset` | `src/build_dataset.py` | `data/processed/care_lens_analytic.parquet`, `cleaning_log.json` |
| 3 | `eda` | `src/eda.py` | `reports/progress/eda/` figures + `eda_facts.json` |
| 4 | `train_baseline` | `src/train_baseline.py` | baseline LR |
| 5-6 | `model_zoo`, `model_selection` | `src/experiments/` | `--full` only: model search, `model_decision.json`, `model_comparison.csv`, `model_cross_panel.csv` |
| 7 | `train_final` | `src/train_final.py` | care-gap model: `model.joblib`, `model_meta.json`, `oof_predictions.parquet` |
| 8 | `explain` | `src/explain_model.py` | care-gap SHAP: `patient_drivers.parquet`, `shap_*` |
| 9 | `train_need` | `src/train_need.py` | needs-care model: `need_model.joblib`, `need_meta.json`, `patient_outputs.parquet` (reads `oof_predictions.parquet`) |
| 10 | `explain_need` | `src/explain_need.py` | `need_drivers.parquet` |
| 11 | `ablation` | `src/experiments/ablation.py` | signal ablation + communication sub-model |
| 12 | `fairness` | `src/experiments/fairness.py` | subgroup audit |
| 13 | `age_scope` | `src/experiments/age_scope.py` | `age_scope.{md,csv,json}`: all ages vs adults only |
| 14 | `freeze` | `src/freeze_results.py` | `final_results.{md,json}`: every headline number with its source |
| 15 | `agent` | `src/run_agent.py` | `review_notes.jsonl` (LLM if `ANTHROPIC_API_KEY` is set) |
| 16 | `export` | `src/export_predictions_excel.py` | per-person Excel file in `FOR_PROFESSOR/` |
| 17 | `showcase` | `src/make_showcase.py` | rebuilds the `FOR_PROFESSOR/` folder |

The `--full` model-search outputs (step 5-6) are committed in `reports/results/`; `train_final.py` pins the
chosen model from `model_decision.json`, so the standard run does not need them.

### All code in one file

| File | Use |
|---|---|
| `CARE-Lens_Complete_Code.py` | Project code (39 files) in one commented file, in pipeline order, for reading or submission. Running it only prints how to run the project. |
| `CARE-Lens_Complete_Code.ipynb` | The same code as a Jupyter notebook that runs the pipeline step by step (Run All; steps 5-6 only with `RUN_SLOW = True`). Opens in VS Code, Jupyter or Google Colab; a Colab setup cell mounts Google Drive, expects the project at `My Drive/Capestone project` and installs `requirements.txt`. |

Both are generated from the source files; rebuild them after any code change with `python src/build_complete_code.py`.

## Dashboard pages

| Page | Contents |
|---|---|
| Overview | KPI tiles (persons, both AUROCs with 95% CI, review-list size, verified AI notes), ROC curves for both models, 2x2 triage matrix (four priority groups), care-gap rate by risk decile, calibration of both models, review-share slider (cases found / hit rate / lift) |
| Review queue | Filters (panel, insurance, age, priority group, flagged only, has AI note), summary tiles, triage map (needs-care vs care-gap risk per patient), ranked list; pick a row and open it |
| Patient detail | Priority badges, score cards for both models with the decision cut-off marked, year-1 profile grouped by signal, top-5 SHAP drivers per model (tabs), AI review note with numbered actions and verification badge, in two tabs: live AI note (llama3.2) and rule-based note |
| Model & evidence | Finalist comparison and all 52 model-search configurations, calibration, signal ablation, AUROC by age group, fairness by subgroup (all with 95% CIs), then every table / note / figure in `reports/results/` |
| Data | Dataset KPIs, cleaning funnel by panel, pipeline steps, data dictionary, EDA figures |

Any page whose inputs are missing shows "not generated yet - run X" instead of failing.

**Look and feel** lives in `app/ui.py` (colour tokens, CSS, Plotly template, HTML tiles). Colours are fixed by
meaning: blue = needs-care model, orange = care-gap model, red / blue in driver charts = raises / lowers a score.

**Review list = adults only.** The care-gap score is unreliable for children (AUROC 0.62 vs 0.81 for adults,
`reports/results/age_scope.md`), so children are never gap-flagged; they still get the needs-care score. The rule is
`GAP_LIST_MIN_AGE = 18` in `src/carelens/config.py` (mirrored in `app/dashboard_data.py`).

### Sharing the dashboard

| Option | Who can open it | How |
|---|---|---|
| Same Wi-Fi | People on your network, while your laptop runs | `http://<your-LAN-IP>:8501` |
| Temporary public link | Anyone, while your laptop and the tunnel run (new link each start) | Start the dashboard, then `cloudflared tunnel --url http://localhost:8501` and share the `https://...trycloudflare.com` link |
| Permanent link | Anyone, laptop off | Streamlit Community Cloud from this GitHub repo: main file `app/streamlit_app.py`; it installs the slim `app/requirements.txt` |

The first two links only work while the dashboard is running. Run it in its own terminal window
(`streamlit run app/streamlit_app.py`) and keep that window open; if the laptop runs low on memory, close other
apps first.

## Project structure

```
app/
  streamlit_app.py        dashboard (5 pages, cached loaders)
  ui.py                   design system: tokens, CSS, Plotly template, HTML components
  dashboard_data.py       loaders + pure helpers (no Streamlit), unit-tested
  requirements.txt        slim dashboard-only dependencies (for Streamlit Cloud)
src/
  carelens/               shared foundation: config, data, pipeline, evaluate, explain, agent/
  build_dataset.py        MEPS -> data/processed/care_lens_analytic.parquet
  eda.py                  figures + eda_facts.json (reports/progress/eda/)
  train_baseline.py       baseline + artifact contract
  convert_meps.py         raw MEPS .xlsx -> data/interim/*.parquet
  train_final.py          care-gap model (secondary) -> artifacts/
  explain_model.py        SHAP global + per-patient drivers (care gap)
  train_need.py           needs-care model (primary) + patient_outputs.parquet
  explain_need.py         per-patient drivers (needs care)
  freeze_results.py       final_results.{md,json}
  run_agent.py            GenAI review notes + verification
  build_complete_code.py  CARE-Lens_Complete_Code.{py,ipynb} (all code in one file / notebook)
  experiments/            model_zoo, model_selection, ablation, fairness, age_scope
data/processed/           analytic dataset, data dictionary, cleaning log
artifacts/                model + per-person outputs (contract below)
reports/results/          evaluation tables (.csv), notes (.md), figures (.png)
tests/                    test_pipeline.py, test_app.py, test_dashboard_need.py, test_agent.py
run_all.py                pipeline orchestrator
CARE-Lens_Complete_Code.py     all code in one commented file (generated, for reading)
CARE-Lens_Complete_Code.ipynb  all code as a runnable notebook (generated)
```

## Artifact contracts

| File | Producer | Schema |
|---|---|---|
| `artifacts/model.joblib` | train_final | fitted sklearn Pipeline (preprocessing + model), all rows |
| `artifacts/model_meta.json` | train_final | `model, params, features, cv{auroc, auroc_sd, auprc, brier, auroc_weighted, pooled_oof, auroc_95ci_cluster_bootstrap}, threshold, flag_rate, n, positives, cv_scheme, trained_at` |
| `artifacts/oof_predictions.parquet` | train_final | `DUPERSID, DUID, PANEL, LONGWT, y, risk, fold` (out-of-fold risk) |
| `artifacts/patient_drivers.parquet` | explain_model | `DUPERSID, rank (1-5), feature, label, signal, value_raw, value_text, shap, direction` |
| `artifacts/need_model.joblib`, `need_meta.json` | train_need | needs-care Pipeline; meta: `target, model, params, features, cv{...}, cross_panel_auroc, decision_threshold, at_threshold, at_0.5, n, positives` |
| `artifacts/patient_outputs.parquet` | train_need | `DUPERSID, DUID, PANEL, needs_care_prob, needs_care, needs_care_actual, care_gap_risk, care_gap_actual, care_gap_flag` |
| `artifacts/need_drivers.parquet` | explain_need | same schema as `patient_drivers.parquet` |
| `artifacts/review_notes.jsonl` | run_agent | one JSON per line: `DUPERSID, risk, risk_percentile, generated_by, summary, drivers[], actions[{action_id, action, rationale, driver}], urgency, caveats[], verification{passed, score, issues[]}, generated_at` |
| `reports/results/*` | experiments | `model_comparison.csv, model_thresholds.csv, model_cross_panel.csv, ablation*.csv, communication*.csv, fairness*.csv, shap_global_importance.csv`, `.md` notes, `.png` figures |

`tests/test_pipeline.py` checks these schemas (skipping any not generated yet), plus: no duplicate
`DUPERSID`, no year-2 / target columns in any feature list, grouped folds never split a household, and
preprocessing fits on a small sample.
