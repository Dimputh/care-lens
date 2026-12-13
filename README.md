# CARE-Lens

**Predicting who will need care next year, and who may miss it because of cost, so a care team can reach out first.**

UMBC M.S. Data Science capstone · Dimputh Raj Pabbathi, Preethika Kuppuri, Rishika Reddy Pallerla

[Final report (PDF)](final_submission/CARE-Lens_Final_Report.pdf) ·
[Final slides (PDF)](final_submission/CARE-Lens_Final_Presentation.pdf) ·
[Run it](#quick-start-run-the-dashboard) ·
[Results](#results) ·
[Technical reference](docs/REFERENCE.md)

![CARE-Lens dashboard overview](docs/screenshots/overview.png)

> **Decision support only.** CARE-Lens does not diagnose, and every suggested action requires clinician review.
> The "patients" are de-identified survey respondents, used to show how the tool would work.

## What it does

Some patients delay or skip care because of cost, and the care team often finds out too late. CARE-Lens uses one
year of survey data to make two predictions about the next year for each person:

| Model | Question it answers |
|---|---|
| **Needs care** (primary) | Will this person use any care next year (visit, ER, hospital stay or prescription)? |
| **Care-gap risk** (secondary) | Will they delay medical care or prescriptions, or be unable to afford them? |

It combines both scores into a ranked review list, shows the reasons behind each score, and drafts a short review
note that is checked against the data.

## Key features

- **Two explainable models.** Logistic regression on 32 year-1 features, with each person's top 5 SHAP drivers.
- **Priority groups.** Both scores place everyone in one of four groups, so the team knows who to call first.
- **AI review notes with guardrails.** A free local model (llama3.2) writes only a three-sentence summary. Code
  supplies the scores, reasons and actions, checks every sentence, and uses a labelled rule-based note if the AI fails.
- **Interactive dashboard.** Six Streamlit pages, from the overview down to a single patient.
- **Evaluated, not just trained.** Household-grouped cross-validation, testing across survey panels, calibration,
  signal ablation and a fairness audit by subgroup.
- **Reproducible.** One command rebuilds everything from the raw files, and
  [every headline number](reports/results/final_results.md) lists its source file.

## Dashboard

| Review queue: who to call first | Patient detail: scores and reasons |
|---|---|
| ![Review queue page](docs/screenshots/review_queue.png) | ![Patient detail page](docs/screenshots/patient_detail.png) |
| **Live AI notes: what the AI wrote and what was rejected** | **Model & evidence: does it hold up?** |
| ![Live AI notes page](docs/screenshots/live_ai_notes.png) | ![Model and evidence page](docs/screenshots/model_evidence.png) |

The sixth page, [Data](docs/screenshots/data.png), shows the cleaning steps and the data dictionary.

## Quick start: run the dashboard

The trained models, predictions and processed data are included, so you **don't need** the raw data, an API key or
Ollama.

**You need:** [Python 3.13](https://www.python.org/downloads/) and [Git](https://git-scm.com/downloads).

**1. Get the project**

```bash
git clone https://github.com/Dimputh/care-lens.git
cd care-lens
```

No Git? Click **Code → Download ZIP** on GitHub, unzip it, and open a terminal in that folder.

**2. Create and activate a virtual environment**

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**3. Install the dashboard packages**

```bash
python -m pip install -r app/requirements.txt
```

**4. Start the dashboard**

```bash
python -m streamlit run app/streamlit_app.py
```

Open **http://localhost:8501** if the browser doesn't open by itself. Press `Ctrl+C` in the terminal to stop.

<details>
<summary><b>Something not working?</b></summary>

| Problem | Fix |
|---|---|
| PowerShell blocks `Activate.ps1` | Run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again |
| `python` is not found | Reinstall Python with "Add to PATH" ticked, or try `py -3.13` |
| A package version fails to install | Check `python --version`; the pinned versions were tested on Python 3.13 |
| Port 8501 is in use | Add `--server.port 8502` to the start command |

</details>

## Reproduce the full pipeline

**1. Install all packages** (modelling, SHAP, tests):

```bash
python -m pip install -r requirements.txt
```

**2. Download the raw MEPS files** by following [datasets/DATASETS.md](datasets/DATASETS.md).

**3. Run everything** (about 10-15 minutes on a laptop):

```bash
python run_all.py
```

This cleans the data, trains both models, runs the evaluation and writes the review notes. Files in `artifacts/` and
`reports/results/` are replaced. Steps, options and file formats are in the [technical reference](docs/REFERENCE.md).

**4. Run the tests** (these also work without the raw data):

```bash
python -m pytest tests -q
```

### Optional: write AI notes yourself

The dashboard shows saved notes. To generate a new one, install [Ollama](https://ollama.com), then:

```bash
ollama pull llama3.2
python src/live_agent_v2.py --ranks 11 --dev
```

The `agent` pipeline step can use Claude instead if `ANTHROPIC_API_KEY` is set; without a key it uses the rule-based
writer. Never commit an API key.

## How it works

```mermaid
flowchart LR
    A["MEPS survey files<br/>Panels 24 and 25"] --> B["Clean and merge<br/>15,382 people"]
    B --> C["Needs-care model"]
    B --> D["Care-gap model"]
    C --> E["Scores, SHAP reasons,<br/>priority group"]
    D --> E
    E --> F["AI writes a<br/>short summary"]
    F --> G{"Passes every<br/>check?"}
    G -- yes --> H["Dashboard for<br/>clinician review"]
    G -- "no, after 3 tries" --> I["Labelled<br/>rule-based note"]
    I --> H
```

**Data.** AHRQ Medical Expenditure Panel Survey (MEPS) public-use files: Panel 24 (2019-2020) and Panel 25 (2020-2021).
Year-1 answers are the features and year-2 answers are the outcomes. The final dataset has 15,382 people in 7,358
households; 80.5% used care in year 2 and 8.7% reported a care gap.

**Validation.** Five-fold cross-validation grouped by household, so family members never appear on both sides of a
split. All scores in the dashboard are out-of-fold: each person is scored by a model that never saw their household.

## Results

| | Needs care (primary) | Care-gap risk (secondary) |
|---|---|---|
| **AUROC** (5-fold CV) | **0.876** (95% CI 0.870-0.883) | **0.818** (95% CI 0.801-0.832) |
| Train on Panel 24, test on Panel 25 | 0.877 | 0.822 |
| Train on Panel 25, test on Panel 24 | 0.871 | 0.813 |
| Brier score (lower is better) | 0.107 | 0.065 |

- **Useful for outreach.** Reviewing the 15% with the highest care-gap risk finds 57% of the people who go on to report
  a gap. About 1 in 3 people reviewed is a true case, 3.8 times better than picking at random.
- **Simple is enough.** The best alternative, a random forest, improved care-gap AUROC by only 0.003 (95% CI -0.002 to
  0.008), so we kept logistic regression.
- **Strongest signals.** Year-1 office visits and prescription fills drive the needs-care score. Having already delayed
  care is the top care-gap driver, leaving demographics aside.
- **AI notes.** Of 2,243 review-list notes, 93.4% passed the checker as written by the AI; the rest use the rule-based
  note. Two separate AI auditors found no factual errors in 40 random notes that had passed
  ([audit](reports/results/live_ollama_v2_all/AUDIT_RESULT.md)).

![Care-gap AUROC by signal group](reports/results/ablation_auroc.png)

More: [model selection](reports/results/model_selection.md) · [ablation](reports/results/ablation.md) ·
[fairness](reports/results/fairness.md) · [explainability](reports/results/explain.md) ·
[all numbers with sources](reports/results/final_results.md)

## Limitations

- **Adults only for the review list.** The care-gap score is unreliable for children (AUROC 0.62, against 0.81 for
  adults), so they are never flagged for it.
- **Uneven across groups.** The share of true cases found differs by insurance and income; see the
  [fairness audit](reports/results/fairness.md).
- **Survey data, 2019-2021.** Outcomes are self-reported, the period includes COVID-19, and the models haven't been
  tested on clinical records.
- **No clinician has reviewed the AI notes.** The auditors were AI agents, and most audited summaries mention only
  factors that raise a score.

## Project structure

```
care-lens/
├── app/                  Streamlit dashboard
├── src/
│   ├── carelens/         shared package: config, data, features, evaluation, AI agent
│   ├── experiments/      model search, ablation, fairness, age-group checks
│   └── *.py              pipeline steps (dataset, training, SHAP, notes)
├── data/processed/       cleaned dataset, data dictionary, cleaning log
├── artifacts/            trained models, predictions, SHAP drivers, review notes
├── reports/results/      evaluation tables, figures, AI note audits
├── tests/                automated tests (112)
├── docs/                 technical reference, screenshots
├── datasets/             raw data download guide
├── final_submission/     final report, slides, annotated notebook
├── run_all.py            runs the whole pipeline
├── requirements.txt      all packages, pinned versions
└── CARE-Lens_Complete_Code.py / .ipynb    all code in one file / one runnable notebook
```

## Built with

Python 3.13 · pandas · scikit-learn · SHAP · XGBoost, LightGBM and CatBoost (model comparison) · Streamlit · Plotly ·
Ollama with llama3.2 · pytest

## Data source

Agency for Healthcare Research and Quality, Medical Expenditure Panel Survey, public-use files HC-225, HC-234, HC-213A
and HC-220A. [meps.ahrq.gov](https://meps.ahrq.gov)
