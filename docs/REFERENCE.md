# Technical reference

Details for anyone re-running or extending the pipeline. Start with the [README](../README.md).

## Pipeline options

```bash
python run_all.py --list             # steps and whether each script exists
python run_all.py --to freeze        # everything except the LLM agent step
python run_all.py --from train_need  # resume from a step (name or number)
python run_all.py --only freeze      # one step
python run_all.py --keep-going       # do not stop at the first failing step
python run_all.py --full             # also the slow model search (model zoo + nested model selection)
```

## Pipeline steps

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

## Sharing the dashboard

| Option | Who can open it | How |
|---|---|---|
| Same Wi-Fi | People on your network, while your laptop runs | `http://<your-LAN-IP>:8501` |
| Temporary public link | Anyone, while your laptop and the tunnel run (new link each start) | Start the dashboard, then `cloudflared tunnel --url http://localhost:8501` and share the `https://...trycloudflare.com` link |
| Permanent link | Anyone, laptop off | Streamlit Community Cloud from this GitHub repo: main file `app/streamlit_app.py`; it installs the slim `app/requirements.txt` |

The first two links only work while the dashboard is running. Run it in its own terminal window
(`streamlit run app/streamlit_app.py`) and keep that window open; if the laptop runs low on memory, close other
apps first.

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
