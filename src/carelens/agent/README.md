# CARE-Lens review-note agent (GenAI layer)

For each selected patient, a tool-using Claude agent writes a short **provider review note**. The note uses **both models**: the primary needs-care model (probability of using care next year + yes/no call at the 0.791 cut-off, with its drivers) and the secondary care-gap model (risk, percentile, flag, with its drivers), plus the resulting **priority group** (same rule as the dashboard). It uses only that patient's data and model drivers, and it suggests next actions from a fixed playbook; the first action depends on the priority group. A verifier then checks every claim in the note. With no API key, a deterministic offline writer produces notes in the same format, and the same verifier checks them.

## Architecture

```
 oof_predictions.parquet ─┐
 patient_outputs.parquet ─┤
 patient_drivers.parquet ─┼─> PatientStore ──> tools.py (pure Python, deterministic)
 need_drivers.parquet ────┤                     get_risk_context    needs-care prob + call, gap risk/flag,
 analytic data + metas ───┘                                         priority group, urgency rule
 playbook.json ───────────────────────────────> get_need_drivers    top-5 needs-care drivers
                                                get_risk_drivers    top-5 care-gap SHAP drivers
                                                get_patient_profile year-1 facts in plain words
                                                get_playbook_actions priority-group action + triggered actions
                                                        │
          ┌─────────────── key present? ────────────────┤
          │ yes                                          │ no / refusal / loop failure
          v                                              v
  agent.py: manual tool-use loop (max 8 steps)    llm.py OfflineGenerator
  Claude (claude-sonnet-5-5) <-> tools              (same tools, rule-based text)
  - cached system prompt, strict tool schemas            │
  - JSON-schema-constrained final note                   │
  - calls scoped to one patient                          │
  - required tools enforced                              │
          │                                              │
          v                                              v
  harness fills DUPERSID / risk / percentile / two-model fields / generated_by / generated_at
          │
          v
  verify.py  deterministic faithfulness checks ──(CRITICAL issues, Claude only)──> 1 repair turn
          │  optional LLM judge (--judge, key only)
          v
  artifacts/review_notes.jsonl (one note per line)  +  reports/results/agent_evaluation.md
```

### Note format (the dashboard reads this)

```json
{"DUPERSID", "risk", "risk_percentile", "generated_by": "claude:<model-id>" | "offline-rules",
 "priority_group": "High need + gap risk" | "Gap risk only" | "Needs care, low gap risk" | "Low priority",
 "needs_care_prob": float, "needs_care": 0|1, "needs_care_call": "likely needs care" | "unlikely to need care",
 "need_threshold": float, "care_gap_risk": float, "care_gap_flag": bool, "gap_threshold": float,
 "summary", "drivers": [{"feature","label","value_text","direction": "raises risk"|"lowers risk"}],
 "need_drivers": [{"feature","label","value_text","direction": "raises need"|"lowers need"}],
 "actions": [{"action_id","action","rationale","driver"}], "urgency": "high"|"medium"|"low",
 "caveats": [str], "verification": {"passed": bool, "score": float, "issues": [str]}, "generated_at"}
```

The two-model keys were **added** (2026-10-21); no earlier key was renamed or removed, so the dashboard's `render_note` is unchanged. `risk` is still the care-gap risk (`care_gap_risk` repeats it for clarity). The two-model keys are present whenever `patient_outputs.parquet` has the patient; `need_drivers` is always present (empty without the needs-care files).

### Priority-group actions

The first action of every note is set by the priority group (`playbook.json["priority_actions"]`, `driver` = `""`); driver-triggered playbook actions follow only when the care-gap model flags the patient. At most 4 actions in total.

| Priority group | First action |
|---|---|
| High need + gap risk | `PRE_VISIT_COST_OUTREACH` - cost/access outreach before the expected visit |
| Gap risk only | `ACCESS_CHECKIN` - light-touch access check-in, no visit scheduled |
| Needs care, low gap risk | `VISIT_READINESS` - routine visit readiness, no cost/access outreach |
| Low priority | `STANDARD_CARE` - no proactive outreach |

Each issue string has the form `"<CRITICAL|minor> <code>: <detail>"`. A note passes when it has no CRITICAL issue. The score is `1 - 0.25*critical - 0.05*minor`, with a floor of 0.

### Verifier checks

1. **Schema:** all required fields are present and have the right types.
2. **Risk numbers:** `risk` and `risk_percentile` equal the model's values; `needs_care_prob`, `needs_care`, `needs_care_call`, `need_threshold`, `care_gap_risk`, `care_gap_flag`, `gap_threshold` and `priority_group` equal the two models' outputs.
3. **Drivers:** every cited care-gap driver and every cited needs-care driver exists for that patient in the matching drivers file, with the same `value_text` and `direction`.
4. **Actions:** every action is in the playbook, links to a driver the note cites, and that driver actually meets one of the action's triggers. No action may be based on race/ethnicity or sex. The priority action must belong to the patient's priority group.
4b. **Claims:** the summary and caveats may not contradict the needs-care call ("likely/unlikely to need care"), the care-gap flag ("flagged for review" / "not flagged") or the priority group (naming another group).
5. **Urgency:** matches the triage rule.
6. **Numbers in text:** every number in the summary, caveats and rationales appears in the patient's data or the model context.
7. **Variable codes:** the text uses no variable codes from outside the patient's data, such as `CARE_GAP_Y2` or `Y2_*`.
8. **Safe wording:** no diagnosis, prescribing instructions or claims of certainty.

The deterministic checks cannot catch a made-up fact with no number and no variable code, for example "lives alone". The optional LLM judge covers that case.

### How features are handled

- **Which features:** the feature list is never hard-coded. Profile features come from `model_meta.json["features"]`, falling back to `config.MAIN_FEATURES`. Labels and known variable codes come from `config.DESCRIPTIONS`.
- **Engineered features:** every feature in `config.DERIVED`, such as `AGE_CHILD` and `AGE_65PLUS`, is context only. These features never anchor any action, not even GENERAL_REVIEW.
- **Context caveats:** when one of these flags is set to 1 for a patient, a context caveat is added from `playbook.json["context_notes"]`. For a child, the caveat covers parent/guardian outreach and Medicaid/CHIP. For age 65 and over, it covers Medicare, Medicare Savings Programs and Extra Help.
- **Never anchors an action:** race/ethnicity and sex (`protected_features`).

### Urgency rule

- **High:** the patient is flagged and is in the top 5% of risk.
- **Medium:** the patient is flagged.
- **Low:** the patient is not flagged.

The same rule is used everywhere.

### Model settings

- **Mode:** LIVE (Anthropic Python SDK) when `ANTHROPIC_API_KEY` is set, otherwise OFFLINE (template writer). `run_agent.py` logs one `MODE: LIVE ...` / `MODE: OFFLINE ...` line to `reports/results/agent_run.log`. The key is never read beyond "is it set" and never logged.
- **Model:** `claude-sonnet-5-5` by default. To use a different model, set `CARELENS_LLM_MODEL` (`CARELENS_MODEL` still works as a legacy alias).
- **Effort:** `medium` by default (set it with `CARELENS_EFFORT`); Sonnet 5.5 defaults to `high`, so it is set explicitly. The LLM-as-predictor script uses `low`.
- **Cost guard:** default cohort = "High need + gap risk", top 200 by care-gap risk (`--limit`, `--groups`, `--per-group`); hard cap 500 patients per run. Live mode logs tokens, cache reads/writes and estimated cost per API call and per note.
- **Thinking and fallbacks:** adaptive thinking is on, and server-side refusal fallbacks are enabled (`fallbacks="default"`).
- **No temperature setting, no forced tool choice:** current models reject non-default sampling parameters and forced `tool_choice`. Instead, stable output comes from strict tool schemas, a structured final answer and the verifier.
- **Retries:** the SDK retries failed requests, and an outer loop also retries rate-limit, 5xx and connection errors with backoff.
- **Prompt caching:** the system prompt and tool definitions are marked for caching. Caching only takes effect if this prefix meets the model's minimum cacheable length. Check `cache_read` in the evaluation report.

## Setting the API key on Windows

```
setx ANTHROPIC_API_KEY "sk-ant-..."
```

Open a **new** terminal afterwards, because `setx` does not affect the current one. To set the key for the current PowerShell session only, run `$env:ANTHROPIC_API_KEY = "sk-ant-..."`. To force offline mode even when a key is set, set `CARELENS_OFFLINE=1` or pass `--offline`.

## How to run (from the project root)

```
python src/run_agent.py                       # High need + gap risk, top 200 by care-gap risk
python src/run_agent.py --limit 20            # pilot
python src/run_agent.py --groups all --per-group --limit 25
python src/run_agent.py --offline             # deterministic writer
python src/run_agent.py --judge               # add the LLM-judge check (needs a key)
python src/llm_predictor.py --dry-run         # LLM-as-predictor: sample, prompt and cost estimate
python src/llm_predictor.py                   # runs with a key; exits cleanly without one
python -m pytest tests/test_agent.py -q       # mocked Anthropic client, no network
```

`run_agent.py` is safe to run again at any time. On each run it reads the current `oof_predictions.parquet`, `model_meta.json`, `patient_drivers.parquet`, `patient_outputs.parquet`, `need_drivers.parquet` and `need_meta.json`, then overwrites the notes, the log and the report. If the drivers file is missing, it falls back to exact linear contributions from the logistic model, says so in each note's caveats, and refuses if the model is not linear.

## Files

| File | Role |
|---|---|
| `playbook.json` | Maps driver patterns to actions. Each action has an id, title, rationale, evidence and triggers. Lists protected and non-actionable features. |
| `tools.py` | The five tools, their strict JSON schemas, value formatting, the trigger matcher, the priority-group rule and the urgency rule. |
| `llm.py` | `ClaudeLLM` wrapper with usage and cost tracking, plus the `OfflineGenerator`. |
| `agent.py` | System prompt, note schema, tool-use loop, repair turn and fallbacks. |
| `verify.py` | Deterministic faithfulness verifier and the optional LLM judge. |
| `../../run_agent.py` | Selects the cohort by priority group, writes the notes, logs mode/tokens/cost, runs the verifier stress test and writes `agent_evaluation.md`. |
| `../../llm_predictor.py` | LLM-as-predictor baseline compared with the ML model's out-of-fold risk on the same 300 fold-0 people. |
