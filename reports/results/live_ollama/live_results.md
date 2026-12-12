# Live local-LLM review notes: results

Run on 2026-12-02 with Ollama. Every row was checked against the raw json and log of that run.

| Run | Model | Patient rank | Time (s) | Tool calls | Written by | Automatic verifier | Independent audit finding |
|---|---|---|---|---|---|---|---|
| 1 | llama3.2 | 1 | 295 | 8 | LLM | FAIL | FAIL: invented an action; gave 1 of 5 care-gap drivers and 0 of 5 need drivers |
| 2 | granite3.3:8b | 1 | 1229 | 0 | **FALLBACK** (offline rules) | FAIL | Not an LLM success; the verifier failure is a false alarm ('12' is from the fallback message) |
| 3 | llama3.2 | 2 | 738 | 10 | LLM | FAIL | FAIL, for other reasons: no need drivers listed, wrong need driver in summary, "not causes" caveat missing; the '65' errors are false alarms |
| 4 | llama3.2 | 3 | 624 | 10 | LLM | FAIL | FAIL, for other reasons: falsely says the needs-care outputs were unavailable; all required caveats missing; the '65' errors are false alarms |
| 5 | llama3.2 | 4 | 991 | 10 | LLM | PASS | **FAIL (audit disagrees)**: false "15% of patients in this priority group" claim; all required caveats missing; 0 of 5 need drivers |
| 6 | llama3.2 | 5 | 538 | 8 | LLM | FAIL | FAIL: invented an action; inverted a caveat rule; the '2' and '3' errors are false alarms |

Time is the note-writing time in the log. Tool calls are the calls shown in the log; they include refused calls.

## Totals per model

| Model | Runs | Written by LLM | Fallback | LLM notes passing verifier | LLM notes passing audit |
|---|---|---|---|---|---|
| llama3.2 | 5 | 5 of 5 | 0 of 5 | 1 of 5 | 0 of 5 |
| granite3.3:8b | 1 | 0 of 1 | 1 of 1 | none to test | none to test |

## Findings

1. llama3.2 called the tools and finished a note in 5 of 5 runs, but none of the 5 notes passed the independent audit.
2. The only verifier pass (run 5) has a false statement and lacks the required caveats, so it should not be shown as a correct note.
3. granite3.3:8b made 12 model calls and no recorded tool calls, so the offline rule writer produced its note. This is a fallback, not a live success.
4. The structured scores, flag and priority group were correct in all 6 notes, but the program fills these in, not the LLM. The common LLM errors were missing drivers (need drivers empty in 4 of 5 LLM notes), missing or invented actions, and wrong or missing caveats.
5. The verifier also has gaps: the audit found false alarms in 4 of 6 runs (2, 3, 4, 6), and it missed false statements in runs 4 and 5.
6. Some failures come partly from our tool handling: the playbook call was refused without a patient ID (runs 1, 6), or its driver list arrived as text and returned only the priority action (runs 3, 4, 5).

## Runner versus raw files

The runner times in `runs.jsonl` are about 3.5 to 12.3 s longer than the log times (299.1, 1241.3, 742.1, 627.5, 994.9 and 548.3 s), so this file uses the log times. Writer, verifier result and tool-call counts agree in all 6 runs. Audit findings about the true drivers and the tool behaviour are the auditor's; they were not re-run here.

## Limitations

- Only 6 notes on 5 patients, one run each, on a CPU laptop. Runs 1 and 2 are the same patient.
- granite3.3:8b was tried once, so this is not a fair comparison of the two models.
- All 5 patients are top-risk adults in "High need + gap risk", so they do not represent all patients.
- The official 200-note result comes from the separate offline rule writer. It is not evidence about these LLMs.
