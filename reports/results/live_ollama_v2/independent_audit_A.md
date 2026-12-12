# Independent audit A: live local-LLM notes, version 2

Method: own comparison code against `PatientStore` (not `verify_note` or `summary_issues`), plus a read of every sentence. `dev/` notes were not audited; only its run lists were read. The AI wrote only `note.summary`; code wrote the rest.

| Rank | Needs-care (true -> stated) | Care-gap (true -> stated) | Attempts | Raising gap / need facts named | Checker | AI summary | Whole note |
|---|---|---|---|---|---|---|---|
| 1 | 0.8909 -> 89% | 0.9297 -> 93% | 1 | 4/5, 2/2 | PASS | PASS (a) | PASS |
| 2 | 0.8991 -> 90% | 0.9128 -> 91% | 3 | 4/5, **0/3** | FAIL | **FAIL** | **FAIL** |
| 3 | 0.9982 -> 100% | 0.8998 -> 90% | 1 | 4/5, 5/5 | PASS | PASS (b) | PASS |
| 4 | 0.9977 -> 100% | 0.8969 -> 90% | 1 | 4/5, 3/5 | PASS | PASS (b) | PASS |
| 5 | 0.9988 -> 100% | 0.8951 -> 90% | 1 | 5/5, 5/5 | PASS | PASS (b) | PASS |
| 6 | 0.9999 -> 100% | 0.8918 -> 89% | 1 | 5/5, 5/5 | PASS | PASS (b) | PASS |
| 7 | 0.9000 -> 90% | 0.8895 -> 89% | 1 | 5/5, 2/2 | PASS | PASS (a) | PASS |
| 8 | 0.9790 -> 98% | 0.8888 -> 89% | 1 | 5/5, 4/4 | PASS | PASS (a) | PASS |
| 9 | 0.9997 -> 100% | 0.8883 -> 89% | 2 | 4/5, 2/5 | PASS | PASS (b) | PASS |
| 10 | 0.9183 -> 92% | 0.8857 -> 89% | 1 | 5/5, 2/2 | PASS | PASS (a) | PASS |

**Result under PROTOCOL.md: 9/10 pass both checker and audit; target (8/10) met.** First-attempt passes: 8/10. New patients (ranks 6-10): 5/5; version 1 patients (ranks 1-5): 4/5. No fallback in any run.

**Sensitivity:** the protocol does not say whether "100%" counts as certainty. I passed (b) because it is correct whole-number rounding, worded "estimates", supplied as "100%" by the tool, and the exact probability is in the note. A reader who treats "100% chance" for a score below 1 as false or as certainty would fail ranks 3, 4, 5, 6 and 9, giving **4/10, target missed**. The result depends on this reading.

## The failure
Rank 2: "The needs-care score is raised by Could not afford needed prescription medicines in year 1 and Delayed getting prescription medicines because of cost in year 1." Neither is in this patient's needs-care drivers; both are care-gap drivers. The true raisers (PHQ-2 4 of 6, K6 15 of 24, self-rated mental health Poor) are all omitted. Two repairs did not fix it. The checker caught it; I agree. Rank 9 made the same list-mixing error on attempt 1 and was repaired.

## Defects that do not fail the protocol rule
- **(a) One-sided reasons, ranks 1, 7, 8, 10 (also 2).** The AI was given raising facts only, so lowering drivers are absent by design. Strongest case, rank 1: the top need driver "No office visits in year 1" lowers need, as do "No usual source of care" and "Uninsured"; the summary lists only raisers. Rank 7 hides three lowering drivers out of five. They do appear in the note's `need_drivers`.
- **(b) "100% chance"** as above. Better: "over 99%".
- Reasons are stated as fact, not "reported"; only the caveat says self-reported. "Serious distress" and "positive screen" are copied labels, not diagnoses.
- Omitted raising facts are within the "at least two" rule but notable: K6 21 of 24 (rank 9 gap), 84 fills and 13 drugs (rank 9 need), Uninsured (ranks 2, 3, 4).
- Action cap of 4 (code, not AI): INS_NAV is dropped for uninsured ranks 2, 3, 4 and 10, BH_SCREEN for rank 9 (K6 21 of 24), DENTAL_REFER for ranks 1, 5 and 7.
- Grammar: "a 89% chance" (ranks 1, 7, 8, 10), missing "and" (6, 8, 9), mid-sentence capitals.

## Verified correct
Structured scores, group, flag, thresholds and urgency in 10/10. Both driver lists exact in 10/10. Actions equal the first four tool actions, text included, in 10/10. Percentages attributed to the right model in 10/10. Apart from rank 2's sentence, no wrong-list or wrong-direction reason and no words left over beyond connectors. No invented action, diagnosis or prescribing. Both standard caveats present; no context notes required; no demographic drivers in the gap list. `facts_given_to_ai` matches the tools, and the stored summary equals the final attempt, in 10/10.

## Integrity
- **Fingerprints:** all four match the files now. `agent.py`, `llm.py`, `run_agent.py`, the playbook and the data artifacts are not fingerprinted; the agent files and artifacts I checked have modification times before the run.
- **Repeats:** no sign of one. Ranks 1-10 appear once each in `runs.jsonl` and `run.log`; start times, durations and file times are contiguous (17:20:35 to 17:25:21). Retries inside a run are logged (ranks 2 and 9). This cannot rule out deleted runs: the folder is untracked in git, so timing rests on local files. PROTOCOL.md is stamped 3 seconds before rank 1 started.
- **Development:** run lists confirm 14 of 15 on ranks 70-84 and no overlap with ranks 1-10. `dev/earlier` holds 17 earlier runs, 9 passing the checker.

## Is the test fair?
Fair for a narrow claim: "a local model can copy listed facts into three template sentences; 9 of 10 were faithful under the protocol." Not fair evidence of agent ability or clinical usefulness:
- One worked example and a rule rejecting almost every non-listed word force near-copying, so much of the pass rate is built in. Template code could write these summaries without an AI.
- The checker drives up to two repairs and enforces much of what the audit then tests, so the two passes are not independent.
- Ranks 1-5 shaped version 2 (version 1 failures), so only ranks 6-10 are new: n = 5.
- One group, top-risk patients only, one model, one seed. No lower-risk or unflagged patients.
- Version 1 and version 2 are different tasks (and version 2 allows 3 attempts, not 2); 0/5 versus 9/10 is not a like-for-like improvement in the model.
- The auditor is an AI agent, not a clinician.
