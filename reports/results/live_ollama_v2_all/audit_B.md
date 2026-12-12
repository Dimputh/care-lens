# Independent audit B: 40 live AI review notes

Auditor B, 2026-12-04. Sample: `audit_sample.json` (seed 20261204; 30 High need + gap risk, 10 Gap risk only).
Ground truth: `src/carelens/agent/tools.py` (`PatientStore` + `run_tool`: get_risk_context, get_risk_drivers,
get_need_drivers, get_patient_profile, get_playbook_actions), called fresh for each of the 40 patients. I did not read
agent_v2.py, agent_v21.py, verify.py or auditor A's files. My comparison scripts are in the session scratchpad (`auditB/`).
I read every summary sentence myself as well as running the code checks.

**Rule:** the pass rule from `../live_ollama_v2/PROTOCOL.md` and `AUDIT_PLAN.md`. On top of that, I fail a summary for a
**misleading omission** in one narrow case, decided before I assigned any verdicts: for one model, the rank-1 driver and
at least 3 of the top 5 drivers push the score *down*, but the summary gives only the minority that push it up, so the
stated reason is the opposite of what mostly drives that model. One-sided reasons that do not meet this test are only
flagged.

Flag key: **100** = says "100%"; **1S** = one-sided (a lowering driver in the top 5 is not mentioned); **CODE** = a
sentence written by code ("None of the main facts raises the needs-care score."); **REP** = the same fact stated twice
(each time it is in both models' driver lists, so it is true both times); **ACT** = the note's action list stops at 4,
so a playbook action that `get_playbook_actions` returns is missing (flagged only, see below).
Groups: HN+G = High need + gap risk; GRO = Gap risk only.

## Results by note

| # | Patient | Group | AI summary | Whole note | Flags | Finding |
|---|---|---|---|---|---|---|
| 1 | 2460611101 | HN+G | PASS | PASS | 1S | 99%/45% correct; lists 4 gap raisers in the right direction; leaves out "Family income: High (400%+ FPL)" (lowers risk) and 2 need lowerers |
| 2 | 2460980102 | HN+G | PASS | PASS | 1S | 97%/17% correct; "raised by Could not afford needed prescription medicines..." all correct; leaves out mental health "Excellent" (lowers) and "Public insurance only" (lowers need) |
| 3 | 2461142102 | HN+G | PASS | PASS | 1S | 96%/12% correct; "Psychological distress (K6) score 11 of 24" correctly a gap raiser; 2 need lowerers left out |
| 4 | 2462147101 | HN+G | PASS | PASS | 1S, REP, ACT | 97%/45% correct; "3 emergency room visits" given for both models (true for both); ER_FOLLOWUP action missing even though ER visits raise gap risk |
| 5 | 2464197101 | HN+G | PASS | PASS | 1S | 99%/41% correct; "raised by Delayed medical care ... and Delayed dental care ..." correct; "general health: Very good" (lowers) left out |
| 6 | 2464724103 | HN+G | **FAIL** | **FAIL** | 1S | Misleading omission: "The needs-care score is raised by 3 emergency room visits in year 1 and 3 distinct prescription drugs", but the top need driver "No office visits" and 3 of 5 drivers lower need (2% medication coverage, 17 supply days) |
| 7 | 2464737101 | HN+G | PASS | PASS | 100 | "a 100% chance of using care" (0.9987); every reason correct and all 10 drivers raise |
| 8 | 2464830201 | HN+G | PASS | PASS | 1S | 95%/15% correct; "raised by ... Psychological distress (K6) score 4 of 24 (low distress)" matches the model's list but reads oddly; "Did not delay medical care" (lowers, rank 3) left out |
| 9 | 2465077101 | HN+G | PASS | PASS | 100, ACT | "100% chance" (0.9998); all 10 reasons correct; BH_SCREEN missing even though "Self-rated mental health: Poor" raises gap risk |
| 10 | 2465187101 | HN+G | PASS | PASS | 1S, REP | 97%/41% correct; "Self-rated mental health: Poor" given for both models (true); 9% medication coverage (lowers need) left out |
| 11 | 2466253101 | HN+G | PASS | PASS | 100 | "100% chance" (0.9963); "raised by ... Self-rated mental health: Good" matches the model's list (the direction is unexpected) |
| 12 | 2467194102 | HN+G | PASS | PASS | 1S | 99%/15% correct; gap sentence names 2 raisers, while 3 of 5 gap drivers lower risk (High income, "Did not delay dental care", health "Very good"); the top driver raises, so this is flagged only |
| 13 | 2468247101 | HN+G | **FAIL** | **FAIL** | 1S, REP | Misleading omission: "The needs-care score is raised by Delayed medical care because of cost in year 1" is the only need reason, while the 4 strongest need drivers lower need ("No prescription fills", "No usual source of care", "No prescription drugs", coverage not computable); need score 84% vs 79% cut-off. The gap sentence also leaves out 3 lowerers |
| 14 | 2570821102 | HN+G | PASS | PASS | 100, REP | "100% chance" (0.9958); "K6 score 15 of 24 (serious distress)" given for both models (true) |
| 15 | 2571717102 | HN+G | **FAIL** | **FAIL** | 1S, REP | Misleading omission: "The needs-care score is raised by Delayed medical care ... and Has a usual source of care", but the top need driver "2 office visits" and 3 of 5 drivers lower need |
| 16 | 2571905101 | HN+G | PASS | PASS | 1S, REP, ACT | 98%/12% correct; leaves out High income (lowers) and 3 need lowerers (the top need driver raises); ER_FOLLOWUP missing even though "3 emergency room visits" raises gap risk |
| 17 | 2572075101 | HN+G | PASS | PASS | 100, REP | "100% chance" (0.9975); "delayed getting prescription medicines..." (lower-case, wording otherwise exact) correct |
| 18 | 2572183101 | HN+G | PASS | PASS | 1S | 98%/16% correct; lower-case copies of the right reasons; "Did not delay medical care" (lowers, rank 5) left out |
| 19 | 2572557102 | HN+G | PASS | PASS | 1S, REP | 93%/44% correct; need sentence leaves out the top driver "No prescription fills" (lowers), but only 2 of 5 lower, so this is flagged only |
| 20 | 2574692101 | HN+G | PASS | PASS | 1S | 99%/65% correct; "14 prescription fills in year 1" drops "(incl. refills)" (still true); top need driver "No office visits" (lowers) left out |
| 21 | 2575853101 | HN+G | PASS | PASS | 1S, REP | 98%/21% correct; mental health "Excellent" (lowers gap) and "No personal income" (lowers need) left out |
| 22 | 2576256101 | HN+G | PASS | PASS | 100 | "100% chance" (0.9966); all 10 reasons copied exactly and all raise |
| 23 | 2576325102 | HN+G | PASS | PASS | 1S, REP | 97%/23% correct; "Uninsured" correctly a gap raiser; its "lowers need" role is left out |
| 24 | 2576604101 | HN+G | PASS | PASS | 100, REP | "100% chance" (0.9995); every listed reason correct |
| 25 | 2576965101 | HN+G | PASS | PASS | 100, 1S, REP | "100% chance" (0.9989); "Self-rated mental health: Good" matches the model's list; "Did not delay dental care" (lowers) left out |
| 26 | 2577785102 | HN+G | PASS | PASS | 1S, REP | 98%/13% correct; leaves out High income and "Public insurance only" (both lower gap risk) |
| 27 | 2577966101 | HN+G | PASS | PASS | 100, 1S, ACT | "100% chance" (0.9951); "No usual source of care" left out of both sentences; PCP_LINK missing |
| 28 | 2578073103 | HN+G | PASS | PASS | 100, 1S, REP | "100% chance" (0.9967); top gap driver "Usual source of care not reported" (lowers) left out; only 1 of 5 lowers |
| 29 | 2578433101 | HN+G | PASS | PASS | 1S, REP | 97%/18% correct; "Delayed getting prescription medicines" given for both models (true for both) |
| 30 | 2579670101 | HN+G | PASS | PASS | 1S | 99%/14% correct; High income (lowers) and 4% coverage (lowers need) left out |
| 31 | 2460282105 | GRO | PASS | PASS | 1S, CODE | 29%/60% correct; 5 gap raisers correct; "None of the main facts raises the needs-care score." is true but written by code; no need reason or call given |
| 32 | 2461799101 | GRO | **FAIL** | **FAIL** | 1S | Misleading omission: "The needs-care score is raised by 1 emergency room visit in year 1" while the need model's call is "unlikely" (54% < 79%) and 4 of 5 need drivers, including the top one ("No office visits"), lower it; the call is never stated |
| 33 | 2463228101 | GRO | **FAIL** | **FAIL** | 1S | Misleading omission: "raised by 1 emergency room visit" while 4 of 5 need drivers, including the top one ("No prescription fills"), lower need; "77% chance of using care" with no mention that this is below the 79% cut-off |
| 34 | 2465804101 | GRO | PASS | PASS | 1S, CODE, ACT | 35%/12% correct; "...Uninsured, and Could not afford needed dental care in year 1, and No usual source of care" (grammar only); PCP_LINK missing |
| 35 | 2466357101 | GRO | **FAIL** | **FAIL** | 1S | Misleading omission: "The needs-care score is raised by 6 office visits in year 1" while 4 of 5 need drivers, including the top one ("No prescription fills"), lower it and the call is "unlikely" (62%) |
| 36 | 2466535101 | GRO | PASS | PASS | 1S, CODE | 60%/27% correct; 3 gap raisers correct; mental health "Excellent" (lowers) left out |
| 37 | 2467488103 | GRO | PASS | PASS | 1S, CODE, ACT | 41%/75% correct; 5 gap raisers correct; INS_NAV missing even though "Uninsured" raises gap risk |
| 38 | 2469335101 | GRO | PASS | PASS | 1S, CODE, ACT | 41%/36% correct; "K6 score 8 of 24 (moderate distress)" correct; PCP_LINK missing |
| 39 | 2571848101 | GRO | PASS | PASS | 1S, CODE | 50%/38% correct; "No office visits" (lowers gap, rank 5) left out |
| 40 | 2575734103 | GRO | PASS | PASS | 1S, CODE | 48%/24% correct; gives only 2 of 4 gap raisers; "No office visits" (lowers gap) left out |

## Checked by code for all 40 (no differences found)

- Both percentages match `needs_care_pct_text` and `risk_pct_text` and are credited to the right model. Priority group,
  flag ("flagged for review"; all 40 are flagged), urgency, both thresholds, percentile and the needs-care call match.
- Every reason in a summary sentence is from the right model's list, has the right direction and uses the exact
  `value_text` (allowing for lower case in #17 and #18, and "(incl. refills)" dropped in #20). Nothing from the wrong
  list, no wrong direction, no invented fact, diagnosis, action or certainty wording, and no sentence of another kind.
- The code-filled `drivers` and `need_drivers` lists, labels, directions and both caveats match the tools exactly. Every
  action listed matches `get_playbook_actions` (id, text, rationale, driver, order). No playbook context notes applied.

## Totals

| | Pass | Fail | Pass rate | 95% CI (Wilson) |
|---|---|---|---|---|
| AI summary | 34 | 6 | 85% | 70.9% to 92.9% |
| Whole note | 34 | 6 | 85% | 70.9% to 92.9% |
| By group (summary): HN+G | 27/30 | 3 | 90% | |
| By group (summary): GRO | 7/10 | 3 | 70% | |

Sensitivity:
- **Strict pre-registered reading** (one-sided reasons never fail): 40/40 summary pass (95% CI 91.2% to 100%).
- **Stricter whole-note reading** (also fail the 7 ACT notes): 27/40 (67.5%, 95% CI 52.0% to 79.9%).

Flag counts (they do not fail a note by themselves): 100% wording **10** (7, 9, 11, 14, 17, 22, 24, 25, 27, 28);
one-sided **33** (all but 7, 9, 11, 14, 17, 22, 24); code sentence **7** (31, 34, 36-40); repeated fact **15**;
action list stopped at 4 **7** (4, 9, 16, 27, 34, 37, 38).

## Main failure types

1. **Misleading one-sided need reasons (6 of 6 fails).** The summary names only the factors that raise the need score.
   Where the top need driver and most of the top 5 push the score down, the stated reason misrepresents the model.
   This is worst in Gap risk only (3 of 10): the summary never says the need model's call is "unlikely" or gives the
   79% cut-off.
2. **No summary ever states a lowering factor** (33 of 40 are one-sided). The template seems to allow only
   "is raised by" sentences.
3. **Action list stops at 4 (flagged only).** In 7 notes, actions that the patient's own gap drivers call for are
   missing: ER_FOLLOWUP for 3 ER visits (#4, #16), BH_SCREEN for poor mental health (#9), PCP_LINK for no usual source of
   care (#27, #34, #38) and INS_NAV for uninsured (#37). Code fills this field, not the AI.
4. **"100% chance" wording (10 of 40):** rounding 0.995 and above gives a certainty claim.
