# Independent audit A: 40 live AI review notes (full run, version 2 / 2.1)

Auditor A, 2026-12-04. Sample: `audit_sample.json` (seed 20261204; 30 High need + gap risk, 10 Gap risk only).
Rule: `../live_ollama_v2/PROTOCOL.md` + `AUDIT_PLAN.md`. Ground truth: `src/carelens/agent/tools.py` (`PatientStore` +
`run_tool`: get_risk_context, get_risk_drivers, get_need_drivers, get_patient_profile, get_playbook_actions with all five
care-gap driver features). Before these verdicts were final I did not open agent_v2.py, agent_v21.py, verify.py or any
other audit. I did not run Ollama and changed no notes, source files or git state.

Method: (1) my own script compared every code-filled field (both probabilities, call, thresholds, flag, percentile,
group, urgency, both driver lists in order with value text and direction, actions, caveats, context notes) with the tool
output; (2) a second script split each summary into its sentences and matched every named reason to the right driver list
and direction, with any text left over reported; (3) I read all 120 summary sentences myself against the driver tables.
Each note had exactly one record. All 40 were `attempts=1` and passed the checker; 38 were written by v2.1 and 2 by v2
(2464737101, 2576256101).

Abbreviations. Group: HN+G = High need + gap risk, GRO = Gap risk only. Flags (recorded only, none fails a note by itself):
**100** = says "100%"; **1S** = one-sided (a lowering driver in a top-5 list is not mentioned); **CS** = code-written
sentence ("None of the main facts..."); **RP** = repeated fact (the same fact named in both sentences; in all 15 cases the
fact really is on both lists). Other notes I recorded: **OR** = a risk-raising driver left out of the summary; **ACT** =
the note lacks an action that get_playbook_actions returns.

## Verdict rule used
- **Summary FAIL**: a wrong percentage or a percentage credited to the wrong model, a wrong group or flag, a named reason
  that is not on that model's list or has the wrong direction, an invented fact, action, diagnosis or certainty, or a
  left-out rank-1 raising driver. Leaving out lower-ranked raising drivers is recorded as OR, not failed: the summary
  never claims to be complete, and the note's driver fields list all five.
- **Whole-note FAIL**: a summary FAIL, or any code-filled field that differs from the tools, a missing caveat, or a
  **misleading omission**. I counted a missing playbook action as a misleading omission when tools.py returns it for a
  driver that the note itself lists (ACT). That is my judgment call. The protocol does not say outright that all actions
  must appear (see "Lenient reading").

## Results table

| # | Patient id | Group | AI summary | Whole note | Flags | One-line finding (quote) |
|---|---|---|---|---|---|---|
| 1 | 2460611101 | HN+G | PASS | PASS | 1S (POVCATY1 high income, IPDISY1, RX_COVER_Y1) | 99% and 45% correct; 4 gap and 3 need reasons correct: "raised by ... Could not afford needed medical care in year 1". Need-driver field says "Medication coverage not computable (no fills ...)" for a patient with 21 fills (data artifact, true to tools) |
| 2 | 2460980102 | HN+G | PASS | PASS | 1S (MNHLTH2, INSCOVY1, OPTOTVY1); OR POVCATY1 | "Medication supply covered 92% of the year per drug" correctly given as a needs-care reason |
| 3 | 2461142102 | HN+G | PASS | PASS | 1S (RX_COVER_Y1, OBTOTVY1); OR POVCATY1 | "Psychological distress (K6) score 11 of 24 (moderate distress)" correctly given as a care-gap reason |
| 4 | 2462147101 | HN+G | PASS | **FAIL** | 1S (OBTOTVY1); RP ERTOTY1; OR MNHLTH2; **ACT ER_FOLLOWUP** | Summary names "3 emergency room visits in year 1" as a care-gap reason, but the action list drops ER_FOLLOWUP, which tools.py returns for that driver |
| 5 | 2464197101 | HN+G | PASS | PASS | 1S (ADGENH2, RX_COVER_Y1); OR POVCATY1 | All reasons correct: "Delayed medical care ... and Delayed dental care ... and Could not afford needed dental care" |
| 6 | 2464724103 | HN+G | PASS | PASS | 1S strong (top need driver OBTOTVY1 "No office visits", -0.955; RX_COVER_Y1; RX_DAYSUP_Y1) | "The needs-care score is raised by 3 emergency room visits in year 1 and 3 distinct prescription drugs in year 1": true, but the largest need driver pushes the score down and is not mentioned |
| 7 | 2464737101 | HN+G | PASS | PASS | 100 | "estimates a 100% chance of using care next year" (probability rounds to 100%); all 10 reasons correct (v2 note) |
| 8 | 2464830201 | HN+G | PASS | PASS | 1S (DLAYCA2 "Did not delay", RX_COVER_Y1, INSCOVY1, OPTOTVY1); OR OBTOTVY1 (gap) | "Psychological distress (K6) score 4 of 24 (low distress)" given as raising care-gap risk: true for the model but reads as contradictory |
| 9 | 2465077101 | HN+G | PASS | **FAIL** | 100; **ACT BH_SCREEN** | Summary names "Self-rated mental health: Poor" as a care-gap reason, but the action list drops BH_SCREEN, which tools.py returns for MNHLTH2 |
| 10 | 2465187101 | HN+G | PASS | PASS | 1S (RX_COVER_Y1); RP MNHLTH2; OR RTHLTH2 | "Self-rated mental health: Poor" correctly given in both lists (raises risk and raises need) |
| 11 | 2466253101 | HN+G | PASS | PASS | 100; OR RTHLTH2 | "raised by ... Self-rated mental health: Good": true (+0.112) but reads oddly to a clinician |
| 12 | 2467194102 | HN+G | PASS | PASS | 1S (POVCATY1 high income at rank 2, DLAYDN2, ADGENH2); OR DLAYCA2 (need) | "raised by Delayed medical care ... and Psychological distress (K6) score 7 of 24" is correct |
| 13 | 2468247101 | HN+G | PASS | PASS | 1S severe (need ranks 1-4 all lower: no fills, no usual source of care, no drugs, RX_COVER_Y1; gap POVCATY1, DLAYDN2, ADGENH2); RP DLAYCA2 | "The needs-care score is raised by Delayed medical care because of cost in year 1.": the only raising need driver, rank 5; the four larger drivers all lower the score |
| 14 | 2570821102 | HN+G | PASS | PASS | 100; RP K6SUM2; OR MNHLTH2 | "Psychological distress (K6) score 15 of 24 (serious distress)" correctly given in both lists |
| 15 | 2571717102 | HN+G | PASS | PASS | 1S (K6SUM2, top need driver OBTOTVY1, RX_COVER_Y1, OPTOTVY1); RP DLAYCA2; OR MNHLTH2, POVCATY1 | "The needs-care score is raised by Delayed medical care ... and Has a usual source of care.": both true, but the top need driver (lowers) is left out |
| 16 | 2571905101 | HN+G | PASS | **FAIL** | 1S (POVCATY1, RX_COVER_Y1, RX_DAYSUP_Y1, INSCOVY1); RP ERTOTY1; **ACT ER_FOLLOWUP** | Summary names "3 emergency room visits in year 1", but ER_FOLLOWUP is dropped from the actions |
| 17 | 2572075101 | HN+G | PASS | PASS | 100; RP OBTOTVY1; OR K6SUM2, POVCATY1, RX_DRUGS_Y1, MNHLTH2 | "raised by delayed getting prescription medicines ..., 68 office visits in year 1, and Self-rated mental health: Fair" is correct (lower-case start is grammar only) |
| 18 | 2572183101 | HN+G | PASS | PASS | 1S (DLAYCA2 "Did not delay"); OR MNHLTH2, RX_DAYSUP_Y1, OBTOTVY1 | "medication supply covered 58% of the year per drug" is a correct needs-care reason |
| 19 | 2572557102 | HN+G | PASS | PASS | 1S (top need driver RXTOTY1 "No prescription fills", RX_DRUGS_Y1); RP MNHLTH2, K6SUM2; OR PHQ22 (gap) | "needs-care score is raised by Depression screen (PHQ-2) score 6 of 6 (positive screen), ..." is correct |
| 20 | 2574692101 | HN+G | PASS | PASS | 1S strong (top need driver OBTOTVY1 "No office visits", -0.955); OR K6SUM2 16/24 | The summary leaves out "Psychological distress (K6) score 16 of 24 (serious distress)" (gap rank 4), although BH_SCREEN is anchored on it; "14 prescription fills in year 1" drops "(incl. refills)" (still true) |
| 21 | 2575853101 | HN+G | PASS | PASS | 1S (MNHLTH2, TTLPY1X, RX_COVER_Y1); RP OBTOTVY1; OR RTHLTH2 | "21 office visits in year 1" correctly given in both lists |
| 22 | 2576256101 | HN+G | PASS | PASS | 100 | All 10 reasons correct; no lowering drivers (v2 note) |
| 23 | 2576325102 | HN+G | PASS | PASS | 1S (INSCOVY1 "Uninsured" lowers need, POVCATY1); RP DLAYCA2, OBTOTVY1; OR MNHLTH2 | "Uninsured, Family income: Low (125-199% FPL)" correctly given as care-gap reasons |
| 24 | 2576604101 | HN+G | PASS | PASS | 100; RP ERTOTY1, OBTOTVY1 | All 10 named reasons correct: "Self-rated mental health: Fair, 3 emergency room visits ..." |
| 25 | 2576965101 | HN+G | PASS | PASS | 100; 1S (DLAYDN2); RP ERTOTY1 | "Self-rated mental health: Good, and Family income: Middle (200-399% FPL)" raise the care-gap score: true for the model |
| 26 | 2577785102 | HN+G | PASS | PASS | 1S (POVCATY1, INSCOVY1, IPDISY1 "1 hospital stay" lowers need, RX_COVER_Y1); RP ERTOTY1 | Correct: "Delayed medical care ..., Delayed dental care ... and 1 emergency room visit in year 1" |
| 27 | 2577966101 | HN+G | PASS | **FAIL** | 100; 1S (HAVEUS2 need); OR HAVEUS2 (gap); **ACT PCP_LINK** | The driver field lists "No usual source of care" (raises risk), but PCP_LINK is dropped from the actions and the summary does not mention it |
| 28 | 2578073103 | HN+G | PASS | PASS | 100; 1S strong (gap rank-1 HAVEUS2 "Usual source of care not reported" lowers, -0.323); RP OBTOTVY1; OR ADGENH2, OPTOTVY1 | "The care-gap score is raised by Self-rated mental health: Fair, 37 office visits ...": true, but the largest gap driver (lowers) is left out |
| 29 | 2578433101 | HN+G | PASS | PASS | 1S (DLAYCA2, RX_COVER_Y1); RP DLAYPM2; OR MNHLTH2, POVCATY1 | Correct: "Could not afford needed prescription medicines ... and Delayed getting prescription medicines ..." |
| 30 | 2579670101 | HN+G | PASS | PASS | 1S (POVCATY1 high income, RX_COVER_Y1) | All 8 named reasons correct |
| 31 | 2460282105 | GRO | PASS | PASS | CS; 1S (all 5 need drivers lower) | "None of the main facts raises the needs-care score." is true (all 5 lower); the call "unlikely to need care" is not stated in the summary |
| 32 | 2461799101 | GRO | PASS | PASS | 1S (need ranks 1-4 lower); OR POVCATY1 | "The needs-care score is raised by 1 emergency room visit in year 1.": the only raiser, rank 5; the call is not stated |
| 33 | 2463228101 | GRO | PASS | PASS | 1S (need ranks 1-3 and 5 lower); OR ADGENH2 | "77% chance of using care" sits just under the 79% cut-off, and the summary never says "unlikely to need care" |
| 34 | 2465804101 | GRO | PASS | **FAIL** | CS; 1S; **ACT PCP_LINK** | Summary names "No usual source of care", but PCP_LINK is dropped; grammar: "Uninsured, and Could not afford ..., and No usual source of care" |
| 35 | 2466357101 | GRO | PASS | PASS | 1S (RXTOTY1, HAVEUS2, RX_DRUGS_Y1, INSCOVY1) | "The needs-care score is raised by 6 office visits in year 1." is correct |
| 36 | 2466535101 | GRO | PASS | PASS | CS; 1S; OR POVCATY1 | "raised by Delayed medical care ..., Uninsured and No usual source of care" is correct |
| 37 | 2467488103 | GRO | PASS | **FAIL** | CS; 1S; **ACT INS_NAV** | Summary names "Uninsured", but the note has no insurance-navigation action (tools.py returns INS_NAV for INSCOVY1=3) |
| 38 | 2469335101 | GRO | PASS | **FAIL** | CS; 1S; OR POVCATY1; **ACT PCP_LINK** | Summary names "No usual source of care", but PCP_LINK is dropped |
| 39 | 2571848101 | GRO | PASS | PASS | CS; 1S (OBTOTVY1 gap and all need) | "raised by Delayed medical care ..., Delayed dental care ..., Could not afford needed dental care ..., and No usual source of care" is correct |
| 40 | 2575734103 | GRO | PASS | PASS | CS; 1S (OBTOTVY1 gap and all need); OR MNHLTH2, POVCATY1 | "raised by Delayed medical care because of cost in year 1 and Uninsured.": names only 2 of the 4 raising gap drivers |

## Totals

| Measure | High need + gap risk (30) | Gap risk only (10) | All 40 | 95% interval (Wilson; Clopper-Pearson) |
|---|---|---|---|---|
| AI summary PASS | 30 | 10 | **40/40 (100%)** | 91.2-100%; 91.2-100% |
| Whole note PASS (strict, ACT = fail) | 26 | 7 | **33/40 (82.5%)** | 68.1-91.3%; 67.2-92.7% |
| Whole note PASS (lenient, action cap accepted) | 30 | 10 | 40/40 | 91.2-100% |

| Flag | Notes |
|---|---|
| Says "100%" | 10 (2464737101, 2465077101, 2466253101, 2570821102, 2572075101, 2576256101, 2576604101, 2576965101, 2577966101, 2578073103) |
| One-sided (a lowering top-5 driver is never mentioned) | 33 of 40. The summary format has no slot for lowering reasons, so this happens whenever such a driver exists; serious cases are 2464724103, 2468247101, 2574692101, 2578073103 (a rank-1 lowering driver left out) |
| Code-written sentence ("None of the main facts ...") | 7 (all Gap risk only: 2460282105, 2465804101, 2466535101, 2467488103, 2469335101, 2571848101, 2575734103); true in all 7 |
| Repeated fact (named in both sentences) | 15; all 15 are on both models' lists, so none is wrong |
| Risk-raising driver left out of the summary (OR) | 24; most often POVCATY1 (income) and MNHLTH2/K6SUM2 (mental health) |
| Action dropped (ACT) | 7 |

Checks with zero errors across all 40: both percentages and which model each belongs to; priority group; flag; needs-care
call field; thresholds; percentile; urgency; both driver lists (feature, value text, direction, order); both caveats;
context notes (none needed for any of the 40); no named reason from the wrong list or with the wrong direction; no text
in a reason sentence that does not match a tool value; no diagnosis words, invented actions or invented facts in any
summary.

## Main failure types
1. **Action list cut to the group action plus 3 driver actions (7 notes, every whole-note failure).** When the tools
   return 4 driver actions, the 4th is dropped. In 6 of the 7 the summary itself names the matching reason
   ("Uninsured", "No usual source of care", "3 emergency room visits", "Self-rated mental health: Poor"), so the note
   names a barrier and then gives no action for it. This is code, not the AI.
2. **One-sided summaries (33 notes, recorded only).** The fixed format "X score is raised by ..." never states a lowering
   factor. In 4 notes the largest driver of a score is a lowering one, so the summary explains a score with its smallest
   inputs (e.g. 2468247101).
3. **Leaving out lower-ranked raising drivers (24 notes, recorded only)**, especially mental-health drivers that anchor a
   BH_SCREEN action (e.g. 2574692101, K6 16/24 serious distress).
4. **Certainty wording**: "100% chance of using care next year" in 10 notes. This comes from rounding but reads as
   certainty.
5. **Gap risk only notes never state the needs-care call** ("unlikely to need care"), even at 77% against a 79% cut-off
   (2463228101).

## Lenient reading
If dropping actions beyond 3 driver actions is a documented design choice, which I could not check without opening the
agent code, the whole-note pass rate is 40/40. The AI-summary result is 40/40 under either reading.
