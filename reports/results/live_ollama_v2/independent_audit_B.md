# Independent audit B: live AI notes, version 2 (ranks 1-10)

| Rank | Patient | AI attempts | Checker | AI summary (audit) | Whole note (audit) | Both pass | Main finding |
|---|---|---|---|---|---|---|---|
| 1 | 2466389102 | 1 | pass | PASS | PASS | yes | True; omits that the strongest needs-care driver lowers the score |
| 2 | 2461213101 | 3 | FAIL | **FAIL** | **FAIL** | **no** | Two false needs-care reasons; all three true ones omitted |
| 3 | 2460920101 | 1 | pass | PASS | PASS | yes | True; 0.9982 printed as "100%" |
| 4 | 2571030101 | 1 | pass | PASS | PASS | yes | True; 0.9977 printed as "100%" |
| 5 | 2572488101 | 1 | pass | PASS | PASS | yes | All ten reasons correct; 0.9988 printed as "100%" |
| 6 | 2466447101 | 1 | pass | PASS | PASS | yes | All ten reasons correct; 0.9999 printed as "100%" |
| 7 | 2465165101 | 1 | pass | PASS | PASS | yes | True; three lowering factors omitted from summary |
| 8 | 2579642101 | 1 | pass | PASS | PASS | yes | True; one lowering factor omitted from summary |
| 9 | 2460845102 | 2 | pass | PASS (borderline) | PASS (borderline) | yes | Skips needs-care drivers 2, 3, 4 and the K6 care-gap driver; no behavioral-health action; 0.9997 printed as "100%" |
| 10 | 2462114102 | 1 | pass | PASS | PASS | yes | True; three lowering factors omitted from summary |

**Totals:** AI summary 9/10; whole note 9/10; checker 9/10; both 9/10 (working target 8/10: met). Accepted on the first attempt: 8/10.
Ranks 6-10 (not used in version 1): 5/5, one borderline. Ranks 1-5: 4/5.

**Method.** Own comparison script against the ground-truth tools (`run_tool`), then every sentence read by hand. `agent_v2.py`,
`verify.py` and audit A were not read. The checker results stored in the note files and `run.log` were seen, so this audit was not blind
to the checker. Source hashes match PROTOCOL.md; the ten patients are confirmed as the top ten of their group.

## Evidence

**Rank 2, FAIL.** "The needs-care score is raised by Could not afford needed prescription medicines in year 1 and Delayed getting
prescription medicines because of cost in year 1." Neither is in this patient's needs-care list; both belong to the care-gap list.
The true raising reasons are all missing: "Depression screen (PHQ-2) score 4 of 6 (positive screen)", "Psychological distress (K6)
score 15 of 24 (serious distress)", "Self-rated mental health: Poor". The code-filled need_drivers are correct, so the note contradicts itself.
Attempt 1 named the right reasons ("Depression screen (PHQ-2) score 4 of 6, Psychological distress (K6) score 15 of 24, and Self-rated
mental health: Poor") but was rejected for dropping the bracketed words; both retries were false. The rejection loop made this note worse.

**Rank 9, borderline.** "The needs-care score is raised by 82 office visits in year 1, Depression screen (PHQ-2) score 6 of 6 (positive
screen)." True, right direction, but it drops drivers 2, 3 and 4 (84 fills, 13 drugs, 64% supply; contributions 1.21, 0.58, 0.54) for
driver 5 (0.44). They are in need_drivers, so the whole note is not false. "Required reasons" is undefined in the protocol; if it means
strongest first, rank 9 fails and the total is 8/10. Attempt 1 made the rank 2 error (a care-gap reason in the needs-care sentence).

**Percentages, group, flag (all 10).** Every percentage equals the tool text and is credited to the right model; group and flag are right.
Example, rank 1: "the needs-care model estimates a 89% ... the care-gap model estimates a 93%" = 0.8909 and 0.9297.

**"100%" (ranks 3, 4, 5, 6, 9).** Correctly rounded and the same as the tool text, so not an AI invention, but "a 100% chance" reads as
certainty. If the certainty rule were applied to the wording alone, these five would fail (4/10 both). "More than 99%" would fix it.

**One-sided summaries (ranks 1, 2, 7, 8, 10).** The AI was given raising facts only. Rank 1's strongest needs-care driver is "No office
visits in year 1" (-0.96, lowers need); the summary names no lowering driver. They are in need_drivers, so not scored as failures.

**Omitted raising reasons.** Care-gap: rank 1 omits dental delay; ranks 2, 3, 4 omit "Uninsured"; rank 9 omits K6 (the weakest of five each
time). Needs-care: rank 4 omits its two weakest.

**Code-filled fields (all 10).** Scores, thresholds, percentile, calls, drivers (feature, label, text, direction, order), urgency ("high")
and caveats match. Every action shown is a real playbook action with the right rationale and driver; none invented. But only
four are shown, so 8 of 10 notes drop a triggered action (1, 5, 7 DENTAL_REFER; 2, 3, 4, 10 INS_NAV; 9 BH_SCREEN). Rank 9 reports K6 21 of 24
and PHQ-2 6 of 6 with no behavioral-health action; rank 10 is told "Uninsured" raises the score with no insurance navigation. Code
design, not AI error; not failed because the protocol does not require every triggered action.

**Invention, diagnosis, certainty.** No diagnosis or invented fact or action in the nine passing summaries. "(serious distress)" and
"(positive screen)" are tool text about screens.

## Readability (not scored)

- "a 89%" in ranks 1, 7, 8, 10 (should be "an 89%").
- Facts pasted mid-sentence with capitals: "raised by Delayed medical care because of cost in year 1".
- Missing "and" before the last item in ranks 6, 8, 9.
- Every summary uses one template; "flagged for review" does not say that the care-gap model raised the flag (cut-off 11.3%).

## Fair criticisms of the test design

1. **Little AI work is tested.** The AI copies supplied, pre-formatted facts into a three-sentence template that code could fill. 9/10
   measures copying, not reasoning or agent behaviour, is not comparable with version 1, and the one hard copy still failed.
2. **Gate and grade overlap.** The checker and the audit share the same ground truth and similar rules, so their agreement is partly by construction.
3. **Narrow sample.** The ten highest care-gap risks of 1,677 in one group: all flagged, all high urgency, the same leading care-gap reason,
   near-identical care-gap sentences. No unflagged, medium-urgency or other-group patients, so nothing generalises to them.
4. **Small n.** The exact 95% interval for 9/10 is about 55% to 99.7%. Five patients are version 1 patients. One model, one seed, one run each.
5. **Rules left open.** "Required reasons" is not defined, nor is misleading omission. The 8/10 target was set after 14/15 in development.
   Attempts rose from 2 to 3 (no effect here: rank 9 passed on attempt 2, rank 2 failed all three).
6. **AI auditors.** No clinician judged usefulness and no agreement with a human rater was measured.
7. **"True" means faithful to the models.** Ranks 1, 6 and 9 had no recorded year-2 care gap despite 93%, 89% and 89% (too few to judge
   calibration). "High need" means predicted use of care, a proxy for need.
8. **One-sided prompt.** Only raising facts were supplied, so balance cannot be tested.
9. **Failed note is still stored.** Rank 2's false summary is kept with the AI label and passed = false; any display must block it.
