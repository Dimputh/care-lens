# Full live run: audit result (40 random live AI notes from the review list)

Plan and sample: AUDIT_PLAN.md, audit_sample.json (fixed before the audit). Details: audit_A.md, audit_B.md. Both auditors
are separate AI agents that checked the same 40 notes against tools.py without seeing each other's work. No human or
clinician reviewed the notes.

| Rule | Auditor A | Auditor B |
|---|---|---|
| Written pass rule (PROTOCOL.md), AI summary | **40/40** (95% CI 91-100%) | **40/40** (91-100%) |
| Stricter: one-sided need reasons fail | not applied | 34/40 (85%, 71-93%) |
| Stricter: a tool action missing from the note fails (code limit) | 33/40 (82.5%, 68-91%) | 27/40 with both strict rules (67.5%, 52-80%) |

Both auditors: no wrong percentage, model, group, flag, reason or direction; nothing invented; drivers, urgency and
caveats correct in all 40.

## Weak points (both auditors)
- One-sided: the AI is given only facts that raise a score, so 33 of 40 summaries leave out a top factor that lowers it.
- "100%" chance in 10 of 40 (rounding of e.g. 0.998).
- Actions stop at 4, so 7 of 40 notes miss a relevant action (ER follow-up, primary care link, insurance, mental health).
  This is the code, not the AI, and the checker does not catch it.
- "Gap risk only" summaries do not state the "unlikely to need care" call. 7 of 40 summaries have a sentence written by code.
- Some model reasons look odd to a clinician (e.g. "Self-rated mental health: Good" raises care-gap risk), and
  "Medication coverage not computable" appears for some patients with fills: a data issue to check.

## How to report it
- The AI's task is near-copying into a template, so this shows the constrained design works, not that the model reasons.
- The audit covered only notes that passed the checker. Live success in the two review-list groups is about
  2,096/2,243 passed the checker (93.4%) x the audit pass rate: about 93% under the written rule, about 79% under B's
  one-sided rule.
- Not comparable with version 1 (different task). n = 40; only 2 of the 40 were written by version 2.
