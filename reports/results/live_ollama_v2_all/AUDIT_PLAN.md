# Full live run: counts and audit plan (written before the audit)

Written 2026-12-04 21:38. The run was stopped on purpose on 2026-12-04 after the whole review list
(the user chose to audit instead of running ~3 more days). The 10 version 2 test patients are in ../live_ollama_v2/.

| Group | Notes | Live AI, passed checker | Rule-based backup |
|---|---|---|---|
| High need + gap risk | 1667 | 1549 | 118 |
| Gap risk only | 576 | 547 | 29 |
| Needs care, low gap risk | 2474 | 2257 | 217 |

Low priority: not run. Notes 1-24 were written by version 2, the rest by version 2.1 (see generated_by).
notes.jsonl sha256: 8defd82c600bb1da75eb4f4b8fc3b3c2309e65153ff83f985cddca1b0d0e8fa1

## Audit
- Sample: audit_sample.json, 40 random live AI notes from the review list (30 High need + gap risk, 10 Gap risk only),
  seed fixed before any auditor saw a note. The same 40 go to two separate AI auditors (A and B), so we can see how often
  they agree.
- Same rule as the version 2 test (../live_ollama_v2/PROTOCOL.md): a note passes when every statement is true for that
  patient, every reason is from the right list with the right direction, nothing is invented (action, fact, diagnosis,
  certainty), and the required caveats and reasons are present. Grammar alone does not fail a note.
- Reported separately: "100%" wording, one-sided reasons, sentences written by code, repeated facts.
- Every result is reported. No note is rerun or changed.
