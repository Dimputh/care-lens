# Live AI run, version 2: protocol (written before the test run)

Written: 2026-12-02 17:20:32

- **Model:** llama3.2 through Ollama, temperature 0, seed 42, local CPU. Up to 3 attempts per note (version 1: 2).
- **Test patients:** ranks 1-10 of "High need + gap risk" (1-5 = the version 1 patients; 6-10 are new). One run each, no
  reruns, no changes after seeing them. All results are reported.
- **Development patients:** ranks 60-63 and 70-84 only (dev/). Final design on ranks 70-84: 14 of 15 passed the checker.
  These ranks were reused while tuning, so 14 of 15 is optimistic.
- **The AI writes only the 3-sentence summary.** Code fills scores, reasons, actions, urgency and caveats, so this is less
  of an agent than version 1. The rules also require copying the facts, so the AI has little freedom.
- **Checker pass:** no CRITICAL issue from verify.py (unchanged) or the new summary checks.
- **Audit pass (separate AI agent, same auditor as version 1):** every statement in the note true for that patient; reasons
  are from the right list with the right direction; no invented action, fact, diagnosis or certainty; required caveats and
  reasons present. Awkward grammar alone does not fail a note.
- **Offline fallback never counts as a live success.**
- **Working target:** at least 8 of 10 notes pass BOTH the checker and the audit. Otherwise version 2 is reported as failed.

Code fingerprint (sha256):
```
d0444b2b810ccdff8b18ce96492d4b9b30d7a9b834213eb4bafd8d632fd66ee7 *src/carelens/agent/agent_v2.py
562e59c1a1c55efee4b051bdd3c8b0744951895938870f68d5759938e5690f36 *src/live_agent_v2.py
a7247368ff06808a7abeb34528884b01811b6c6c222f9074d3c72e72528e59a0 *src/carelens/agent/verify.py
df6fec814395c068e2f08e0932e8960e75f24f468cc4293be8b3ca5cb76139fc *src/carelens/agent/tools.py
```
