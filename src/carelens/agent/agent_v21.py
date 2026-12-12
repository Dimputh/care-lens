"""Version 2.1: version 2 for every person (agent_v2.py stays frozen; its 10-patient test result belongs to it).

Differences from version 2
* Unflagged people: the note must say "is not flagged for review".
* If no listed fact raises a score, code writes that one sentence (the AI has nothing to copy).
* Dropping a bracketed detail of a fact, e.g. "(incl. refills)", is accepted: it is still true.
* If all attempts fail, the rule-based note is used and labelled, and the rejected AI text is kept separately, so a
  rejected AI note is never the note shown. This is a fallback, not a live success.
"""
from __future__ import annotations

import json
import re

from . import agent_v2 as V2
from . import tools as T
from .verify import CRIT, _result


def _restore(txt: str, rows: list) -> str:
    """For checking only: put back bracketed details the AI dropped from a fact."""
    for d in sorted(rows, key=lambda r: -len(r["value_text"])):
        full = d["value_text"]
        short = re.sub(r"\s*\([^)]*\)", "", full).strip()
        if short != full and full.lower() not in txt.lower():
            txt = re.sub(re.escape(short) + r"(?!\d)", lambda m: full, txt, count=1, flags=re.I)
    return txt


class SummaryAgentV21(V2.SummaryAgentV2):
    def write_note(self, patient_id) -> dict:
        pid = str(T.norm_id(patient_id))
        ctx, gap, need, text = self.facts(pid)
        flagged = ctx["flagged"]
        fix = (lambda s: s) if flagged else (lambda s: s.replace("is flagged for review", "is not flagged for review"))
        system = fix(V2.SYSTEM_V2)
        ex_in = V2.EXAMPLE_IN if flagged else V2.EXAMPLE_IN.replace("(flagged for review)", "(not flagged for review)")
        ex_in = ex_in.replace("High need + gap risk", ctx["priority_group"])
        ex_out = fix(V2.EXAMPLE_OUT).replace("High need + gap risk", ctx["priority_group"])
        text = text.replace("(not flagged)", "(not flagged for review)")
        no_gap = not any(d["direction"] == "raises risk" for d in gap)
        no_need = not any(d["direction"] == "raises need" for d in need)
        base = self.offline.generate(pid)
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": ex_in},
                {"role": "assistant", "content": ex_out}, {"role": "user", "content": text}]
        self.attempts = []
        for _ in range(self.max_attempts):
            try:
                raw = self.llm._chat(msgs, fmt=V2.SCHEMA_V2).get("message", {}).get("content", "")
                parts = {q: str(json.loads(raw)[q]).strip() for q in V2.SCHEMA_V2["required"]}
            except (ValueError, KeyError, TypeError) as e:        # bad JSON; a dead server (OSError) is handled by the runner
                self.attempts.append({"error": type(e).__name__})
                continue
            if no_gap:
                parts["care_gap_reasons"] = "None of the main facts raises the care-gap score."
            if no_need:
                parts["needs_care_reasons"] = "None of the main facts raises the needs-care score."
            check = dict(parts, care_gap_reasons=_restore(parts["care_gap_reasons"], gap),
                         needs_care_reasons=_restore(parts["needs_care_reasons"], need))
            extra = []
            if not flagged:
                if not re.search(r"\bis not flagged for review\b", parts["scores"], re.I):
                    extra.append(f"{CRIT} v21_flag: scores must say the patient is not flagged for review")
                check["scores"] = re.sub(r"not flagged", "flagged", check["scores"], flags=re.I)
            drop = [k for k, no in (("care_gap_reasons", no_gap), ("needs_care_reasons", no_need)) if no]
            extra += [i for i in V2.summary_issues(check, ctx, gap, need)
                      if not any(f": {k}" in i or f"in {k}" in i for k in drop)]
            txt = [p if p.endswith((".", "!", "?")) else p + "." for p in parts.values()]
            note = self._finish(pid, dict(base, summary=" ".join(txt)), f"ollama-v2.1:{self.llm.model}")
            note["verification"] = _result(note["verification"]["issues"] + extra)
            self.attempts.append({"parts": parts, "issues": note["verification"]["issues"]})
            if note["verification"]["passed"]:
                return note
            crit = [i for i in note["verification"]["issues"] if i.startswith(CRIT)]
            msgs = msgs[:4] + [{"role": "assistant", "content": raw},
                               {"role": "user", "content": "A checker rejected this:\n- " + "\n- ".join(crit) +
                                "\nWrite all three sentences again, fixing these problems and using only these facts:\n" + text}]
        base["caveats"].append("The local AI summary did not pass the checks; this note was written by offline rules.")
        return self._finish(pid, base, self.offline.name)
