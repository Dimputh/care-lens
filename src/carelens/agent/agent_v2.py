"""Version 2 of the live review-note agent (small local models).

What changed from version 1 (agent.py tool loop):
* Code fetches all of the patient's facts through the same tools, in one go (no tool loop for the model).
* The model writes ONLY the three summary sentences. Reasons, actions, urgency, scores and caveats are filled in
  by code, so this version is less of an agent than version 1 and must be reported that way.
* Extra checks on the summary (``summary_issues``) on top of the unchanged verifier.
* Up to two repair attempts (version 1 had one). A note that still fails is kept and marked failed. If the model cannot answer, the offline
  writer is used and the note is labelled a fallback.
"""
from __future__ import annotations

import json
import re

from . import tools as T
from .agent import ReviewNoteAgent
from .llm import OfflineGenerator
from .verify import CRIT, _num_value, _result, numbers_in

SYSTEM_V2 = """You write a three-sentence summary of one patient's review note for a care team.
Use ONLY the facts given. Plain English. Exactly ONE sentence per field.
- scores: a full sentence starting with "The patient is in the priority group". Give the full group name, say the
  needs-care model estimates its percentage chance of using care next year, say the care-gap model estimates its
  percentage chance of a care gap next year, and say the patient is flagged for review. Use no other numbers.
- care_gap_reasons: a full sentence starting with "The care-gap score is raised by". Copy at least two of those facts
  word for word.
- needs_care_reasons: a full sentence starting with "The needs-care score is raised by". Copy at least two of those
  facts word for word.
Do not suggest actions. Do not diagnose. Do not say what will happen; say what the model estimates. Do not add
facts, causes, rates for a group, or comments about the data or these instructions. Never move a fact from one list to
the other: each reasons sentence uses only its own list."""

# one made-up example (not a real patient)
EXAMPLE_IN = """Priority group: High need + gap risk
Needs-care model: 61% estimated chance of using care next year (likely needs care)
Care-gap model: 33% estimated chance of a care gap next year (flagged for review)

Facts that RAISE the care-gap score:
- Example fact A
- Example fact B
- Example fact C
Facts that RAISE the needs-care score:
- Example fact D
- Example fact E"""
EXAMPLE_OUT = json.dumps({
    "scores": "The patient is in the priority group High need + gap risk and is flagged for review: the needs-care model "
              "estimates a 61% chance of using care next year, and the care-gap model estimates a 33% chance of a care "
              "gap next year.",
    "care_gap_reasons": "The care-gap score is raised by Example fact A, Example fact B and Example fact C.",
    "needs_care_reasons": "The needs-care score is raised by Example fact D and Example fact E."})

SCHEMA_V2 = {"type": "object", "additionalProperties": False,
             "properties": {k: {"type": "string"} for k in ("scores", "care_gap_reasons", "needs_care_reasons")},
             "required": ["scores", "care_gap_reasons", "needs_care_reasons"]}

_BANNED = [(re.compile(r"\b(unavailable|not available|not supported|missing data|context notes?)\b", re.I),
            "comment about the data or instructions"),
           (re.compile(r"\b(refer|recommend|suggest|consider|schedule|should)\w*\b", re.I), "action in the summary"),
           (re.compile(r"\bof (?:all )?(?:patients|people)\b", re.I), "group rate")]

_JOIN = set("the care gap needs score is raised by a an and also being having facts following".split())

def _has(text: str, phrase: str) -> bool:
    n = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return n(phrase) in n(text)


def summary_issues(parts: dict, ctx: dict, gap: list, need: list) -> list[str]:
    """Strict, rule-based checks of the three model-written sentences."""
    out = []
    add = lambda code, msg: out.append(f"{CRIT} {code}: {msg}")
    for k in SCHEMA_V2["required"]:
        if not parts.get(k, "").strip():
            add("v2_empty", k)
    for k, txt in parts.items():
        for d in gap + need:                    # dots inside copied facts are not sentence ends
            txt = re.sub(re.escape(d["value_text"]), "fact", txt, flags=re.I)
        if len(re.findall(r"[.!?](?=\s+\S)", txt)) > 0:
            add("v2_one_sentence", f"{k} must be exactly one sentence")
    s = parts.get("scores", "")
    if re.search(r"high need(?! \+ gap risk)", s, re.I):
        add("v2_group_wrong", f"use the full group name '{ctx['priority_group']}'")
    np_, gp = ctx["needs_care"]["needs_care_pct_text"], ctx["risk_pct_text"]
    if not _has(s, ctx["priority_group"]):
        add("v2_group_missing", "scores must name the priority group")
    nums = [_num_value(t) for t in numbers_in(s)]
    want = [_num_value(np_), _num_value(gp)]
    if set(nums) != set(want):
        add("v2_score_numbers", f"scores must contain exactly {np_} (needs care) and {gp} (care gap); found {nums}")
    if "flagged" not in s.lower() or "not flagged" in s.lower():
        add("v2_flag_missing", "scores must say the patient is flagged for review")
    if not re.search(r"care-gap model", s, re.I) or not re.search(r"needs-care model", s, re.I):
        add("v2_models", "scores must name the needs-care model and the care-gap model with their own percentage")
    if not re.search(r"estimat", s, re.I) or s.lower().count("chance") < 2 or re.search(r"%\s+likely", s, re.I):
        add("v2_wording", "scores must say each model estimates a percentage chance, not '% likely'")
    if len(re.findall(re.escape(np_) + r"[^.%]{0,40}using care", s, re.I)) < 1 or             len(re.findall(re.escape(gp) + r"[^.%]{0,40}care gap", s, re.I)) < 1:
        add("v2_score_meaning", f"scores must say {np_} is the chance of using care and {gp} is the chance of a care gap")
    for key, rows, up, need_n in (("care_gap_reasons", gap, "raises risk", 2), ("needs_care_reasons", need, "raises need", 2)):
        txt = parts.get(key, "")
        ups = [d["value_text"] for d in rows if d["direction"] == up]
        hit = sum(_has(txt, v) for v in ups)
        if hit < min(need_n, len(ups)):
            add("v2_reasons", f"{key} must copy at least {min(need_n, len(ups))} raising fact(s) word for word")
        for d in rows:                          # only raising facts may be named, so direction cannot be mixed up
            if d["direction"] != up and _has(txt, d["value_text"]):
                add("v2_direction", f"{key} names '{d['value_text']}', which lowers the score")
        if not re.search(r"\brais", txt, re.I) or re.search(r"\blower|\breduc|\bnot raised", txt, re.I):
            add("v2_raises", f"{key} must say these facts raise the score")
        rest = txt                             # nothing may be left except joining words: no invented reasons
        for v in sorted(ups, key=len, reverse=True):
            rest = re.sub(re.escape(v), " ", rest, flags=re.I)
        extra = [w for w in re.findall(r"[a-z0-9]+", rest.lower()) if w not in _JOIN]
        if extra:
            add("v2_extra_words", f"{key} has words that are not in the listed facts: {' '.join(extra[:12])}. "
                                  "Copy the facts exactly and add nothing else")
        allowed = {_num_value(t) for d in rows for t in numbers_in(d["value_text"])}
        for tok in numbers_in(txt):
            if _num_value(tok) not in allowed:
                add("v2_number", f"'{tok}' in {key} is not in that list of reasons")
    for key, txt in parts.items():
        for rx, why in _BANNED:
            # facts copied from the data may contain a listed word, so remove them first
            clean = txt
            for d in gap + need:
                clean = re.sub(re.escape(d["value_text"]), " ", clean, flags=re.I)
            m = rx.search(clean)
            if m:
                add("v2_banned", f"{why}: '{m.group(0)}' in {key}")
    return out


class SummaryAgentV2:
    def __init__(self, store: T.PatientStore, llm, on_event=None, max_attempts: int = 3):
        self.max_attempts = max_attempts
        self.store, self.llm, self.say = store, llm, on_event or (lambda m: None)
        self.offline = OfflineGenerator(store)
        self._finish = ReviewNoteAgent(store, llm=llm)._finish
        self.attempts: list[dict] = []

    def facts(self, pid: str) -> tuple[dict, list, list, str]:
        ctx = T.run_tool(self.store, "get_risk_context", {"patient_id": pid})
        gap = T.run_tool(self.store, "get_risk_drivers", {"patient_id": pid})["drivers"]
        need = T.run_tool(self.store, "get_need_drivers", {"patient_id": pid})["drivers"]
        lst = lambda rows, d: "\n".join(f"- {r['value_text']}" for r in rows if r["direction"] == d) or "- (none)"
        n = ctx["needs_care"]
        text = (f"Priority group: {ctx['priority_group']}\n"
                f"Needs-care model: {n['needs_care_pct_text']} estimated chance of using care next year ({n['needs_care_call']})\n"
                f"Care-gap model: {ctx['risk_pct_text']} estimated chance of a care gap next year "
                f"({'flagged for review' if ctx['flagged'] else 'not flagged'})\n\n"
                f"Facts that RAISE the care-gap score:\n{lst(gap, 'raises risk')}\n"
                f"Facts that RAISE the needs-care score:\n{lst(need, 'raises need')}")
        return ctx, gap, need, text

    def write_note(self, patient_id) -> dict:
        pid = str(T.norm_id(patient_id))
        ctx, gap, need, text = self.facts(pid)
        base = self.offline.generate(pid)           # code-filled parts; its summary is replaced below
        msgs = [{"role": "system", "content": SYSTEM_V2}, {"role": "user", "content": EXAMPLE_IN},
                {"role": "assistant", "content": EXAMPLE_OUT}, {"role": "user", "content": text}]
        self.attempts = []
        note = None
        for k in range(self.max_attempts):
            try:
                raw = self.llm._chat(msgs, fmt=SCHEMA_V2).get("message", {}).get("content", "")
                parts = {q: str(json.loads(raw)[q]).strip() for q in SCHEMA_V2["required"]}
            except (ValueError, KeyError, TypeError, OSError) as e:
                self.attempts.append({"error": type(e).__name__})
                if note is None:                    # no model answer at all -> labelled fallback
                    base["caveats"].append("The local AI did not answer; this note was written by offline rules.")
                    return self._finish(pid, base, self.offline.name)
                break
            parts_txt = [p if p.endswith((".", "!", "?")) else p + "." for p in parts.values()]
            note = self._finish(pid, dict(base, summary=" ".join(parts_txt)), f"ollama-v2:{self.llm.model}")
            extra = summary_issues(parts, ctx, gap, need)
            note["verification"] = _result(note["verification"]["issues"] + extra)
            self.attempts.append({"parts": parts, "issues": note["verification"]["issues"]})
            if note["verification"]["passed"]:
                break
            crit = [i for i in note["verification"]["issues"] if i.startswith(CRIT)]
            self.say(f"   attempt {k + 1} rejected: {crit}")
            msgs += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": "A checker rejected this:\n- " + "\n- ".join(crit) +
                      "\nWrite all three sentences again, fixing these problems and using only these facts:\n" + text}]
        return note
