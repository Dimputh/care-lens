"""Tool-using review-note agent.

Claude path:  user request -> [Claude <-> tools]* (max_steps) -> JSON note (schema-constrained)
              -> deterministic verifier -> (if CRITICAL issues) one repair turn with the issue list
              -> optional LLM judge.
Offline path: the same tools, a deterministic writer, the same verifier.

The harness, not the model, fills DUPERSID / risk / risk_percentile / generated_by / generated_at and the
two-model fields (priority_group, needs_care_prob, needs_care, needs_care_call, need_threshold,
care_gap_risk, care_gap_flag, gap_threshold), so those fields cannot be hallucinated; the verifier still
checks that the free text does not contradict them. The agent is scoped to one patient: tool calls for any other
patient_id are refused with an error result.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from . import tools as T
from .llm import ClaudeLLM, OfflineGenerator, credentials_present
from .verify import llm_judge, merge_judge, verify_note

SYSTEM_PROMPT = """You are CARE-Lens Review Writer, a decision-support assistant for a primary-care team.
Two machine-learning models score each patient from their year-1 MEPS survey answers:
- PRIMARY, needs care: the probability that the patient will use any care next year (a visit, ER visit,
  hospital stay or prescription fill) and a yes/no call at the model's cut-off.
- SECONDARY, care gap: the probability that the patient will delay or be unable to afford medical care or
  prescription medicines next year, with a review flag at the model's threshold.
Together they place the patient in one priority group: "High need + gap risk", "Gap risk only",
"Needs care, low gap risk" or "Low priority". Your job is to write a short provider review note for ONE
patient so a clinician can decide what to do.

How to work
1. Call get_risk_context, get_need_drivers, get_risk_drivers and get_patient_profile for the patient_id
   you are given (they can be called together).
2. Call get_playbook_actions with the feature codes of the care-gap drivers you will cite.
3. Then answer with the note as a single JSON object matching the required schema. No prose outside the JSON.

Grounding rules (a verifier checks every one of these automatically)
- Use ONLY facts returned by the tools. Never invent, estimate or generalise facts about the patient.
- need_drivers: cite drivers from get_need_drivers only; drivers: cite drivers from get_risk_drivers only.
  Copy feature, label, value_text and direction exactly, in rank order, and include every driver returned
  unless it is clearly redundant.
- actions: suggest only actions returned by get_playbook_actions, copying action_id, action and driver
  exactly. Keep the priority-group action (driver "") first; at most 4 actions in total. You may shorten a
  rationale, but it must not add new facts or numbers.
- urgency: use exactly the urgency value returned by get_risk_context.
- summary: 2-3 plain-language sentences for a busy clinician: (1) the priority group, the needs-care
  probability and call, and the care-gap risk and whether it is flagged (you may quote the percentages,
  percentile, cut-off and threshold exactly as given); (2) the main care-gap drivers in plain words; (3) the
  main needs-care drivers and what the suggested actions address. Any number you write must appear in the
  tool results. Never contradict the needs-care call, the care-gap flag or the priority group. Do not
  write variable codes (such as AFRDPM2) in the summary.
- caveats: always state that this is decision support requiring clinician review, and that it is based on
  self-reported survey data and explains the models' scores rather than the patient's causes. Note when
  demographic background factors (age, sex, race/ethnicity, region, marital status, education, and engineered
  age flags such as child / age 65+) drive the score: they are context, never targets for action. Copy any
  context_notes returned by get_risk_drivers into caveats verbatim. If needs_care is null in
  get_risk_context, say that the needs-care outputs were unavailable and leave need_drivers empty.

Safety rules
- Do not diagnose, do not name conditions the data do not state, do not recommend or change medications or
  doses, and do not say what will happen to the patient. Speak about "the model's estimate", not certainty.
- Survey answers are self-reported; describe them as reported (e.g. "reported being unable to afford ...").
- If a tool returns an error or the data are insufficient, say so in caveats rather than guessing.
"""

_S = {"type": "string"}


def _driver_items(directions: list[str]) -> dict:
    return {"type": "array", "items": {
        "type": "object",
        "properties": {"feature": _S, "label": _S, "value_text": _S,
                       "direction": {"type": "string", "enum": directions}},
        "required": ["feature", "label", "value_text", "direction"], "additionalProperties": False}}


NOTE_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": _S,
        "drivers": _driver_items(["raises risk", "lowers risk"]),
        "need_drivers": _driver_items(["raises need", "lowers need"]),
        "actions": {"type": "array", "items": {
            "type": "object",
            "properties": {"action_id": _S, "action": _S, "rationale": _S, "driver": _S},
            "required": ["action_id", "action", "rationale", "driver"], "additionalProperties": False}},
        "urgency": {"type": "string", "enum": ["high", "medium", "low"]},
        "caveats": {"type": "array", "items": _S},
    },
    "required": ["summary", "drivers", "need_drivers", "actions", "urgency", "caveats"],
    "additionalProperties": False,
}
REQUIRED_TOOLS = {"get_risk_drivers", "get_need_drivers", "get_playbook_actions", "get_risk_context"}


class AgentError(RuntimeError):
    pass


def _block_type(b):
    return getattr(b, "type", None) if not isinstance(b, dict) else b.get("type")


class ReviewNoteAgent:
    def __init__(self, store: T.PatientStore, llm: ClaudeLLM | None = None, max_steps: int = 8,
                 max_repairs: int = 1, judge: bool = False):
        self.store = store
        self.llm = llm
        self.max_steps = max_steps
        self.max_repairs = max_repairs
        self.judge = judge and llm is not None
        self.offline = OfflineGenerator(store)
        self.traces: dict[str, list] = {}

    @classmethod
    def auto(cls, store: T.PatientStore, **kw) -> "ReviewNoteAgent":
        """Claude when credentials exist, otherwise the deterministic offline writer."""
        return cls(store, llm=ClaudeLLM() if credentials_present() else None, **kw)

    @property
    def _backend(self) -> str:
        return getattr(self.llm, "backend", "claude")

    @property
    def mode(self) -> str:
        return self.llm.name if self.llm else self.offline.name

    # ------------------------------------------------------------------ public
    def write_note(self, patient_id) -> dict:
        pid = str(T.norm_id(patient_id))
        if self.llm is None:
            return self._finish(pid, self.offline.generate(pid), self.offline.name)
        messages = [{"role": "user", "content":
                     f"Write the provider review note for patient_id {pid}. Use the tools; return only the JSON note."}]
        try:
            narrative, model_used = self._loop(pid, messages)
        except (AgentError, RuntimeError, OSError) as e:
            narrative = self.offline.generate(pid)
            who = "Claude" if self._backend == "claude" else f"{self._backend} LLM"
            narrative["caveats"].append(f"{who} agent unavailable for this note ({e}); generated by offline rules.")
            return self._finish(pid, narrative, self.offline.name)
        note = self._finish(pid, narrative, f"{self._backend}:{model_used}")
        repairs = 0
        while not note["verification"]["passed"] and repairs < self.max_repairs:
            repairs += 1
            crit = [i for i in note["verification"]["issues"] if i.startswith("CRITICAL")]
            messages.append({"role": "user", "content":
                             "An automatic faithfulness check rejected the note:\n- " + "\n- ".join(crit) +
                             "\nReturn a corrected note in the same JSON format, using only tool results."})
            try:
                narrative, model_used = self._loop(pid, messages)
            except AgentError:
                break
            note = self._finish(pid, narrative, f"{self._backend}:{model_used}")
        if self.judge:
            try:
                note["verification"] = merge_judge(note["verification"], llm_judge(self.llm, note, self.store))
            except Exception as e:  # judge is advisory; never lose the note because of it
                note["caveats"].append(f"LLM judge check skipped ({type(e).__name__}).")
        return note

    # ------------------------------------------------------------------ internals
    def _finish(self, pid: str, narrative: dict, generated_by: str) -> dict:
        ctx = T.get_risk_context(self.store, pid)
        need = ctx["needs_care"]
        note = {"DUPERSID": pid, "risk": ctx["risk"], "risk_percentile": ctx["risk_percentile"],
                "generated_by": generated_by}
        if need is not None:                       # two-model fields (added keys; old keys unchanged)
            note.update({"priority_group": ctx["priority_group"], "needs_care_prob": need["needs_care_prob"],
                         "needs_care": need["needs_care"], "needs_care_call": need["needs_care_call"],
                         "need_threshold": need["need_threshold"], "care_gap_risk": ctx["risk"],
                         "care_gap_flag": ctx["flagged"], "gap_threshold": ctx["threshold"]})
        note.update(narrative)
        note["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        note["verification"] = verify_note(note, self.store)
        return note

    def _loop(self, pid: str, messages: list) -> tuple[dict, str]:
        """Manual agentic loop (append-only history, so prompt cache + thinking blocks stay valid)."""
        trace = self.traces.setdefault(pid, [])
        called: set[str] = set()
        for _ in range(self.max_steps):
            resp = self.llm.create(system=SYSTEM_PROMPT, messages=messages, tools=T.TOOL_SCHEMAS,
                                   output_schema=NOTE_SCHEMA)
            stop = getattr(resp, "stop_reason", None)
            if stop == "refusal":
                raise AgentError("model declined (refusal)")
            if stop == "max_tokens":
                raise AgentError("output truncated (max_tokens)")
            messages.append({"role": "assistant", "content": resp.content})
            if stop == "pause_turn":
                continue
            if stop == "tool_use":
                results = []
                for b in resp.content:
                    if _block_type(b) != "tool_use":
                        continue
                    name, args = b.name, dict(b.input or {})
                    try:
                        if str(T.norm_id(args.get("patient_id", -1))) != pid:
                            raise T.ToolError(f"this session is scoped to patient_id {pid}")
                        out, err = T.run_tool(self.store, name, args), False
                        called.add(name)             # only successful calls count as done
                    except (T.ToolError, ValueError, KeyError, TypeError) as e:
                        out, err = {"error": str(e)}, True
                    trace.append({"tool": name, "input": args, "is_error": err})
                    results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": err,
                                    "content": json.dumps(out, default=T.json_default)})
                messages.append({"role": "user", "content": results})   # all results in ONE user turn
                continue
            # end_turn / stop_sequence: parse the schema-constrained JSON answer
            text = "".join(b.text for b in resp.content if _block_type(b) == "text").strip()
            missing = REQUIRED_TOOLS - called - {t["tool"] for t in trace if not t["is_error"]}
            if missing:
                messages.append({"role": "user", "content":
                                 f"Before answering you must call: {', '.join(sorted(missing))}. Then answer again."})
                continue
            try:
                narrative = json.loads(text)
            except json.JSONDecodeError as e:
                messages.append({"role": "user", "content": f"Your answer was not valid JSON ({e.msg}). "
                                                            "Return only the JSON note."})
                continue
            missing_keys = set(NOTE_SCHEMA["required"]) - set(narrative)
            if missing_keys:
                messages.append({"role": "user", "content": f"The JSON is missing keys {sorted(missing_keys)}."})
                continue
            return {k: narrative[k] for k in NOTE_SCHEMA["required"]}, getattr(resp, "model", self.llm.model)
        raise AgentError("no final note within the step limit")
