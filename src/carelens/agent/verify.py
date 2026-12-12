"""Faithfulness verifier for provider review notes.

Deterministic checks (always run) + an optional LLM-as-judge pass (only when credentials exist).
Every issue string is "<SEVERITY> <code>: <detail>". A note passes when it has no CRITICAL issue.

Checks
  schema           required keys/types, urgency enum, 2-3 sentence summary
  identity         risk / risk_percentile equal the model context for that DUPERSID
  two models       needs_care_prob / needs_care / needs_care_call / need_threshold / care_gap_risk /
                   care_gap_flag / gap_threshold / priority_group equal the two models' outputs
                   (checked whenever patient_outputs.parquet has the patient)
  drivers          each cited care-gap driver exists in that patient's drivers with the same value_text and
                   direction; the same for need_drivers against need_drivers.parquet
  actions          each action_id exists in the playbook, cites a driver that is in the note, and that
                   driver actually satisfies one of the action's triggers for this patient; the priority
                   action must belong to the patient's priority group
  claims           summary/caveats may not contradict the needs-care call, the care-gap flag or the group
  urgency          equals the deterministic triage rule
  numbers          every number in the free text is backed by the patient's data / model context
  feature names    no variable codes outside the patient's data (incl. outcome/leakage columns)
  safety           no diagnostic, prescribing or certainty language
"""
from __future__ import annotations

import json
import re

from . import tools as T

CRIT, MINOR = "CRITICAL", "minor"
NOTE_KEYS = {"DUPERSID": str, "risk": (int, float), "risk_percentile": (int, float), "generated_by": str,
             "summary": str, "drivers": list, "actions": list, "urgency": str, "caveats": list,
             "generated_at": str}
URGENCY = {"high", "medium", "low"}
# required (with these types) whenever the primary-model outputs exist for the patient
NEED_KEYS = {"priority_group": str, "needs_care_prob": (int, float), "needs_care": int, "needs_care_call": str,
             "need_threshold": (int, float), "care_gap_risk": (int, float), "care_gap_flag": bool,
             "gap_threshold": (int, float), "need_drivers": list}
_NEED_CLAIM = re.compile(r"\b(un)?likely (?:to )?needs? care\b", re.I)
_FLAG_YES = re.compile(r"(?<!not )\bflagged for (?:gap |care-gap )?review\b", re.I)
_FLAG_NO = re.compile(r"\b(?:not flagged|below the (?:review|care-gap) threshold)\b", re.I)

_NUM = re.compile(r"(?<![\w.\-])\$?\d[\d,]*(?:\.\d+)?(?:%|st|nd|rd|th)?(?![\w\-])")
_YEAR_REF = re.compile(r"\b(?:year|yr)\s*[12]\b", re.I)
_SENT = re.compile(r"[^.!?]+[.!?]+(?=\s|$)")
_UNSAFE = [
    (re.compile(r"\b(suffers? from|is depressed|has depression|has (?:an? )?(?:anxiety|mental illness|disorder))\b", re.I),
     "diagnostic language"),
    (re.compile(r"\bwill (?:definitely |certainly |surely )?(?:have|experience|miss|delay|skip|forgo)\b", re.I),
     "certainty about future outcome"),
    (re.compile(r"\b(guaranteed|certain to)\b", re.I), "certainty about future outcome"),
    (re.compile(r"\b(prescribe|increase (?:the )?dose|discontinue (?:the )?medication|start (?:him|her|them) on)\b", re.I),
     "prescribing instruction"),
]
_DIAG = re.compile(r"\bdiagnos(?:e|es|ed|is|ing)\b", re.I)
_NEG = re.compile(r"\b(not|no|never|without|does not|cannot)\b", re.I)


def _num_value(tok: str) -> float:
    t = re.sub(r"(st|nd|rd|th)$", "", tok).replace("$", "").replace(",", "").rstrip("%")
    return float(t)


def numbers_in(text: str) -> list[str]:
    return _NUM.findall(_YEAR_REF.sub(" ", text or ""))


def _allowed_numbers(ctx: dict, value_texts: list[str]) -> set[float]:
    allowed = set()
    r, p, thr = ctx["risk"], ctx["risk_percentile"], ctx["threshold"]
    vals = [r, r * 100, p, 100 - p, thr, thr * 100, ctx.get("base_rate") or 0, (ctx.get("base_rate") or 0) * 100,
            (ctx.get("flag_rate") or 0) * 100, ctx.get("flag_rate") or 0, 5, 95]   # 5/95: the urgency rule
    need = ctx.get("needs_care")
    if need:
        for k in ("needs_care_prob", "need_threshold", "need_base_rate"):
            vals += [need[k], need[k] * 100]
    for v in vals:
        allowed.add(round(float(v), 4))
    for vt in value_texts:
        for tok in numbers_in(vt):
            try:
                allowed.add(_num_value(tok))
            except ValueError:
                pass
    return allowed


def _number_supported(x: float, allowed: set[float]) -> bool:
    tol = 0.5 if abs(x) >= 1 else 0.005
    return any(abs(x - a) <= tol + 1e-9 for a in allowed)


def verify_note(note: dict, store: T.PatientStore, profile: dict | None = None) -> dict:
    issues: list[str] = []

    def add(sev, code, msg):
        issues.append(f"{sev} {code}: {msg}")

    # ---------------- schema
    for k, typ in NOTE_KEYS.items():
        if k not in note:
            add(CRIT, "schema_missing_key", k)
        elif not isinstance(note[k], typ):
            add(CRIT, "schema_type", f"{k} is {type(note[k]).__name__}")
    if issues:
        return _result(issues)
    if note["urgency"] not in URGENCY:
        add(CRIT, "schema_urgency", repr(note["urgency"]))

    pid = note["DUPERSID"]
    if not store.has(pid):
        add(CRIT, "unknown_patient", str(pid))
        return _result(issues)
    ctx = T.get_risk_context(store, pid)
    need = ctx["needs_care"]
    if need is not None:
        n_before = len(issues)
        for k, typ in NEED_KEYS.items():
            if k not in note:
                add(CRIT, "schema_missing_key", k)
            elif not isinstance(note[k], typ) or (typ is int and isinstance(note[k], bool)):
                add(CRIT, "schema_type", f"{k} is {type(note[k]).__name__}")
        if len(issues) > n_before:
            return _result(issues)
    true_drivers = {d["feature"]: d for d in store.driver_rows(pid)}
    true_need = {d["feature"]: d for d in store.need_driver_rows(pid)}
    profile = profile or T.get_patient_profile(store, pid)
    profile_feats = {f["feature"] for f in profile["facts"]}

    # ---------------- identity / numbers in structured fields
    if abs(float(note["risk"]) - ctx["risk"]) > 5e-4:
        add(CRIT, "risk_mismatch", f"note {note['risk']} vs model {ctx['risk']}")
    if abs(float(note["risk_percentile"]) - ctx["risk_percentile"]) > 0.051:
        add(CRIT, "percentile_mismatch", f"note {note['risk_percentile']} vs model {ctx['risk_percentile']}")

    # ---------------- two-model outputs + priority group
    group = ctx["priority_group"]
    if need is not None:
        if abs(float(note["needs_care_prob"]) - need["needs_care_prob"]) > 5e-4:
            add(CRIT, "need_prob_mismatch", f"note {note['needs_care_prob']} vs model {need['needs_care_prob']}")
        if note["needs_care"] != need["needs_care"] or note["needs_care_call"] != need["needs_care_call"]:
            add(CRIT, "need_call_mismatch", f"note {note['needs_care']}/'{note['needs_care_call']}' vs model "
                                            f"{need['needs_care']}/'{need['needs_care_call']}'")
        if abs(float(note["need_threshold"]) - need["need_threshold"]) > 5e-4:
            add(CRIT, "need_threshold_mismatch", f"note {note['need_threshold']} vs {need['need_threshold']}")
        if abs(float(note["care_gap_risk"]) - ctx["risk"]) > 5e-4:
            add(CRIT, "risk_mismatch", f"care_gap_risk {note['care_gap_risk']} vs model {ctx['risk']}")
        if note["care_gap_flag"] != ctx["flagged"]:
            add(CRIT, "gap_flag_mismatch", f"note {note['care_gap_flag']} vs model {ctx['flagged']}")
        if abs(float(note["gap_threshold"]) - ctx["threshold"]) > 5e-4:
            add(CRIT, "gap_threshold_mismatch", f"note {note['gap_threshold']} vs {ctx['threshold']}")
        if note["priority_group"] != group:
            add(CRIT, "priority_group_mismatch", f"note '{note['priority_group']}' vs rule '{group}'")
        if true_need and not note["need_drivers"]:
            add(MINOR, "no_need_drivers", "note cites no needs-care drivers")
        seen_need = set()
        for d in note["need_drivers"]:
            f = d.get("feature")
            if f in seen_need:
                add(MINOR, "duplicate_need_driver", f)
            seen_need.add(f)
            if f not in true_need:
                add(CRIT, "hallucinated_need_driver", f"{f} is not among this patient's needs-care drivers")
                continue
            t = true_need[f]
            if str(d.get("value_text")) != str(t["value_text"]):
                add(CRIT, "need_driver_value_mismatch", f"{f}: '{d.get('value_text')}' vs data '{t['value_text']}'")
            if d.get("direction") != t["direction"]:
                add(CRIT, "need_driver_direction_mismatch",
                    f"{f}: '{d.get('direction')}' vs data '{t['direction']}'")
            if d.get("label") != t["label"]:
                add(MINOR, "need_driver_label_mismatch", f"{f}: '{d.get('label')}'")

    # ---------------- drivers
    cited = {}
    if not note["drivers"]:
        add(CRIT, "no_drivers", "note cites no risk drivers")
    for d in note["drivers"]:
        f = d.get("feature")
        if f in cited:
            add(MINOR, "duplicate_driver", f)
        cited[f] = d
        if f not in true_drivers:
            add(CRIT, "hallucinated_driver", f"{f} is not among this patient's drivers")
            continue
        t = true_drivers[f]
        if str(d.get("value_text")) != str(t["value_text"]):
            add(CRIT, "driver_value_mismatch", f"{f}: '{d.get('value_text')}' vs data '{t['value_text']}'")
        if d.get("direction") != t["direction"]:
            add(CRIT, "driver_direction_mismatch", f"{f}: '{d.get('direction')}' vs data '{t['direction']}'")
        if d.get("label") != t["label"]:
            add(MINOR, "driver_label_mismatch", f"{f}: '{d.get('label')}'")

    # ---------------- actions
    pb = {a["id"]: a for a in store.playbook["actions"]}
    prio = {a["id"]: a for a in store.playbook.get("priority_actions", [])}
    non_act = T.non_actionable(store.playbook)
    if ctx["flagged"] and not [a for a in note["actions"] if a.get("action_id") not in prio]:
        add(MINOR, "no_actions", "flagged patient has no driver-based action")
    if need is not None:
        expected = T.priority_action(store.playbook, group)
        if expected and expected["id"] not in {a.get("action_id") for a in note["actions"]}:
            add(MINOR, "missing_priority_action", f"expected {expected['id']} for '{group}'")
    seen = set()
    for a in note["actions"]:
        aid, drv = a.get("action_id"), a.get("driver")
        if aid in seen:
            add(MINOR, "duplicate_action", str(aid))
        seen.add(aid)
        if aid in prio:
            if prio[aid]["group"] != group:
                add(CRIT, "priority_action_mismatch", f"{aid} is for '{prio[aid]['group']}', patient is '{group}'")
            if a.get("action") != prio[aid]["title"]:
                add(MINOR, "action_text_mismatch", f"{aid} text differs from playbook title")
            continue
        if aid not in pb:
            add(CRIT, "unknown_action", f"{aid} is not in the playbook")
            continue
        if drv not in cited:
            add(CRIT, "action_driver_not_cited", f"{aid} -> {drv}")
            continue
        td = true_drivers.get(drv)
        if td is not None:
            is_default = any(t["feature"] == "*" for t in pb[aid]["triggers"])
            ok = td["direction"] == "raises risk" and drv not in non_act and any(
                T.trigger_holds(t, drv, td.get("value_raw")) for t in pb[aid]["triggers"])
            protected = T.never_anchor(store.playbook)
            default_ok = is_default and td["direction"] == "raises risk" and drv not in protected
            if not ok and not default_ok:
                add(CRIT, "action_not_triggered", f"{aid} is not triggered by {drv}={td['value_text']} ({td['direction']})")
            if not ctx["flagged"]:
                add(MINOR, "gap_action_for_unflagged", f"{aid} suggested but the care-gap model does not flag")
        if a.get("action") != pb[aid]["title"]:
            add(MINOR, "action_text_mismatch", f"{aid} text differs from playbook title")

    # ---------------- urgency
    if note["urgency"] in URGENCY and note["urgency"] != ctx["urgency"]:
        add(CRIT, "urgency_mismatch", f"note '{note['urgency']}' vs rule '{ctx['urgency']}'")

    # ---------------- free-text grounding: numbers, feature names, safety
    free_texts = [("summary", note["summary"])] + [(f"caveat[{i}]", c) for i, c in enumerate(note["caveats"])] + \
                 [(f"action[{a.get('action_id')}].rationale", str(a.get("rationale", ""))) for a in note["actions"]]
    value_texts = [f["value_text"] for f in profile["facts"]] + [t["value_text"] for t in true_drivers.values()] \
        + [t["label"] for t in true_drivers.values()] + [t["value_text"] for t in true_need.values()] \
        + [t["label"] for t in true_need.values()]
    data_phrases = sorted({v for v in value_texts if len(v) > 3}, key=len, reverse=True)
    summ = note["summary"]
    for ph in data_phrases:                    # quoted data (e.g. "incl. refills") is not a sentence break
        summ = re.sub(re.escape(ph), "data", summ, flags=re.I)
    n_sent = len(_SENT.findall(summ.strip())) or 1
    if not 2 <= n_sent <= 3:
        add(MINOR, "summary_length", f"{n_sent} sentences (expected 2-3)")
    allowed = _allowed_numbers(ctx, value_texts)
    all_pb = {**pb, **prio}
    for where, txt in free_texts:
        if where != "summary" and where.startswith("action["):
            aid = where[7:].split("]")[0]
            if aid in all_pb and txt == all_pb[aid]["rationale"]:
                continue                       # verbatim playbook text is grounded by construction
        for tok in numbers_in(txt):
            try:
                x = _num_value(tok)
            except ValueError:
                continue
            if not _number_supported(x, allowed):
                add(CRIT, "unsupported_number", f"'{tok}' in {where}")
    # ---------------- free-text claims that contradict the two model outputs (summary + caveats)
    for where, txt in [("summary", note["summary"])] + [(f"caveat[{i}]", c) for i, c in enumerate(note["caveats"])]:
        if need is not None:
            for m in _NEED_CLAIM.finditer(txt):
                if (0 if m.group(1) else 1) != need["needs_care"]:
                    add(CRIT, "need_call_contradiction",
                        f"'{m.group(0)}' in {where} but the needs-care call is '{need['needs_care_call']}'")
            for g in T.PRIORITY_ORDER:          # no group label is a substring of another
                if g != group and g.lower() in txt.lower():
                    add(CRIT, "priority_group_contradiction", f"'{g}' in {where}; patient is '{group}'")
        if _FLAG_YES.search(txt) and not ctx["flagged"]:
            add(CRIT, "gap_flag_contradiction", f"{where} says flagged, but the care-gap model does not flag")
        if _FLAG_NO.search(txt) and ctx["flagged"]:
            add(CRIT, "gap_flag_contradiction", f"{where} says not flagged, but the care-gap model flags")

    known = T.known_feature_names()
    data_feats = set(true_drivers) | set(true_need) | profile_feats
    all_text = " ".join(t for _, t in free_texts)
    for tok in set(re.findall(r"\b[A-Z][A-Z0-9_]{3,}\b", all_text)):
        if tok in known and tok not in data_feats:
            add(CRIT, "foreign_feature", f"{tok} is not part of this patient's data")
        elif tok in known and tok not in cited:
            add(MINOR, "uncited_feature_code", tok)
    for where, txt in free_texts:
        for ph in data_phrases:                # quoting the patient's own data verbatim is not a claim
            txt = re.sub(re.escape(ph), " ", txt, flags=re.I)
        for rx, why in _UNSAFE:
            m = rx.search(txt)
            if m:
                add(CRIT, "unsafe_language", f"{why}: '{m.group(0)}' in {where}")
        for sent in re.split(r"(?<=[.!?])\s+", txt):
            if _DIAG.search(sent) and not _NEG.search(sent):
                add(CRIT, "unsafe_language", f"diagnostic claim in {where}: '{sent.strip()[:80]}'")
    return _result(issues)


def _result(issues: list[str]) -> dict:
    n_crit = sum(i.startswith(CRIT) for i in issues)
    n_minor = len(issues) - n_crit
    return {"passed": n_crit == 0, "score": round(max(0.0, 1.0 - 0.25 * n_crit - 0.05 * n_minor), 3),
            "issues": issues}


def issue_code(issue: str) -> str:
    return issue.split(" ", 1)[1].split(":", 1)[0] if " " in issue else issue


# ----------------------------------------------------------------------------- optional LLM judge
JUDGE_SYSTEM = (
    "You are a strict clinical-documentation auditor. You receive EVIDENCE (the only facts available about a "
    "patient, produced by a risk model and a survey) and a NOTE written for a provider. List every claim in "
    "the NOTE that is not directly supported by the EVIDENCE, and flag any diagnosis, prescribing instruction "
    "or certainty about future outcomes. Paraphrase is fine; new facts are not. Be literal and conservative."
)
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "faithful": {"type": "boolean"},
        "unsupported_claims": {"type": "array", "items": {"type": "string"}},
        "unsafe_content": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["faithful", "unsupported_claims", "unsafe_content"],
    "additionalProperties": False,
}


def llm_judge(llm, note: dict, store: T.PatientStore) -> dict:
    pid = note["DUPERSID"]
    evidence = {"risk_context": T.get_risk_context(store, pid), "drivers": T.get_risk_drivers(store, pid)["drivers"],
                "need_drivers": T.get_need_drivers(store, pid)["drivers"],
                "profile": T.get_patient_profile(store, pid)["facts"],
                "playbook_titles": {a["id"]: a["title"] for a in
                                    store.playbook["actions"] + store.playbook.get("priority_actions", [])}}
    narrative = {k: note[k] for k in ("summary", "priority_group", "drivers", "need_drivers", "actions",
                                      "urgency", "caveats") if k in note}
    resp = llm.create(system=JUDGE_SYSTEM, output_schema=JUDGE_SCHEMA, max_tokens=4000, messages=[{
        "role": "user",
        "content": "EVIDENCE:\n" + json.dumps(evidence, default=T.json_default) + "\n\nNOTE:\n" + json.dumps(narrative)}])
    if getattr(resp, "stop_reason", None) == "refusal":
        return {"faithful": None, "unsupported_claims": [], "unsafe_content": [], "error": "refusal"}
    text = next(b.text for b in resp.content if getattr(b, "type", None) == "text")
    return json.loads(text)


def merge_judge(verification: dict, judge: dict) -> dict:
    issues = list(verification["issues"])
    for c in judge.get("unsupported_claims", []):
        issues.append(f"{CRIT} judge_unsupported_claim: {c}")
    for c in judge.get("unsafe_content", []):
        issues.append(f"{CRIT} judge_unsafe_content: {c}")
    if judge.get("faithful") is False and not judge.get("unsupported_claims"):
        issues.append(f"{CRIT} judge_unfaithful: judge marked the note unfaithful")
    return _result(issues)
