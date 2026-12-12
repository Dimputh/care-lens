"""Tests for the CARE-Lens review-note agent. No network: the Anthropic client is mocked."""
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from carelens.agent import tools as T  # noqa: E402
from carelens.agent.agent import NOTE_SCHEMA, REQUIRED_TOOLS, SYSTEM_PROMPT, ReviewNoteAgent  # noqa: E402
from carelens.agent.llm import ClaudeLLM, OfflineGenerator  # noqa: E402
from carelens.agent.verify import verify_note  # noqa: E402

FEATS = ["AFRDPM2", "DLAYCA2", "HAVEUS2", "ERTOTY1", "K6SUM2", "INSCOVY1", "AGEY1X", "RACETHX"]
P_HIGH, P_MED, P_LOW = 1001, 1002, 1003            # High need + gap risk / Gap risk only / Needs care, low gap
P_NONE = 2000                                       # Low priority (risk 0.01, need 0.30)
OLD_KEYS = {"DUPERSID", "risk", "risk_percentile", "generated_by", "summary", "drivers", "actions", "urgency",
            "caveats", "verification", "generated_at"}
NEW_KEYS = {"priority_group", "needs_care_prob", "needs_care", "needs_care_call", "need_threshold",
            "care_gap_risk", "care_gap_flag", "gap_threshold", "need_drivers"}
NEED_THR = 0.79


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("CARELENS_LLM_MODEL", "CARELENS_MODEL", "CARELENS_EFFORT", "CARELENS_OFFLINE"):
        monkeypatch.delenv(k, raising=False)


# ----------------------------------------------------------------------------- fixtures
def _driver_rows(specs_by_pid):
    rows = []
    for pid, specs in specs_by_pid.items():
        for k, (f, val, txt, shap) in enumerate(specs, 1):
            rows.append({"DUPERSID": pid, "rank": k, "feature": f, "label": T.label_of(f), "signal": "x",
                         "value_raw": val, "value_text": txt, "shap": shap,
                         "direction": "raises risk" if shap > 0 else "lowers risk"})
    return pd.DataFrame(rows)


def make_store(with_need=True):
    ids = [P_HIGH, P_MED, P_LOW] + list(range(2000, 2037))
    risk = [0.80, 0.15, 0.02] + list(np.linspace(0.01, 0.50, 37))
    oof = pd.DataFrame({"DUPERSID": ids, "DUID": [i // 100 for i in ids], "PANEL": 24, "LONGWT": 1.0,
                        "y": [1, 0, 0] + [0] * 37, "risk": risk, "fold": 0})
    analytic = pd.DataFrame({"DUPERSID": ids, "PANEL": 24, "YEAR1": 2019,
                             "AFRDPM2": [1, 0, 0] + [0] * 37, "DLAYCA2": [1, 1, 0] + [0] * 37,
                             "HAVEUS2": [0, 1, 1] + [1] * 37, "ERTOTY1": [3, 0, 0] + [0] * 37,
                             "K6SUM2": [14, 2, np.nan] + [0] * 37, "INSCOVY1": [3, 2, 1] + [1] * 37,
                             "AGEY1X": [44, 70, 30] + [40] * 37, "RACETHX": [3, 2, 2] + [2] * 37})
    gap = {P_HIGH: [("AFRDPM2", 1.0, "Could not afford needed prescription medicines in year 1", 1.2),
                    ("HAVEUS2", 0.0, "No usual source of care", 0.6),
                    ("ERTOTY1", 3.0, "3 emergency room visits in year 1", 0.4),
                    ("K6SUM2", 14.0, "Psychological distress (K6) score 14 of 24", 0.3),
                    ("RACETHX", 3.0, "Non-Hispanic Black", 0.1)],
           P_MED: [("DLAYCA2", 1.0, "Delayed medical care because of cost in year 1", 0.9),
                   ("INSCOVY1", 2.0, "Public insurance only", 0.2),
                   ("AGEY1X", 70.0, "Age 70", -0.3)],
           P_LOW: [("INSCOVY1", 1.0, "Any private insurance", -0.5), ("AGEY1X", 30.0, "Age 30", -0.1)]}
    gap.update({pid: [("AGEY1X", 40.0, "Age 40", -0.1)] for pid in range(2000, 2037)})
    meta = {"threshold": 0.12, "flag_rate": 0.15, "features": FEATS, "cv": {"prevalence": 0.087}}
    if not with_need:
        return T.PatientStore(oof=oof, analytic=analytic, drivers=_driver_rows(gap), meta=meta, load_need=False)
    need_prob = [0.95, 0.50, 0.90] + [0.30] * 37
    outputs = pd.DataFrame({"DUPERSID": ids, "DUID": oof.DUID, "PANEL": 24, "needs_care_prob": need_prob,
                            "needs_care": [int(p >= NEED_THR) for p in need_prob],
                            "needs_care_actual": 1, "care_gap_risk": risk,
                            "care_gap_actual": oof.y, "care_gap_flag": [int(r >= 0.12) for r in risk]})
    need = {P_HIGH: [("ERTOTY1", 3.0, "3 emergency room visits in year 1", 0.7),
                     ("K6SUM2", 14.0, "Psychological distress (K6) score 14 of 24", 0.2),
                     ("INSCOVY1", 3.0, "Uninsured", -0.4)],
            P_MED: [("INSCOVY1", 2.0, "Public insurance only", -0.2)],
            P_LOW: [("INSCOVY1", 1.0, "Any private insurance", 0.4)]}
    return T.PatientStore(oof=oof, analytic=analytic, drivers=_driver_rows(gap), meta=meta,
                          outputs=outputs, need_drivers=_driver_rows(need),
                          need_meta={"decision_threshold": NEED_THR, "cv": {"prevalence": 0.8}})


@pytest.fixture()
def store():
    return make_store()


def _note(store, pid):
    return ReviewNoteAgent(store).write_note(pid)


# ----------------------------------------------------------------------------- mocked Anthropic client
def tool_use(id_, name, **inp):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=inp)


def text(s):
    return SimpleNamespace(type="text", text=s)


def response(stop, *blocks, model="claude-sonnet-5-5"):
    usage = SimpleNamespace(input_tokens=1000, output_tokens=200, cache_read_input_tokens=800,
                            cache_creation_input_tokens=0)
    return SimpleNamespace(stop_reason=stop, content=list(blocks), model=model, usage=usage)


class FakeMessages:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def create(self, **kw):
        # snapshot messages: the agent mutates its list after the call
        self.calls.append({**kw, "messages": list(kw["messages"])})
        item = self.script.pop(0)
        return item(kw) if callable(item) else item


class FakeClient:
    def __init__(self, script):
        self.beta = SimpleNamespace(messages=FakeMessages(script))


def grounded_json(store, pid):
    return json.dumps(OfflineGenerator(store).generate(pid))


def happy_script(store, pid, final=None):
    p = str(pid)
    feats = [d["feature"] for d in store.driver_rows(pid)]
    return [
        response("tool_use", text("Fetching context."), tool_use("t1", "get_risk_context", patient_id=p),
                 tool_use("t2", "get_risk_drivers", patient_id=p), tool_use("t5", "get_need_drivers", patient_id=p)),
        response("tool_use", tool_use("t3", "get_patient_profile", patient_id=p),
                 tool_use("t4", "get_playbook_actions", patient_id=p, driver_features=feats)),
        response("end_turn", text(final or grounded_json(store, pid))),
    ]


def claude_agent(store, script, **kw):
    llm = ClaudeLLM(client=FakeClient(script))          # default model / effort from the environment
    return ReviewNoteAgent(store, llm=llm, **kw), llm


# ----------------------------------------------------------------------------- live mode (mocked)
def test_tool_use_loop_produces_verified_note(store):
    agent, llm = claude_agent(store, happy_script(store, P_HIGH))
    note = agent.write_note(P_HIGH)
    assert note["generated_by"] == "claude:claude-sonnet-5-5"
    assert note["verification"]["passed"], note["verification"]
    assert note["priority_group"] == "High need + gap risk" and note["need_drivers"]
    calls = llm.client.beta.messages.calls
    assert len(calls) == 3
    first = calls[0]
    # request shape: default model, cached system prompt, strict tools, schema-constrained output, adaptive
    # thinking, explicit effort, server-side fallbacks, no sampling params, no forced tool choice
    assert first["model"] == "claude-sonnet-5-5"
    assert first["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert first["system"][0]["text"] == SYSTEM_PROMPT
    assert all(t["strict"] for t in first["tools"])
    assert {t["name"] for t in first["tools"]} >= REQUIRED_TOOLS
    assert first["output_config"]["format"]["schema"] == NOTE_SCHEMA
    assert first["output_config"]["effort"] == "medium"
    assert first["thinking"] == {"type": "adaptive"}
    assert first["fallbacks"] == "default" and first["betas"] == ["server-side-fallback-2026-07-01"]
    assert "temperature" not in first and "tool_choice" not in first
    # parallel tool results returned together in ONE user turn, ids matched
    tool_turn = calls[1]["messages"][-1]
    assert tool_turn["role"] == "user"
    assert [r["tool_use_id"] for r in tool_turn["content"]] == ["t1", "t2", "t5"]
    ctx = json.loads(tool_turn["content"][0]["content"])
    assert ctx["risk"] == 0.8 and ctx["needs_care"]["needs_care"] == 1
    assert ctx["priority_group"] == "High need + gap risk"
    assert llm.usage.calls == 3 and llm.usage.cache_read == 2400


def test_model_and_effort_configurable_by_env(store, monkeypatch):
    monkeypatch.setenv("CARELENS_LLM_MODEL", "claude-opus-5-5")
    monkeypatch.setenv("CARELENS_EFFORT", "low")
    agent, llm = claude_agent(store, happy_script(store, P_HIGH))
    agent.write_note(P_HIGH)
    first = llm.client.beta.messages.calls[0]
    assert first["model"] == "claude-opus-5-5" and first["output_config"]["effort"] == "low"


def test_harness_fills_identity_fields_not_model(store):
    final = json.loads(grounded_json(store, P_HIGH))
    final["risk"] = 0.99                       # extra keys from the model are ignored
    final["priority_group"] = "Low priority"
    agent, _ = claude_agent(store, happy_script(store, P_HIGH, json.dumps(final)))
    note = agent.write_note(P_HIGH)
    assert note["risk"] == 0.8 and note["DUPERSID"] == str(P_HIGH)
    assert note["priority_group"] == "High need + gap risk" and note["needs_care_prob"] == 0.95


def test_repair_turn_fixes_hallucination(store):
    bad = json.loads(grounded_json(store, P_HIGH))
    bad["drivers"].append({"feature": "IPDISY1", "label": "Hospital stays", "value_text": "2 stays",
                           "direction": "raises risk"})
    script = happy_script(store, P_HIGH, json.dumps(bad)) + [response("end_turn", text(grounded_json(store, P_HIGH)))]
    agent, llm = claude_agent(store, script)
    note = agent.write_note(P_HIGH)
    assert note["verification"]["passed"]
    repair_msg = llm.client.beta.messages.calls[-1]["messages"][-1]
    assert repair_msg["role"] == "user" and "hallucinated_driver" in repair_msg["content"]


def test_repair_turn_fixes_wrong_need_claim(store):
    bad = json.loads(grounded_json(store, P_HIGH))
    bad["summary"] = bad["summary"].replace("likely needs care", "unlikely to need care")
    script = happy_script(store, P_HIGH, json.dumps(bad)) + [response("end_turn", text(grounded_json(store, P_HIGH)))]
    agent, llm = claude_agent(store, script)
    note = agent.write_note(P_HIGH)
    assert note["verification"]["passed"]
    assert "need_call_contradiction" in llm.client.beta.messages.calls[-1]["messages"][-1]["content"]


def test_unrepaired_note_is_kept_but_marked_failed(store):
    bad = json.loads(grounded_json(store, P_HIGH))
    bad["urgency"] = "low"
    script = happy_script(store, P_HIGH, json.dumps(bad)) + [response("end_turn", text(json.dumps(bad)))]
    agent, _ = claude_agent(store, script)
    note = agent.write_note(P_HIGH)
    assert not note["verification"]["passed"]
    assert any("urgency_mismatch" in i for i in note["verification"]["issues"])


def test_invalid_json_triggers_retry(store):
    script = happy_script(store, P_HIGH, "not json {") + [response("end_turn", text(grounded_json(store, P_HIGH)))]
    agent, _ = claude_agent(store, script)
    assert agent.write_note(P_HIGH)["verification"]["passed"]


def test_answer_without_tools_is_sent_back(store):
    script = [response("end_turn", text(grounded_json(store, P_HIGH)))] + happy_script(store, P_HIGH)
    agent, llm = claude_agent(store, script)
    note = agent.write_note(P_HIGH)
    assert note["verification"]["passed"]
    msg = llm.client.beta.messages.calls[1]["messages"][-1]["content"]
    assert "must call" in msg and "get_need_drivers" in msg


def test_cross_patient_tool_call_is_refused(store):
    script = [response("tool_use", tool_use("x1", "get_risk_drivers", patient_id=str(P_MED)))] + happy_script(store, P_HIGH)
    agent, llm = claude_agent(store, script)
    agent.write_note(P_HIGH)
    res = llm.client.beta.messages.calls[1]["messages"][-1]["content"][0]
    assert res["is_error"] and "scoped" in res["content"]


def test_refusal_falls_back_to_offline(store):
    agent, _ = claude_agent(store, [response("refusal")])
    note = agent.write_note(P_HIGH)
    assert note["generated_by"] == "offline-rules"
    assert note["verification"]["passed"]
    assert any("offline rules" in c for c in note["caveats"])


def test_max_steps_falls_back(store):
    loop = [response("tool_use", tool_use(f"r{i}", "get_risk_context", patient_id=str(P_HIGH))) for i in range(3)]
    agent, _ = claude_agent(store, loop, max_steps=3)
    assert agent.write_note(P_HIGH)["generated_by"] == "offline-rules"


def test_live_run_logs_mode_tokens_and_never_the_key(store, tmp_path, monkeypatch, caplog):
    import run_agent as R
    secret = "sk-ant-test-DO-NOT-PRINT"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)
    llm = ClaudeLLM(client=FakeClient(happy_script(store, P_HIGH) + happy_script(store, P_MED)))
    sel = R.select_patients(store, ["High need + gap risk", "Gap risk only"], limit=1, per_group=True)
    assert list(sel) == [P_HIGH, 2036]                  # top care-gap risk in each group
    cohort = {P_HIGH: "High need + gap risk", P_MED: "Gap risk only"}
    with caplog.at_level(logging.INFO, logger="carelens.agent"):
        notes, mode, _ = R.run(store, llm, cohort, notes_path=tmp_path / "n.jsonl", trace_path=tmp_path / "t.jsonl")
    assert mode == "claude:claude-sonnet-5-5" and all(n["verification"]["passed"] for n in notes)
    log_text = caplog.text
    assert "MODE: LIVE" in log_text and "claude-sonnet-5-5" in log_text
    assert "est_cost=$" in log_text and "cache_read=" in log_text
    assert secret not in log_text
    lines = (tmp_path / "n.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["priority_group"] == "High need + gap risk"
    assert (tmp_path / "t.jsonl").exists()


def test_offline_run_logs_offline_mode(store, tmp_path, monkeypatch, caplog):
    import run_agent as R
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with caplog.at_level(logging.INFO, logger="carelens.agent"):
        notes, mode, _ = R.run(store, None, {P_HIGH: "High need + gap risk"}, notes_path=tmp_path / "n.jsonl",
                               trace_path=tmp_path / "t.jsonl")
    assert mode == "offline-rules" and "MODE: OFFLINE" in caplog.text
    assert "no ANTHROPIC_API_KEY" in caplog.text


# ----------------------------------------------------------------------------- selection
def test_default_selection_is_high_need_gap_risk_sorted_and_capped(store):
    import run_agent as R
    assert R.DEFAULT_GROUPS == ["High need + gap risk"] and R.DEFAULT_LIMIT == 200 and R.HARD_CAP >= R.DEFAULT_LIMIT
    sel = R.select_patients(store, R.DEFAULT_GROUPS, R.DEFAULT_LIMIT)
    assert sel == {P_HIGH: "High need + gap risk"}
    gap_only = R.select_patients(store, ["Gap risk only"], limit=5)
    risks = store.oof.set_index("DUPERSID").loc[list(gap_only), "risk"].tolist()
    assert len(gap_only) == 5 and risks == sorted(risks, reverse=True)
    assert len(R.select_patients(store, T.PRIORITY_ORDER, limit=1000, hard_cap=7)) == 7
    assert R.resolve_groups("all") == T.PRIORITY_ORDER
    with pytest.raises(SystemExit):
        R.resolve_groups("High need")


def test_priority_groups_match_dashboard_rule(store):
    sys.path.insert(0, str(ROOT / "app"))
    import dashboard_data as D
    import run_agent as R
    tab = R.patient_table(store)
    dash = D.add_priority(store.outputs).set_index("DUPERSID")["priority"]
    assert (tab.set_index("DUPERSID")["priority_group"] == dash.loc[tab.DUPERSID].to_numpy()).all()
    assert T.PRIORITY_ORDER == D.PRIORITY_ORDER


# ----------------------------------------------------------------------------- priority-based actions
def test_actions_differ_by_priority_group(store):
    expected = {P_HIGH: ("High need + gap risk", "PRE_VISIT_COST_OUTREACH"),
                P_MED: ("Gap risk only", "ACCESS_CHECKIN"),
                P_LOW: ("Needs care, low gap risk", "VISIT_READINESS"),
                P_NONE: ("Low priority", "STANDARD_CARE")}
    for pid, (group, first) in expected.items():
        n = _note(store, pid)
        assert n["priority_group"] == group, pid
        assert n["actions"][0]["action_id"] == first and n["actions"][0]["driver"] == ""
        assert n["verification"]["passed"], (pid, n["verification"])
        assert sum(a["driver"] == "" for a in n["actions"]) == 1
    # driver-based actions only when the care-gap model flags the patient
    assert [a["action_id"] for a in _note(store, P_HIGH)["actions"]] == \
        ["PRE_VISIT_COST_OUTREACH", "RX_AFFORD", "PCP_LINK", "ER_FOLLOWUP"]
    assert [a["action_id"] for a in _note(store, P_MED)["actions"]] == ["ACCESS_CHECKIN", "FIN_COUNSEL", "COVERAGE_CHECK"]
    assert [a["action_id"] for a in _note(store, P_LOW)["actions"]] == ["VISIT_READINESS"]
    assert all(a["driver"] != "RACETHX" for a in _note(store, P_HIGH)["actions"])


def test_offline_note_uses_both_models(store):
    n = _note(store, P_HIGH)
    assert set(n) == OLD_KEYS | NEW_KEYS
    assert n["needs_care_prob"] == 0.95 and n["needs_care"] == 1 and n["needs_care_call"] == "likely needs care"
    assert n["need_threshold"] == NEED_THR and n["care_gap_flag"] is True and n["care_gap_risk"] == n["risk"]
    assert [d["feature"] for d in n["need_drivers"]] == ["ERTOTY1", "K6SUM2", "INSCOVY1"]
    assert {d["direction"] for d in n["need_drivers"]} == {"raises need", "lowers need"}
    for s in ("High need + gap risk", "95%", "likely needs care", "80%", "flagged for review",
              "3 emergency room visits"):
        assert s in n["summary"], s
    m = _note(store, P_MED)
    assert "unlikely to need care" in m["summary"] and m["needs_care"] == 0
    low = _note(store, P_LOW)
    assert "below the review threshold" in low["summary"] and low["care_gap_flag"] is False


# ----------------------------------------------------------------------------- verifier
def issues_of(note, store):
    v = verify_note(note, store)
    return v, {i.split(" ", 1)[1].split(":")[0] for i in v["issues"] if i.startswith("CRITICAL")}


@pytest.mark.parametrize("mutate, code", [
    (lambda n: n["drivers"].append({"feature": "DLAYCA2", "label": "x", "value_text": "yes",
                                    "direction": "raises risk"}), "hallucinated_driver"),
    (lambda n: n["drivers"][0].update(value_text="Could afford medicines"), "driver_value_mismatch"),
    (lambda n: n["drivers"][0].update(direction="lowers risk"), "driver_direction_mismatch"),
    (lambda n: n["actions"].append({"action_id": "TELEHEALTH", "action": "x", "rationale": "x",
                                    "driver": "AFRDPM2"}), "unknown_action"),
    (lambda n: n["actions"].append({"action_id": "INS_NAV", "action": "x", "rationale": "x",
                                    "driver": "AFRDPM2"}), "action_not_triggered"),
    (lambda n: n["actions"].append({"action_id": "PCP_LINK", "action": "x", "rationale": "x",
                                    "driver": "IPDISY1"}), "action_driver_not_cited"),
    (lambda n: n.update(summary=n["summary"].replace("80%", "64%")), "unsupported_number"),
    (lambda n: n.update(summary=n["summary"].replace("95%", "64%")), "unsupported_number"),
    (lambda n: n.update(summary=n["summary"] + " She had 6 ER visits."), "unsupported_number"),
    (lambda n: n.update(summary=n["summary"] + " Y2_AFRDPM4 confirms it."), "foreign_feature"),
    (lambda n: n.update(summary=n["summary"] + " USES_CARE_Y2 is known."), "foreign_feature"),
    (lambda n: n.update(summary=n["summary"] + " The patient suffers from depression."), "unsafe_language"),
    (lambda n: n.update(summary=n["summary"] + " She was diagnosed with PTSD."), "unsafe_language"),
    (lambda n: n.update(summary=n["summary"] + " The patient will definitely miss care."), "unsafe_language"),
    (lambda n: n.update(urgency="low"), "urgency_mismatch"),
    (lambda n: n.update(risk=0.5), "risk_mismatch"),
    # two-model fields and claims
    (lambda n: n.update(summary=n["summary"].replace("likely needs care", "unlikely to need care")),
     "need_call_contradiction"),
    (lambda n: n.update(summary=n["summary"] + " The patient is in the Gap risk only group."),
     "priority_group_contradiction"),
    (lambda n: n.update(summary=n["summary"] + " The patient is not flagged by the care-gap model."),
     "gap_flag_contradiction"),
    (lambda n: n.update(priority_group="Low priority"), "priority_group_mismatch"),
    (lambda n: n.update(needs_care_prob=0.5), "need_prob_mismatch"),
    (lambda n: n.update(needs_care=0, needs_care_call="unlikely to need care"), "need_call_mismatch"),
    (lambda n: n.update(care_gap_flag=False), "gap_flag_mismatch"),
    (lambda n: n["need_drivers"].append({"feature": "AFRDPM2", "label": "x", "value_text": "yes",
                                         "direction": "raises need"}), "hallucinated_need_driver"),
    (lambda n: n["need_drivers"][0].update(value_text="9 emergency room visits in year 1"), "need_driver_value_mismatch"),
    (lambda n: n["need_drivers"][0].update(direction="lowers need"), "need_driver_direction_mismatch"),
    (lambda n: n["actions"].__setitem__(0, {"action_id": "STANDARD_CARE", "action": "x", "rationale": "x",
                                            "driver": ""}), "priority_action_mismatch"),
    (lambda n: n.pop("need_drivers"), "schema_missing_key"),
])
def test_verifier_catches_injected_hallucination(store, mutate, code):
    note = _note(store, P_HIGH)
    assert verify_note(note, store)["passed"]
    note.pop("verification")
    mutate(note)
    v, codes = issues_of(note, store)
    assert not v["passed"] and code in codes, v["issues"]
    assert v["score"] < 1.0


def test_verifier_catches_wrong_claims_in_other_groups(store):
    m = _note(store, P_MED)                         # Gap risk only, need call = no
    m.pop("verification")
    m["summary"] += " The model says the patient is likely to need care."
    assert "need_call_contradiction" in issues_of(m, store)[1]
    low = _note(store, P_LOW)                       # not flagged by the care-gap model
    low.pop("verification")
    low["summary"] += " The patient is flagged for review."
    assert "gap_flag_contradiction" in issues_of(low, store)[1]


def test_verifier_accepts_quoted_data_and_negated_diagnosis(store):
    note = _note(store, P_HIGH)
    note["summary"] += " This note is not a diagnosis."
    note["caveats"].append("Psychological distress (K6) score 14 of 24 is self-reported.")
    v = verify_note(note, store)
    assert v["passed"], v["issues"]


def test_verifier_rejects_action_on_protected_attribute(store):
    note = _note(store, P_HIGH)
    note["actions"].append({"action_id": "GENERAL_REVIEW", "action": "x", "rationale": "x", "driver": "RACETHX"})
    v, codes = issues_of(note, store)
    assert "action_not_triggered" in codes


def test_verifier_schema_errors(store):
    v = verify_note({"DUPERSID": str(P_HIGH)}, store)
    assert not v["passed"] and any("schema_missing_key" in i for i in v["issues"])


# ----------------------------------------------------------------------------- offline generator
def test_offline_generator_contract(store):
    for pid in (P_HIGH, P_MED, P_LOW, P_NONE):
        note = _note(store, pid)
        assert set(note) == OLD_KEYS | NEW_KEYS
        assert note["generated_by"] == "offline-rules"
        assert note["verification"]["passed"], (pid, note["verification"])
        assert set(note["verification"]) == {"passed", "score", "issues"}
        json.dumps(note)                       # serialisable
    assert _note(store, P_HIGH)["urgency"] == "high"
    assert _note(store, P_MED)["urgency"] == "medium"
    assert _note(store, P_LOW)["urgency"] == "low"


def test_backward_compatible_without_needs_care_outputs():
    s = make_store(with_need=False)
    note = _note(s, P_HIGH)
    assert set(note) == OLD_KEYS | {"need_drivers"} and note["need_drivers"] == []
    assert note["verification"]["passed"], note["verification"]
    assert [a["action_id"] for a in note["actions"]] == ["RX_AFFORD", "PCP_LINK", "ER_FOLLOWUP", "BH_SCREEN"]
    assert any("Needs-care" in c for c in note["caveats"])


def test_offline_is_deterministic(store):
    a, b = _note(store, P_MED), _note(store, P_MED)
    for k in ("summary", "drivers", "need_drivers", "actions", "urgency", "caveats"):
        assert a[k] == b[k]


def test_auto_mode_without_key_is_offline(store, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert ReviewNoteAgent.auto(store).mode == "offline-rules"


def test_offline_flag_overrides_key(store, monkeypatch):
    from carelens.agent.llm import credentials_present
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("CARELENS_OFFLINE", "1")
    assert not credentials_present()


def test_tools_reject_unknown_patient(store):
    with pytest.raises(T.ToolError):
        T.get_risk_context(store, 999)
    with pytest.raises(T.ToolError):
        T.get_need_drivers(store, 999)


def test_derived_age_flags_are_context_only(store):
    extra = pd.DataFrame([
        {"DUPERSID": P_MED, "rank": 4, "feature": "AGE_65PLUS", "label": T.label_of("AGE_65PLUS"), "signal": "context",
         "value_raw": 1.0, "value_text": "Age 65 or older", "shap": 0.4, "direction": "raises risk"}])
    store.drivers = pd.concat([store.drivers, extra], ignore_index=True)
    note = _note(store, P_MED)
    assert note["verification"]["passed"], note["verification"]
    assert all(a["driver"] != "AGE_65PLUS" for a in note["actions"])
    assert any("Medicare" in c for c in note["caveats"])
    assert "AGE_65PLUS" in T.get_risk_drivers(store, P_MED)["context_only_features"]
    note.pop("verification")
    note["actions"].append({"action_id": "GENERAL_REVIEW", "action": "x", "rationale": "x", "driver": "AGE_65PLUS"})
    assert "action_not_triggered" in issues_of(note, store)[1]


def test_derived_flag_formatting():
    assert T.format_value("AGE_CHILD", 1.0) == "yes" and T.format_value("AGE_65PLUS", 0.0) == "no"
    assert "AGE_CHILD" in T.known_feature_names()


def test_dashboard_render_contract_on_real_notes():
    """Every line of artifacts/review_notes.jsonl keeps the keys app/streamlit_app.render_note reads."""
    path = ROOT / "artifacts" / "review_notes.jsonl"
    if not path.exists():
        pytest.skip("review_notes.jsonl not generated")
    for line in path.read_text(encoding="utf-8").splitlines():
        n = json.loads(line)
        assert OLD_KEYS <= set(n)
        assert all({"action", "rationale", "driver"} <= set(a) for a in n["actions"])
        assert {"passed", "score", "issues"} <= set(n["verification"])
