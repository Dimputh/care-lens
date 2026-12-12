"""Version 2 live agent: strict summary checks (no Ollama needed)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from carelens.agent import tools as T  # noqa: E402
from carelens.agent.agent_v2 import SummaryAgentV2, summary_issues  # noqa: E402
from run_agent import select_patients  # noqa: E402


class FakeLLM:
    model, backend = "fake", "ollama"

    def __init__(self, replies):
        self.replies = list(replies)

    def _chat(self, msgs, fmt=None):
        r = self.replies.pop(0)
        return {"message": {"content": r if isinstance(r, str) else json.dumps(r)}}


@pytest.fixture(scope="module")
def case():
    store = T.PatientStore()
    pid = str(list(select_patients(store, ["High need + gap risk"], 60))[59])
    ctx, gap, need, _ = SummaryAgentV2(store, FakeLLM([])).facts(pid)
    g = [d["value_text"] for d in gap if d["direction"] == "raises risk"]
    n = [d["value_text"] for d in need if d["direction"] == "raises need"]
    good = {"scores": f"The patient is in the priority group {ctx['priority_group']} and is flagged for review: the "
                      f"needs-care model estimates a {ctx['needs_care']['needs_care_pct_text']} chance of using care next "
                      f"year, and the care-gap model estimates a {ctx['risk_pct_text']} chance of a care gap next year.",
            "care_gap_reasons": f"The care-gap score is raised by {', '.join(g[:2])}.",
            "needs_care_reasons": f"The needs-care score is raised by {' and '.join(n[:2])}."}
    return store, pid, ctx, gap, need, good


def test_good_summary_passes(case):
    _, _, ctx, gap, need, good = case
    assert summary_issues(good, ctx, gap, need) == []


@pytest.mark.parametrize("key,old,new", [
    ("scores", "chance of a care gap next year.", "chance of a care gap. 15% of patients in this group are flagged."),
    ("scores", "is flagged for review", "is not flagged for review"),
    ("scores", "High need + gap risk", "High need"),
    ("care_gap_reasons", ".", " and no transportation."),
    ("care_gap_reasons", "is raised by", "is lowered by"),
    ("needs_care_reasons", ".", ". Refer to social services."),
    ("needs_care_reasons", "The needs-care score is raised by", "The needs-care outputs were unavailable:"),
])
def test_bad_summaries_are_rejected(case, key, old, new):
    _, _, ctx, gap, need, good = case
    bad = dict(good)
    i = bad[key].rindex(old)
    bad[key] = bad[key][:i] + new + bad[key][i + len(old):]
    assert summary_issues(bad, ctx, gap, need)


def test_repair_then_pass_and_code_fills_the_rest(case):
    store, pid, ctx, gap, need, good = case
    a = SummaryAgentV2(store, FakeLLM([dict(good, scores="Bad."), good]))
    note = a.write_note(pid)
    assert note["verification"]["passed"] and len(a.attempts) == 2
    assert note["drivers"] and note["need_drivers"] and note["actions"] and len(note["caveats"]) >= 2
    assert note["generated_by"].startswith("ollama-v2")


def test_no_answer_is_a_labelled_fallback(case):
    store, pid, *_ = case
    note = SummaryAgentV2(store, FakeLLM(["not json"])).write_note(pid)
    assert note["generated_by"] == "offline-rules" and note["verification"]["passed"]


def test_playbook_accepts_list_sent_as_text(case):
    store, pid, _, gap, *_ = case
    feats = [d["feature"] for d in gap]
    assert T.get_playbook_actions(store, pid, json.dumps(feats)) == T.get_playbook_actions(store, pid, feats)
