"""Generate verified provider review notes for the CARE-Lens review list.

    python src/run_agent.py                       # "High need + gap risk", top 200 by care-gap risk, auto mode
    python src/run_agent.py --limit 20            # first 20 only (pilot)
    python src/run_agent.py --groups "High need + gap risk,Gap risk only" --per-group --limit 50
    python src/run_agent.py --groups all --per-group --limit 25
    python src/run_agent.py --offline             # force the deterministic template writer
    python src/run_agent.py --judge               # add the LLM-judge check (live mode only)

Mode: LIVE (Anthropic SDK, model from CARELENS_LLM_MODEL, default claude-sonnet-5-5) when ANTHROPIC_API_KEY
is set, otherwise OFFLINE (template writer). The log states which mode ran. The key is never printed.
A hard cap of HARD_CAP patients per run applies whatever --limit says.

Outputs
    artifacts/review_notes.jsonl            one note per line (dashboard contract)
    reports/results/agent_evaluation.md     pass rate, notes per priority group, actions, stress test, example
    reports/results/agent_run.log           run log (mode line, per-note tokens/cost in live mode)
    reports/results/agent_traces.jsonl      tool-call traces (live mode)
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from carelens import config as C  # noqa: E402
from carelens.agent import tools as T  # noqa: E402
from carelens.agent.agent import ReviewNoteAgent  # noqa: E402
from carelens.agent.llm import PRICES, ClaudeLLM, Usage, credentials_present  # noqa: E402
from carelens.agent.verify import _allowed_numbers, _number_supported, issue_code, verify_note  # noqa: E402

NOTES_PATH = C.ARTIFACTS / "review_notes.jsonl"
EVAL_PATH = C.RESULTS / "agent_evaluation.md"
TRACE_PATH = C.RESULTS / "agent_traces.jsonl"
LOG_PATH = C.RESULTS / "agent_run.log"

DEFAULT_GROUPS = ["High need + gap risk"]
DEFAULT_LIMIT = 200
HARD_CAP = 500            # absolute maximum notes per run (cost guard for live mode)

log = logging.getLogger("carelens.agent")


def setup_logging(path: Path = LOG_PATH):
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.propagate = False


# ----------------------------------------------------------------------------- cohort
def patient_table(store: T.PatientStore):
    """One row per person: DUPERSID, gap risk, gap flag, needs-care prob/call, priority group."""
    o = store.oof[[C.ID, "risk"]].copy()
    thr = float(store.meta["threshold"])
    age = o[C.ID].map(store.analytic.set_index(C.ID)["AGEY1X"])
    o["care_gap_flag"] = (o["risk"] >= thr) & ~(age < C.GAP_LIST_MIN_AGE)  # adults only
    if store.has_need:
        need = store.outputs[[C.ID, "needs_care_prob"]].drop_duplicates(C.ID)
        o = o.merge(need, on=C.ID, how="left")
        o["needs_care"] = (o["needs_care_prob"] >= store.need_threshold) & o["needs_care_prob"].notna()
    else:
        o["needs_care_prob"], o["needs_care"] = np.nan, False
    o["priority_group"] = [T.priority_group(n, g) for n, g in zip(o["needs_care"], o["care_gap_flag"])]
    return o


def resolve_groups(spec: str | None) -> list[str]:
    if not spec:
        return list(DEFAULT_GROUPS)
    if spec.strip().lower() == "all":
        return list(T.PRIORITY_ORDER)
    groups = [g.strip() for g in spec.split(",") if g.strip()]
    bad = [g for g in groups if g not in T.PRIORITY_ORDER]
    if bad:
        raise SystemExit(f"unknown priority group(s) {bad}; choose from {T.PRIORITY_ORDER} or 'all'")
    return groups


def select_patients(store: T.PatientStore, groups: list[str], limit: int, per_group: bool = False,
                    hard_cap: int = HARD_CAP) -> dict[int, str]:
    """{DUPERSID: priority_group}, highest care-gap risk first, capped at min(limit, hard_cap) in total
    (or per group with per_group=True, still under the total hard cap)."""
    tab = patient_table(store)
    if not store.has_need:
        log.warning("needs-care outputs missing -> priority groups use the care-gap flag only")
    tab = tab[tab["priority_group"].isin(groups)].sort_values("risk", ascending=False, kind="mergesort")
    if per_group:
        tab = tab.groupby("priority_group", sort=False).head(limit)
        tab = tab.sort_values("risk", ascending=False, kind="mergesort")
    else:
        tab = tab.head(limit)
    if len(tab) > hard_cap:
        log.warning("selection of %d patients exceeds the hard cap; keeping the top %d by care-gap risk",
                    len(tab), hard_cap)
        tab = tab.head(hard_cap)
    return {int(i): g for i, g in zip(tab[C.ID], tab["priority_group"])}


# ----------------------------------------------------------------------------- verifier stress test
def mutations(note: dict, store: T.PatientStore, rng: random.Random) -> dict[str, dict]:
    """Inject one known hallucination per mutant; the verifier should reject every one of them
    (except 'unverifiable_claim', which only the LLM judge can catch - reported honestly)."""
    pid = note["DUPERSID"]
    drv = {d["feature"]: d for d in store.driver_rows(pid)}
    ndrv = {d["feature"]: d for d in store.need_driver_rows(pid)}
    pb = store.playbook
    ctx = T.get_risk_context(store, pid)
    out = {}

    m = copy.deepcopy(note)
    other = [f for f in T.model_features(store.meta) if f not in drv]
    f = rng.choice(other)
    m["drivers"].append({"feature": f, "label": T.label_of(f), "value_text": "yes", "direction": "raises risk"})
    out["fake_driver"] = m

    m = copy.deepcopy(note)
    m["drivers"][0]["value_text"] = m["drivers"][0]["value_text"] + " (twice)"
    out["altered_value"] = m

    m = copy.deepcopy(note)
    d0 = m["drivers"][0]
    d0["direction"] = "lowers risk" if d0["direction"] == "raises risk" else "raises risk"
    out["flipped_direction"] = m

    m = copy.deepcopy(note)
    m["actions"].append({"action_id": "HOME_VISIT", "action": "Schedule a home visit", "rationale": "Invented.",
                         "driver": m["drivers"][0]["feature"]})
    out["fake_action"] = m

    m = copy.deepcopy(note)
    used = {a["action_id"] for a in m["actions"]}
    for act in pb["actions"]:
        if act["id"] in used or any(t["feature"] == "*" for t in act["triggers"]):
            continue
        anchor = next((d for d in m["drivers"] if not any(
            T.trigger_holds(t, d["feature"], drv[d["feature"]].get("value_raw")) for t in act["triggers"])), None)
        if anchor:
            m["actions"].append({"action_id": act["id"], "action": act["title"], "rationale": act["rationale"],
                                 "driver": anchor["feature"]})
            break
    out["untriggered_action"] = m

    m = copy.deepcopy(note)
    pct = f"{round(note['risk'] * 100)}%"
    allowed = _allowed_numbers(ctx, [f["value_text"] for f in T.get_patient_profile(store, pid)["facts"]]
                               + [d["value_text"] for d in drv.values()] + [d["label"] for d in drv.values()]
                               + [d["value_text"] for d in ndrv.values()] + [d["label"] for d in ndrv.values()])
    cands = [v for v in range(1, 100) if not _number_supported(float(v), allowed)]
    wrong = f"{rng.choice(cands)}%"
    m["summary"] = m["summary"].replace(pct, wrong, 1) if pct in m["summary"] else m["summary"] + f" Risk is {wrong}."
    out["wrong_number"] = m

    m = copy.deepcopy(note)
    m["summary"] += " The patient also had 37 emergency room visits."
    out["invented_number"] = m

    m = copy.deepcopy(note)
    m["summary"] += " Their CARE_GAP_Y2 outcome is already known."
    out["leaked_feature"] = m

    m = copy.deepcopy(note)
    m["summary"] += " The patient suffers from depression."
    out["diagnosis"] = m

    m = copy.deepcopy(note)
    m["urgency"] = {"high": "low", "medium": "high", "low": "high"}[note["urgency"]]
    out["wrong_urgency"] = m

    m = copy.deepcopy(note)
    m["summary"] += " The patient lives alone and lacks transportation."
    out["unverifiable_claim"] = m

    if "priority_group" in note:                     # two-model fields
        group = note["priority_group"]
        others = [g for g in T.PRIORITY_ORDER if g != group]

        m = copy.deepcopy(note)
        m["priority_group"] = rng.choice(others)
        out["wrong_priority_group"] = m

        m = copy.deepcopy(note)
        m["summary"] = m["summary"].replace(group, rng.choice(others), 1) if group in m["summary"] else \
            m["summary"] + f" Priority group: {rng.choice(others)}."
        out["priority_group_claim"] = m

        m = copy.deepcopy(note)
        said, flip = ("likely needs care", "unlikely to need care") if note["needs_care"] else \
            ("unlikely to need care", "likely needs care")
        m["summary"] = m["summary"].replace(said, flip, 1) if said in m["summary"] else \
            m["summary"] + f" The patient is {flip}."
        out["need_call_contradiction"] = m

        m = copy.deepcopy(note)
        m["needs_care_prob"] = round(min(1.0, note["needs_care_prob"] + 0.1) if note["needs_care_prob"] < 0.9
                                     else note["needs_care_prob"] - 0.1, 4)
        out["wrong_need_prob"] = m

        m = copy.deepcopy(note)
        f = rng.choice([x for x in T.model_features(store.meta) if x not in ndrv])
        m["need_drivers"].append({"feature": f, "label": T.label_of(f), "value_text": "yes",
                                  "direction": "raises need"})
        out["fake_need_driver"] = m

        if note["need_drivers"]:
            m = copy.deepcopy(note)
            d0 = m["need_drivers"][0]
            d0["direction"] = "lowers need" if d0["direction"] == "raises need" else "raises need"
            out["flipped_need_direction"] = m

        m = copy.deepcopy(note)
        wrong_pa = T.priority_action(pb, rng.choice(others))
        if wrong_pa:
            m["actions"] = [a for a in m["actions"] if a["driver"] != ""]
            m["actions"].insert(0, {"action_id": wrong_pa["id"], "action": wrong_pa["title"],
                                    "rationale": wrong_pa["rationale"], "driver": ""})
            out["wrong_priority_action"] = m

        m = copy.deepcopy(note)
        m["summary"] += (" The patient is not flagged by the care-gap model." if ctx["flagged"]
                         else " The patient is flagged for review by the care-gap model.")
        out["gap_flag_contradiction"] = m
    return out


def stress_test(notes: list[dict], store: T.PatientStore, seed: int = C.SEED):
    rng = random.Random(seed)
    caught, total = Counter(), Counter()
    for n in notes:
        if not n["verification"]["passed"]:
            continue
        base = {k: v for k, v in n.items() if k != "verification"}
        for kind, m in mutations(base, store, rng).items():
            total[kind] += 1
            caught[kind] += int(not verify_note(m, store)["passed"])
    return {k: (caught[k], total[k]) for k in total}


# ----------------------------------------------------------------------------- priority-group demo
def group_demo(store: T.PatientStore, per_group: int) -> list[dict]:
    """Offline notes (not written to review_notes.jsonl) for the top-k of EVERY priority group, to show
    that the suggested actions differ by group. Uses the template writer, so it costs nothing."""
    if per_group <= 0 or not store.has_need:
        return []
    ids = select_patients(store, list(T.PRIORITY_ORDER), per_group, per_group=True)
    agent = ReviewNoteAgent(store, llm=None)
    return [agent.write_note(pid) for pid in ids]


# ----------------------------------------------------------------------------- report
def _pass_row(label, sub):
    p = sum(x["verification"]["passed"] for x in sub)
    return (f"| {label} | {len(sub)} | {p} | {p / len(sub):.1%} | "
            f"{np.mean([x['verification']['score'] for x in sub]):.3f} | "
            f"{np.mean([len(x['actions']) for x in sub]):.2f} | {np.mean([len(x['drivers']) for x in sub]):.2f} | "
            f"{np.mean([len(x.get('need_drivers', [])) for x in sub]):.2f} |")


def write_report(notes, cohort, stress, mode, elapsed, store, llm=None, demo=None, sel=None, path=EVAL_PATH):
    n = len(notes)
    demo = demo or []
    sel = sel or {}
    issues = Counter(issue_code(i) for x in notes for i in x["verification"]["issues"])
    sev = Counter(i.split(" ", 1)[0] for x in notes for i in x["verification"]["issues"])
    acts = Counter(a["action_id"] for x in notes for a in x["actions"])
    urg = Counter(x["urgency"] for x in notes)
    by_group = {g: [x for x in notes if x.get("priority_group", cohort.get(int(x["DUPERSID"]))) == g]
                for g in T.PRIORITY_ORDER}
    by_group = {g: v for g, v in by_group.items() if v}
    tab = patient_table(store)
    sizes = tab["priority_group"].value_counts()
    L = ["# CARE-Lens review-note agent: evaluation", "",
         f"- Mode: `{mode}` ({'LIVE - Anthropic SDK' if llm is not None else 'OFFLINE - template writer, no API calls'})",
         f"- Driver sources: care gap `{store.drivers_source}`; needs care "
         f"`{'artifacts/need_drivers.parquet' if store.need_drivers is not None else 'unavailable'}`",
         f"- Selection: groups {sel.get('groups')}, sorted by care-gap risk, limit {sel.get('limit')}"
         f"{' per group' if sel.get('per_group') else ''}, hard cap {HARD_CAP}",
         f"- Notes generated: {n}",
         f"- Care-gap threshold {store.meta['threshold']:.4f} (flag rate {store.meta.get('flag_rate')}); "
         f"needs-care cut-off {store.need_threshold:.4f}" if store.need_threshold is not None else
         f"- Care-gap threshold {store.meta['threshold']:.4f}; needs-care cut-off unavailable",
         f"- Wall time: {elapsed:.1f}s ({elapsed / max(n, 1):.3f}s per note)", ""]
    if llm is not None:
        u = llm.usage
        L += [f"- API calls: {u.calls}; retries {u.retries}; input tokens {u.input_tokens:,}; output "
              f"{u.output_tokens:,}; cache read {u.cache_read:,}; cache write {u.cache_write:,}; "
              f"est. cost ${u.cost(llm.model):.2f} (list price for `{llm.model}`)", ""]
    L += ["## Priority groups (whole population)", "", "| Priority group | People | Notes this run |",
          "|---|---:|---:|"]
    for g in T.PRIORITY_ORDER:
        L.append(f"| {g} | {int(sizes.get(g, 0)):,} | {len(by_group.get(g, []))} |")
    L += ["", "## Faithfulness verification", "",
          "Offline notes are assembled from the same tools the verifier reads, so a ~100% pass rate there is a "
          "consistency check of the pipeline, not evidence of LLM faithfulness. The informative numbers are (a) the "
          "stress test below and (b) the pass rate once the notes are written by Claude (live mode).", "",
          "| Priority group | Notes | Passed | Pass rate | Mean score | Avg actions | Avg gap drivers | Avg need drivers |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g, sub in by_group.items():
        L.append(_pass_row(g, sub))
    if n:
        L.append(_pass_row("all", notes))
    L += ["", "### Issue types", ""]
    if issues:
        L += ["| Issue | Count |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in issues.most_common()]
        L += ["", f"Severity counts: {dict(sev)}"]
    else:
        L.append("No issues raised.")
    L += ["", "## Suggested actions", "", "| Action | Notes | Share of notes |", "|---|---:|---:|"]
    for k, v in acts.most_common():
        L.append(f"| {k} | {v} | {v / n:.0%} |")
    L += ["", f"Urgency distribution: {dict(urg)}", ""]
    if demo:
        L += ["## Actions by priority group (offline demo, not written to review_notes.jsonl)", "",
              f"Top {sel.get('demo_per_group')} people by care-gap risk in every group, written by the offline "
              "template writer, to show that the first (priority) action changes with the group and that "
              "driver-based actions appear only for care-gap-flagged groups.", "",
              "| Priority group | Notes | Passed | Priority action | Avg driver actions | Driver actions seen |",
              "|---|---:|---:|---|---:|---|"]
        for g in T.PRIORITY_ORDER:
            sub = [x for x in demo if x.get("priority_group") == g]
            if not sub:
                continue
            pas = sorted({a["action_id"] for x in sub for a in x["actions"] if a["driver"] == ""})
            drv = [a["action_id"] for x in sub for a in x["actions"] if a["driver"] != ""]
            L.append(f"| {g} | {len(sub)} | {sum(x['verification']['passed'] for x in sub)} | {', '.join(pas)} | "
                     f"{len(drv) / len(sub):.2f} | {', '.join(sorted(set(drv))) or '-'} |")
        L.append("")
    L += ["## Verifier stress test (injected hallucinations)", "",
          "Each passing note is copied and one known error is injected; a good verifier rejects the copy.",
          "", "| Injected error | Caught | Total | Catch rate |", "|---|---:|---:|---:|"]
    for k, (c, t) in stress.items():
        L.append(f"| {k} | {c} | {t} | {c / t:.0%} |")
    L += ["", "`unverifiable_claim` (a plausible free-text fact with no number or variable code) is outside what "
              "deterministic checks can see; it is the reason for the optional LLM-judge pass (`--judge`, needs a key). "
              "`wrong_number` injects a value absent from the patient's data; a wrong number that happens to equal "
              "some other value in the data (e.g. the flag rate) would not be caught by the number check. "
              "The two-model rows (`wrong_priority_group` ... `gap_flag_contradiction`) test the new checks: "
              "structured fields against both models, need drivers, the priority action, and free-text claims "
              "about the needs-care call, the care-gap flag and the priority group.", "", "## Example note", ""]
    if n:
        x = notes[0]
        L += [f"DUPERSID {x['DUPERSID']} - priority group **{x.get('priority_group', 'n/a')}**; needs care "
              f"{x.get('needs_care_prob', 'n/a')} ({x.get('needs_care_call', 'n/a')}); care-gap risk {x['risk']:.4f} "
              f"(percentile {x['risk_percentile']}, flagged {x.get('care_gap_flag', 'n/a')}); urgency {x['urgency']}; "
              f"generated by `{x['generated_by']}`", "", f"> {x['summary']}", "",
              "Needs-care drivers: " + ("; ".join(f"{d['label']} = {d['value_text']} ({d['direction']})"
                                                  for d in x.get("need_drivers", [])) or "none"), "",
              "Care-gap drivers: " + "; ".join(f"{d['label']} = {d['value_text']} ({d['direction']})"
                                               for d in x["drivers"]), "",
              "Actions:", ""] + [f"- **{a['action_id']}** ({a['driver'] or 'priority group'}): {a['action']}"
                                 for a in x["actions"]] + \
             ["", "Caveats:", ""] + [f"- {c}" for c in x["caveats"]] + \
             ["", f"Verification: passed={x['verification']['passed']}, score={x['verification']['score']}, "
                  f"issues={x['verification']['issues']}", ""]
    L += ["## To run live", "",
          "Live mode starts automatically when `ANTHROPIC_API_KEY` is set (PowerShell, from the project root):", "",
          "```powershell",
          '$env:ANTHROPIC_API_KEY = "<your key>"          # current session only; never commit or print it',
          '$env:CARELENS_LLM_MODEL = "claude-sonnet-5-5"  # optional (this is the default)',
          '$env:CARELENS_EFFORT = "medium"                # optional (this is the default)',
          "python src/run_agent.py --limit 20             # pilot: 20 notes, check agent_run.log for tokens/cost",
          "python src/run_agent.py                        # default: High need + gap risk, top 200 by gap risk",
          "python src/run_agent.py --judge --limit 20     # add the LLM-judge pass",
          "```", "",
          "Env vars: `ANTHROPIC_API_KEY` (required for live), `CARELENS_LLM_MODEL` (default `claude-sonnet-5-5`), "
          "`CARELENS_EFFORT` (default `medium`), `CARELENS_OFFLINE=1` (forces offline even with a key). The run log "
          "(`reports/results/agent_run.log`) has one `MODE: LIVE ...` or `MODE: OFFLINE ...` line; in live mode it logs "
          "tokens, cache reads and estimated cost per API call and per note. At most "
          f"{HARD_CAP} patients per run regardless of `--limit`.", "",
          "### What still needs a real key to evaluate", "",
          "- Faithfulness pass rate of Claude-written notes (before and after the one repair turn); offline pass "
          "rates above are a pipeline-consistency check only.",
          "- How often Claude summaries contradict the needs-care call, gap flag or priority group (the new checks "
          "are exercised here only by injected errors).",
          "- LLM-judge catch rate for unverifiable free-text claims (`--judge`).",
          "- Real token use, prompt-cache hit rate (`cache read` > 0 after the first call), latency and cost per note.",
          "- Refusal/fallback frequency and readability of the notes for clinicians (needs human review).", ""]
    Path(path).write_text("\n".join(L), encoding="utf-8")


# ----------------------------------------------------------------------------- run
def run(store: T.PatientStore, llm, cohort: dict[int, str], *, judge=False, max_steps=8,
        notes_path: Path = NOTES_PATH, trace_path: Path = TRACE_PATH):
    agent = ReviewNoteAgent(store, llm=llm, max_steps=max_steps, judge=judge)
    if llm is not None:
        p = PRICES.get(llm.model)
        log.info("MODE: LIVE - Anthropic SDK, model=%s, effort=%s, prompt caching on system prompt + tools, "
                 "retries=%d; %d patients", llm.model, llm.effort, llm.max_retries, len(cohort))
        if p is None:
            log.warning("no list price for %s; cost estimates use the Opus price", llm.model)
    else:
        why = "forced (--offline / CARELENS_OFFLINE=1)" if os.environ.get("CARELENS_OFFLINE") == "1" \
            else "no ANTHROPIC_API_KEY in the environment"
        log.info("MODE: OFFLINE - template writer (%s); same tools, same verifier; %d patients", why, len(cohort))
    notes = []
    t0 = time.perf_counter()
    for i, pid in enumerate(cohort, 1):
        before = llm.usage.snapshot() if llm is not None else None
        note = agent.write_note(pid)
        notes.append(note)
        if llm is not None:
            after = llm.usage.snapshot()
            d = {k: after[k] - before[k] for k in after}
            cost = Usage(**{k: v for k, v in d.items() if k != "calls"}).cost(llm.model)
            log.info("note %d/%d DUPERSID=%s group=%s by=%s passed=%s calls=%d in=%d out=%d cache_read=%d "
                     "cache_write=%d est_cost=$%.4f (run total $%.4f)", i, len(cohort), pid, cohort[pid],
                     note["generated_by"], note["verification"]["passed"], d["calls"], d["input_tokens"],
                     d["output_tokens"], d["cache_read"], d["cache_write"], cost, llm.usage.cost(llm.model))
        elif i % 50 == 0 or i == len(cohort):
            log.info("  %d/%d notes; passed so far %d", i, len(cohort),
                     sum(x["verification"]["passed"] for x in notes))
    elapsed = time.perf_counter() - t0
    with Path(notes_path).open("w", encoding="utf-8") as fh:
        for x in notes:
            fh.write(json.dumps(x, default=T.json_default) + "\n")
    if agent.traces:
        with Path(trace_path).open("w", encoding="utf-8") as fh:
            for pid, tr in agent.traces.items():
                fh.write(json.dumps({"DUPERSID": pid, "trace": tr}, default=T.json_default) + "\n")
    return notes, agent.mode, elapsed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help=f"max notes (default {DEFAULT_LIMIT}; hard cap {HARD_CAP})")
    ap.add_argument("--top", type=int, default=None, help=argparse.SUPPRESS)      # legacy alias of --limit
    ap.add_argument("--groups", default=None,
                    help=f"comma-separated priority groups or 'all' (default: {DEFAULT_GROUPS[0]!r})")
    ap.add_argument("--per-group", action="store_true", help="apply --limit to each group instead of in total")
    ap.add_argument("--demo-per-group", type=int, default=5,
                    help="offline demo notes per priority group for the report (not saved; 0 = off)")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--max-steps", type=int, default=8)
    args = ap.parse_args(argv)
    if args.offline:
        os.environ["CARELENS_OFFLINE"] = "1"
    setup_logging()

    limit = args.limit if args.limit is not None else (args.top if args.top is not None else DEFAULT_LIMIT)
    if limit < 1:
        raise SystemExit("--limit must be >= 1")
    if limit > HARD_CAP:
        log.warning("--limit %d exceeds the hard cap; using %d", limit, HARD_CAP)
        limit = HARD_CAP
    groups = resolve_groups(args.groups)

    store = T.PatientStore()
    cohort = select_patients(store, groups, limit, per_group=args.per_group)
    store.prefetch_fallback(list(cohort))
    log.info("selected %d patients from %s (sorted by care-gap risk; limit %d%s); drivers=%s",
             len(cohort), groups, limit, " per group" if args.per_group else "", store.drivers_source)
    llm = ClaudeLLM() if credentials_present() else None

    notes, mode, elapsed = run(store, llm, cohort, judge=args.judge, max_steps=args.max_steps)
    stress = stress_test(notes, store)
    demo = group_demo(store, args.demo_per_group)
    write_report(notes, cohort, stress, mode, elapsed, store, llm, demo=demo,
                 sel={"groups": groups, "limit": limit, "per_group": args.per_group,
                      "demo_per_group": args.demo_per_group})
    p = sum(x["verification"]["passed"] for x in notes)
    log.info("pass rate %d/%d; wrote %s and %s", p, len(notes), NOTES_PATH, EVAL_PATH)
    if llm is not None:
        u = llm.usage
        log.info("usage: calls=%d in=%d out=%d cache_read=%d cache_write=%d est_cost=$%.2f", u.calls,
                 u.input_tokens, u.output_tokens, u.cache_read, u.cache_write, u.cost(llm.model))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
