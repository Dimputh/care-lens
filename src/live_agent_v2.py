"""Live AI review notes, version 2 (local Ollama model writes only the summary; see carelens/agent/agent_v2.py).

    python src/live_agent_v2.py --ranks 1-10            # the protocol run (reports/results/live_ollama_v2/PROTOCOL.md)
    python src/live_agent_v2.py --ranks 60 --dev        # development patient, saved under dev/

Patients are the n-th highest care-gap risks in "High need + gap risk". Existing notes are never overwritten.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from carelens import config as C  # noqa: E402
from carelens.agent import tools as T  # noqa: E402
from carelens.agent.agent_v2 import SummaryAgentV2  # noqa: E402
from carelens.agent.llm import OllamaLLM  # noqa: E402
from run_agent import select_patients  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", default="1-10")
    ap.add_argument("--model", default="llama3.2")
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args(argv)
    lo, _, hi = a.ranks.partition("-")
    ranks = range(int(lo), int(hi or lo) + 1)
    out = C.RESULTS / "live_ollama_v2"
    if a.dev:
        out = out / "dev"
    out.mkdir(parents=True, exist_ok=True)
    say = lambda m="": print(m, flush=True)
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # keep the laptop awake
    store = T.PatientStore()
    ids = list(select_patients(store, ["High need + gap risk"], max(ranks)))
    for k in ranks:
        pid, stem = str(ids[k - 1]), f"{k:02d}_{a.model.replace(':', '-')}_rank{k}"
        path = out / f"{stem}.json"
        if path.exists():
            say(f"rank {k}: {path.name} exists, skipped")
            continue
        llm = OllamaLLM(model=a.model, on_event=say, num_ctx=4096)
        ok, why = llm.available()
        if not ok:
            say(f"ERROR: {why}")
            return 1
        say(f"rank {k} patient {pid} started {datetime.now():%H:%M:%S}")
        agent = SummaryAgentV2(store, llm, on_event=say)
        t0 = time.perf_counter()
        note = agent.write_note(pid)
        secs = round(time.perf_counter() - t0, 1)
        rec = {"rank": k, "model": a.model, "seconds": secs, "model_calls": llm.usage.calls, "attempts": agent.attempts,
               "facts_given_to_ai": agent.facts(pid)[3], "note": note}
        path.write_text(json.dumps(rec, indent=2, default=T.json_default), encoding="utf-8")
        with open(out / "runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"rank": k, "patient_id": pid, "model": a.model, "seconds": secs,
                                "attempts": len(agent.attempts), "generated_by": note["generated_by"],
                                "verifier_passed": note["verification"]["passed"],
                                "issues": note["verification"]["issues"]}) + "\n")
        say(f"   {note['generated_by']} passed={note['verification']['passed']} {secs}s\n   {note['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
