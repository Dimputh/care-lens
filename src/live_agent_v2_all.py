"""Live AI notes for every person in the data (15,382). Resumable: run again to continue.

    python src/live_agent_v2_all.py                 # continue from where it stopped
    python src/live_agent_v2_all.py --dev 4         # 4 random people per group, saved to dev.jsonl
    create reports/results/live_ollama_v2_all/STOP  # stop after the current note

Order: the 4 priority groups, highest care-gap risk first inside each. The 10 version 2 test patients are not rerun. A
rejected AI note is replaced by the labelled rule-based note (the AI text is kept in "attempts"). Waits and retries if
Ollama is down. Does not touch artifacts/review_notes.jsonl. The first notes were written by version 2 (see generated_by).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from carelens import config as C  # noqa: E402
from carelens.agent import tools as T  # noqa: E402
from carelens.agent.agent_v21 import SummaryAgentV21  # noqa: E402
from carelens.agent.llm import OllamaLLM  # noqa: E402
from run_agent import patient_table  # noqa: E402

OUT = C.RESULTS / "live_ollama_v2_all"


def run_one(store, g, pid):
    llm = OllamaLLM(model="llama3.2", num_ctx=4096, timeout=600)
    agent = SummaryAgentV21(store, llm)
    t0 = time.perf_counter()
    note = agent.write_note(pid)
    rec = {"patient_id": pid, "group": g, "seconds": round(time.perf_counter() - t0, 1),
           "attempts": len(agent.attempts), "note": note}
    if not note["generated_by"].startswith("ollama"):
        rec["rejected_ai"] = agent.attempts
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=0)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":                                          # no sleep and keep the display on
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
    store = T.PatientStore()
    tab = patient_table(store)
    queue = []
    for g in T.PRIORITY_ORDER:
        t = tab[tab["priority_group"] == g].sort_values("risk", ascending=False, kind="mergesort")
        ids = [str(int(i)) for i in t[C.ID]]
        if a.dev:
            queue += [(g, p) for p in random.Random(7).sample(ids[200:], a.dev)]
        else:
            queue += [(g, p) for p in (ids[10:] if g == "High need + gap risk" else ids)]
    notes = OUT / ("dev.jsonl" if a.dev else "notes.jsonl")
    done = set()
    if notes.exists() and not a.dev:
        for line in notes.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["patient_id"])
            except (ValueError, KeyError):
                pass
    todo = [x for x in queue if x[1] not in done]
    print(f"{datetime.now():%m-%d %H:%M} queue {len(queue)}, done {len(done)}, to do {len(todo)}", flush=True)
    t_start, n_live, n_fb, n_err = time.time(), 0, 0, 0
    for k, (g, pid) in enumerate(todo, 1):
        if (OUT / "STOP").exists() and not a.dev:
            print("STOP file found", flush=True)
            return 0
        rec = None
        while rec is None:
            try:
                rec = run_one(store, g, pid)
            except OSError as e:                                         # Ollama down, timed out or laptop resumed
                print(f"{datetime.now():%m-%d %H:%M} waiting for Ollama: {type(e).__name__}", flush=True)
                time.sleep(60)
            except Exception as e:                                       # one bad record must not end the run
                n_err += 1
                rec = {"patient_id": pid, "group": g, "error": f"{type(e).__name__}: {e}"}
        if "note" in rec:
            live = rec["note"]["generated_by"].startswith("ollama")
            n_live += live
            n_fb += not live
        with open(notes, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=T.json_default) + "\n")
        if a.dev:
            print(f"[{g}] live={rec.get('note', {}).get('generated_by')} attempts={rec.get('attempts')} {rec.get('seconds')}s "
                  f"{rec.get('error', '')}\n   {rec.get('note', {}).get('summary')}", flush=True)
        elif k % 25 == 0 or k <= 2:
            rate = (time.time() - t_start) / k
            print(f"{datetime.now():%m-%d %H:%M} {k}/{len(todo)} live {n_live} fallback {n_fb} errors {n_err} "
                  f"{rate:.1f}s each, about {rate * (len(todo) - k) / 3600:.1f} h left", flush=True)
    if not a.dev:
        (OUT / "DONE").write_text(datetime.now().isoformat(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
