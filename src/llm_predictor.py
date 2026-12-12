"""LLM-as-predictor baseline: can Claude, reading a patient's year-1 survey answers as text, rank
care-gap risk as well as the trained ML model?

    python src/llm_predictor.py --dry-run     # sample + prompt preview + cost/latency estimate (no key needed)
    python src/llm_predictor.py               # runs when ANTHROPIC_API_KEY is set; exits cleanly otherwise
    python src/llm_predictor.py --n-pos 100 --n-neg 200 --workers 8

Design
- Fixed sample from CV fold 0 (seed 42): n_pos positives + n_neg negatives (case-enriched, so AUROC is
  stable; AUPRC is reported for both methods on the SAME people, so they are comparable to each other but
  not to the population AUPRC). The ML comparator is the out-of-fold risk for the same people, i.e. a model
  that never saw them.
- Each patient is serialised with the same plain-language profile the review agent uses (model features
  only; no outcome or year-2 columns). Claude returns a JSON-schema-constrained probability.
- Paired bootstrap (resampling people) for the AUROC difference.

Outputs: reports/results/agent_llm_predictor.md, reports/results/agent_llm_predictor_preds.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from carelens import config as C  # noqa: E402
from carelens.agent import tools as T  # noqa: E402
from carelens.agent.llm import DEFAULT_MODEL, PRICES, ClaudeLLM, credentials_present  # noqa: E402

PREDS = C.RESULTS / "agent_llm_predictor_preds.csv"
REPORT = C.RESULTS / "agent_llm_predictor.md"

SYSTEM = """You are a health-services researcher estimating risk from survey data.
You will see one adult or child's answers from year 1 of the US Medical Expenditure Panel Survey (MEPS).
Estimate the probability that in YEAR 2 this person will report a care gap: delaying, or being unable to
afford, needed medical care or prescription medicines.
About 8.7% of people in the full MEPS population studied have such a care gap in year 2.
Use only the information given. Return a calibrated probability between 0 and 1 and up to three short
factors that most influenced your estimate."""

SCHEMA = {
    "type": "object",
    "properties": {"probability": {"type": "number"},
                   "key_factors": {"type": "array", "items": {"type": "string"}}},
    "required": ["probability", "key_factors"],
    "additionalProperties": False,
}
EST_OUTPUT_TOKENS = 350          # JSON answer + low-effort adaptive thinking (assumption)
EST_SECONDS_PER_CALL = 6.0       # assumption for a short low-effort request; measured when run


def sample(store: T.PatientStore, n_pos: int, n_neg: int, seed: int = C.SEED) -> pd.DataFrame:
    f0 = store.oof[store.oof["fold"] == 0]
    pos = f0[f0["y"] == 1].sample(n=min(n_pos, int(f0["y"].sum())), random_state=seed)
    neg = f0[f0["y"] == 0].sample(n=n_neg, random_state=seed)
    return pd.concat([pos, neg]).sample(frac=1, random_state=seed).reset_index(drop=True)


def serialise(store: T.PatientStore, pid) -> str:
    prof = T.get_patient_profile(store, pid)
    lines = [f"- {f['label']}: {f['value_text']}" for f in prof["facts"]]
    return "Year-1 survey answers:\n" + "\n".join(lines) + \
        "\n\nWhat is the probability of a care gap in year 2? Answer in the required JSON format."


def estimate(texts: list[str], model: str, workers: int) -> dict:
    p = PRICES.get(model, PRICES["claude-opus-5-5"])
    sys_tok = len(SYSTEM) / 4
    user_tok = np.mean([len(t) for t in texts]) / 4
    n = len(texts)
    # system prompt is below the minimum cacheable prefix, so assume no caching
    cost = n * ((sys_tok + user_tok + 30) * p["in"] + EST_OUTPUT_TOKENS * p["out"]) / 1e6
    return {"n_calls": n, "input_tokens_per_call": int(round(sys_tok + user_tok)), "output_tokens_per_call": EST_OUTPUT_TOKENS,
            "est_cost_usd": round(float(cost), 2), "est_minutes": round(n * EST_SECONDS_PER_CALL / workers / 60, 1),
            "est_cost_batch_api_usd": round(float(cost) / 2, 2)}


def predict_one(llm: ClaudeLLM, pid, text: str) -> dict:
    t0 = time.perf_counter()
    resp = llm.create(system=SYSTEM, messages=[{"role": "user", "content": text}], output_schema=SCHEMA,
                      max_tokens=4000)
    secs = time.perf_counter() - t0
    if resp.stop_reason != "end_turn":
        return {"DUPERSID": pid, "llm_prob": np.nan, "status": resp.stop_reason, "seconds": secs}
    out = json.loads(next(b.text for b in resp.content if b.type == "text"))
    return {"DUPERSID": pid, "llm_prob": float(np.clip(out["probability"], 0, 1)),
            "key_factors": "; ".join(out["key_factors"][:3]), "status": "ok", "seconds": secs,
            "model": getattr(resp, "model", llm.model)}


def paired_bootstrap(y, a, b, reps=2000, seed=C.SEED):
    rng = np.random.default_rng(seed)
    d = []
    n = len(y)
    for _ in range(reps):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return np.percentile(d, [2.5, 97.5])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-pos", type=int, default=100)
    ap.add_argument("--n-neg", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--effort", default="low", help="classification route: low effort is the cost-sane default")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    store = T.PatientStore()
    s = sample(store, args.n_pos, args.n_neg)
    texts = {int(p): serialise(store, p) for p in s[C.ID]}
    est = estimate(list(texts.values()), DEFAULT_MODEL, args.workers)
    print(f"sample: {len(s)} people from fold 0 ({int(s.y.sum())} positives)")
    print(f"estimate for {DEFAULT_MODEL}: {est}")
    if args.dry_run:
        print("\n--- example prompt ---\n" + SYSTEM + "\n\n" + next(iter(texts.values())))
        return 0
    if not credentials_present():
        print("\nANTHROPIC_API_KEY is not set: the LLM-as-predictor baseline needs the Claude API, so nothing was run.\n"
              "Set the key (Windows: setx ANTHROPIC_API_KEY \"sk-ant-...\" then open a new terminal) and re-run.")
        return 0

    llm = ClaudeLLM(model=DEFAULT_MODEL, effort=args.effort)
    done = pd.read_csv(PREDS) if PREDS.exists() else pd.DataFrame(columns=["DUPERSID"])
    done = done[done.get("status", pd.Series(dtype=str)) == "ok"] if len(done) else done
    todo = [p for p in texts if p not in set(done["DUPERSID"].astype("int64"))]
    rows = done.to_dict("records")
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(predict_one, llm, p, texts[p]): p for p in todo}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                rows.append(f.result())
            except Exception as e:  # keep going; failures are reported
                rows.append({"DUPERSID": futs[f], "llm_prob": np.nan, "status": f"error:{type(e).__name__}"})
            if k % 25 == 0:
                print(f"  {k}/{len(todo)}")
                pd.DataFrame(rows).to_csv(PREDS, index=False)
    wall = time.perf_counter() - t0
    pr = pd.DataFrame(rows)
    pr.to_csv(PREDS, index=False)

    m = s.merge(pr, on=C.ID, how="left")
    ok = m[m["llm_prob"].notna()]
    y, a, b = ok["y"].to_numpy(), ok["llm_prob"].to_numpy(), ok["risk"].to_numpy()
    res = {"LLM (Claude, zero-shot)": (roc_auc_score(y, a), average_precision_score(y, a)),
           "ML model (OOF)": (roc_auc_score(y, b), average_precision_score(y, b))}
    lo, hi = paired_bootstrap(y, a, b)
    u = llm.usage
    L = ["# LLM-as-predictor baseline", "",
         f"- Model: `{llm.model}` (effort `{args.effort}`, adaptive thinking, JSON-schema output)",
         f"- Sample: {len(s)} people from CV fold 0, {int(s.y.sum())} positives (case-enriched; seed {C.SEED}); "
         f"scored: {len(ok)}; failed: {len(m) - len(ok)}",
         "", "| Method | AUROC | AUPRC (this sample) |", "|---|---:|---:|"]
    L += [f"| {k} | {v[0]:.3f} | {v[1]:.3f} |" for k, v in res.items()]
    L += ["", f"AUROC difference (LLM - ML), paired bootstrap 95% CI: [{lo:.3f}, {hi:.3f}]",
          f"Spearman correlation LLM vs ML risk: {ok['llm_prob'].corr(ok['risk'], method='spearman'):.3f}", "",
          "## Cost and latency (measured)", "",
          f"- Calls this run: {u.calls}; input {u.input_tokens:,} tok; output {u.output_tokens:,} tok; "
          f"cost ${u.cost(llm.model):.2f}",
          f"- Mean latency per call {u.seconds / max(u.calls, 1):.1f}s; wall time {wall / 60:.1f} min with {args.workers} workers",
          f"- Pre-run estimate: {est}", "",
          "Interpretation: the LLM sees the same year-1 facts as the model but has no training on MEPS outcomes; "
          "this tests whether general medical knowledge alone ranks risk. It is a baseline, not a replacement."]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
