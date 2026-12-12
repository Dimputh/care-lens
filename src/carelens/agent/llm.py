"""LLM backends behind one interface.

* ``ClaudeLLM`` - thin wrapper over the official ``anthropic`` SDK (Messages API, beta namespace for
  server-side refusal fallbacks). Credentials come from the environment and are never read, printed or
  logged here; cached system prompt (+ tools, which render before it); adaptive thinking; explicit effort;
  typed-error retries; per-call token/cost logging.
* ``OfflineGenerator`` - deterministic template writer that produces the *same note contract* from the
  same tools. Used automatically when no credentials are present (or CARELENS_OFFLINE=1), and as a
  safety net when the Claude path fails.

Model: ``claude-sonnet-5-5`` by default; override with CARELENS_LLM_MODEL (CARELENS_MODEL is still read
as a legacy alias). Effort: ``medium`` (CARELENS_EFFORT), set explicitly because Sonnet 5.5 defaults to
``high`` and medium is the recommended starting point for multi-step tool use.

Note on "temperature": current Claude models reject non-default sampling parameters. Output stability
comes instead from strict tool schemas, a JSON-schema-constrained final answer and the post-hoc verifier.
"""
from __future__ import annotations

import logging
import os
import random
import time
from dataclasses import dataclass, field

from . import tools as T

log = logging.getLogger("carelens.agent")

FALLBACK_MODEL = "claude-sonnet-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"     # pairs with fallbacks="default"


def default_model() -> str:
    return os.environ.get("CARELENS_LLM_MODEL") or os.environ.get("CARELENS_MODEL") or FALLBACK_MODEL


def default_effort() -> str:
    return os.environ.get("CARELENS_EFFORT", "medium")


DEFAULT_MODEL = default_model()                       # import-time value (used by llm_predictor.py)
DEFAULT_EFFORT = default_effort()

# USD per million tokens (Anthropic first-party list price). Cache writes assumed at 1.25x input (5-min TTL).
PRICES = {
    "claude-opus-5-5": {"in": 4.00, "out": 20.00, "cache_read": 0.20, "cache_write": 5.00},
    "claude-sonnet-5-5": {"in": 2.00, "out": 10.00, "cache_read": 0.20, "cache_write": 2.50},
    "claude-haiku-4-5": {"in": 1.00, "out": 5.00, "cache_read": 0.10, "cache_write": 1.25},
}


def credentials_present() -> bool:
    """True when an API credential env var is set (its value is never inspected beyond non-emptiness)."""
    if os.environ.get("CARELENS_OFFLINE") == "1":
        return False
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0
    seconds: float = 0.0
    retries: int = 0

    def add(self, u, secs: float):
        self.calls += 1
        self.seconds += secs
        if u is None:
            return
        self.input_tokens += int(getattr(u, "input_tokens", 0) or 0)
        self.output_tokens += int(getattr(u, "output_tokens", 0) or 0)
        self.cache_read += int(getattr(u, "cache_read_input_tokens", 0) or 0)
        self.cache_write += int(getattr(u, "cache_creation_input_tokens", 0) or 0)

    def snapshot(self) -> dict:
        return {"calls": self.calls, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "cache_read": self.cache_read, "cache_write": self.cache_write}

    def cost(self, model: str) -> float:
        p = PRICES.get(model, PRICES["claude-opus-5-5"])     # unknown model -> conservative (Opus) price
        return (self.input_tokens * p["in"] + self.output_tokens * p["out"] + self.cache_read * p["cache_read"]
                + self.cache_write * p["cache_write"]) / 1e6


@dataclass
class ClaudeLLM:
    client: object = None
    model: str = field(default_factory=default_model)
    effort: str = field(default_factory=default_effort)
    use_fallbacks: bool = True
    max_retries: int = 3
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self):
        if self.client is None:
            import anthropic
            # The SDK resolves the credential itself; it already retries 408/409/429/5xx with backoff.
            self.client = anthropic.Anthropic(max_retries=4, timeout=180.0)

    @property
    def name(self) -> str:
        return f"claude:{self.model}"

    def create(self, *, system: str, messages: list, tools: list | None = None,
               output_schema: dict | None = None, max_tokens: int = 16000):
        output_config = {"effort": self.effort}
        if output_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": output_schema}
        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            # frozen system prompt -> prompt-cache prefix (tools render before system, so they are cached too)
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
            thinking={"type": "adaptive"},
            output_config=output_config,
        )
        if tools:
            kwargs["tools"] = tools
        if self.use_fallbacks:
            kwargs.update(betas=[FALLBACK_BETA], fallbacks="default")
        return self._with_retries(kwargs)

    def _with_retries(self, kwargs):
        import anthropic
        attempt = 0
        while True:
            t0 = time.perf_counter()
            try:
                resp = self.client.beta.messages.create(**kwargs)
            except (anthropic.BadRequestError, anthropic.AuthenticationError, anthropic.PermissionDeniedError,
                    anthropic.NotFoundError):
                raise                                           # not retryable
            except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError) as e:
                attempt += 1
                self.usage.retries += 1
                if attempt > self.max_retries:
                    raise
                wait = min(30.0, 2 ** attempt + random.random())
                log.warning("API %s; retry %d/%d in %.1fs", type(e).__name__, attempt, self.max_retries, wait)
                time.sleep(wait)
                continue
            secs = time.perf_counter() - t0
            self.usage.add(getattr(resp, "usage", None), secs)
            u = getattr(resp, "usage", None)
            log.info("api call model=%s stop=%s in=%s out=%s cache_read=%s cache_write=%s %.1fs",
                     getattr(resp, "model", self.model), getattr(resp, "stop_reason", None),
                     getattr(u, "input_tokens", None), getattr(u, "output_tokens", None),
                     getattr(u, "cache_read_input_tokens", None), getattr(u, "cache_creation_input_tokens", None),
                     secs)
            return resp


# ----------------------------------------------------------------------------- offline generator
def _lc(s: str) -> str:
    return s[:1].lower() + s[1:] if s and not s[:2].isupper() else s


def _a(pct_text: str) -> str:
    """Indefinite article for a spoken percentage ("an 89%", "an 11%", "a 76%")."""
    n = pct_text.rstrip("%")
    return "an" if n.startswith("8") or n in ("11", "18") else "a"


def _pct_word(p) -> str:
    return str(int(p)) if float(p).is_integer() else str(p)


class OfflineGenerator:
    """Deterministic note writer that uses exactly the same tools as the Claude agent."""
    name = "offline-rules"

    def __init__(self, store: T.PatientStore, max_actions: int = 4):
        self.store = store
        self.max_actions = max_actions

    def generate(self, patient_id) -> dict:
        ctx = T.get_risk_context(self.store, patient_id)
        need = ctx["needs_care"]
        drv = T.get_risk_drivers(self.store, patient_id)
        drivers = drv["drivers"]
        need_drivers = T.get_need_drivers(self.store, patient_id)["drivers"]
        acts = T.get_playbook_actions(self.store, patient_id, [d["feature"] for d in drivers])["actions"]
        acts = acts[: self.max_actions]
        non_act = T.non_actionable(self.store.playbook)

        raising = [d for d in drivers if d["direction"] == "raises risk"]
        gap_txt = (f"the care-gap model estimates {_a(ctx['risk_pct_text'])} {ctx['risk_pct_text']} chance of a care gap "
                   f"(risk percentile {_pct_word(ctx['risk_percentile'])}; review threshold "
                   f"{ctx['threshold_pct_text']}), so the patient is "
                   f"{'flagged for review' if ctx['flagged'] else 'below the review threshold'}")
        if need is not None:
            s1 = (f"Priority group '{ctx['priority_group']}': the needs-care model estimates "
                  f"{_a(need['needs_care_pct_text'])} {need['needs_care_pct_text']} chance of using care next year ({need['needs_care_call']}; "
                  f"cut-off {need['need_threshold_pct_text']}), and {gap_txt}.")
        else:
            s1 = gap_txt[0].upper() + gap_txt[1:] + "."
        if raising:
            s2 = "Main factors raising the gap estimate: " + "; ".join(_lc(d["value_text"]) for d in raising[:3]) + "."
        else:
            s2 = "None of the top care-gap factors raise the estimate for this patient."
        need_up = [d for d in need_drivers if d["direction"] == "raises need"]
        if need_up:
            s3 = "The needs-care estimate rests mainly on: " + "; ".join(_lc(d["value_text"]) for d in need_up[:3]) + "."
        else:
            s3 = "Suggested actions below follow from the priority group and these factors and need clinician review."

        caveats = ["Decision support only: a clinician must review this note before any action is taken.",
                   "Based on self-reported year-1 survey answers, not clinical records; drivers explain the "
                   "models' scores, not the patient's causes."]
        demo = [d["label"] for d in drivers if d["feature"] in non_act]
        if demo:
            caveats.append("Background factors (" + "; ".join(demo) + ") affect the score but are not targets for action.")
        caveats += drv.get("context_notes", [])
        if not drv["source"].startswith("artifacts/"):
            caveats.append("Drivers computed with the linear fallback because the SHAP driver file was not available.")
        if need is None:
            caveats.append("Needs-care (primary model) outputs were not available for this patient; the note uses "
                           "the care-gap model only.")
        return {
            "summary": " ".join([s1, s2, s3]),
            "drivers": [{k: d[k] for k in ("feature", "label", "value_text", "direction")} for d in drivers],
            "need_drivers": [{k: d[k] for k in ("feature", "label", "value_text", "direction")} for d in need_drivers],
            "actions": [{k: a[k] for k in ("action_id", "action", "rationale", "driver")} for a in acts],
            "urgency": ctx["urgency"],
            "caveats": caveats,
        }


# ----------------------------------------------------------------------------- local LLM (Ollama)
class _Obj:
    """Tiny attribute bag so Ollama replies look like Anthropic SDK objects to the agent loop."""
    def __init__(self, **kw):
        self.__dict__.update(kw)


DEFAULT_OLLAMA_MODEL = "granite3.3:8b"
OLLAMA_URL = "http://localhost:11434"


@dataclass
class OllamaLLM:
    """Free local LLM through Ollama's native /api/chat (no API key, runs on this computer).

    Same interface as ``ClaudeLLM.create``; returns Anthropic-shaped responses (content blocks of type
    ``text`` / ``tool_use`` and a ``stop_reason``), so ``ReviewNoteAgent`` and the verifier are reused
    unchanged. When the model stops calling tools, a second call constrains the final answer to the note's
    JSON schema (Ollama structured outputs).
    """
    model: str = field(default_factory=lambda: os.environ.get("CARELENS_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL))
    url: str = field(default_factory=lambda: os.environ.get("OLLAMA_HOST", OLLAMA_URL))
    num_ctx: int = 16384
    timeout: float = 900.0
    required_tools: tuple = ("get_risk_context", "get_need_drivers", "get_risk_drivers", "get_playbook_actions")
    on_event: object = None                     # optional callback(str) for live progress printing
    usage: Usage = field(default_factory=Usage)
    backend = "ollama"

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    # -------------------------------------------------------------- HTTP
    def _http(self, path: str, body: dict | None = None, timeout: float | None = None) -> dict:
        import json as _json
        import urllib.request
        data = None if body is None else _json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.url.rstrip("/") + path, data=data,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            return _json.loads(r.read().decode("utf-8"))

    def available(self) -> tuple[bool, str]:
        try:
            tags = self._http("/api/tags", timeout=10)
        except Exception as e:
            return False, f"Ollama server not reachable at {self.url} ({type(e).__name__}). Start the Ollama app."
        names = {m.get("name") for m in tags.get("models", [])}
        if self.model not in names and f"{self.model}:latest" not in names:
            return False, f"model {self.model} not pulled (run: ollama pull {self.model})"
        return True, "ok"

    def _say(self, msg: str):
        if self.on_event:
            self.on_event(msg)

    # -------------------------------------------------------------- format conversion
    @staticmethod
    def _tools(tools: list | None) -> list:
        return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                  "parameters": t["input_schema"]}} for t in (tools or [])]

    @staticmethod
    def _get(b, key):
        return b.get(key) if isinstance(b, dict) else getattr(b, key, None)

    def _messages(self, system: str, messages: list) -> tuple[list, set]:
        out = [{"role": "system", "content": system}]
        id_to_name, called = {}, set()
        for m in messages:
            c = m["content"]
            if isinstance(c, str):
                out.append({"role": m["role"], "content": c})
                continue
            if m["role"] == "assistant":
                text, calls = "", []
                for b in c:
                    t = self._get(b, "type")
                    if t == "text":
                        text += self._get(b, "text") or ""
                    elif t == "tool_use":
                        name = self._get(b, "name")
                        id_to_name[self._get(b, "id")] = name
                        called.add(name)
                        calls.append({"function": {"name": name, "arguments": self._get(b, "input") or {}}})
                msg = {"role": "assistant", "content": text}
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
            else:                                   # user turn holding tool results
                for b in c:
                    if self._get(b, "type") == "tool_result":
                        out.append({"role": "tool", "content": self._get(b, "content"),
                                    "tool_name": id_to_name.get(self._get(b, "tool_use_id"), "")})
                    elif self._get(b, "type") == "text":
                        out.append({"role": "user", "content": self._get(b, "text")})
        return out, called

    # -------------------------------------------------------------- main call
    def _chat(self, msgs: list, tools: list | None = None, fmt: dict | None = None) -> dict:
        body = {"model": self.model, "messages": msgs, "stream": False,
                "options": {"temperature": 0, "num_ctx": self.num_ctx, "seed": 42}}
        if tools:
            body["tools"] = tools
        if fmt is not None:
            body["format"] = fmt
        t0 = time.perf_counter()
        r = self._http("/api/chat", body)
        secs = time.perf_counter() - t0
        self.usage.add(_Obj(input_tokens=r.get("prompt_eval_count", 0), output_tokens=r.get("eval_count", 0)), secs)
        self._say(f"   model call: {r.get('prompt_eval_count', 0)} tokens in, {r.get('eval_count', 0)} out, {secs:.1f}s")
        return r

    def create(self, *, system: str, messages: list, tools: list | None = None,
               output_schema: dict | None = None, max_tokens: int = 16000):
        import json as _json
        msgs, called = self._messages(system, messages)
        r = self._chat(msgs, tools=self._tools(tools))
        m = r.get("message", {})
        calls = m.get("tool_calls") or []
        if calls:
            blocks = []
            if m.get("content"):
                blocks.append(_Obj(type="text", text=m["content"]))
            for i, tc in enumerate(calls):
                f = tc.get("function", {})
                args = f.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = _json.loads(args)
                    except ValueError:
                        args = {}
                self._say(f"   tool call -> {f.get('name')}({', '.join(f'{k}={v}' for k, v in args.items())})")
                blocks.append(_Obj(type="tool_use", id=f"toolu_{self.usage.calls}_{i}", name=f.get("name", ""),
                                   input=args))
            return _Obj(content=blocks, stop_reason="tool_use", model=self.model, usage=None)
        text = m.get("content", "") or ""
        # tools finished: once every required tool has run, ask for the schema-constrained JSON note
        if output_schema is not None and set(self.required_tools) <= called:
            self._say("   writing the JSON review note (schema-constrained) ...")
            msgs2 = msgs + ([{"role": "assistant", "content": text}] if text.strip() else []) + [
                {"role": "user", "content": "Now return ONLY the final review note as one JSON object that follows "
                                            "the schema, copying drivers, actions and urgency exactly from the tool "
                                            "results."}]
            r2 = self._chat(msgs2, fmt=output_schema)
            text = r2.get("message", {}).get("content", "") or ""
        return _Obj(content=[_Obj(type="text", text=text)], stop_reason="end_turn", model=self.model, usage=None)
