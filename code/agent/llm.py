"""Provider-neutral LLM layer with three interchangeable back ends.

  LLM_PROVIDER=gemini     -> Google Gemini API (free tier works)       key: GEMINI_API_KEY
  LLM_PROVIDER=organizer  -> any OpenAI-compatible endpoint (e.g. the  key: ORGANIZER_API_KEY
                             organizer's credits; GPT / Grok)          url: ORGANIZER_BASE_URL
  LLM_PROVIDER=anthropic  -> Anthropic Messages API (Claude)           key: ANTHROPIC_API_KEY

The agent speaks a neutral history format:
  {"role": "user", "text": str, "images": [{"mime","data","label"}]?}
  {"role": "assistant", "text": str, "tool_calls": [{"id","name","args"}], "raw": <provider object>}
  {"role": "tool", "results": [{"id","name","content": str}]}
Every call is metered (tokens, latency) into the shared UsageMeter for the usage report.
"""
from __future__ import annotations

import base64
import json
import os
import random
import threading
import time
import uuid
from dataclasses import dataclass, field

DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "organizer": "grok-4.7",
    "anthropic": "claude-sonnet-5-5",
    "openrouter": "deepseek/deepseek-chat:free",
}

# USD per 1M tokens (input, output). Free tiers are billed at 0 but we also report list price.
PRICES = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5-5": (4.00, 20.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[dict]
    raw: object
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = ""


@dataclass
class UsageMeter:
    path: str | None = None
    records: list[dict] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, **rec):
        if rec.get("error"):
            import re as _re
            rec["error"] = _re.sub(r"org_[0-9A-Za-z]{10,}", "org_REDACTED", rec["error"])
        rec["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self.lock:
            self.records.append(rec)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")


class RateLimiter:
    """Simple process-wide spacing between calls (free tiers limit requests per minute)."""

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self.lock = threading.Lock()
        self.next_at = 0.0

    def wait(self):
        if not self.interval:
            return
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next_at)
            self.next_at = t + self.interval
        if t > now:
            time.sleep(t - now)


class BaseLLM:
    provider = "base"

    def __init__(self, model: str, meter: UsageMeter, rpm: float = 0, temperature: float = 0.2, max_retries: int = 6):
        # "a,b,c" = a chain of models: move to the next one when the current model's daily quota is exhausted
        self.models = [m.strip() for m in model.split(",") if m.strip()]
        self.model = self.models[0]
        self.model_lock = threading.Lock()
        self.meter = meter
        self.limiter = RateLimiter(rpm)
        self.temperature = temperature
        self.max_retries = max_retries

    # subclasses implement _chat(system, history, tools, max_tokens) -> LLMResponse
    def chat(self, system: str, history: list[dict], tools: list[dict] | None = None, max_tokens: int = 8000,
             purpose: str = "agent", case_id: str | None = None) -> LLMResponse:
        delay = 5.0
        last = None
        for attempt in range(self.max_retries + 1):
            self.limiter.wait()
            t0 = time.time()
            try:
                resp = self._chat(system, history, tools or [], max_tokens)
                self.meter.add(provider=self.provider, model=self.model, purpose=purpose, case_id=case_id,
                               input_tokens=resp.input_tokens, output_tokens=resp.output_tokens,
                               latency_s=round(time.time() - t0, 2), ok=True)
                return resp
            except Exception as e:  # retry on rate limits / transient errors
                last = e
                msg = str(e).lower()
                retryable = any(s in msg for s in ("429", "rate", "quota", "resource_exhausted", "503", "500", "overloaded",
                                                   "unavailable", "timeout", "timed out", "connection", "deadline",
                                                   "tool call validation", "failed to call a function", "tool_use_failed"))
                self.meter.add(provider=self.provider, model=self.model, purpose=purpose, case_id=case_id,
                               input_tokens=0, output_tokens=0, latency_s=round(time.time() - t0, 2), ok=False,
                               error=str(e)[:1500])
                if not retryable or attempt == self.max_retries:
                    break
                if "per day" in msg or "perday" in msg or "daily" in msg:
                    with self.model_lock:
                        i = self.models.index(self.model) if self.model in self.models else len(self.models) - 1
                        if i + 1 < len(self.models):
                            self.model = self.models[i + 1]
                            self.meter.add(provider=self.provider, model=self.model, purpose="switch", case_id=case_id,
                                           input_tokens=0, output_tokens=0, latency_s=0, ok=False,
                                           error=f"daily quota exhausted on {self.models[i]}; switched to {self.model}")
                            continue
                    raise RuntimeError(f"daily quota exhausted: {e}") from e
                time.sleep(delay + random.random() * 2)
                delay = min(delay * 2, 90)
        raise RuntimeError(f"{self.provider} call failed: {last}")

    def _chat(self, system, history, tools, max_tokens) -> LLMResponse:  # pragma: no cover
        raise NotImplementedError


# ============================================================================ Gemini
class GeminiLLM(BaseLLM):
    provider = "gemini"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        from google import genai
        from google.genai import types
        self.types = types
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        self.client = genai.Client(api_key=key)

    def _contents(self, history):
        T = self.types
        contents = []
        for m in history:
            if m["role"] == "user":
                parts = [T.Part.from_text(text=m["text"])]
                for img in m.get("images", []):
                    parts.append(T.Part.from_text(text=img.get("label", "")))
                    parts.append(T.Part.from_bytes(data=img["data"], mime_type=img["mime"]))
                contents.append(T.Content(role="user", parts=parts))
            elif m["role"] == "assistant":
                if m.get("raw") is not None:
                    contents.append(m["raw"])
                else:
                    parts = []
                    if m.get("text"):
                        parts.append(T.Part.from_text(text=m["text"]))
                    for tc in m.get("tool_calls", []):
                        parts.append(T.Part(function_call=T.FunctionCall(name=tc["name"], args=tc["args"], id=tc["id"])))
                    contents.append(T.Content(role="model", parts=parts))
            elif m["role"] == "tool":
                parts = [T.Part.from_function_response(name=r["name"], response={"result": r["content"]}) for r in m["results"]]
                contents.append(T.Content(role="user", parts=parts))
        return contents

    def _chat(self, system, history, tools, max_tokens):
        T = self.types
        cfg = dict(system_instruction=system, temperature=self.temperature, max_output_tokens=max_tokens)
        if tools:
            cfg["tools"] = [T.Tool(function_declarations=[
                T.FunctionDeclaration(name=t["name"], description=t["description"], parameters_json_schema=t["parameters"])
                for t in tools])]
            cfg["automatic_function_calling"] = T.AutomaticFunctionCallingConfig(disable=True)
        resp = self.client.models.generate_content(model=self.model, contents=self._contents(history),
                                                   config=T.GenerateContentConfig(**cfg))
        cand = resp.candidates[0] if resp.candidates else None
        text_parts, calls = [], []
        if cand is not None and cand.content is not None:
            for p in cand.content.parts or []:
                if getattr(p, "function_call", None):
                    fc = p.function_call
                    calls.append({"id": fc.id or f"call_{uuid.uuid4().hex[:8]}", "name": fc.name, "args": dict(fc.args or {})})
                elif getattr(p, "text", None) and not getattr(p, "thought", False):
                    text_parts.append(p.text)
        um = resp.usage_metadata
        out_tok = (getattr(um, "candidates_token_count", 0) or 0) + (getattr(um, "thoughts_token_count", 0) or 0)
        return LLMResponse(text="".join(text_parts), tool_calls=calls, raw=cand.content if cand else None,
                           input_tokens=getattr(um, "prompt_token_count", 0) or 0, output_tokens=out_tok,
                           stop_reason=str(getattr(cand, "finish_reason", "")))


def _nullable(schema: dict) -> dict:
    """Allow null for optional properties (strict gateways reject a model that sends null for an optional arg)."""
    import copy
    sc = copy.deepcopy(schema)
    req = set(sc.get("required", []))
    for name, prop in (sc.get("properties") or {}).items():
        t = prop.get("type")
        if name not in req and isinstance(t, str):
            prop["type"] = [t, "null"]
    return sc


# ============================================================================ OpenAI-compatible (organizer)
class OpenAICompatLLM(BaseLLM):
    provider = "organizer"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        from openai import OpenAI
        key = os.environ.get("ORGANIZER_API_KEY") or os.environ.get("PAIR_CREDITS_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("ORGANIZER_API_KEY (or PAIR_CREDITS_API_KEY / OPENAI_API_KEY) is not set")
        base = os.environ.get("ORGANIZER_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or None
        self.client = OpenAI(api_key=key, base_url=base, max_retries=0, timeout=float(os.environ.get("LLM_TIMEOUT", "300")))
        self.drop_params: set[str] = set()

    def _messages(self, system, history):
        msgs = [{"role": "system", "content": system}]
        for m in history:
            if m["role"] == "user":
                if m.get("images"):
                    content = [{"type": "text", "text": m["text"]}]
                    for img in m["images"]:
                        b64 = base64.b64encode(img["data"]).decode()
                        content.append({"type": "text", "text": img.get("label", "")})
                        content.append({"type": "image_url", "image_url": {"url": f"data:{img['mime']};base64,{b64}"}})
                    msgs.append({"role": "user", "content": content})
                else:
                    msgs.append({"role": "user", "content": m["text"]})
            elif m["role"] == "assistant":
                msg = {"role": "assistant", "content": m.get("text") or None}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [{"id": tc["id"], "type": "function",
                                          "function": {"name": tc["name"], "arguments": json.dumps(tc["args"])}}
                                         for tc in m["tool_calls"]]
                msgs.append(msg)
            elif m["role"] == "tool":
                for r in m["results"]:
                    msgs.append({"role": "tool", "tool_call_id": r["id"], "content": r["content"]})
        return msgs

    def _chat(self, system, history, tools, max_tokens):
        kw = dict(model=self.model, messages=self._messages(system, history), max_tokens=max_tokens,
                  temperature=self.temperature)
        if tools:
            kw["tools"] = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                             "parameters": _nullable(t["parameters"])}} for t in tools]
        for k in list(self.drop_params):
            kw.pop(k, None)
        try:
            resp = self.client.chat.completions.create(**kw)
        except Exception as e:  # some gateways/reasoning models reject sampling or token params: drop and retry once
            msg = str(e).lower()
            dropped = [k for k in ("temperature", "max_tokens") if k in kw and k in msg]
            if not dropped:
                raise
            for k in dropped:
                self.drop_params.add(k)
                kw.pop(k, None)
                if k == "max_tokens":
                    kw["max_completion_tokens"] = max_tokens
            resp = self.client.chat.completions.create(**kw)
        if not resp.choices:
            raise RuntimeError("empty response from gateway (no choices)")
        ch = resp.choices[0]
        calls = []
        for tc in ch.message.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append({"id": tc.id, "name": tc.function.name, "args": args})
        u = resp.usage
        return LLMResponse(text=ch.message.content or "", tool_calls=calls, raw=None,
                           input_tokens=getattr(u, "prompt_tokens", 0) or 0,
                           output_tokens=getattr(u, "completion_tokens", 0) or 0, stop_reason=ch.finish_reason or "")


class OpenRouterLLM(OpenAICompatLLM):
    """OpenRouter (OpenAI-compatible; free ':free' models incl. DeepSeek / Qwen / GLM). Key: OPENROUTER_API_KEY."""
    provider = "openrouter"

    def __init__(self, model, meter, rpm: float = 0, temperature: float = 0.2, max_retries: int = 6):
        BaseLLM.__init__(self, model, meter, rpm=rpm, temperature=temperature, max_retries=max_retries)
        from openai import OpenAI
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        self.client = OpenAI(api_key=key, base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
                             max_retries=0, timeout=float(os.environ.get("LLM_TIMEOUT", "300")))
        self.drop_params: set[str] = set()


# ============================================================================ Anthropic
class AnthropicLLM(BaseLLM):
    provider = "anthropic"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        import anthropic
        # The desktop app may export its own ANTHROPIC_BASE_URL; only use a custom base URL if asked to.
        base = os.environ.get("AGENT_ANTHROPIC_BASE_URL", "https://api.anthropic.com")
        self.client = anthropic.Anthropic(base_url=base, max_retries=0)
        self.effort = os.environ.get("ANTHROPIC_EFFORT", "medium")

    def _messages(self, history):
        msgs = []
        for m in history:
            if m["role"] == "user":
                content = [{"type": "text", "text": m["text"]}]
                for img in m.get("images", []):
                    content.append({"type": "text", "text": img.get("label", "")})
                    content.append({"type": "image", "source": {"type": "base64", "media_type": img["mime"],
                                                                "data": base64.b64encode(img["data"]).decode()}})
                msgs.append({"role": "user", "content": content})
            elif m["role"] == "assistant":
                if m.get("raw") is not None:
                    msgs.append({"role": "assistant", "content": m["raw"]})
                else:
                    content = [{"type": "text", "text": m["text"]}] if m.get("text") else []
                    content += [{"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["args"]} for tc in m.get("tool_calls", [])]
                    msgs.append({"role": "assistant", "content": content})
            elif m["role"] == "tool":
                msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": r["id"], "content": r["content"]}
                                                         for r in m["results"]]})
        return msgs

    def _chat(self, system, history, tools, max_tokens):
        kw = dict(
            model=self.model, max_tokens=max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=self._messages(history),
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
        )
        if tools:
            kw["tools"] = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]
        with self.client.messages.stream(**kw) as stream:
            resp = stream.get_final_message()
        if resp.stop_reason == "refusal":
            raise RuntimeError("model refused (stop_reason=refusal)")
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [{"id": b.id, "name": b.name, "args": dict(b.input)} for b in resp.content if b.type == "tool_use"]
        u = resp.usage
        inp = (u.input_tokens or 0) + (getattr(u, "cache_read_input_tokens", 0) or 0) + (getattr(u, "cache_creation_input_tokens", 0) or 0)
        return LLMResponse(text=text, tool_calls=calls, raw=[b.model_dump(exclude_none=True) for b in resp.content],
                           input_tokens=inp, output_tokens=u.output_tokens or 0, stop_reason=resp.stop_reason or "")


def make_llm(meter: UsageMeter, provider: str | None = None, model: str | None = None, role: str = "agent") -> BaseLLM:
    """role='agent' reads LLM_PROVIDER/LLM_MODEL; role='judge' reads JUDGE_*; role='vision' reads VISION_*.
    A per-provider model can be set with GEMINI_MODEL / ORGANIZER_MODEL / ANTHROPIC_MODEL."""
    prefix = {"judge": "JUDGE_", "vision": "VISION_"}.get(role, "LLM_")
    provider = (provider or os.environ.get(f"{prefix}PROVIDER") or os.environ.get("LLM_PROVIDER") or "gemini").lower()
    if provider == "openai":
        provider = "organizer"
    agent_provider = (os.environ.get("LLM_PROVIDER") or "gemini").lower()
    model = (model or os.environ.get(f"{prefix}MODEL") or os.environ.get(f"{provider.upper()}_MODEL")
             or (os.environ.get("LLM_MODEL") if provider == agent_provider else None) or DEFAULT_MODELS[provider])
    rpm = float(os.environ.get(f"{prefix}RPM") or os.environ.get(f"{provider.upper()}_RPM") or os.environ.get("LLM_RPM")
                or (9 if provider == "gemini" else 0))
    cls = {"gemini": GeminiLLM, "organizer": OpenAICompatLLM, "anthropic": AnthropicLLM, "openrouter": OpenRouterLLM}[provider]
    return cls(model, meter, rpm=rpm)
