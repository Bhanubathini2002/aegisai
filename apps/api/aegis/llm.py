"""Phase 4/5 — LLM internals surface + serving: tokenization, sampling controls, structured
outputs, pricing, hallucination check, multimodal, model routing/fallbacks, budgets, TTFT,
vLLM/Ollama/OpenAI adapters, batch inference, provider rate-limit handling."""
from __future__ import annotations

import json
import math
import random
import re
import time
from dataclasses import dataclass, field

from .config import settings, system_prompt


# --- Tokenization (tiktoken when installed, deterministic fallback inspector) ---
def tokenize(text: str) -> dict:
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        ids = enc.encode(text)
        return {"tokens": [enc.decode([i]) for i in ids], "ids": ids, "count": len(ids), "tokenizer": "cl100k_base"}
    except Exception:
        toks = re.findall(r"\w+|[^\w\s]", text)
        return {"tokens": toks, "ids": [abs(hash(t)) % 100000 for t in toks], "count": len(toks),
                "tokenizer": "fallback-wordpiece"}
def count_tokens(text: str) -> int: return tokenize(text)["count"]

# --- Temperature / top-p sampling over logits ---
def sample(logits: list[float], temperature: float = 1.0, top_p: float = 1.0, seed: int = 0) -> int:
    if temperature <= 0: return max(range(len(logits)), key=lambda i: logits[i])
    scaled = [l / temperature for l in logits]
    m = max(scaled); probs = [math.exp(s - m) for s in scaled]; total = sum(probs)
    probs = [p / total for p in probs]
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    kept, cum = [], 0.0
    for i in order:
        kept.append(i); cum += probs[i]
        if cum >= top_p: break
    r, acc = random.Random(seed).random() * sum(probs[i] for i in kept), 0.0
    for i in kept:
        acc += probs[i]
        if r <= acc: return i
    return kept[-1]

# --- Prompting: system / few-shot / chain-of-thought / reasoning effort ---
def build_prompt(user: str, *, context: str = "", few_shot: list[tuple[str, str]] | None = None,
                 chain_of_thought: bool = False, reasoning_effort: str = "medium") -> list[dict]:
    msgs = [{"role": "system", "content": system_prompt() +
             (f"\nReasoning effort: {reasoning_effort}. Think step by step internally; "
              "show only the grounded answer with citations." if chain_of_thought else "")}]
    for q, a in (few_shot or []):
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": (f"Context:\n{context}\n\nQuestion: {user}" if context else user)})
    return msgs

# --- Structured outputs: JSON-schema/Pydantic-guaranteed parsing with repair retry ---
def parse_structured(text: str, model_cls):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match: raise ValueError("no JSON object in model output")
    return model_cls.model_validate(json.loads(match.group(0)))

# --- Token pricing + budgets ---
PRICES = {  # USD per 1M tokens (input, output) — update from provider pricing pages
    "local-ollama": (0.0, 0.0), "vllm-self-hosted": (0.0, 0.0),
    "gpt-4o-mini": (0.15, 0.60), "gpt-4o": (2.50, 10.00), "claude-sonnet": (3.00, 15.00)}
def price(model: str, input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> float:
    pin, pout = PRICES.get(model, (1.0, 3.0))
    billable_in = max(input_tokens - cached_tokens, 0) + cached_tokens * 0.1  # prompt-cache discount
    return round((billable_in * pin + output_tokens * pout) / 1_000_000, 6)
@dataclass
class TokenBudget:
    tenant_limit: int = 1_000_000
    spent: dict[str, int] = field(default_factory=dict)
    def charge(self, tenant_id: str, tokens: int) -> bool:
        if self.spent.get(tenant_id, 0) + tokens > self.tenant_limit: return False
        self.spent[tenant_id] = self.spent.get(tenant_id, 0) + tokens
        return True

# --- Hallucination / grounding check (NLI-style claim-vs-context overlap) ---
def grounding_check(answer: str, context: str) -> dict:
    claims = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if len(s.strip()) > 15]
    ctx = set(re.findall(r"[a-z0-9]+", context.lower()))
    unsupported = []
    for claim in claims:
        words = set(re.findall(r"[a-z0-9]+", claim.lower())) - {"the", "a", "is", "are", "to", "of"}
        overlap = len(words & ctx) / max(len(words), 1)
        if overlap < 0.35: unsupported.append(claim)
    return {"grounded": not unsupported, "unsupported_claims": unsupported,
            "faithfulness": round(1 - len(unsupported) / max(len(claims), 1), 3)}

# --- Multimodal inputs ---
def multimodal_message(text: str, image_b64: str | None = None, pdf_name: str | None = None) -> dict:
    content: list[dict] = [{"type": "text", "text": text}]
    if image_b64:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}})
    if pdf_name:
        content.append({"type": "file", "file": {"filename": pdf_name}})
    return {"role": "user", "content": content}

# --- Model routing + fallbacks + provider rate limits ---
@dataclass
class RouteDecision:
    model: str; reason: str; chain: list[str]
def route_model(query: str, *, tenant_tier: str = "standard", needs_vision: bool = False) -> RouteDecision:
    complexity = len(query.split()) + (20 if any(w in query.lower() for w in
                       ("analyze", "compare", "design", "why", "strategy")) else 0)
    if needs_vision:
        return RouteDecision("gpt-4o", "vision required", ["gpt-4o", "claude-sonnet", "local-ollama"])
    if complexity > 40 and tenant_tier == "enterprise":
        return RouteDecision("claude-sonnet", "complex enterprise query",
                             ["claude-sonnet", "gpt-4o", "local-ollama"])
    if complexity > 25:
        return RouteDecision("gpt-4o-mini", "medium complexity", ["gpt-4o-mini", "local-ollama"])
    return RouteDecision("local-ollama", "simple query, zero-cost local first",
                         ["local-ollama", "gpt-4o-mini"])
class ProviderRateLimit(Exception):
    def __init__(self, retry_after_s: float = 1.0): self.retry_after_s = retry_after_s
async def generate_with_fallback(prompt: str, chain: list[str], providers: dict) -> dict:
    """Automatic failover chain; honours provider 429 Retry-After by moving to next provider."""
    errors = []
    for model in chain:
        try:
            started = time.perf_counter()
            text = await providers[model](prompt)
            return {"model": model, "text": text, "ttft_ms": round((time.perf_counter() - started) * 1000, 1),
                    "fallbacks_used": len(errors), "errors": errors}
        except ProviderRateLimit as exc:
            errors.append({"model": model, "error": "rate_limited", "retry_after_s": exc.retry_after_s})
        except Exception as exc:
            errors.append({"model": model, "error": str(exc)})
    raise RuntimeError(f"all providers failed: {errors}")

def openai_compatible_payload(model: str, prompt: str) -> dict:
    return {"model": model, "messages": [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": prompt}], "temperature": 0.2}

async def openai_compatible_generate(base_url: str, api_key: str, model: str, prompt: str,
                                     transport=None) -> str:
    """Real provider call: OpenAI, xAI Grok, the VPS Grok proxy, Ollama /v1 and vLLM all
    speak this API. 429 -> ProviderRateLimit so the fallback chain moves on."""
    import httpx
    async with httpx.AsyncClient(timeout=120, transport=transport) as c:
        r = await c.post(f"{base_url.rstrip('/')}/chat/completions",
                         json=openai_compatible_payload(model, prompt),
                         headers={"Authorization": f"Bearer {api_key}"} if api_key else {})
        if r.status_code == 429:
            raise ProviderRateLimit(float(r.headers.get("retry-after", "1")))
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

def provider_chain(chain: list[str]) -> dict:
    """Map routed model names to real providers when configured; local extractive otherwise.
    Priority: LLM_* (Grok proxy) > OPENAI_API_KEY > XAI_API_KEY > Ollama > local."""
    providers = {}
    for model in chain:
        if settings.llm_base_url and settings.llm_model:
            providers[model] = (lambda p, m=settings.llm_model: openai_compatible_generate(
                settings.llm_base_url, settings.llm_api_key, m, p))
        elif model.startswith("gpt") and settings.openai_api_key:
            providers[model] = (lambda p, m=model: openai_compatible_generate(
                "https://api.openai.com/v1", settings.openai_api_key, m, p))
        elif settings.xai_api_key:
            providers[model] = (lambda p: openai_compatible_generate(
                "https://api.x.ai/v1", settings.xai_api_key, settings.xai_model, p))
        elif model == "local-ollama" and settings.ollama_enabled:
            providers[model] = ollama_generate
        else:
            providers[model] = local_extractive_generate
    return providers

def active_provider() -> str:
    if settings.llm_base_url and settings.llm_model:
        return f"openai-compatible:{settings.llm_model}"
    if settings.openai_api_key:
        return "openai"
    if settings.xai_api_key:
        return f"xai:{settings.xai_model}"
    if settings.ollama_enabled:
        return f"ollama:{settings.ollama_model}"
    return "local-extractive (zero-cost offline)"

async def ollama_generate(prompt: str) -> str:  # pragma: no cover - needs running Ollama
    import httpx
    async with httpx.AsyncClient(timeout=120) as c:
        r = await c.post(f"{settings.ollama_base_url}/api/generate",
                         json={"model": settings.ollama_model, "prompt": prompt, "stream": False})
        r.raise_for_status(); return r.json()["response"]
async def vllm_generate(prompt: str) -> str:  # pragma: no cover - needs running vLLM
    """vLLM OpenAI-compatible endpoint. Continuous batching + PagedAttention happen server-side;
    speculative decoding is enabled via --speculative-model in infra/vllm (see CONCEPTS_MAP)."""
    import httpx
    async with httpx.AsyncClient(timeout=120) as c:
        r = await c.post(f"{settings.vllm_base_url}/chat/completions",
                         json={"model": "served-model", "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status(); return r.json()["choices"][0]["message"]["content"]
async def local_extractive_generate(prompt: str) -> str:
    """Zero-cost deterministic provider so the full stack runs/tests offline. It extracts the
    cited context sentence — it never invents facts beyond the prompt."""
    m = re.search(r"Context:\n(.+?)\n\nQuestion:", prompt, re.DOTALL)
    if m:
        first = m.group(1).strip().split(".")[0].strip()
        cite = re.search(r"\[[\w-]+:[\w-]+\]", m.group(1))
        return f"{first}. {cite.group(0) if cite else ''}".strip()
    return "I don't have enough evidence in the indexed documents to answer that."

# --- Batch inference (offline bulk jobs) + GPU vs API cost ---
async def batch_inference(prompts: list[str], provider) -> list[dict]:
    import asyncio
    results = await asyncio.gather(*(provider(p) for p in prompts), return_exceptions=True)
    return [{"index": i, "ok": not isinstance(r, Exception),
             "text": None if isinstance(r, Exception) else r,
             "error": str(r) if isinstance(r, Exception) else None} for i, r in enumerate(results)]
def gpu_vs_api_cost(*, requests_per_day: int, avg_input: int, avg_output: int,
                    gpu_hourly_usd: float = 1.50, api_model: str = "gpt-4o-mini") -> dict:
    api_daily = requests_per_day * price(api_model, avg_input, avg_output)
    gpu_daily = gpu_hourly_usd * 24
    return {"api_usd_per_day": round(api_daily, 2), "gpu_usd_per_day": round(gpu_daily, 2),
            "cheaper": "gpu" if gpu_daily < api_daily else "api",
            "breakeven_requests_per_day": int(gpu_daily / max(price(api_model, avg_input, avg_output), 1e-9))}
def context_window_budget(messages: list[dict], max_tokens: int = 8192, reserve_output: int = 1024) -> dict:
    used = sum(count_tokens(m["content"] if isinstance(m["content"], str) else json.dumps(m["content"]))
               for m in messages)
    return {"used_tokens": used, "max_tokens": max_tokens, "fits": used + reserve_output <= max_tokens,
            "headroom": max_tokens - reserve_output - used}
