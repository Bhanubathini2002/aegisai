import pytest
from aegis.lab import (
    MiniTransformerBlock,
    distillation_dataset,
    kv_cache_benchmark,
    lora_config,
    open_vs_closed_benchmark,
    qlora_config,
    quantization_plan,
    rag_vs_finetuning,
    scaled_dot_product_attention,
    tiny_lora_training,
)
from aegis.llm import (
    ProviderRateLimit,
    TokenBudget,
    batch_inference,
    build_prompt,
    context_window_budget,
    generate_with_fallback,
    gpu_vs_api_cost,
    grounding_check,
    multimodal_message,
    parse_structured,
    price,
    route_model,
    sample,
    tokenize,
)
from aegis.rag import embed
from aegis.store import PrefixCache, SemanticCache
from pydantic import BaseModel


def test_tokenization_sampling_prompts_structured():
    assert tokenize("hello world")["count"] >= 2
    assert sample([0.1, 5.0, 0.2], temperature=0) == 1
    assert sample([0.1, 5.0, 0.2], temperature=0.7, top_p=0.9, seed=3) in (0, 1, 2)
    msgs = build_prompt("leave?", context="20 days", few_shot=[("q", "a")], chain_of_thought=True)
    assert msgs[0]["role"] == "system" and "step by step" in msgs[0]["content"]
    class Out(BaseModel): days: int
    assert parse_structured('noise {"days": 20} tail', Out).days == 20
    assert multimodal_message("describe", image_b64="abc")["content"][1]["type"] == "image_url"

def test_pricing_budget_grounding_routing():
    assert price("local-ollama", 100000, 100000) == 0.0
    assert price("gpt-4o", 1_000_000, 0) == 2.5
    assert price("gpt-4o", 1_000_000, 0, cached_tokens=1_000_000) < 2.5   # prompt cache discount
    budget = TokenBudget(tenant_limit=100)
    assert budget.charge("t", 60) and not budget.charge("t", 60)
    assert grounding_check("Employees get 20 days leave.", "Employees get 20 days leave.")["grounded"]
    assert not grounding_check("The moon base grants 99 days leave.", "Employees get 20 days leave.")["grounded"]
    assert route_model("hi").model == "local-ollama"
    assert route_model("analyze compare design strategy " + "word " * 40, tenant_tier="enterprise").model == "claude-sonnet"
    assert context_window_budget([{"role": "user", "content": "hello"}])["fits"]

@pytest.mark.asyncio
async def test_fallbacks_batch_and_caches():
    async def limited(p): raise ProviderRateLimit(5)
    async def ok(p): return "answer"
    result = await generate_with_fallback("q", ["a", "b"], {"a": limited, "b": ok})
    assert result["model"] == "b" and result["fallbacks_used"] == 1 and result["ttft_ms"] >= 0
    batch = await batch_inference(["x", "y"], ok)
    assert all(b["ok"] for b in batch)
    cache = SemanticCache(threshold=0.8)
    cache.store("t1", embed("annual leave days policy"), {"answer": "20"})
    assert cache.lookup("t1", embed("annual leave days policy"))[0] == {"answer": "20"}
    assert cache.lookup("t2", embed("annual leave days policy"))[0] is None   # tenant isolation
    pc = PrefixCache()
    assert not pc.check("system prompt", 100)["cache_hit"] and pc.check("system prompt", 100)["cache_hit"]
    cost = gpu_vs_api_cost(requests_per_day=100000, avg_input=2000, avg_output=500)
    assert cost["cheaper"] in ("gpu", "api") and cost["breakeven_requests_per_day"] > 0

def test_transformer_attention_kv_cache_and_training():
    out, weights = scaled_dot_product_attention([[1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]],
                                                [[10.0, 0.0], [0.0, 10.0]])
    assert weights[0][0] > weights[0][1] and out[0][0] > out[0][1]
    block = MiniTransformerBlock(d_model=8, heads=2)
    cache = {}
    block.forward([[0.1] * 8], cache)
    decoded, _ = block.forward([[0.2] * 8], cache)
    assert len(decoded) == 1 and len(cache["K"]) == 2
    bench = kv_cache_benchmark(seq_len=16, d_model=8)
    assert bench["cache_bytes"] > 0 and bench["speedup"] > 0
    training = tiny_lora_training(steps=80)
    assert training["improved"] and training["final_loss"] < training["initial_loss"]
    assert lora_config()["r"] == 16 and "NF4" in qlora_config()["base_quantization"]
    assert quantization_plan(4)["memory_gb_for_7b"] == 3.5
    assert distillation_dataset([{"question": "q", "answer": "a", "context": "c"}])[0]["output"] == "a"
    bench2 = open_vs_closed_benchmark([
        {"model": "open-8b", "kind": "open", "accuracy": 0.8, "latency_ms": 300, "cost_per_1k": 0.1},
        {"model": "closed-xl", "kind": "closed", "accuracy": 0.9, "latency_ms": 900, "cost_per_1k": 5.0}])
    assert bench2["best_accuracy"] == "closed-xl" and bench2["fastest"] == "open-8b"
    assert "RAG" in rag_vs_finetuning()["aegis_default"]

def test_real_provider_wiring(monkeypatch):
    from aegis import llm
    from aegis.config import settings
    # Payload shape for OpenAI-compatible providers (Grok proxy/OpenAI/xAI/Ollama/vLLM)
    payload = llm.openai_compatible_payload("grok-4", "leave?")
    assert payload["model"] == "grok-4" and payload["messages"][-1]["content"] == "leave?"
    # Provider selection: LLM_* (Grok proxy) wins; nothing configured -> local extractive
    monkeypatch.setattr(settings, "llm_base_url", "https://proxy.example/v1")
    monkeypatch.setattr(settings, "llm_model", "grok-4.7")
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    assert llm.active_provider() == "openai-compatible:grok-4.7"
    monkeypatch.setattr(settings, "llm_base_url", "")
    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(settings, "xai_api_key", "")
    monkeypatch.setattr(settings, "ollama_enabled", False)
    assert "local-extractive" in llm.active_provider()
    assert llm.provider_chain(["local-ollama"])["local-ollama"] is llm.local_extractive_generate

@pytest.mark.asyncio
async def test_openai_compatible_call_and_429():
    import httpx
    from aegis import llm
    def handler(request):
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(200, json={"choices": [{"message": {"content": "20 days [doc_hr:c0]"}}]})
    text = await llm.openai_compatible_generate(
        "https://proxy.example/v1", "test-key", "grok-4.7", "leave?",
        transport=httpx.MockTransport(handler))
    assert text == "20 days [doc_hr:c0]"
    def limited(request):
        return httpx.Response(429, headers={"retry-after": "3"}, json={})
    with pytest.raises(llm.ProviderRateLimit):
        await llm.openai_compatible_generate(
            "https://proxy.example/v1", "k", "m", "q", transport=httpx.MockTransport(limited))
