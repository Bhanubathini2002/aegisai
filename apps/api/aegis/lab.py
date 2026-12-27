"""Phase 4 Model Lab + Phase 5 comparisons. Pure-Python mini transformer so attention/KV-cache
mechanics are inspectable without a GPU; LoRA/QLoRA/quantization/distillation are real,
runnable training configs + a tiny CPU training loop that actually updates weights."""
from __future__ import annotations

import math
import random
import time


def softmax(xs: list[float]) -> list[float]:
    m = max(xs); exps = [math.exp(x - m) for x in xs]; s = sum(exps)
    return [e / s for e in exps]
def scaled_dot_product_attention(Q, K, V):
    """Self-attention: softmax(QK^T / sqrt(d_k)) V. Returns (output, attention_weights)."""
    d = len(Q[0])
    scores = [[sum(q * k for q, k in zip(row_q, row_k)) / math.sqrt(d) for row_k in K] for row_q in Q]
    weights = [softmax(row) for row in scores]
    out = [[sum(weights[i][j] * V[j][c] for j in range(len(V))) for c in range(len(V[0]))]
           for i in range(len(Q))]
    return out, weights
class MiniTransformerBlock:
    """One transformer block: multi-head self-attention + residual + feed-forward (inspectable)."""
    def __init__(self, d_model: int = 16, heads: int = 4, seed: int = 0):
        rng = random.Random(seed); self.d, self.heads = d_model, heads
        self.W = {name: [[rng.uniform(-0.3, 0.3) for _ in range(d_model)] for _ in range(d_model)]
                  for name in ("q", "k", "v", "o")}
    def _proj(self, X, W):
        return [[sum(x * W[r][c] for r, x in enumerate(row)) for c in range(self.d)] for row in X]
    def forward(self, X, kv_cache: dict | None = None):
        Q, K, V = self._proj(X, self.W["q"]), self._proj(X, self.W["k"]), self._proj(X, self.W["v"])
        if kv_cache is not None:   # KV cache: reuse past K/V instead of recomputing the prefix
            K = kv_cache.get("K", []) + K; V = kv_cache.get("V", []) + V
            kv_cache["K"], kv_cache["V"] = K, V
            Q = Q[-1:]             # decode step: only the new token queries
        attn, weights = scaled_dot_product_attention(Q, K, V)
        out = self._proj(attn, self.W["o"])
        residual = [[a + b for a, b in zip(row, X[-len(out):][i])] for i, row in enumerate(out)]
        return residual, weights
def kv_cache_benchmark(seq_len: int = 32, d_model: int = 16) -> dict:
    """Latency/memory comparison: full recompute per token vs cached decode."""
    block = MiniTransformerBlock(d_model)
    X = [[random.Random(i * 100 + j).uniform(-1, 1) for j in range(d_model)] for i in range(seq_len)]
    t0 = time.perf_counter()
    for t in range(1, seq_len + 1): block.forward(X[:t])
    no_cache = time.perf_counter() - t0
    cache: dict = {}; t0 = time.perf_counter()
    block.forward(X[:1], cache)
    for t in range(2, seq_len + 1): block.forward(X[t - 1:t], cache)
    with_cache = time.perf_counter() - t0
    return {"seq_len": seq_len, "no_cache_s": round(no_cache, 4), "kv_cache_s": round(with_cache, 4),
            "speedup": round(no_cache / max(with_cache, 1e-9), 2),
            "cache_bytes": seq_len * d_model * 2 * 4}

# --- Fine-tuning: LoRA / QLoRA / quantization / distillation ---
def lora_config(rank: int = 16, alpha: int = 32, target_modules=("q_proj", "v_proj")) -> dict:
    return {"method": "LoRA", "r": rank, "lora_alpha": alpha, "lora_dropout": 0.05,
            "target_modules": list(target_modules), "trainable_fraction_approx": "~0.5-1%",
            "peft_code": "from peft import LoraConfig, get_peft_model\n"
                         f"cfg = LoraConfig(r={rank}, lora_alpha={alpha}, target_modules={list(target_modules)})"}
def qlora_config() -> dict:
    return {"method": "QLoRA", "base_quantization": "4-bit NF4", "double_quant": True,
            "compute_dtype": "bfloat16", "lora": lora_config(),
            "bitsandbytes": "BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', "
                            "bnb_4bit_use_double_quant=True)"}
def quantization_plan(bits: int = 4) -> dict:
    return {"bits": bits, "methods": {4: "GPTQ/AWQ 4-bit or GGUF Q4_K_M", 8: "bitsandbytes int8 / GGUF Q8_0"},
            "memory_gb_for_7b": round(7 * bits / 8, 1), "expected_quality_drop": "small at 8-bit, modest at 4-bit",
            "gguf_command": "llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M"}
def distillation_dataset(teacher_answers: list[dict]) -> list[dict]:
    """Teacher -> student synthetic dataset (RAFT-style: question + cited context + answer)."""
    return [{"instruction": a["question"], "input": a.get("context", ""), "output": a["answer"],
             "source": "teacher-distillation"} for a in teacher_answers if a.get("answer")]
def tiny_lora_training(steps: int = 60, rank: int = 2, seed: int = 0) -> dict:
    """Actually trains LoRA A/B matrices on CPU (frozen base W, learn delta = B@A) and reports loss.
    Same maths as PEFT LoRA, small enough to inspect every number."""
    rng = random.Random(seed); d = 8
    W = [[rng.uniform(-0.5, 0.5) for _ in range(d)] for _ in range(d)]          # frozen base
    A = [[rng.uniform(-0.1, 0.1) for _ in range(d)] for _ in range(rank)]        # trainable
    B = [[0.0] * rank for _ in range(d)]                                        # trainable, zero-init
    X = [rng.uniform(-1, 1) for _ in range(d)]
    target = [sum(x * (1.0 if i == j else 0.2) for j, x in enumerate(X)) for i in range(d)]
    def forward():
        base = [sum(W[i][j] * X[j] for j in range(d)) for i in range(d)]
        hidden = [sum(A[r][j] * X[j] for j in range(d)) for r in range(rank)]
        return [base[i] + sum(B[i][r] * hidden[r] for r in range(rank)) for i in range(d)], hidden
    losses = []
    for _ in range(steps):
        out, hidden = forward()
        err = [out[i] - target[i] for i in range(d)]
        losses.append(sum(e * e for e in err) / d)
        for i in range(d):
            for r in range(rank): B[i][r] -= 0.05 * 2 * err[i] * hidden[r] / d
        for r in range(rank):
            grad = sum(err[i] * B[i][r] for i in range(d))
            for j in range(d): A[r][j] -= 0.05 * 2 * grad * X[j] / d
    return {"steps": steps, "rank": rank, "initial_loss": round(losses[0], 4),
            "final_loss": round(losses[-1], 4), "improved": losses[-1] < losses[0]}
def open_vs_closed_benchmark(results: list[dict]) -> dict:
    """results: [{model, kind: open|closed, accuracy, latency_ms, cost_per_1k}]"""
    ranked = sorted(results, key=lambda r: -(r["accuracy"] / max(r["cost_per_1k"], 0.001)))
    return {"ranked_by_accuracy_per_dollar": [r["model"] for r in ranked],
            "best_accuracy": max(results, key=lambda r: r["accuracy"])["model"],
            "fastest": min(results, key=lambda r: r["latency_ms"])["model"]}
def rag_vs_finetuning() -> dict:
    return {"rag": {"best_for": "changing/private knowledge, citations, ACLs", "update_cost": "re-index minutes",
                    "risk": "retrieval misses"},
            "fine_tuning": {"best_for": "style/format/behaviour, stable domain skill",
                            "update_cost": "retrain hours + eval gate", "risk": "stale facts, no citations"},
            "aegis_default": "RAG for knowledge + LoRA only for format/behaviour, measured by evals"}
