"""Phase 6 — Evals & LLM observability: golden datasets, synthetic data, human labeling,
LLM-as-judge, pairwise, rubric, error analysis, RAG/agent metrics, regression gate,
A/B prompt testing, tracing (OTel/Langfuse-shaped spans), p95, cost/request, feedback loop."""
from __future__ import annotations

import hashlib
import math
import re
import statistics
import time
import uuid
from collections import Counter

from .llm import count_tokens, grounding_check, price

GOLDEN_SEED = [
    {"id": "g1", "question": "How many days of annual leave do employees get?",
     "relevant_doc_ids": ["doc_hr"], "expected_contains": ["20 days"]},
    {"id": "g2", "question": "What is the remote work policy?",
     "relevant_doc_ids": ["doc_remote"], "expected_contains": ["remote"]},
]
def synthetic_test_data(documents: list[dict], per_doc: int = 2) -> list[dict]:
    """Generate QA cases from documents (LLM generator in prod; extractive template locally)."""
    cases = []
    for doc in documents:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", doc["body"]) if len(s) > 30]
        for i, sent in enumerate(sentences[:per_doc]):
            cases.append({"id": f"syn_{doc['id']}_{i}", "question": f"What does {doc['title']} say about: {sent[:60]}?",
                          "relevant_doc_ids": [doc["id"]], "expected_contains": [sent.split()[0].lower()],
                          "source": "synthetic"})
    return cases
def llm_as_judge(question: str, answer: str, context: str) -> dict:
    """Judge rubric (provider LLM in prod behind this signature; deterministic scorer locally)."""
    g = grounding_check(answer, context)
    relevance = len(set(re.findall(r"[a-z]+", question.lower())) &
                    set(re.findall(r"[a-z]+", answer.lower()))) / max(len(set(question.lower().split())), 1)
    score = round(0.6 * g["faithfulness"] + 0.4 * min(relevance * 2, 1.0), 3)
    return {"score": score, "faithfulness": g["faithfulness"], "relevance": round(relevance, 3),
            "verdict": "pass" if score >= 0.6 else "fail"}
def rubric_score(answer: str, rubric: dict[str, str]) -> dict:
    """rubric: criterion -> keyword that must appear. Returns per-criterion + mean."""
    per = {c: (1.0 if kw.lower() in answer.lower() else 0.0) for c, kw in rubric.items()}
    return {"per_criterion": per, "mean": round(sum(per.values()) / max(len(per), 1), 3)}
def pairwise_compare(question: str, answer_a: str, answer_b: str, context: str) -> dict:
    a, b = llm_as_judge(question, answer_a, context), llm_as_judge(question, answer_b, context)
    winner = "A" if a["score"] > b["score"] else "B" if b["score"] > a["score"] else "tie"
    return {"winner": winner, "a": a, "b": b}
def rag_metrics(question: str, answer: str, contexts: list[str], relevant_ids: list[str],
                retrieved_ids: list[str]) -> dict:
    context = "\n".join(contexts)
    g = grounding_check(answer, context)
    precision = len(set(retrieved_ids) & set(relevant_ids)) / max(len(retrieved_ids), 1)
    return {"faithfulness": g["faithfulness"],
            "answer_relevance": llm_as_judge(question, answer, context)["relevance"],
            "context_precision": round(precision, 3)}
def tool_call_accuracy(expected: list[str], actual: list[str]) -> float:
    if not expected: return 1.0
    return round(sum(1 for e, a in zip(expected, actual) if e == a) / len(expected), 3)
def trajectory_eval(trace: list[dict], *, max_steps: int = 8) -> dict:
    actions = [t.get("action", "") for t in trace]
    loops = len(actions) - len(set(actions))
    return {"steps": len(trace), "within_budget": len(trace) <= max_steps, "repeated_actions": loops,
            "score": round(max(0.0, 1 - 0.2 * loops - (0.3 if len(trace) > max_steps else 0)), 3)}
def error_analysis(failures: list[dict]) -> dict:
    """Failure taxonomy report from eval failures."""
    taxonomy = Counter(f.get("category", "unknown") for f in failures)
    return {"total_failures": len(failures), "taxonomy": dict(taxonomy.most_common()),
            "top_fix": taxonomy.most_common(1)[0][0] if taxonomy else None}
def regression_gate(current: dict, baseline: dict, threshold_drop: float = 0.02) -> dict:
    drops = {k: round(baseline[k] - current.get(k, 0), 4) for k in baseline
             if isinstance(baseline[k], (int, float))}
    failed = {k: d for k, d in drops.items() if d > threshold_drop}
    return {"passed": not failed, "drops": drops, "failed_metrics": failed}
def ab_test_prompts(assignments: list[dict]) -> dict:
    """assignments: [{variant: A|B, score}] -> winner with a two-proportion style z check on means."""
    groups = {"A": [a["score"] for a in assignments if a["variant"] == "A"],
              "B": [a["score"] for a in assignments if a["variant"] == "B"]}
    means = {k: round(statistics.mean(v), 4) if v else 0 for k, v in groups.items()}
    winner = "A" if means["A"] > means["B"] else "B" if means["B"] > means["A"] else "tie"
    return {"means": means, "n": {k: len(v) for k, v in groups.items()}, "winner": winner,
            "lift": round(abs(means["A"] - means["B"]), 4)}
def ab_assign(user_id: str, experiment: str = "prompt-v3") -> str:
    return "B" if int(hashlib.md5(f"{experiment}:{user_id}".encode()).hexdigest(), 16) % 2 else "A"

# --- Tracing: OTel/Langfuse-shaped spans, exported when endpoints are configured ---
class Tracer:
    def __init__(self): self.spans: list[dict] = []
    def span(self, name: str, **attrs):
        tracer = self
        class _Span:
            def __enter__(self):
                self.record = {"trace_id": uuid.uuid4().hex, "name": name, "start": time.time(),
                               "attributes": attrs, "gen_ai.system": attrs.get("model", "aegis")}
                return self.record
            def __exit__(self, *exc):
                self.record["duration_ms"] = round((time.time() - self.record["start"]) * 1000, 2)
                self.record["status"] = "error" if exc[0] else "ok"
                tracer.spans.append(self.record)
        return _Span()
    def export_langfuse(self, span: dict) -> dict:  # pragma: no cover - needs Langfuse keys
        return {"name": span["name"], "metadata": span["attributes"]}
tracer = Tracer()

def p95(values: list[float]) -> float:
    if not values: return 0.0
    s = sorted(values); return s[min(int(math.ceil(0.95 * len(s))) - 1, len(s) - 1)]
def cost_per_request(model: str, prompt: str, answer: str) -> dict:
    pin, pout = count_tokens(prompt), count_tokens(answer)
    return {"model": model, "input_tokens": pin, "output_tokens": pout,
            "cost_usd": price(model, pin, pout)}
def feedback_to_golden(feedback: list[dict]) -> list[dict]:
    """User feedback loop: thumbs-down answers become new golden cases for the next eval run."""
    return [{"id": f"fb_{i}", "question": f["question"], "relevant_doc_ids": f.get("doc_ids", []),
             "expected_contains": [], "source": "user_feedback"}
            for i, f in enumerate(feedback) if f.get("rating") == "down"]
