"""Regression eval gate for CI: fail if retrieval MRR drops below threshold."""
import sys

sys.path.insert(0, "apps/api")
from aegis.main import store
from aegis.rag import evaluate_retrieval

cases = [{"query": g["question"], "relevant": g["relevant_doc_ids"]} for g in store.golden[:2]]
result = evaluate_retrieval(cases, store.tenant_chunks("default"), k=3)
print("eval:", result)
sys.exit(0 if result["mrr"] >= 0.5 else 1)
