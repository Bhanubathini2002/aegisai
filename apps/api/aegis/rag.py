"""Phase 2 — Production RAG engine: parsing, chunking, embeddings, BM25, hybrid RRF,
reranking, query rewriting, HyDE, contextual retrieval, citations, GraphRAG, Agentic RAG, metrics."""
from __future__ import annotations

import hashlib
import io
import math
import re
import zipfile
from collections import Counter, defaultdict


# ---------- Document parsing: PDF / DOCX / Markdown / HTML / tables ----------
def parse_document(filename: str, data: bytes) -> dict:
    name = filename.lower()
    if name.endswith(".docx"):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            xml = z.read("word/document.xml").decode()
        text = re.sub(r"<[^>]+>", " ", xml)
        kind = "docx"
    elif name.endswith(".pdf"):
        # Text-layer extraction (production: pypdf/Unstructured behind this interface).
        raw = data.decode("latin-1", errors="ignore")
        text = " ".join(re.findall(r"\(([^)]{2,})\)\s*Tj", raw)) or re.sub(r"[^\x20-\x7e\n]", " ", raw)
        kind = "pdf"
    elif name.endswith((".html", ".htm")):
        text = re.sub(r"(?is)<(script|style).*?</\1>", " ", data.decode(errors="ignore"))
        text = re.sub(r"<[^>]+>", " ", text); kind = "html"
    else:
        text = data.decode(errors="ignore"); kind = "markdown" if name.endswith(".md") else "text"
    tables = [line for line in text.splitlines() if line.count("|") >= 2]  # markdown tables kept intact
    return {"kind": kind, "text": re.sub(r"[ \t]+", " ", text).strip(), "tables": tables}

# ---------- Chunking: fixed / recursive / semantic / parent-child ----------
def chunk_fixed(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    return [text[i:i + size] for i in range(0, max(len(text), 1), max(size - overlap, 1)) if text[i:i + size].strip()]
def chunk_recursive(text: str, size: int = 500) -> list[str]:
    parts, cur = [], ""
    for piece in re.split(r"(?<=[.!?])\s+|\n{2,}", text):
        if len(cur) + len(piece) > size and cur:
            parts.append(cur.strip()); cur = piece
        else:
            cur += " " + piece
    if cur.strip(): parts.append(cur.strip())
    return parts or [text]
def embed(text: str, dim: int = 384) -> list[float]:
    """Deterministic hashing embedding (local/dev). Prod adapter: OpenAI/Voyage/bge behind same fn.
    Hashing trick keeps tests offline and reproducible; cosine behaviour is real."""
    vec = [0.0] * dim
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        vec[h % dim] += 1.0 if (h >> 8) % 2 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]
def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) / ((math.sqrt(sum(x*x for x in a)) or 1) *
                                                (math.sqrt(sum(y*y for y in b)) or 1))
def chunk_semantic(text: str, threshold: float = 0.25) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if not sentences: return []
    chunks, cur = [], sentences[0]
    for s in sentences[1:]:
        if cosine(embed(cur), embed(s)) < threshold:
            chunks.append(cur); cur = s
        else:
            cur += " " + s
    chunks.append(cur)
    return chunks
def chunk_parent_child(text: str, parent_size: int = 1200, child_size: int = 300) -> list[dict]:
    out = []
    for pi, parent in enumerate(chunk_recursive(text, parent_size)):
        for ci, child in enumerate(chunk_recursive(parent, child_size)):
            out.append({"parent_id": f"p{pi}", "child_id": f"p{pi}c{ci}", "parent_text": parent, "text": child})
    return out
def contextual_prefix(doc_title: str, chunk: str) -> str:
    """Contextual Retrieval: situate the chunk in its document before embedding (LLM in prod,
    deterministic extractive prefix locally — same slot in the pipeline)."""
    first = chunk.strip().split(".")[0][:120]
    return f"From '{doc_title}': this passage discusses {first}. "

# ---------- BM25 + hybrid RRF + reranking ----------
def _tokens(t: str) -> list[str]: return re.findall(r"[a-z0-9]+", t.lower())
class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = [_tokens(d) for d in docs], k1, b
        self.avgdl = sum(len(d) for d in self.docs) / max(len(self.docs), 1)
        df = Counter()
        for d in self.docs: df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
    def scores(self, query: str) -> list[float]:
        out = []
        for doc in self.docs:
            tf, score = Counter(doc), 0.0
            for t in _tokens(query):
                if t not in tf: continue
                score += self.idf.get(t, 0) * tf[t] * (self.k1 + 1) / (
                    tf[t] + self.k1 * (1 - self.b + self.b * len(doc) / self.avgdl))
            out.append(score)
        return out
def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion of dense + BM25 rankings."""
    fused: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] += 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda x: -x[1])
def rerank(query: str, candidates: list[dict]) -> list[dict]:
    """Cross-encoder-style rerank: query/passage interaction features (exact phrase, term
    coverage, proximity). Prod adapter swaps in bge-reranker / Cohere behind this signature."""
    q = set(_tokens(query))
    for c in candidates:
        toks = _tokens(c["text"]); coverage = len(q & set(toks)) / max(len(q), 1)
        phrase = 1.0 if query.lower() in c["text"].lower() else 0.0
        c["rerank_score"] = round(0.6 * coverage + 0.4 * phrase + 0.01 * c.get("score", 0), 4)
    return sorted(candidates, key=lambda c: -c["rerank_score"])

# ---------- Query rewriting / HyDE ----------
SYNONYMS = {"pto": "paid time off leave", "wfh": "remote work", "sso": "single sign on"}
def rewrite_query(query: str) -> str:
    out = query
    for abbr, full in SYNONYMS.items():
        out = re.sub(rf"\b{abbr}\b", f"{abbr} {full}", out, flags=re.IGNORECASE)
    return out
def hyde(query: str) -> str:
    """Hypothetical Document Embeddings: embed a plausible answer passage, not just the question."""
    return (f"The company policy states the answer regarding {query}. Employees should follow the "
            f"documented procedure, eligibility rules, approval steps and effective dates for {query}.")

# ---------- Retrieval over tenant chunks (ACL/metadata already applied by Store) ----------
def retrieve(query: str, chunks: list[dict], top_k: int = 5, mode: str = "hybrid") -> list[dict]:
    if not chunks: return []
    q = rewrite_query(query)
    qvec = embed(hyde(q) if mode == "hyde" else q)
    dense = sorted(range(len(chunks)), key=lambda i: -cosine(qvec, chunks[i]["embedding"]))
    if mode == "dense":
        ranked = [(i, cosine(qvec, chunks[i]["embedding"])) for i in dense[:top_k]]
    else:
        bm = BM25([c["text"] for c in chunks]).scores(q)
        sparse = sorted(range(len(chunks)), key=lambda i: -bm[i])
        ranked = rrf([dense, sparse])[:top_k * 2]
    results = [{**chunks[i], "score": round(float(s), 4),
                "citation": f"[{chunks[i]['doc_id']}:{chunks[i]['id']}]"} for i, s in ranked]
    return rerank(query, results)[:top_k]

def answer_with_citations(query: str, results: list[dict]) -> dict:
    if not results or results[0].get("rerank_score", 0) <= 0:
        return {"answer": "I don't have enough evidence in the indexed documents to answer that.",
                "citations": [], "abstained": True}
    top = [r for r in results[:3] if r.get("rerank_score", 0) >= 0.25] or results[:1]
    sentences = []
    for r in top:
        first = r["text"].strip().split(".")[0].strip()
        sentences.append(f"{first}. {r['citation']}")
    return {"answer": " ".join(sentences), "citations": [r["citation"].strip("[]") for r in top],
            "abstained": False}

# ---------- GraphRAG: entity/relationship extraction + traversal ----------
def extract_graph(text: str) -> dict:
    entities = sorted(set(re.findall(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)+\b", text)))
    edges = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        present = [e for e in entities if e in sent]
        for a in present:
            for b in present:
                if a < b: edges.append({"source": a, "target": b, "relation": "co_mentioned"})
    return {"entities": entities, "edges": edges}
def graph_neighbors(graph: dict, entity: str, depth: int = 2) -> list[str]:
    seen, frontier = {entity}, {entity}
    for _ in range(depth):
        nxt = set()
        for e in graph["edges"]:
            if e["source"] in frontier: nxt.add(e["target"])
            if e["target"] in frontier: nxt.add(e["source"])
        frontier = nxt - seen; seen |= frontier
    return sorted(seen - {entity})

# ---------- Agentic RAG: retrieve -> grade -> rewrite -> retry ----------
def agentic_rag(query: str, chunks: list[dict], max_rounds: int = 3) -> dict:
    trace, current = [], query
    for round_no in range(max_rounds):
        results = retrieve(current, chunks, top_k=5)
        grade = results[0]["rerank_score"] if results else 0.0
        trace.append({"round": round_no, "query": current, "grade": grade, "hits": len(results)})
        if grade >= 0.3:
            return {**answer_with_citations(query, results), "trace": trace, "results": results}
        current = rewrite_query(current) + " policy procedure eligibility"
    return {**answer_with_citations(query, results), "trace": trace, "results": results}

# ---------- Retrieval metrics ----------
def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    return len(set(retrieved[:k]) & relevant) / max(len(relevant), 1)
def mrr(retrieved: list[str], relevant: set[str]) -> float:
    for i, doc in enumerate(retrieved, 1):
        if doc in relevant: return 1.0 / i
    return 0.0
def ndcg(retrieved: list[str], relevant: set[str], k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(retrieved[:k], 1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0
def evaluate_retrieval(cases: list[dict], chunks: list[dict], k: int = 3) -> dict:
    rows = []
    for case in cases:
        got = [r["doc_id"] for r in retrieve(case["query"], chunks, top_k=k)]
        rows.append({"recall@k": recall_at_k(got, set(case["relevant"]), k),
                     "mrr": mrr(got, set(case["relevant"])), "ndcg": ndcg(got, set(case["relevant"]), k)})
    avg = lambda key: round(sum(r[key] for r in rows) / max(len(rows), 1), 4)
    return {"cases": len(rows), f"recall@{k}": avg("recall@k"), "mrr": avg("mrr"), "ndcg": avg("ndcg")}
