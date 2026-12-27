from aegis.rag import (
    BM25,
    agentic_rag,
    chunk_fixed,
    chunk_parent_child,
    chunk_recursive,
    chunk_semantic,
    cosine,
    embed,
    evaluate_retrieval,
    extract_graph,
    graph_neighbors,
    hyde,
    mrr,
    ndcg,
    parse_document,
    recall_at_k,
    rerank,
    retrieve,
    rewrite_query,
    rrf,
)


def _chunks():
    docs = [("doc_hr", "Employees get 20 days of annual leave. Sick leave is 10 days."),
            ("doc_it", "VPN access requires SSO and MFA. Laptops are refreshed every three years.")]
    return [{"id": f"c{i}", "doc_id": d, "tenant_id": "default", "text": t, "embedding": embed(t)}
            for i, (d, t) in enumerate(docs)]

def test_parsing_all_formats():
    assert parse_document("a.md", b"# Title\n| a | b |\n| 1 | 2 |")["tables"]
    assert "Hello" in parse_document("a.html", b"<html><script>x</script><p>Hello world</p></html>")["text"]
    assert parse_document("a.txt", b"plain text")["kind"] == "text"

def test_chunking_strategies():
    text = " ".join(f"Sentence number {i} about policy." for i in range(40))
    assert len(chunk_fixed(text, 200, 20)) > 1
    assert len(chunk_recursive(text, 200)) > 1
    assert chunk_semantic("Cats are small. Dogs bark loudly. Quantum computers use qubits.")
    pc = chunk_parent_child(text, 600, 200)
    assert pc and all(p["parent_text"] and p["text"] for p in pc)

def test_embeddings_bm25_hybrid_rerank():
    assert cosine(embed("annual leave policy"), embed("annual leave")) > cosine(
        embed("annual leave policy"), embed("quantum physics"))
    bm = BM25(["annual leave policy", "vpn access guide"])
    assert bm.scores("leave")[0] > bm.scores("leave")[1]
    assert rrf([[0, 1], [1, 0]])[0][1] >= rrf([[0, 1], [1, 0]])[1][1]
    ranked = rerank("annual leave", [{"text": "vpn guide", "score": 0.9},
                                     {"text": "annual leave is 20 days", "score": 0.1}])
    assert "annual leave" in ranked[0]["text"]
    assert "paid time off" in rewrite_query("how much PTO?")
    assert "policy states" in hyde("leave?")

def test_retrieve_citations_graph_agentic_metrics():
    chunks = _chunks()
    results = retrieve("how many days annual leave", chunks)
    assert results[0]["doc_id"] == "doc_hr" and results[0]["citation"] == "[doc_hr:c0]"
    graph = extract_graph("Acme Corp hired Jane Smith. Jane Smith leads Platform Team at Acme Corp.")
    assert "Jane Smith" in graph["entities"]
    assert graph_neighbors(graph, "Jane Smith")
    agent = agentic_rag("annual leave days", chunks)
    assert agent["citations"] and agent["trace"]
    assert recall_at_k(["a", "b"], {"a"}, 2) == 1.0
    assert mrr(["b", "a"], {"a"}) == 0.5
    assert 0 < ndcg(["b", "a"], {"a"}) < 1
    ev = evaluate_retrieval([{"query": "annual leave", "relevant": ["doc_hr"]}], chunks)
    assert ev["recall@3"] == 1.0 and ev["mrr"] == 1.0
