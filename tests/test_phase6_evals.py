from aegis.evals import (
    ab_assign,
    ab_test_prompts,
    cost_per_request,
    error_analysis,
    feedback_to_golden,
    llm_as_judge,
    p95,
    pairwise_compare,
    rag_metrics,
    regression_gate,
    rubric_score,
    synthetic_test_data,
    tool_call_accuracy,
    tracer,
    trajectory_eval,
)
from aegis.main import app
from fastapi.testclient import TestClient

client = TestClient(app)
def auth():
    r = client.post("/auth/login", json={"user_id": "eval-user", "role": "admin"})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}

def test_judge_pairwise_rubric_metrics():
    ctx = "Employees get 20 days of annual leave per year."
    assert llm_as_judge("annual leave days?", "Employees get 20 days annual leave.", ctx)["verdict"] == "pass"
    assert pairwise_compare("leave?", "20 days annual leave.", "No idea.", ctx)["winner"] == "A"
    assert rubric_score("20 days [doc:c0]", {"days": "20", "citation": "[doc"})["mean"] == 1.0
    m = rag_metrics("leave?", "20 days annual leave.", [ctx], ["doc_hr"], ["doc_hr", "doc_x"])
    assert m["context_precision"] == 0.5 and m["faithfulness"] >= 0.5
    assert tool_call_accuracy(["search", "verify"], ["search", "verify"]) == 1.0
    assert trajectory_eval([{"action": "search"}, {"action": "verify"}])["score"] == 1.0
    assert error_analysis([{"category": "retrieval_miss"}] * 3)["top_fix"] == "retrieval_miss"
    assert synthetic_test_data([{"id": "d1", "title": "HR", "body": ctx + " Sick leave is ten days total."}])

def test_regression_ab_tracing_cost_feedback():
    assert regression_gate({"mrr": 0.9}, {"mrr": 0.85})["passed"]
    assert not regression_gate({"mrr": 0.7}, {"mrr": 0.85})["passed"]
    ab = ab_test_prompts([{"variant": "A", "score": 0.6}, {"variant": "B", "score": 0.9}])
    assert ab["winner"] == "B" and ab_assign("u1") in ("A", "B")
    with tracer.span("test-span", model="local-ollama"):
        pass
    assert tracer.spans[-1]["duration_ms"] >= 0
    assert p95(list(range(1, 101))) == 95
    assert cost_per_request("local-ollama", "hello", "world")["cost_usd"] == 0.0
    golden = feedback_to_golden([{"question": "q?", "rating": "down", "doc_ids": ["d1"]}])
    assert golden and golden[0]["source"] == "user_feedback"

def test_eval_and_feedback_endpoints():
    r = client.post("/evals/run", headers=auth())
    assert r.status_code == 200 and "retrieval" in r.json()
    fb = client.post("/feedback", json={"question": "leave?", "rating": "down", "doc_ids": ["doc_hr"]},
                     headers=auth())
    assert fb.status_code == 201 and fb.json()["added_to_golden"] == 1
    assert client.get("/labeling/queue", headers=auth()).json()["queue"]
    chat = client.post("/chat", json={"question": "How many days of annual leave do employees get?"},
                       headers=auth())
    assert chat.status_code == 200 and "20 days" in chat.json()["answer"] and chat.json()["citations"]
    costs = client.get("/costs", headers=auth()).json()
    assert costs["requests"] >= 1
