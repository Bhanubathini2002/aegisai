import pytest
from aegis.db import Base, Document, Tenant, make_engine, unit_of_work
from aegis.main import app
from aegis.security import create_jwt, oauth_authorize_url, verify_jwt
from aegis.store import (
    CircuitBreaker,
    RateLimiter,
    paginate,
    presigned_url,
    retry_with_backoff,
    verify_presigned,
)
from fastapi.testclient import TestClient

client = TestClient(app)
def auth(role="analyst", tenant="default", user="u1"):
    r = client.post("/auth/login", json={"user_id": user, "tenant_id": tenant, "role": role})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}

def test_health_and_status_codes():
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200
    assert client.get("/documents").status_code == 401          # unauthenticated
    assert client.get("/documents/nope", headers=auth()).status_code == 404
    assert client.post("/documents", json={"title": "", "body": "x"}, headers=auth()).status_code == 422
    assert client.post("/documents", json={"title": "t", "body": "hello world policy"},
                       headers=auth(role="viewer")).status_code == 403

def test_jwt_refresh_and_oauth_url():
    token = create_jwt("u1", "default", "admin")
    assert verify_jwt(token)["role"] == "admin"
    with pytest.raises(ValueError): verify_jwt(token + "x")
    r = client.post("/auth/login", json={"user_id": "u1"})
    refreshed = client.post("/auth/refresh", json={"refresh_token": r.json()["refresh_token"]})
    assert refreshed.status_code == 200 and refreshed.json()["access_token"]
    assert "accounts.google.com" in oauth_authorize_url("google", "cid", "http://x/cb", "s")

def test_create_idempotency_pagination_presign():
    h = {**auth(), "Idempotency-Key": "key-123"}
    body = {"title": "Travel Policy", "body": "Travel approval needs manager sign-off. Flights under 500 dollars."}
    first = client.post("/documents", json=body, headers=h)
    second = client.post("/documents", json=body, headers=h)
    assert first.status_code == 201 and first.json() == second.json()   # replay, no duplicate
    page = client.get("/documents?limit=2", headers=auth()).json()
    assert page["total"] >= 3 and page["next_cursor"]
    page2 = client.get(f"/documents?limit=2&cursor={page['next_cursor']}", headers=auth()).json()
    assert page2["items"] and page2["items"][0]["id"] != page["items"][0]["id"]
    url = presigned_url("aegis-docs", "t/f.pdf", "secret")
    assert verify_presigned(url, "secret") and not verify_presigned(url, "wrong")
    assert client.post("/uploads/presign?filename=f.pdf", headers=auth()).status_code == 200

def test_rate_limiter_and_retry_circuit():
    rl = RateLimiter(capacity=2, refill_per_s=0)
    assert rl.allow("k")[0] and rl.allow("k")[0] and not rl.allow("k")[0]
    assert paginate(list(range(10)), limit=3)["items"] == [0, 1, 2]

@pytest.mark.asyncio
async def test_retry_backoff():
    attempts = {"n": 0}
    async def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3: raise RuntimeError("boom")
        return "ok"
    assert await retry_with_backoff(flaky, base_s=0.001) == "ok"
    breaker = CircuitBreaker(failure_threshold=2)
    breaker.record(False); breaker.record(False)
    assert breaker.state == "open"

@pytest.mark.asyncio
async def test_transactions_rollback(tmp_path):
    engine = make_engine(f"sqlite+aiosqlite:///{tmp_path}/t.db")
    async with engine.begin() as conn: await conn.run_sync(Base.metadata.create_all)
    async with unit_of_work(engine) as s:
        s.add(Tenant(id="t1", name="Acme"))
    with pytest.raises(RuntimeError):
        async with unit_of_work(engine) as s:
            s.add(Document(id="d1", tenant_id="t1", title="x", body="y"))
            raise RuntimeError("fail -> rollback")
    async with unit_of_work(engine) as s:
        assert await s.get(Document, "d1") is None       # rolled back
        assert await s.get(Tenant, "t1") is not None     # committed earlier

def test_sse_and_websocket_and_jobs():
    with client.stream("GET", "/chat/stream?question=annual+leave", headers=auth()) as r:
        text = "".join(r.iter_text())
    assert "data:" in text and "done" in text
    with client.websocket_connect("/ws/jobs") as ws:
        assert ws.receive_json()["type"] == "connected"
        ws.send_text("ping"); assert ws.receive_json()["type"] == "echo"
    job = client.post("/jobs", json={"prompts": ["Context:\nLeave is 20 days [doc_hr:c0].\n\nQuestion: leave?"]},
                      headers=auth())
    assert job.status_code == 202
    assert client.get(f"/jobs/{job.json()['job_id']}", headers=auth()).status_code == 200
