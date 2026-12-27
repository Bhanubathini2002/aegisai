# Phase 1 Walkthrough — Enterprise Backend Foundation (Concepts 1–20)

How to use this: run the API once, then do each lesson in order — read the file,
run the command, do the 2-minute exercise. Every lesson ends with the interview one-liner.

```bash
cd aegisai
PYTHONPATH=apps/api .venv/bin/uvicorn aegis.main:app --port 8000   # terminal 1
TOKEN=$(curl -s -X POST localhost:8000/auth/login -H 'Content-Type: application/json' \
  -d '{"user_id":"u1","tenant_id":"default","role":"admin"}' \
  | python3 -c "import sys,json;print(json.load(sys.stdin)['access_token'])")
```

## 1. REST APIs
Resources as nouns, verbs as HTTP methods: `POST /documents`, `GET /documents/{id}`,
`POST /chat`, `POST /jobs`. Read: `apps/api/aegis/main.py` route list (`curl localhost:8000/openapi.json`).
Try: `curl localhost:8000/docs` in a browser — FastAPI generates OpenAPI from types.
Exercise: find which endpoint returns 202 and why it isn't 201.
*Interview: "REST = stateless resource-oriented HTTP; the contract is the OpenAPI schema."*

## 2. HTTP and Status Codes
201 created · 202 queued (async job) · 400 guardrail-blocked · 401 no/bad token ·
403 authenticated but not allowed · 404 missing **or other tenant's** (don't leak existence) ·
409 conflict · 422 validation · 429 rate-limited/budget · 503 not ready.
Try: `curl -i localhost:8000/documents` (401), then with `$TOKEN` (200).
Exercise: make a 422 by posting `{"title":"","body":"x"}` to `/documents`.
*Interview: "401 = who are you, 403 = I know you and no, 422 = well-formed JSON, invalid meaning."*

## 3. Async and Await
Every endpoint is `async def`; DB via SQLAlchemy async + asyncpg, HTTP via httpx.
One process serves many concurrent requests because it never blocks a thread on I/O.
Read: `aegis/db.py` `unit_of_work`, `aegis/security.py` `oauth_exchange`.
Exercise: find the one place we deliberately use a subprocess instead of async (`sandboxed_run`) — why?
*Interview: "Async wins on I/O-bound concurrency; CPU work still needs processes/workers."*

## 4. Streaming with SSE
`GET /chat/stream` sends `data: {"token": ...}` events, then a final `done` + citations.
SSE is one-way server→client over plain HTTP — perfect for LLM tokens, auto-reconnects.
Try: `curl -N 'localhost:8000/chat/stream?question=annual+leave' -H "Authorization: Bearer $TOKEN"`.
*Interview: "SSE for token streams; WebSockets when the client also pushes."*

## 5. WebSockets
`/ws/jobs` pushes job/approval status and echoes client messages — full-duplex.
Try: `pytest tests/test_phase1_backend.py::test_sse_and_websocket_and_jobs`.
*Interview: "WS = persistent bidirectional channel; costs a held connection per client."*

## 6. Authentication with JWT
HS256 signed token: header.payload.signature, claims `sub/tenant_id/role/kind/exp/jti`.
Access 15 min, refresh 7 days, `kind` checked so a refresh token can't call APIs.
Read: `aegis/security.py` `create_jwt/verify_jwt`. Try: decode your `$TOKEN` middle segment with base64.
Exercise: tamper one character and watch 401 "bad signature".
*Interview: "JWT is signed, not encrypted — never put secrets in claims; short access + refresh rotation."*

## 7. OAuth 2.0 / OIDC
Authorization-code flow: redirect to Google/GitHub → `code` → exchange for token → userinfo → mint our JWT.
Try: `curl 'localhost:8000/auth/oauth/google/url'`. Read `oauth_authorize_url/oauth_exchange`.
*Interview: "OAuth = delegated authorization; OIDC adds the identity layer (id_token/userinfo)."*

## 8. SQL vs NoSQL
Postgres = system of record (tenants, documents, chunks, usage — joins, constraints, ACID).
MongoDB = schemaless audit/feedback event docs. Pick per access pattern, not fashion.
Read: `aegis/db.py` header. *Interview: "Relational for integrity, document store for evolving event shapes."*

## 9. Database Indexing
B-tree composite `(tenant_id, department)`, GIN full-text, partial indexes, HNSW for vectors.
Try: `python scripts/benchmark_index.py` — watch `SCAN` become `SEARCH ... USING INDEX`, ~3× faster at 20k rows.
*Interview: "Index the filter+sort columns of your hot queries; verify with EXPLAIN, not vibes."*

## 10. Transactions and ACID
`unit_of_work`: commit together or roll back together. The test writes a document,
raises, and proves the row is gone while the earlier tenant commit survives.
Try: `pytest tests/test_phase1_backend.py::test_transactions_rollback`.
*Interview: "Atomicity is what makes multi-table writes safe under crashes."*

## 11. Caching with Redis
`TTLCache` interface mirrors Redis `SETEX/GET`; compose runs real Redis. Cache reads,
invalidate on write, always tenant-scope keys. *Interview: "Cache is a latency/DB-load trade; staleness is the price."*

## 12. Message Queues
RabbitMQ broker + Celery tasks (`apps/worker/worker.py`); `JobQueue` mirrors the semantics locally.
Queues decouple request latency from work latency and absorb spikes.
*Interview: "Queue = buffer + retry + backpressure between producers and workers."*

## 13. Background Jobs
`POST /jobs` → **202** + `job_id`; worker executes; `GET /jobs/{id}` polls status/result/attempts.
Try it with two prompts. *Interview: "Anything slow or retryable leaves the request path."*

## 14. Rate Limiting
Token bucket per `tenant:user` in `aegis/store.py` `RateLimiter`; 429 + `Retry-After`.
Same algorithm as the Redis Lua version. *Interview: "Token bucket allows bursts, caps sustained rate."*

## 15. Idempotency Keys
Send `Idempotency-Key` on mutations; a replay returns the first response, no duplicate write.
Try: post the same document twice with one key (test does exactly this).
*Interview: "Idempotency makes retries safe — essential with queues and flaky networks."*

## 16. Retries with Backoff + Circuit Breaker
Jittered exponential backoff (`retry_with_backoff`); breaker opens after repeated failures
so you stop hammering a dead dependency, half-opens after a cooldown.
*Interview: "Retry transient, break on persistent, jitter to avoid thundering herds."*

## 17. File Uploads to S3 (presigned URLs)
`POST /uploads/presign` returns an HMAC-signed, expiring PUT URL — bytes go straight to
MinIO/S3, never through the API. Multipart `/documents/upload` exists for small files.
*Interview: "Presigned URLs keep big bytes off your app servers and scope access by key+expiry."*

## 18. Pagination
Cursor pagination (stable under inserts) + offset; `limit` capped at 100.
Try: `curl 'localhost:8000/documents?limit=2' -H "Authorization: Bearer $TOKEN"`, follow `next_cursor`.
*Interview: "Cursor for feeds/large tables; offset only for small admin lists."*

## 19. Input Validation with Pydantic
`DocumentIn/ChatIn` models + field validators; bad input dies at the boundary with 422
before any business logic runs. *Interview: "Validate at the edge, trust types inside."*

## 20. Logging and Monitoring
Structured JSON log per request: correlation ID (echoed in `x-correlation-id`), method,
path, status, latency, prompt/model versions. `/metrics` feeds Prometheus → Grafana.
Try: `curl -i localhost:8000/healthz | grep -i correlation`, then `curl localhost:8000/metrics`.
*Interview: "Correlation IDs turn scattered logs into one traceable request story."*

## Phase 1 checkpoint
You can now explain, from code you ran: how a request is authenticated, authorized,
rate-limited, validated, made idempotent, queued, transacted, cached, logged — and
which status code each failure returns. Next: Phase 2 (RAG) in `CONCEPTS_MAP.md` rows 21–40.
