"""AegisAI API — Phase 1 foundation wiring Phases 2-8 behind REST/SSE/WebSocket.
Structured JSON logs + correlation IDs on every request; strict status codes:
200 ok · 201 created · 202 queued · 400 bad input · 401 unauthenticated · 403 forbidden
404 missing · 409 conflict · 422 validation · 429 rate-limited · 503 dependency down."""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile, WebSocket
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from .agents import (
    AGENT_CARD,
    CheckpointStore,
    MCPClient,
    MCPServer,
    Memory,
    Tool,
    ToolRegistry,
    a2a_handle,
    load_skills,
    run_agent,
    sandboxed_run,
)
from .config import flags, settings, system_prompt
from .evals import (
    GOLDEN_SEED,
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
    synthetic_test_data,
    tracer,
)
from .lab import (
    kv_cache_benchmark,
    lora_config,
    qlora_config,
    quantization_plan,
    rag_vs_finetuning,
    tiny_lora_training,
)
from .llm import (
    TokenBudget,
    active_provider,
    batch_inference,
    build_prompt,
    generate_with_fallback,
    gpu_vs_api_cost,
    grounding_check,
    local_extractive_generate,
    provider_chain,
    route_model,
    tokenize,
)
from .rag import (
    agentic_rag,
    chunk_parent_child,
    contextual_prefix,
    embed,
    evaluate_retrieval,
    extract_graph,
    graph_neighbors,
    parse_document,
    retrieve,
)
from .security import (
    ApiKeyRing,
    AuditLog,
    authorize,
    create_jwt,
    input_guardrail,
    oauth_authorize_url,
    output_validation,
    redact_pii,
    scan_ingestion,
    scan_retrieved_doc,
    verify_jwt,
)
from .store import (
    CircuitBreaker,
    IdempotencyStore,
    JobQueue,
    PrefixCache,
    RateLimiter,
    SemanticCache,
    Store,
    TTLCache,
    new_id,
    paginate,
    presigned_url,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("aegis")
app = FastAPI(title="AegisAI", version="0.1.0",
              description="Enterprise AI Knowledge, Document Intelligence & Autonomous Operations")

store = Store(); store.golden = list(GOLDEN_SEED)
limiter = RateLimiter(capacity=120, refill_per_s=2.0)
idempotency = IdempotencyStore(); cache = TTLCache()
semantic_cache = SemanticCache(); prefix_cache = PrefixCache()
queue = JobQueue(); audit = AuditLog(); key_ring = ApiKeyRing()
budget = TokenBudget(); checkpoints = CheckpointStore(); memory = Memory(store)
breaker = CircuitBreaker()
registry = ToolRegistry()
registry.register(Tool("search_knowledge", "Search tenant knowledge base", lambda q: {"echo": q}))
registry.register(Tool("delete_document", "Delete a document (high risk)", lambda q: {"deleted": q},
                       required_action="execute", high_risk=True))
mcp_server = MCPServer(registry)

@app.middleware("http")
async def observability(request: Request, call_next):
    correlation_id = request.headers.get("x-correlation-id", uuid.uuid4().hex)
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["x-correlation-id"] = correlation_id
    log.info(json.dumps({"correlation_id": correlation_id, "method": request.method,
                         "path": request.url.path, "status": response.status_code,
                         "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                         "prompt_version": settings.prompt_version, "model_version": settings.model_version}))
    return response

def current_user(authorization: str | None) -> dict:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "missing bearer token")
    try:
        return verify_jwt(authorization.removeprefix("Bearer "))
    except ValueError as exc:
        raise HTTPException(401, str(exc))
def guard_rate(key: str):
    allowed, remaining = limiter.allow(key)
    if not allowed:
        raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": "1"})
    return remaining

# ---------------- health / versioning / flags (Phase 8) ----------------
@app.get("/healthz")
async def healthz(): return {"status": "ok", "env": settings.env, "provider": active_provider()}
@app.get("/readyz")
async def readyz():
    problems = settings.validate_prod()
    if problems: return JSONResponse({"status": "not_ready", "problems": problems}, status_code=503)
    return {"status": "ready", "documents": len(store.documents), "chunks": len(store.chunks)}
@app.get("/flags")
async def get_flags(tenant_id: str = "default"):
    return {name: flags.enabled(name, tenant_id) for name in flags.flags}
@app.get("/versions")
async def versions():
    return {"prompt_version": settings.prompt_version, "model_version": settings.model_version,
            "system_prompt": system_prompt()}

# ---------------- auth (Phase 1) ----------------
class LoginIn(BaseModel):
    user_id: str = Field(min_length=1); tenant_id: str = "default"; role: str = "analyst"
@app.post("/auth/login")
async def login(body: LoginIn):
    if not settings.demo_auth:
        raise HTTPException(403, "demo login disabled; use OAuth/OIDC")
    # Demo posture (also on the public deploy): role capped at analyst, tenant pinned to
    # the seeded demo tenant, so admin/operator endpoints are unreachable via demo login.
    if settings.env == "prod":
        role = body.role if body.role in ("viewer", "analyst") else "analyst"
        tenant_id = "default"
    else:
        role, tenant_id = body.role, body.tenant_id
    return {"access_token": create_jwt(body.user_id, tenant_id, role),
            "refresh_token": create_jwt(body.user_id, tenant_id, role, ttl_s=7 * 86400, kind="refresh"),
            "token_type": "bearer", "role": role, "tenant_id": tenant_id}
class RefreshIn(BaseModel): refresh_token: str
@app.post("/auth/refresh")
async def refresh(body: RefreshIn):
    try: payload = verify_jwt(body.refresh_token, kind="refresh")
    except ValueError as exc: raise HTTPException(401, str(exc))
    return {"access_token": create_jwt(payload["sub"], payload["tenant_id"], payload["role"])}
@app.get("/auth/oauth/{provider}/url")
async def oauth_url(provider: str, client_id: str = "demo", redirect_uri: str = "http://localhost:8000/callback"):
    if provider not in ("google", "github"): raise HTTPException(404, "unknown provider")
    return {"authorize_url": oauth_authorize_url(provider, client_id, redirect_uri, state=uuid.uuid4().hex)}
@app.post("/auth/api-keys/rotate")
async def rotate_key(authorization: str | None = Header(None)):
    user = current_user(authorization)
    if user["role"] != "admin": raise HTTPException(403, "admin only")
    audit.append(user["sub"], "api_key_rotated", user["tenant_id"])
    return {"new_key": key_ring.rotate(), "previous_key_still_valid": True}

# ---------------- documents: upload / ingest / list (Phase 1+2+7) ----------------
class DocumentIn(BaseModel):
    title: str = Field(min_length=1); body: str = Field(min_length=1)
    department: str = "general"; doc_type: str = "policy"
    acl_departments: list[str] | None = None
    @field_validator("body")
    @classmethod
    def body_not_blank(cls, v: str) -> str:
        if not v.strip(): raise ValueError("body must not be blank")
        return v
def _ingest(tenant_id: str, title: str, body: str, department: str, doc_type: str,
            acl_departments=None, doc_id: str | None = None) -> dict:
    scan = scan_ingestion(body)
    if not scan["accept"]:
        raise HTTPException(400, f"ingestion rejected by poisoning scanner: {scan}")
    doc_id = doc_id or new_id("doc_")
    if doc_id in store.documents:
        raise HTTPException(409, "document already exists")
    doc = {"id": doc_id, "tenant_id": tenant_id, "title": title, "body": body,
           "department": department, "doc_type": doc_type, "acl_departments": acl_departments,
           "graph": extract_graph(body)}
    store.documents[doc_id] = doc
    for i, piece in enumerate(chunk_parent_child(body)):
        text = contextual_prefix(title, piece["text"]) + piece["text"]
        store.chunks.append({"id": f"c{i}", "doc_id": doc_id, "tenant_id": tenant_id,
                             "department": department, "doc_type": doc_type, "text": piece["text"],
                             "parent_text": piece["parent_text"], "embedding": embed(text)})
    audit.append("system", "document_ingested", tenant_id, {"doc_id": doc_id})
    return doc

@app.post("/documents", status_code=201)
async def create_document(body: DocumentIn, authorization: str | None = Header(None),
                          idempotency_key: str | None = Header(None)):
    user = current_user(authorization); guard_rate(f"{user['tenant_id']}:{user['sub']}")
    if idempotency_key and (prev := idempotency.get(idempotency_key)):
        return prev                                    # replay: same response, no duplicate write
    if not authorize(user["role"], "ingest", tenant_id=user["tenant_id"], resource_tenant=user["tenant_id"]):
        raise HTTPException(403, "role cannot ingest")
    doc = _ingest(user["tenant_id"], body.title, body.body, body.department, body.doc_type, body.acl_departments)
    response = {"id": doc["id"], "title": doc["title"], "chunks": sum(1 for c in store.chunks if c["doc_id"] == doc["id"])}
    if idempotency_key: idempotency.put(idempotency_key, response)
    return response
@app.post("/documents/upload", status_code=201)
async def upload_document(file: UploadFile = File(...), department: str = "general",
                          authorization: str | None = Header(None)):
    user = current_user(authorization)
    parsed = parse_document(file.filename or "doc.txt", await file.read())
    doc = _ingest(user["tenant_id"], file.filename or "upload", parsed["text"], department, parsed["kind"])
    return {"id": doc["id"], "kind": parsed["kind"], "tables": len(parsed["tables"])}
@app.get("/documents")
async def list_documents(cursor: str | None = None, offset: int = 0, limit: int = 20,
                         authorization: str | None = Header(None)):
    user = current_user(authorization)
    mine = [{"id": d["id"], "title": d["title"], "department": d["department"]}
            for d in store.documents.values() if d["tenant_id"] == user["tenant_id"]]
    return paginate(mine, cursor=cursor, offset=offset, limit=limit)
@app.get("/documents/{doc_id}")
async def get_document(doc_id: str, authorization: str | None = Header(None)):
    user = current_user(authorization)
    doc = store.documents.get(doc_id)
    if not doc or doc["tenant_id"] != user["tenant_id"]: raise HTTPException(404, "document not found")
    return {k: v for k, v in doc.items() if k != "graph"}
@app.post("/uploads/presign")
async def presign(filename: str, authorization: str | None = Header(None)):
    user = current_user(authorization)
    key = f"{user['tenant_id']}/{uuid.uuid4().hex}/{filename}"
    return {"upload_url": presigned_url(settings.s3_bucket, key, settings.jwt_secret), "key": key}

# ---------------- chat / RAG (Phase 2+5+6+7) ----------------
class ChatIn(BaseModel):
    question: str = Field(min_length=1); department: str | None = None
    session_id: str = "default"; mode: str = "hybrid"
@app.post("/chat")
async def chat(body: ChatIn, authorization: str | None = Header(None)):
    user = current_user(authorization); guard_rate(f"{user['tenant_id']}:{user['sub']}")
    guard = input_guardrail(body.question)
    if not guard["allowed"]:
        raise HTTPException(400, {"blocked_by_guardrail": guard["injection"] or guard["moderation"]})
    question = guard["sanitized"]
    with tracer.span("chat", model=settings.model_version, tenant=user["tenant_id"]):
        cached, sim = semantic_cache.lookup(user["tenant_id"], embed(question))
        if cached: return {**cached, "semantic_cache_hit": True, "similarity": round(sim, 3)}
        chunks = store.tenant_chunks(user["tenant_id"], department=body.department)
        chunks = [{**c, "text": scan_retrieved_doc(c["text"])["safe_text"]} for c in chunks]
        if body.mode == "agentic" and flags.enabled("agentic_rag", user["tenant_id"]):
            result = agentic_rag(question, chunks)
        else:
            results = retrieve(question, chunks, top_k=5, mode=body.mode)
            from .rag import answer_with_citations
            result = {**answer_with_citations(question, results), "results": results}
        route = route_model(question, tenant_tier="enterprise" if user["role"] == "admin" else "standard")
        if not budget.charge(user["tenant_id"], 500):
            raise HTTPException(429, "tenant token budget exhausted")
        context = "\n".join(f"{r['citation']} {r['text']}" for r in result.get("results", []))
        prompt = build_prompt(question, context=context)[-1]["content"]
        gen = await generate_with_fallback(prompt, route.chain, provider_chain(route.chain))
        # Use the real provider's answer only when its citations validate against
        # retrieved evidence; otherwise fall back to the extractive cited answer.
        gen_validation = output_validation(gen["text"], result["citations"])
        answer = gen["text"] if (gen_validation["valid"] and gen_validation["cited"]
                                 and not result["abstained"]) else result["answer"]
        validation = output_validation(answer, result["citations"])
        cost = cost_per_request(gen["model"], prompt, answer)
        store.usage.append({**cost, "tenant_id": user["tenant_id"], "latency_ms": gen["ttft_ms"]})
        memory.session_append(body.session_id, "user", question)
        memory.session_append(body.session_id, "assistant", answer)
        response = {"answer": answer, "citations": result["citations"], "abstained": result["abstained"],
                    "model": settings.llm_model or gen["model"], "route_reason": route.reason, "ttft_ms": gen["ttft_ms"],
                    "cost": cost, "output_valid": validation["valid"],
                    "grounding": grounding_check(answer, context),
                    "prompt_variant": ab_assign(user["sub"]), "semantic_cache_hit": False}
        semantic_cache.store(user["tenant_id"], embed(question), response)
        return response
@app.get("/chat/stream")
async def chat_stream(question: str, authorization: str | None = Header(None)):
    user = current_user(authorization)
    chunks = store.tenant_chunks(user["tenant_id"])
    results = retrieve(question, chunks, top_k=3)
    from .rag import answer_with_citations
    answer = answer_with_citations(question, results)["answer"]
    async def events():
        for word in answer.split():
            yield f"data: {json.dumps({'token': word + ' '})}\n\n"
            await asyncio.sleep(0.01)
        yield f"data: {json.dumps({'done': True, 'citations': [r['citation'] for r in results]})}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream")
@app.websocket("/ws/jobs")
async def ws_jobs(ws: WebSocket):
    await ws.accept()
    await ws.send_json({"type": "connected", "jobs": len(queue.jobs),
                        "approvals_pending": sum(1 for a in store.approvals.values() if a["status"] == "pending")})
    try:
        while True:
            msg = await ws.receive_text()
            await ws.send_json({"type": "echo", "message": msg,
                                "jobs": {j.id: j.status for j in queue.jobs.values()}})
    except Exception:
        return
@app.get("/graph/{doc_id}")
async def graph(doc_id: str, entity: str = "", authorization: str | None = Header(None)):
    user = current_user(authorization)
    doc = store.documents.get(doc_id)
    if not doc or doc["tenant_id"] != user["tenant_id"]: raise HTTPException(404, "document not found")
    return {"graph": doc["graph"], "neighbors": graph_neighbors(doc["graph"], entity) if entity else []}

# ---------------- agents / MCP / A2A / approvals (Phase 3+7) ----------------
class AgentIn(BaseModel): goal: str; thread_id: str = "t1"; approved: bool = False
@app.post("/agents/run")
async def agents_run(body: AgentIn, authorization: str | None = Header(None)):
    user = current_user(authorization)
    result = await run_agent(body.goal, store=store, tenant_id=user["tenant_id"], role=user["role"],
                             thread_id=body.thread_id, checkpoints=checkpoints, approved=body.approved)
    if result["status"] == "awaiting_approval":
        approval_id = new_id("appr_")
        store.approvals[approval_id] = {"id": approval_id, "status": "pending",
                                        "tenant_id": user["tenant_id"], **result["approval"]}
        result["approval_id"] = approval_id
    return result
@app.post("/approvals/{approval_id}")
async def decide_approval(approval_id: str, approve: bool = True, authorization: str | None = Header(None)):
    user = current_user(authorization)
    approval = store.approvals.get(approval_id)
    if not approval or approval["tenant_id"] != user["tenant_id"]: raise HTTPException(404, "approval not found")
    if not authorize(user["role"], "approve", tenant_id=user["tenant_id"], resource_tenant=user["tenant_id"]):
        raise HTTPException(403, "role cannot approve")
    approval["status"] = "approved" if approve else "rejected"
    audit.append(user["sub"], f"approval_{approval['status']}", user["tenant_id"], {"id": approval_id})
    return approval
@app.get("/mcp/tools")
async def mcp_tools():
    client = MCPClient(mcp_server)
    return {"server": mcp_server.manifest(), "tools": await client.discover()}
@app.post("/mcp")
async def mcp_call(request: Request, authorization: str | None = Header(None)):
    user = current_user(authorization)
    return await mcp_server.handle(await request.json(), role=user["role"], tenant_id=user["tenant_id"])
@app.get("/a2a/agent-card")
async def agent_card(): return AGENT_CARD
@app.post("/a2a")
async def a2a(request: Request, authorization: str | None = Header(None)):
    user = current_user(authorization)
    return await a2a_handle(await request.json(), store=store, tenant_id=user["tenant_id"])
@app.get("/skills")
async def skills(): return {"skills": load_skills("skills")}
@app.post("/sandbox/run")
async def sandbox(code: str, authorization: str | None = Header(None)):
    user = current_user(authorization)
    if user["role"] not in ("operator", "admin"): raise HTTPException(403, "operator/admin only")
    return sandboxed_run(code)
class MemoryIn(BaseModel): text: str; kind: str = "semantic"
@app.post("/memory", status_code=201)
async def add_memory(body: MemoryIn, authorization: str | None = Header(None)):
    user = current_user(authorization)
    memory.remember(user["tenant_id"], user["sub"], redact_pii(body.text)[0], body.kind)
    return {"stored": True}
@app.get("/memory/recall")
async def recall_memory(q: str, authorization: str | None = Header(None)):
    user = current_user(authorization)
    return {"memories": memory.recall(user["tenant_id"], user["sub"], q)}

# ---------------- jobs / batch (Phase 1+5) ----------------
class JobIn(BaseModel): kind: str = "batch_inference"; prompts: list[str] = []
@app.post("/jobs", status_code=202)
async def create_job(body: JobIn, authorization: str | None = Header(None)):
    user = current_user(authorization)
    job = queue.enqueue(body.kind, {"prompts": body.prompts}, user["tenant_id"])
    async def handler(payload):
        return {"results": await batch_inference(payload["prompts"], local_extractive_generate)}
    asyncio.create_task(queue.run_worker_once({body.kind: handler}))
    return {"job_id": job.id, "status": job.status}
@app.get("/jobs/{job_id}")
async def get_job(job_id: str, authorization: str | None = Header(None)):
    user = current_user(authorization)
    job = queue.jobs.get(job_id)
    if not job or job.tenant_id != user["tenant_id"]: raise HTTPException(404, "job not found")
    return {"id": job.id, "status": job.status, "result": job.result, "attempts": job.attempts}

# ---------------- lab / serving / evals / costs (Phase 4+5+6) ----------------
@app.get("/lab/tokenize")
async def lab_tokenize(text: str): return tokenize(text)
@app.get("/lab/kv-cache")
async def lab_kv(): return kv_cache_benchmark()
@app.post("/lab/train-lora")
async def lab_lora(): return {"training": tiny_lora_training(), "lora": lora_config(),
                             "qlora": qlora_config(), "quantization": quantization_plan(4),
                             "rag_vs_fine_tuning": rag_vs_finetuning()}
@app.get("/serving/cost-calculator")
async def cost_calc(requests_per_day: int = 10000, avg_input: int = 2000, avg_output: int = 500):
    return gpu_vs_api_cost(requests_per_day=requests_per_day, avg_input=avg_input, avg_output=avg_output)
@app.get("/costs")
async def costs(authorization: str | None = Header(None)):
    user = current_user(authorization)
    mine = [u for u in store.usage if u["tenant_id"] == user["tenant_id"]]
    return {"requests": len(mine), "total_cost_usd": round(sum(u["cost_usd"] for u in mine), 6),
            "p95_latency_ms": p95([u["latency_ms"] for u in mine]),
            "budget_spent_tokens": budget.spent.get(user["tenant_id"], 0)}
@app.post("/evals/run")
async def evals_run(authorization: str | None = Header(None)):
    user = current_user(authorization)
    chunks = store.tenant_chunks(user["tenant_id"])
    cases = [{"query": g["question"], "relevant": g["relevant_doc_ids"]} for g in store.golden]
    retrieval = evaluate_retrieval(cases, chunks, k=3) if chunks else {"cases": 0}
    judge = llm_as_judge("leave policy", "Employees get 20 days annual leave [doc_hr:c0].",
                         "Employees get 20 days annual leave.")
    gate = regression_gate({"mrr": retrieval.get("mrr", 0)}, {"mrr": 0.5})
    return {"retrieval": retrieval, "judge_example": judge, "regression_gate_vs_baseline_0.5": gate,
            "synthetic_cases": len(synthetic_test_data(
                [d for d in store.documents.values() if d["tenant_id"] == user["tenant_id"]])),
            "ab_example": ab_test_prompts([{"variant": "A", "score": 0.7}, {"variant": "B", "score": 0.85}]),
            "pairwise_example": pairwise_compare("leave?", "20 days leave.", "I don't know.",
                                                 "Employees get 20 days annual leave."),
            "rag_metrics_example": rag_metrics("leave?", "20 days annual leave.",
                                               ["Employees get 20 days annual leave."], ["doc_hr"], ["doc_hr"]),
            "error_taxonomy": error_analysis([{"category": "retrieval_miss"}, {"category": "retrieval_miss"},
                                              {"category": "hallucination"}])}
class FeedbackIn(BaseModel): question: str; rating: str; doc_ids: list[str] = []
@app.post("/feedback", status_code=201)
async def feedback(body: FeedbackIn, authorization: str | None = Header(None)):
    user = current_user(authorization)
    entry = {**body.model_dump(), "tenant_id": user["tenant_id"], "user": user["sub"]}
    store.feedback.append(entry)
    new_golden = feedback_to_golden([entry])
    store.golden.extend(new_golden)
    store.labeling_queue.append({"question": body.question, "status": "awaiting_human_label"})
    return {"stored": True, "added_to_golden": len(new_golden), "labeling_queue": len(store.labeling_queue)}
@app.get("/labeling/queue")
async def labeling_queue(authorization: str | None = Header(None)):
    current_user(authorization); return {"queue": store.labeling_queue}
@app.get("/audit")
async def audit_log(authorization: str | None = Header(None)):
    user = current_user(authorization)
    if user["role"] != "admin": raise HTTPException(403, "admin only")
    return {"entries": audit.entries, "chain_valid": audit.verify_chain()}
@app.get("/metrics")
async def metrics():
    """Prometheus text exposition (scraped per infra/prometheus)."""
    lines = [f"aegis_documents {len(store.documents)}", f"aegis_chunks {len(store.chunks)}",
             f"aegis_requests_total {len(store.usage)}",
             f"aegis_p95_latency_ms {p95([u['latency_ms'] for u in store.usage])}"]
    return StreamingResponse(iter(["\n".join(lines) + "\n"]), media_type="text/plain")

# Seed demo corpus so a fresh `docker compose up` / uvicorn answers immediately.
_ingest("default", "HR Leave Policy",
        "Employees get 20 days of annual leave per year. Sick leave is 10 days. "
        "Leave requests need manager approval five days in advance.", "hr", "policy", doc_id="doc_hr")
_ingest("default", "Remote Work Policy",
        "Employees may work remote three days per week. Remote work requires VPN and SSO. "
        "Core collaboration hours are 10am to 3pm.", "hr", "policy", doc_id="doc_remote")
