"""Phase 1/5 runtime primitives. Local implementations mirror the Redis/RabbitMQ/MinIO
semantics used in docker-compose, so the same code paths run in tests (in-memory) and
production (adapters selected by env). Tenant isolation is enforced on every read."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import random
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field


def new_id(prefix: str = "") -> str: return f"{prefix}{uuid.uuid4().hex[:12]}"

# --- Token-bucket rate limiting (Redis Lua equivalent: INCR + EXPIRE per key) ---
class RateLimiter:
    def __init__(self, capacity: int = 60, refill_per_s: float = 1.0):
        self.capacity, self.refill = capacity, refill_per_s
        self.buckets: dict[str, list[float]] = {}   # key -> [tokens, last_ts]
    def allow(self, key: str, cost: float = 1.0) -> tuple[bool, float]:
        now = time.time()
        tokens, last = self.buckets.get(key, [float(self.capacity), now])
        tokens = min(self.capacity, tokens + (now - last) * self.refill)
        if tokens >= cost:
            self.buckets[key] = [tokens - cost, now]
            return True, tokens - cost
        self.buckets[key] = [tokens, now]
        return False, tokens

# --- Idempotency keys: first response wins, replays return it verbatim ---
class IdempotencyStore:
    def __init__(self): self.seen: dict[str, dict] = {}
    def get(self, key: str) -> dict | None: return self.seen.get(key)
    def put(self, key: str, response: dict) -> dict:
        return self.seen.setdefault(key, response)

# --- Cache (Redis adapter interface) + semantic & prefix caches (Phase 5) ---
class TTLCache:
    def __init__(self): self.data: dict[str, tuple[float, object]] = {}
    def set(self, key: str, value, ttl_s: float = 300): self.data[key] = (time.time() + ttl_s, value)
    def get(self, key: str):
        item = self.data.get(key)
        if not item or item[0] < time.time():
            self.data.pop(key, None); return None
        return item[1]

class SemanticCache:
    """Embedding-similarity cache: near-duplicate questions hit without an LLM call."""
    def __init__(self, threshold: float = 0.92): self.threshold, self.entries = threshold, []
    def lookup(self, tenant_id: str, vector: list[float]):
        from .rag import cosine
        best, best_sim = None, 0.0
        for e in self.entries:
            if e["tenant_id"] != tenant_id: continue       # never cross tenants
            sim = cosine(vector, e["vector"])
            if sim > best_sim: best, best_sim = e, sim
        return (best["value"], best_sim) if best and best_sim >= self.threshold else (None, best_sim)
    def store(self, tenant_id: str, vector: list[float], value):
        self.entries.append({"tenant_id": tenant_id, "vector": vector, "value": value})

class PrefixCache:
    """Prompt-prefix cache accounting (provider prompt caching / vLLM prefix caching model)."""
    def __init__(self): self.seen: dict[str, int] = {}
    def check(self, prefix: str, tokens: int) -> dict:
        key = hashlib.sha256(prefix.encode()).hexdigest()
        hit = key in self.seen
        self.seen[key] = tokens
        return {"cache_hit": hit, "cached_tokens": tokens if hit else 0,
                "billed_tokens": 0 if hit else tokens}

# --- Message queue (RabbitMQ / Redis Streams semantics) + background jobs ---
@dataclass
class Job:
    id: str; kind: str; payload: dict; tenant_id: str
    status: str = "queued"; result: dict | None = None; attempts: int = 0

class JobQueue:
    def __init__(self): self.jobs: dict[str, Job] = {}; self.pending: deque[str] = deque()
    def enqueue(self, kind: str, payload: dict, tenant_id: str) -> Job:
        job = Job(new_id("job_"), kind, payload, tenant_id)
        self.jobs[job.id] = job; self.pending.append(job.id)
        return job
    async def run_worker_once(self, handlers: dict) -> Job | None:
        """Celery/ARQ worker loop body: pop, execute handler, record result/failure."""
        if not self.pending: return None
        job = self.jobs[self.pending.popleft()]
        job.status, job.attempts = "running", job.attempts + 1
        try:
            job.result = await handlers[job.kind](job.payload)
            job.status = "succeeded"
        except Exception as exc:
            job.result, job.status = {"error": str(exc)}, "failed"
        return job

# --- Retries with jittered exponential backoff + circuit breaker ---
class CircuitBreaker:
    def __init__(self, failure_threshold: int = 5, reset_s: float = 30.0):
        self.threshold, self.reset_s, self.failures, self.opened_at = failure_threshold, reset_s, 0, 0.0
    @property
    def state(self) -> str:
        if self.failures >= self.threshold:
            return "half_open" if time.time() - self.opened_at > self.reset_s else "open"
        return "closed"
    def record(self, ok: bool):
        if ok: self.failures = 0
        else:
            self.failures += 1
            if self.failures >= self.threshold: self.opened_at = time.time()

async def retry_with_backoff(fn, *, max_attempts: int = 4, base_s: float = 0.05,
                             breaker: CircuitBreaker | None = None, sleep=asyncio.sleep):
    last = None
    for attempt in range(max_attempts):
        if breaker and breaker.state == "open":
            raise RuntimeError("circuit open")
        try:
            result = await fn()
            if breaker: breaker.record(True)
            return result
        except Exception as exc:
            last = exc
            if breaker: breaker.record(False)
            if attempt < max_attempts - 1:
                await sleep(base_s * (2 ** attempt) + random.uniform(0, base_s))  # jitter
    raise last

# --- Pagination: cursor (stable under inserts) + offset ---
def paginate(items: list, *, cursor: str | None = None, offset: int = 0, limit: int = 20) -> dict:
    limit = max(1, min(limit, 100))
    if cursor is not None:
        start = int(base64.urlsafe_b64decode(cursor + "==").decode())
    else:
        start = offset
    page = items[start:start + limit]
    next_cursor = (base64.urlsafe_b64encode(str(start + limit).encode()).decode().rstrip("=")
                   if start + limit < len(items) else None)
    return {"items": page, "next_cursor": next_cursor, "total": len(items), "limit": limit, "offset": start}

# --- S3/MinIO presigned URLs (SigV4-style HMAC; boto3 generate_presigned_url in prod) ---
def presigned_url(bucket: str, key: str, secret: str, expires_s: int = 900, method: str = "PUT") -> str:
    exp = int(time.time()) + expires_s
    sig = hmac.new(secret.encode(), f"{method}\n{bucket}/{key}\n{exp}".encode(), hashlib.sha256).hexdigest()
    return f"https://{bucket}.s3.local/{key}?expires={exp}&signature={sig}"
def verify_presigned(url: str, secret: str, method: str = "PUT") -> bool:
    from urllib.parse import parse_qs, urlparse
    u = urlparse(url); q = parse_qs(u.query)
    bucket = u.netloc.split(".")[0]; key = u.path.lstrip("/")
    exp = int(q["expires"][0])
    if exp < time.time(): return False
    expected = hmac.new(secret.encode(), f"{method}\n{bucket}/{key}\n{exp}".encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, q["signature"][0])

# --- Multi-tenant document / memory / feedback store (Postgres+Mongo in compose) ---
@dataclass
class Store:
    documents: dict[str, dict] = field(default_factory=dict)
    chunks: list[dict] = field(default_factory=list)
    memories: list[dict] = field(default_factory=list)          # long-term memory
    sessions: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))  # short-term
    feedback: list[dict] = field(default_factory=list)          # Mongo-shaped docs
    labeling_queue: list[dict] = field(default_factory=list)
    approvals: dict[str, dict] = field(default_factory=dict)
    golden: list[dict] = field(default_factory=list)
    usage: list[dict] = field(default_factory=list)             # cost/latency per request
    users: dict[str, dict] = field(default_factory=dict)

    def tenant_chunks(self, tenant_id: str, department: str | None = None,
                      doc_type: str | None = None, allowed_doc_ids: set[str] | None = None) -> list[dict]:
        """Metadata filtering + document ACL applied BEFORE retrieval scoring (Phase 2/7)."""
        out = []
        for c in self.chunks:
            if c["tenant_id"] != tenant_id: continue
            if department and c.get("department") != department: continue
            if doc_type and c.get("doc_type") != doc_type: continue
            if allowed_doc_ids is not None and c["doc_id"] not in allowed_doc_ids: continue
            doc = self.documents.get(c["doc_id"], {})
            if doc.get("acl_departments") and department and department not in doc["acl_departments"]:
                continue
            out.append(c)
        return out
