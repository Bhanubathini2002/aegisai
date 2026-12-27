# AegisAI — Enterprise AI Knowledge, Document Intelligence & Autonomous Operations Platform

One cohesive, multi-tenant enterprise AI platform built to learn **160 production AI &
backend concepts** by running real code: internal copilot + document RAG + multi-agent
workflow automation + LLMOps/Evals/Security control plane.

**Learning map:** [`CONCEPTS_MAP.md`](CONCEPTS_MAP.md) — all 160 concepts → file path,
how it works here, runnable command. **Security matrix:** [`docs/OWASP_LLM_TOP10.md`](docs/OWASP_LLM_TOP10.md).

## Architecture

```mermaid
flowchart TB
  subgraph Clients
    WEB[Next.js Control Plane<br/>dashboard · chat · labeling · approvals · costs]
    API_CLIENT[API clients / A2A agents / MCP clients]
  end
  subgraph AegisAI_API[FastAPI API — apps/api/aegis]
    MW[Middleware: correlation IDs · JSON logs · rate limit · JWT/RBAC/ABAC]
    CHAT[Chat / RAG<br/>hybrid BM25+dense RRF · rerank · HyDE · GraphRAG · Agentic RAG]
    AGENTS[Multi-Agent Orchestration<br/>ReAct · handoffs · MCP · skills · HITL checkpoints · A2A]
    LAB[Model Lab<br/>tokenizer · transformer · KV cache · LoRA/QLoRA]
    EVALS[Evals & Observability<br/>golden · judge · regression gate · tracing · p95/cost]
    SEC[Security & Governance<br/>guardrails · PII · ACL-in-RAG · audit hash-chain · red team]
    ROUTER[Model Router<br/>local Ollama → vLLM → frontier APIs · fallbacks · budgets]
  end
  subgraph Data
    PG[(PostgreSQL + pgvector<br/>ACID · HNSW · GIN)]
    REDIS[(Redis<br/>cache · rate limit · queues)]
    MONGO[(MongoDB<br/>audit / feedback docs)]
    MINIO[(MinIO / S3<br/>presigned uploads)]
    MQ[RabbitMQ + Celery workers]
  end
  subgraph Serving
    OLLAMA[Ollama local models]
    VLLM[vLLM GPU<br/>continuous batching · PagedAttention · speculative decoding]
    FRONTIER[OpenAI / Anthropic APIs]
  end
  subgraph Ops
    PROM[Prometheus + alerts] --> GRAF[Grafana dashboards]
    LANGFUSE[Langfuse tracing]
    K8S[Kubernetes + Helm + HPA + Ingress canary]
    TF[Terraform: VPC · RDS · S3 · GPU instance]
    CI[GitHub Actions: lint · tests · eval gate · red-team gate]
  end
  WEB --> MW
  API_CLIENT --> MW
  MW --> CHAT & AGENTS & LAB & EVALS & SEC
  CHAT --> PG & REDIS
  AGENTS --> MQ
  CHAT --> ROUTER
  ROUTER --> OLLAMA & VLLM & FRONTIER
  MW --> MONGO & MINIO
  AegisAI_API --> PROM & LANGFUSE
```

## Monorepo tree

```text
aegisai/
├── CONCEPTS_MAP.md            # all 160 concepts → path / how / runnable command
├── README.md                  # this file (architecture + tree + quickstart)
├── docker-compose.yml         # full stack: pgvector, redis, mongo, minio, rabbitmq,
│                              #   api, worker, web, prometheus, grafana, langfuse
│                              #   profiles: local-llm (Ollama), gpu (vLLM)
├── .env.example               # every config knob, zero-cost local defaults
├── pyproject.toml  Makefile   # deps (core + agents/lab/otel extras), make test/eval/redteam
├── apps/
│   ├── api/
│   │   ├── Dockerfile         # multi-stage, non-root, healthcheck
│   │   └── aegis/
│   │       ├── main.py        # FastAPI: REST/SSE/WS, status codes, middleware, all endpoints
│   │       ├── config.py      # typed env configs, feature flags, prompt/model versions, secrets
│   │       ├── security.py    # JWT, OAuth/OIDC, RBAC/ABAC, PII, guardrails, audit chain, MCP trust
│   │       ├── store.py       # rate limit, idempotency, caches, queue/jobs, pagination, presigned S3
│   │       ├── db.py          # SQLAlchemy async models, pgvector/HNSW/GIN DDL, unit-of-work ACID
│   │       ├── rag.py         # parsing, chunking, embeddings, BM25, hybrid RRF, rerank, HyDE,
│   │       │                  #   contextual retrieval, citations, GraphRAG, Agentic RAG, metrics
│   │       ├── agents.py      # tools, ReAct, planning/reflection, memory, MCP server/client,
│   │       │                  #   skills, handoffs, checkpoints, HITL, compaction, stop, A2A, sandbox
│   │       ├── llm.py         # tokenization, sampling, structured outputs, pricing, grounding,
│   │       │                  #   routing/fallbacks, budgets, TTFT, Ollama/vLLM adapters, batch, cost calc
│   │       ├── lab.py         # mini transformer, attention, KV-cache bench, LoRA/QLoRA/quant/
│   │       │                  #   distillation, open-vs-closed, RAG-vs-fine-tuning
│   │       ├── evals.py       # golden/synthetic/labeling, judge/pairwise/rubric, RAG+agent metrics,
│   │       │                  #   regression gate, A/B prompts, tracing, p95, cost, feedback loop
│   │       └── mcp_server.py  # standalone MCP server over stdio (JSON-RPC)
│   ├── web/                   # Next.js/TypeScript control plane
│   │   ├── Dockerfile  package.json  tsconfig.json
│   │   └── app/               # layout, dashboard, chat, labeling, approvals, costs
│   └── worker/worker.py       # Celery worker (RabbitMQ broker, Redis backend)
├── skills/                    # Agent Skills (SKILL.md): research, sql-analyst, security-review
├── tests/                     # one test file per phase pair, all offline
│   ├── test_phase1_backend.py        test_phase2_rag.py
│   ├── test_phase3_agents.py         test_phase4_5_llm_serving.py
│   ├── test_phase6_evals.py          test_phase7_security.py
│   └── test_phase8_ops.py
├── scripts/                   # eval_gate.py · red_team.py · load_test.py (Locust)
│                              # benchmark_index.py (EXPLAIN) · seed_demo.py · rollback.sh
├── infra/
│   ├── k8s/                   # deployment+service+configmap+secret, hpa, ingress (canary)
│   ├── helm/aegisai/          # Chart.yaml, values.yaml, templates/deployment.yaml
│   ├── terraform/main.tf      # VPC, RDS Postgres, S3, GPU instance for vLLM
│   ├── prometheus/            # prometheus.yml + alerts.yml
│   ├── grafana/dashboard.json
│   ├── nginx/nginx.conf       # load balancing, SSE-friendly proxy
│   └── lambda/handler.py      # serverless S3 webhook → ingest job
├── docs/OWASP_LLM_TOP10.md    # risk → control → verifying test
└── .github/workflows/ci.yml   # lint → tests → eval gate → red-team gate → image build
```

## Quickstart

```bash
# Option A — full stack (needs Docker)
cp .env.example .env
docker compose up --build          # API :8000/docs · Web :3000 · Grafana :3001 · Langfuse :3002
docker compose --profile local-llm up ollama   # optional zero-cost local LLM

# Option B — API + tests only, no Docker, zero cost (deterministic local providers)
uv venv .venv
uv pip install --python .venv/bin/python fastapi "uvicorn[standard]" pydantic httpx \
  "sqlalchemy[asyncio]" aiosqlite pytest pytest-asyncio python-multipart ruff
PYTHONPATH=apps/api .venv/bin/python -m pytest -q
PYTHONPATH=apps/api .venv/bin/uvicorn aegis.main:app --port 8000

# Try it
TOKEN=$(curl -s -X POST localhost:8000/auth/login -H 'Content-Type: application/json' \
  -d '{"user_id":"u1","tenant_id":"default","role":"admin"}' | python3 -c "import sys,json;print(json.load(sys.stdin)['access_token'])")
curl -X POST localhost:8000/chat -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d '{"question":"How many days of annual leave do employees get?"}'
curl -X POST localhost:8000/agents/run -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d '{"goal":"delete the old policy document","thread_id":"t1"}'  # pauses for approval
make eval && make redteam
```

## Honest scope

- **Runs and tests offline at zero cost.** Embeddings, the local generator, the judge and
  the reranker are deterministic local implementations behind the same interfaces as the
  provider versions (OpenAI/Voyage embeddings, frontier LLMs, bge/Cohere rerank, Presidio,
  LangGraph, OpenAI Agents SDK, Vault). Set the env keys / install the `agents`/`lab`/`otel`
  extras to swap in the real providers — no call-site changes.
- **Infra artifacts are complete configs, not applied.** Compose/K8s/Helm/Terraform/CI are
  ready to run; the VPS deploy uses deploy/docker-compose.vps.yml (single resource-capped API container behind Caddy).
- Seeded demo corpus: HR leave + remote-work policies for tenant `default`, so `/chat`
  answers with citations immediately.
