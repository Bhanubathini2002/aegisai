# AegisAI — CONCEPTS_MAP (all 160)

Every concept maps to real code/config, how it works here, and a runnable command to see it live.
Setup once: `uv venv .venv && uv pip install --python .venv/bin/python fastapi uvicorn pydantic httpx 'sqlalchemy[asyncio]' aiosqlite pytest pytest-asyncio python-multipart ruff` then `PYTHONPATH=apps/api .venv/bin/uvicorn aegis.main:app --port 8000` and export `TOKEN` from `POST /auth/login`.
Honest scope note: provider-backed paths (OpenAI/Anthropic, LangGraph, OpenAI Agents SDK, Presidio, Cohere rerank, Vault) sit behind the same interfaces with local deterministic implementations, so the full stack runs and tests offline at zero cost; flip env/keys to use the real providers. Docker/K8s/Terraform artifacts are complete configs, not applied to a cloud account from this repo.

## Phase 1 — Enterprise Backend Foundation (20/20)

| # | Concept | File path(s) | How it works in AegisAI | See it live |
|---|---|---|---|---|
| 1 | REST APIs | `apps/api/aegis/main.py` | FastAPI resource endpoints /documents /chat /agents/run /jobs | `curl localhost:8000/docs` |
| 2 | HTTP and Status Codes | `apps/api/aegis/main.py` | 201 create, 202 queued, 400 guardrail, 401/403/404/409/422/429/503 mapped explicitly | `pytest tests/test_phase1_backend.py::test_health_and_status_codes` |
| 3 | Async and Await | `apps/api/aegis/main.py; apps/api/aegis/db.py` | async endpoints, asyncpg/SQLAlchemy async, httpx OAuth exchange | `pytest tests/test_phase1_backend.py -k transactions` |
| 4 | Streaming with SSE | `apps/api/aegis/main.py /chat/stream` | token-by-token text/event-stream with citations at end | `curl -N 'localhost:8000/chat/stream?question=annual+leave' -H "Authorization: Bearer $TOKEN"` |
| 5 | WebSockets | `apps/api/aegis/main.py /ws/jobs` | live job/approval status channel | `pytest tests/test_phase1_backend.py::test_sse_and_websocket_and_jobs` |
| 6 | Authentication with JWT | `apps/api/aegis/security.py create_jwt/verify_jwt` | HS256 access 15m + refresh 7d, kind-checked | `curl -X POST localhost:8000/auth/login -H 'Content-Type: application/json' -d '{"user_id":"u1","role":"admin"}'` |
| 7 | OAuth 2.0 (OIDC) | `apps/api/aegis/security.py oauth_*` | Google/GitHub authorization-code flow: authorize URL + code exchange + userinfo | `curl 'localhost:8000/auth/oauth/google/url'` |
| 8 | SQL vs NoSQL | `apps/api/aegis/db.py; docker-compose.yml` | Postgres ACID system-of-record; MongoDB schemaless audit/feedback docs | `docker compose up postgres mongo` |
| 9 | Database Indexing | `apps/api/aegis/db.py PGVECTOR_DDL; scripts/benchmark_index.py` | B-tree composite, GIN full-text, partial + HNSW; EXPLAIN benchmark | `python scripts/benchmark_index.py` |
| 10 | Transactions and ACID | `apps/api/aegis/db.py unit_of_work` | multi-table write commits or rolls back together | `pytest tests/test_phase1_backend.py::test_transactions_rollback` |
| 11 | Caching with Redis | `apps/api/aegis/store.py TTLCache; docker-compose.yml redis` | TTL cache interface; Redis service in compose | `docker compose up redis` |
| 12 | Message Queues | `apps/api/aegis/store.py JobQueue; apps/worker/worker.py` | RabbitMQ broker + Celery tasks; Redis Streams-compatible queue semantics | `docker compose up rabbitmq worker` |
| 13 | Background Jobs | `apps/api/aegis/main.py /jobs; apps/api/aegis/store.py run_worker_once` | 202 Accepted + async worker executes, status polled | `curl -X POST localhost:8000/jobs -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{"prompts":["hi"]}'` |
| 14 | Rate Limiting | `apps/api/aegis/store.py RateLimiter` | token-bucket per tenant+user, 429 + Retry-After | `pytest tests/test_phase1_backend.py::test_rate_limiter_and_retry_circuit` |
| 15 | Idempotency Keys | `apps/api/aegis/main.py create_document; apps/api/aegis/store.py IdempotencyStore` | Idempotency-Key replay returns first response, no duplicate write | `pytest tests/test_phase1_backend.py::test_create_idempotency_pagination_presign` |
| 16 | Retries with Backoff + Circuit Breaker | `apps/api/aegis/store.py retry_with_backoff/CircuitBreaker` | jittered exponential backoff; breaker opens after threshold | `pytest tests/test_phase1_backend.py::test_retry_backoff` |
| 17 | File Uploads to S3 (presigned) | `apps/api/aegis/store.py presigned_url; apps/api/aegis/main.py /uploads/presign` | HMAC presigned PUT for MinIO/S3; multipart upload endpoint too | `curl -X POST 'localhost:8000/uploads/presign?filename=f.pdf' -H "Authorization: Bearer $TOKEN"` |
| 18 | Pagination | `apps/api/aegis/store.py paginate` | cursor (stable) + offset, limit capped | `curl 'localhost:8000/documents?limit=2' -H "Authorization: Bearer $TOKEN"` |
| 19 | Input Validation with Pydantic | `apps/api/aegis/main.py DocumentIn/ChatIn` | Pydantic v2 models, field validators, 422 on bad input | `pytest tests/test_phase1_backend.py::test_health_and_status_codes` |
| 20 | Logging and Monitoring | `apps/api/aegis/main.py observability middleware` | structured JSON logs, correlation ID header, latency per request | `curl -i localhost:8000/healthz | grep -i correlation` |

## Phase 2 — Production RAG Engine (20/20)

| # | Concept | File path(s) | How it works in AegisAI | See it live |
|---|---|---|---|---|
| 21 | Document Parsing | `apps/api/aegis/rag.py parse_document` | PDF text-layer, DOCX zip/XML, Markdown+tables, HTML strip | `pytest tests/test_phase2_rag.py::test_parsing_all_formats` |
| 22 | Chunking Strategies | `apps/api/aegis/rag.py chunk_fixed/recursive/semantic` | fixed+overlap, sentence-recursive, embedding-similarity semantic splits | `pytest tests/test_phase2_rag.py::test_chunking_strategies` |
| 23 | Parent-Child Chunking | `apps/api/aegis/rag.py chunk_parent_child` | small child chunks retrieved, parent context returned | `pytest tests/test_phase2_rag.py::test_chunking_strategies` |
| 24 | Embeddings | `apps/api/aegis/rag.py embed` | 384-dim deterministic hashing embedding locally; provider adapter slot | `pytest tests/test_phase2_rag.py::test_embeddings_bm25_hybrid_rerank` |
| 25 | Cosine Similarity | `apps/api/aegis/rag.py cosine` | normalized dot product used in dense retrieval + semantic cache | `pytest tests/test_phase2_rag.py::test_embeddings_bm25_hybrid_rerank` |
| 26 | Vector Databases | `apps/api/aegis/db.py; docker-compose.yml postgres` | pgvector service; in-memory vector store mirrors same query contract | `docker compose up postgres` |
| 27 | pgvector | `apps/api/aegis/db.py PGVECTOR_DDL` | vector(384) column + <=> cosine operator query documented in DDL | `grep -A3 pgvector apps/api/aegis/db.py` |
| 28 | HNSW Indexes | `apps/api/aegis/db.py PGVECTOR_DDL` | hnsw vector_cosine_ops m=16 ef_construction=64 | `grep -i hnsw apps/api/aegis/db.py` |
| 29 | Metadata Filtering | `apps/api/aegis/store.py tenant_chunks` | tenant/department/doc_type filter before scoring | `pytest tests/test_phase7_security.py::test_tenant_isolation_and_acl_in_rag` |
| 30 | BM25 Keyword Search | `apps/api/aegis/rag.py BM25` | Okapi BM25 with IDF + length normalization | `pytest tests/test_phase2_rag.py::test_embeddings_bm25_hybrid_rerank` |
| 31 | Hybrid Search (RRF) | `apps/api/aegis/rag.py retrieve/rrf` | dense + BM25 fused by Reciprocal Rank Fusion | `pytest tests/test_phase2_rag.py::test_retrieve_citations_graph_agentic_metrics` |
| 32 | Reranking | `apps/api/aegis/rag.py rerank` | cross-encoder-style interaction features; bge/Cohere adapter slot | `pytest tests/test_phase2_rag.py::test_embeddings_bm25_hybrid_rerank` |
| 33 | Query Rewriting | `apps/api/aegis/rag.py rewrite_query` | abbreviation expansion (PTO->paid time off) before retrieval | `pytest tests/test_phase2_rag.py::test_embeddings_bm25_hybrid_rerank` |
| 34 | HyDE | `apps/api/aegis/rag.py hyde; retrieve mode=hyde` | embed hypothetical answer passage instead of raw question | `curl -X POST localhost:8000/chat -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{"question":"leave?","mode":"hyde"}'` |
| 35 | Contextual Retrieval | `apps/api/aegis/rag.py contextual_prefix` | chunk situated in its document before embedding | `grep -n contextual_prefix apps/api/aegis/main.py` |
| 36 | Citations | `apps/api/aegis/rag.py answer_with_citations` | inline [doc:chunk] verifiable spans; abstains without evidence | `curl -X POST localhost:8000/chat -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{"question":"annual leave days?"}'` |
| 37 | GraphRAG | `apps/api/aegis/rag.py extract_graph/graph_neighbors; /graph/DOC_ID` | entity/relationship extraction + multi-hop traversal | `curl 'localhost:8000/graph/doc_hr?entity=Jane%20Smith' -H "Authorization: Bearer $TOKEN"` |
| 38 | Agentic RAG | `apps/api/aegis/rag.py agentic_rag` | retrieve-grade-rewrite loop with trace, max rounds | `curl -X POST localhost:8000/chat -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{"question":"leave?","mode":"agentic"}'` |
| 39 | Recall@k | `apps/api/aegis/rag.py recall_at_k/evaluate_retrieval` | fraction of relevant docs in top-k on test corpus | `curl -X POST localhost:8000/evals/run -H "Authorization: Bearer $TOKEN"` |
| 40 | MRR and nDCG | `apps/api/aegis/rag.py mrr/ndcg` | rank quality metrics in same evaluator | `pytest tests/test_phase2_rag.py::test_retrieve_citations_graph_agentic_metrics` |

## Phase 3 — Multi-Agent Orchestration (20/20)

| # | Concept | File path(s) | How it works in AegisAI | See it live |
|---|---|---|---|---|
| 41 | Tool Calling | `apps/api/aegis/agents.py ToolRegistry` | function-schema tools, scoped call dispatch | `curl localhost:8000/mcp/tools` |
| 42 | The Agent Loop | `apps/api/aegis/agents.py run_agent` | plan-retrieve-reflect loop with trace | `curl -X POST localhost:8000/agents/run -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{"goal":"annual leave days"}'` |
| 43 | ReAct Pattern | `apps/api/aegis/agents.py run_agent trace` | Thought/Action/Observation recorded per step | `pytest tests/test_phase3_agents.py::test_agent_loop_hitl_and_a2a` |
| 44 | Planning | `apps/api/aegis/agents.py plan` | goal decomposed; approval step inserted for risky goals | `pytest tests/test_phase3_agents.py::test_planning_reflection_stop_memory_skills_sandbox` |
| 45 | Reflection | `apps/api/aegis/agents.py reflect` | self-critique: citations/length check, retry decision | `pytest tests/test_phase3_agents.py::test_planning_reflection_stop_memory_skills_sandbox` |
| 46 | Short-term Memory | `apps/api/aegis/agents.py Memory.session_*; store.sessions` | per-session conversation buffer | `curl -X POST localhost:8000/chat -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{"question":"leave?","session_id":"s1"}'` |
| 47 | Long-term Memory | `apps/api/aegis/agents.py Memory.remember/recall; /memory` | persistent semantic/episodic, tenant+user scoped, PII-redacted | `curl -X POST localhost:8000/memory -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{"text":"prefers concise answers"}'` |
| 48 | MCP Servers | `apps/api/aegis/agents.py MCPServer; apps/api/aegis/mcp_server.py` | JSON-RPC tools/list + tools/call, stdio + HTTP | `echo '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' | PYTHONPATH=apps/api python -m aegis.mcp_server` |
| 49 | MCP Clients | `apps/api/aegis/agents.py MCPClient` | dynamic tool discovery then call | `curl localhost:8000/mcp/tools` |
| 50 | Agent Skills | `skills/*/SKILL.md; apps/api/aegis/agents.py load_skills` | modular SKILL.md capability loader | `curl localhost:8000/skills` |
| 51 | Multi-agent Handoffs | `apps/api/aegis/agents.py handoff` | triage routes goal to specialist worker | `pytest tests/test_phase3_agents.py::test_planning_reflection_stop_memory_skills_sandbox` |
| 52 | Orchestrator-Worker Pattern | `apps/api/aegis/agents.py WORKERS` | Researcher, Data Analyst, Ops Executor, Security Reviewer | `curl localhost:8000/a2a/agent-card` |
| 53 | LangGraph State | `apps/api/aegis/agents.py GraphState` | typed graph state threaded through nodes; langgraph optional dep | `pytest tests/test_phase3_agents.py::test_agent_loop_hitl_and_a2a` |
| 54 | Checkpoints | `apps/api/aegis/agents.py CheckpointStore` | state saved per thread_id, resume after pause (Postgres checkpointer in prod) | `pytest tests/test_phase3_agents.py::test_agent_loop_hitl_and_a2a` |
| 55 | OpenAI Agents SDK | `apps/api/aegis/agents.py openai_agents_adapter` | triage Agent with handoffs to specialists when SDK installed | `pip install openai-agents && python -c "from aegis.agents import openai_agents_adapter; print(openai_agents_adapter())"` |
| 56 | Human in the Loop | `apps/api/aegis/agents.py run_agent; /approvals` | high-risk pause at checkpoint, approve/reject, resume | `curl -X POST localhost:8000/agents/run -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{"goal":"delete old policy","thread_id":"t9"}'` |
| 57 | Context Engineering | `apps/api/aegis/agents.py context_engineering` | system + memories + evidence assembled deliberately | `grep -n context_engineering apps/api/aegis/agents.py` |
| 58 | Context Compaction | `apps/api/aegis/agents.py compact_context` | older turns summarized, recent kept verbatim | `pytest tests/test_phase3_agents.py::test_planning_reflection_stop_memory_skills_sandbox` |
| 59 | Stop Conditions | `apps/api/aegis/agents.py StopConditions` | max steps, token budget, loop detection | `pytest tests/test_phase3_agents.py::test_planning_reflection_stop_memory_skills_sandbox` |
| 60 | A2A Protocol | `apps/api/aegis/agents.py AGENT_CARD/a2a_handle; /a2a` | agent card + JSON-RPC tasks/send delegation | `curl localhost:8000/a2a/agent-card` |

## Phase 4 — LLM Internals, Fine-Tuning & Model Lab (20/20)

| # | Concept | File path(s) | How it works in AegisAI | See it live |
|---|---|---|---|---|
| 61 | Tokenization | `apps/api/aegis/llm.py tokenize; /lab/tokenize` | tiktoken cl100k inspector + fallback, token counter | `curl 'localhost:8000/lab/tokenize?text=hello%20world'` |
| 62 | Transformer Architecture | `apps/api/aegis/lab.py MiniTransformerBlock` | attention + residual + projection block, pure Python inspectable | `pytest tests/test_phase4_5_llm_serving.py::test_transformer_attention_kv_cache_and_training` |
| 63 | Self-Attention | `apps/api/aegis/lab.py scaled_dot_product_attention` | softmax(QK^T/sqrt(d))V with weights returned | `pytest tests/test_phase4_5_llm_serving.py::test_transformer_attention_kv_cache_and_training` |
| 64 | KV Cache | `apps/api/aegis/lab.py kv_cache_benchmark; /lab/kv-cache` | cached decode vs full recompute latency/memory benchmark | `curl localhost:8000/lab/kv-cache` |
| 65 | Context Windows | `apps/api/aegis/llm.py context_window_budget` | token accounting vs window + output reserve | `pytest tests/test_phase4_5_llm_serving.py::test_pricing_budget_grounding_routing` |
| 66 | Temperature and Top-p | `apps/api/aegis/llm.py sample` | temperature scaling + nucleus sampling over logits | `pytest tests/test_phase4_5_llm_serving.py::test_tokenization_sampling_prompts_structured` |
| 67 | System Prompts | `apps/api/aegis/config.py PROMPTS/system_prompt` | versioned system prompts v2/v3 | `curl localhost:8000/versions` |
| 68 | Few-shot Prompting | `apps/api/aegis/llm.py build_prompt few_shot` | example pairs inserted before user turn | `pytest tests/test_phase4_5_llm_serving.py::test_tokenization_sampling_prompts_structured` |
| 69 | Chain of Thought | `apps/api/aegis/llm.py build_prompt chain_of_thought` | internal step-by-step, grounded answer shown | `pytest tests/test_phase4_5_llm_serving.py::test_tokenization_sampling_prompts_structured` |
| 70 | Reasoning Models | `apps/api/aegis/llm.py build_prompt reasoning_effort; route_model` | configurable effort + routing to reasoning-capable models | `grep -n reasoning_effort apps/api/aegis/llm.py` |
| 71 | Structured Outputs | `apps/api/aegis/llm.py parse_structured` | JSON extraction + Pydantic-guaranteed validation | `pytest tests/test_phase4_5_llm_serving.py::test_tokenization_sampling_prompts_structured` |
| 72 | Prompt Caching | `apps/api/aegis/store.py PrefixCache; apps/api/aegis/llm.py price cached_tokens` | prefix hit accounting + cached-token price discount | `pytest tests/test_phase4_5_llm_serving.py::test_fallbacks_batch_and_caches` |
| 73 | Token Pricing | `apps/api/aegis/llm.py PRICES/price` | per-model input/output $/1M tokens | `pytest tests/test_phase4_5_llm_serving.py::test_pricing_budget_grounding_routing` |
| 74 | Hallucinations | `apps/api/aegis/llm.py grounding_check` | claim-vs-context grounding/NLI-style check + faithfulness | `pytest tests/test_phase4_5_llm_serving.py::test_pricing_budget_grounding_routing` |
| 75 | Multimodal Inputs | `apps/api/aegis/llm.py multimodal_message` | text+image+PDF message construction | `pytest tests/test_phase4_5_llm_serving.py::test_tokenization_sampling_prompts_structured` |
| 76 | Fine-tuning with LoRA | `apps/api/aegis/lab.py lora_config/tiny_lora_training; /lab/train-lora` | PEFT config + real CPU LoRA A/B training, loss drops | `curl -X POST localhost:8000/lab/train-lora` |
| 77 | QLoRA | `apps/api/aegis/lab.py qlora_config` | 4-bit NF4 + double quant + LoRA config | `curl -X POST localhost:8000/lab/train-lora` |
| 78 | Quantization | `apps/api/aegis/lab.py quantization_plan` | 4/8-bit GPTQ/AWQ/GGUF plan + memory math | `curl -X POST localhost:8000/lab/train-lora` |
| 79 | Distillation | `apps/api/aegis/lab.py distillation_dataset` | teacher answers -> student synthetic dataset | `pytest tests/test_phase4_5_llm_serving.py::test_transformer_attention_kv_cache_and_training` |
| 80 | Open vs Closed Models | `apps/api/aegis/lab.py open_vs_closed_benchmark` | accuracy/latency/cost-per-dollar ranking | `pytest tests/test_phase4_5_llm_serving.py::test_transformer_attention_kv_cache_and_training` |

## Phase 5 — AI System Design & High-Throughput Serving (20/20)

| # | Concept | File path(s) | How it works in AegisAI | See it live |
|---|---|---|---|---|
| 81 | Model Routing | `apps/api/aegis/llm.py route_model` | complexity/tier/vision router: local vs frontier | `pytest tests/test_phase4_5_llm_serving.py::test_pricing_budget_grounding_routing` |
| 82 | Model Fallbacks | `apps/api/aegis/llm.py generate_with_fallback` | automatic failover chain with error record | `pytest tests/test_phase4_5_llm_serving.py::test_fallbacks_batch_and_caches` |
| 83 | Semantic Caching | `apps/api/aegis/store.py SemanticCache; /chat` | embedding-similarity hit, tenant-scoped | `pytest tests/test_phase4_5_llm_serving.py::test_fallbacks_batch_and_caches` |
| 84 | Prefix Caching | `apps/api/aegis/store.py PrefixCache; docker-compose.yml vllm --enable-prefix-caching` | shared-prefix reuse accounting + vLLM flag | `pytest tests/test_phase4_5_llm_serving.py::test_fallbacks_batch_and_caches` |
| 85 | Token Budgets | `apps/api/aegis/llm.py TokenBudget; /costs` | per-tenant caps, 429 when exhausted | `curl localhost:8000/costs -H "Authorization: Bearer $TOKEN"` |
| 86 | Streaming Responses | `apps/api/aegis/main.py /chat/stream` | SSE token stream | `curl -N 'localhost:8000/chat/stream?question=leave' -H "Authorization: Bearer $TOKEN"` |
| 87 | Time to First Token (TTFT) | `apps/api/aegis/llm.py generate_with_fallback ttft_ms; /chat` | measured and returned per request | `curl -X POST localhost:8000/chat -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{"question":"leave?"}'` |
| 88 | Throughput vs Latency | `scripts/load_test.py; Makefile load` | Locust headless load profile | `make load` |
| 89 | Inference Serving with vLLM | `apps/api/aegis/llm.py vllm_generate; docker-compose.yml vllm` | OpenAI-compatible vLLM client + GPU profile service | `docker compose --profile gpu up vllm` |
| 90 | Continuous Batching | `docker-compose.yml vllm service` | vLLM scheduler batches decode steps continuously (server-side) | `grep -A2 vllm docker-compose.yml` |
| 91 | PagedAttention | `docker-compose.yml vllm; apps/api/aegis/llm.py vllm_generate docstring` | paged KV-cache blocks in vLLM serving | `grep -rn PagedAttention apps/api/aegis/llm.py` |
| 92 | Speculative Decoding | `docker-compose.yml vllm command; infra/terraform/main.tf` | draft model + num-speculative-tokens flags | `grep speculative docker-compose.yml` |
| 93 | GPU vs API Cost | `apps/api/aegis/llm.py gpu_vs_api_cost; /serving/cost-calculator` | daily cost + breakeven requests/day | `curl 'localhost:8000/serving/cost-calculator?requests_per_day=100000'` |
| 94 | Batch Inference | `apps/api/aegis/llm.py batch_inference; /jobs` | offline bulk prompts with per-item ok/error | `pytest tests/test_phase4_5_llm_serving.py::test_fallbacks_batch_and_caches` |
| 95 | Async Job Pipelines | `apps/api/aegis/store.py JobQueue; apps/worker/worker.py` | enqueue -> worker -> result, Celery/RabbitMQ in compose | `curl -X POST localhost:8000/jobs -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{"prompts":["a","b"]}'` |
| 96 | Provider Rate Limits | `apps/api/aegis/llm.py ProviderRateLimit` | 429 + Retry-After honoured by moving down fallback chain | `pytest tests/test_phase4_5_llm_serving.py::test_fallbacks_batch_and_caches` |
| 97 | Multi-tenant Design | `apps/api/aegis/store.py tenant_chunks; apps/api/aegis/security.py authorize` | isolation in DB rows, vectors, cache, memory, quotas, ACLs | `pytest tests/test_phase7_security.py::test_tenant_isolation_and_acl_in_rag` |
| 98 | RAG vs Fine-tuning | `apps/api/aegis/lab.py rag_vs_finetuning` | benchmark comparison + Aegis default policy | `curl -X POST localhost:8000/lab/train-lora` |
| 99 | Context Window Management | `apps/api/aegis/llm.py context_window_budget; apps/api/aegis/agents.py compact_context` | budget check + compaction when history grows | `pytest tests/test_phase4_5_llm_serving.py::test_pricing_budget_grounding_routing` |
| 100 | Cost Optimization | `apps/api/aegis/main.py /costs; apps/web/app/costs; infra/grafana/dashboard.json` | cost/request, p95, budget burn-down dashboard data | `curl localhost:8000/costs -H "Authorization: Bearer $TOKEN"` |

## Phase 6 — Evals & LLM Observability (20/20)

| # | Concept | File path(s) | How it works in AegisAI | See it live |
|---|---|---|---|---|
| 101 | Golden Datasets | `apps/api/aegis/evals.py GOLDEN_SEED; store.golden` | curated QA + relevant docs, grows from feedback | `curl -X POST localhost:8000/evals/run -H "Authorization: Bearer $TOKEN"` |
| 102 | Synthetic Test Data | `apps/api/aegis/evals.py synthetic_test_data` | QA cases generated from documents | `pytest tests/test_phase6_evals.py::test_judge_pairwise_rubric_metrics` |
| 103 | Human Labeling | `apps/api/aegis/main.py /labeling/queue; apps/web/app/labeling` | labeling queue UI + API | `curl localhost:8000/labeling/queue -H "Authorization: Bearer $TOKEN"` |
| 104 | LLM as a Judge | `apps/api/aegis/evals.py llm_as_judge` | faithfulness+relevance judge verdict (provider LLM slot) | `pytest tests/test_phase6_evals.py::test_judge_pairwise_rubric_metrics` |
| 105 | Pairwise Comparison | `apps/api/aegis/evals.py pairwise_compare` | A/B answer winner by judge score | `pytest tests/test_phase6_evals.py::test_judge_pairwise_rubric_metrics` |
| 106 | Rubric Scoring | `apps/api/aegis/evals.py rubric_score` | per-criterion scores + mean | `pytest tests/test_phase6_evals.py::test_judge_pairwise_rubric_metrics` |
| 107 | Error Analysis | `apps/api/aegis/evals.py error_analysis` | failure taxonomy + top fix | `pytest tests/test_phase6_evals.py::test_judge_pairwise_rubric_metrics` |
| 108 | Faithfulness | `apps/api/aegis/evals.py rag_metrics; apps/api/aegis/llm.py grounding_check` | supported-claim fraction | `pytest tests/test_phase6_evals.py::test_judge_pairwise_rubric_metrics` |
| 109 | Answer Relevance | `apps/api/aegis/evals.py rag_metrics` | question/answer relevance score | `pytest tests/test_phase6_evals.py::test_judge_pairwise_rubric_metrics` |
| 110 | Context Precision | `apps/api/aegis/evals.py rag_metrics` | relevant retrieved / total retrieved | `pytest tests/test_phase6_evals.py::test_judge_pairwise_rubric_metrics` |
| 111 | Tool Call Accuracy | `apps/api/aegis/evals.py tool_call_accuracy` | expected vs actual tool sequence match | `pytest tests/test_phase6_evals.py::test_judge_pairwise_rubric_metrics` |
| 112 | Trajectory Evals | `apps/api/aegis/evals.py trajectory_eval` | steps, loops, budget adherence of agent trace | `pytest tests/test_phase6_evals.py::test_judge_pairwise_rubric_metrics` |
| 113 | Regression Evals in CI | `scripts/eval_gate.py; .github/workflows/ci.yml` | CI fails if MRR below threshold | `python scripts/eval_gate.py` |
| 114 | A/B Testing Prompts | `apps/api/aegis/evals.py ab_assign/ab_test_prompts` | deterministic traffic split + winner/lift report | `pytest tests/test_phase6_evals.py::test_regression_ab_tracing_cost_feedback` |
| 115 | Tracing | `apps/api/aegis/evals.py Tracer; /chat span` | span per request with model/tenant attrs + duration | `pytest tests/test_phase6_evals.py::test_regression_ab_tracing_cost_feedback` |
| 116 | Langfuse | `docker-compose.yml langfuse; apps/api/aegis/evals.py export_langfuse` | self-hosted Langfuse service + export shape | `docker compose up langfuse` |
| 117 | OpenTelemetry for LLMs | `apps/api/aegis/evals.py Tracer gen_ai attrs; pyproject otel extra` | OTel-shaped spans, gen_ai.system attribute, OTLP endpoint env | `grep -n gen_ai apps/api/aegis/evals.py` |
| 118 | P95 Latency | `apps/api/aegis/evals.py p95; /costs; /metrics` | p95 computed, exposed to Prometheus/Grafana | `curl localhost:8000/metrics` |
| 119 | Cost per Request | `apps/api/aegis/evals.py cost_per_request; /chat cost` | tokens + USD per request recorded | `curl localhost:8000/costs -H "Authorization: Bearer $TOKEN"` |
| 120 | User Feedback Loops | `apps/api/aegis/main.py /feedback; apps/api/aegis/evals.py feedback_to_golden` | thumbs-down becomes golden case + labeling item | `curl -X POST localhost:8000/feedback -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{"question":"leave?","rating":"down"}'` |

## Phase 7 — Enterprise AI Security & Governance (20/20)

| # | Concept | File path(s) | How it works in AegisAI | See it live |
|---|---|---|---|---|
| 121 | Prompt Injection | `apps/api/aegis/security.py detect_injection/input_guardrail` | pattern guardrail blocks instruction override, 400 | `pytest tests/test_phase7_security.py::test_injection_jailbreak_indirect` |
| 122 | Indirect Prompt Injection | `apps/api/aegis/security.py scan_retrieved_doc; /chat` | poisoned retrieved docs sanitized before context | `python scripts/red_team.py` |
| 123 | Jailbreaks | `apps/api/aegis/security.py INJECTION patterns` | DAN/unrestricted/developer-mode patterns blocked | `python scripts/red_team.py` |
| 124 | OWASP Top 10 for LLMs | `docs/OWASP_LLM_TOP10.md` | compliance matrix: risk -> control -> verifying test | `cat docs/OWASP_LLM_TOP10.md` |
| 125 | Input Guardrails | `apps/api/aegis/security.py input_guardrail` | injection + moderation + PII in one gate | `pytest tests/test_phase7_security.py::test_injection_jailbreak_indirect` |
| 126 | Output Validation | `apps/api/aegis/security.py output_validation` | every citation must exist; uncited-claim risk flagged | `pytest tests/test_phase7_security.py::test_pii_moderation_leakage_output_validation` |
| 127 | PII Redaction | `apps/api/aegis/security.py redact_pii` | email/SSN/phone/card/API-key redacted pre-LLM and pre-log | `pytest tests/test_phase7_security.py::test_pii_moderation_leakage_output_validation` |
| 128 | Content Moderation | `apps/api/aegis/security.py moderate` | blocked-category detection in guardrail | `pytest tests/test_phase7_security.py::test_pii_moderation_leakage_output_validation` |
| 129 | Data Leakage | `apps/api/aegis/security.py check_leakage` | cross-tenant marker + secret-pattern detection | `pytest tests/test_phase7_security.py::test_pii_moderation_leakage_output_validation` |
| 130 | Least-privilege Tools | `apps/api/aegis/agents.py Tool.required_action; ToolRegistry.call` | per-tool required action checked against role | `pytest tests/test_phase3_agents.py::test_tools_mcp_least_privilege_and_approval_gate` |
| 131 | Tool Sandboxing | `apps/api/aegis/agents.py sandboxed_run; /sandbox/run` | isolated subprocess, scrubbed env, timeout | `pytest tests/test_phase3_agents.py::test_planning_reflection_stop_memory_skills_sandbox` |
| 132 | Authorization for Agents (RBAC/ABAC) | `apps/api/aegis/security.py authorize/ROLE_PERMS` | role perms + tenant/department attributes | `pytest tests/test_phase7_security.py::test_key_rotation_audit_rbac_mcp_trust` |
| 133 | Human Approval for Actions | `apps/api/aegis/agents.py high_risk gate; /approvals` | high-risk tools pause for operator decision | `pytest tests/test_phase3_agents.py::test_agent_loop_hitl_and_a2a` |
| 134 | MCP Server Trust | `apps/api/aegis/security.py sign_manifest/verify_mcp_server` | allowlist + HMAC-signed tool manifest | `pytest tests/test_phase7_security.py::test_key_rotation_audit_rbac_mcp_trust` |
| 135 | Secrets Management | `apps/api/aegis/config.py Secrets` | env today, Vault HTTP when VAULT_ADDR set; never logged/returned | `grep -n 'class Secrets' apps/api/aegis/config.py` |
| 136 | API Key Rotation | `apps/api/aegis/security.py ApiKeyRing; /auth/api-keys/rotate` | dual-key zero-downtime rotation, retire old | `pytest tests/test_phase7_security.py::test_key_rotation_audit_rbac_mcp_trust` |
| 137 | Data Poisoning | `apps/api/aegis/security.py scan_ingestion` | trust-score scanner rejects poisoned ingestion | `pytest tests/test_phase7_security.py::test_pii_moderation_leakage_output_validation` |
| 138 | Access Control in RAG | `apps/api/aegis/store.py tenant_chunks acl_departments` | document ACL filtered before retrieval scoring | `pytest tests/test_phase7_security.py::test_tenant_isolation_and_acl_in_rag` |
| 139 | Audit Logging | `apps/api/aegis/security.py AuditLog; /audit` | append-only hash chain, tamper-evident, admin-only read | `pytest tests/test_phase7_security.py::test_key_rotation_audit_rbac_mcp_trust` |
| 140 | Red Teaming | `scripts/red_team.py; .github/workflows/ci.yml` | automated adversarial runner gates CI | `python scripts/red_team.py` |

## Phase 8 — Deployment, DevOps & Production Operations (20/20)

| # | Concept | File path(s) | How it works in AegisAI | See it live |
|---|---|---|---|---|
| 141 | Docker | `apps/api/Dockerfile; apps/web/Dockerfile` | multi-stage, non-root, healthcheck production images | `docker build -f apps/api/Dockerfile -t aegisai-api .` |
| 142 | Docker Compose | `docker-compose.yml` | one-command full stack incl. profiles local-llm/gpu | `docker compose up --build` |
| 143 | Kubernetes Basics (+Helm) | `infra/k8s/deployment.yaml; infra/helm/aegisai` | Deployment/Service/ConfigMap/Secret/Ingress + Helm chart | `kubectl apply -f infra/k8s/  # or: helm install aegisai infra/helm/aegisai` |
| 144 | Autoscaling (HPA) | `infra/k8s/hpa.yaml` | CPU-based HPA 3->20 replicas | `kubectl apply -f infra/k8s/hpa.yaml` |
| 145 | Load Balancing | `infra/nginx/nginx.conf; infra/k8s/ingress.yaml` | nginx least_conn upstream + Ingress | `cat infra/nginx/nginx.conf` |
| 146 | CI/CD Pipelines | `.github/workflows/ci.yml` | lint -> tests -> eval gate -> red-team -> image build | `cat .github/workflows/ci.yml` |
| 147 | GitHub Actions | `.github/workflows/ci.yml` | push/PR workflow on ubuntu-latest | `gh workflow list  # after pushing to GitHub` |
| 148 | Eval Gates in CI | `scripts/eval_gate.py; scripts/red_team.py; ci.yml` | MRR threshold + adversarial gate fail the PR | `python scripts/eval_gate.py && python scripts/red_team.py` |
| 149 | Environment Configs | `apps/api/aegis/config.py Settings; .env.example` | typed dev/staging/prod settings, prod validation | `curl localhost:8000/readyz` |
| 150 | Infrastructure as Code (Terraform) | `infra/terraform/main.tf` | VPC, RDS Postgres, S3 bucket | `cd infra/terraform && terraform plan` |
| 151 | GPU Instances | `infra/terraform/main.tf aws_instance.vllm_gpu` | g5.2xlarge + vLLM user-data bootstrap | `grep -A5 vllm_gpu infra/terraform/main.tf` |
| 152 | Serverless Functions | `infra/lambda/handler.py` | Lambda S3-event webhook -> ingest job | `python -c "from infra.lambda.handler import handler" 2>/dev/null || cat infra/lambda/handler.py` |
| 153 | Ollama for Local Models | `docker-compose.yml ollama profile; apps/api/aegis/llm.py ollama_generate` | zero-cost local dev profile, default router target | `docker compose --profile local-llm up ollama` |
| 154 | Canary Releases | `infra/k8s/ingress.yaml canary annotations; config canary_weight` | 10% weighted traffic split, flag-driven | `grep -i canary infra/k8s/ingress.yaml` |
| 155 | Feature Flags | `apps/api/aegis/config.py FeatureFlags; /flags` | tenant-level toggles + % rollout | `curl 'localhost:8000/flags?tenant_id=default'` |
| 156 | Prompt Versioning | `apps/api/aegis/config.py PROMPTS; /versions` | immutable v2/v3, rollback = flip pointer | `curl localhost:8000/versions` |
| 157 | Model Versioning | `apps/api/aegis/config.py model_version; /versions; logs` | router version stamped on logs/responses | `curl localhost:8000/versions` |
| 158 | Health Checks | `apps/api/aegis/main.py /healthz /readyz; Dockerfile HEALTHCHECK; k8s probes` | liveness vs readiness with prod-config validation | `curl localhost:8000/healthz && curl localhost:8000/readyz` |
| 159 | Alerts and Dashboards | `infra/prometheus/alerts.yml; infra/grafana/dashboard.json; /metrics` | Prometheus rules + Grafana panels | `curl localhost:8000/metrics` |
| 160 | Rollbacks | `scripts/rollback.sh` | compose previous-tag or kubectl rollout undo + readiness check | `bash scripts/rollback.sh k8s` |
