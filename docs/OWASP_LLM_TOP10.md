# OWASP Top 10 for LLMs — AegisAI compliance matrix
| Risk | Control in AegisAI | Verified by |
|---|---|---|
| LLM01 Prompt Injection | input_guardrail + scan_retrieved_doc (indirect) | tests/test_phase7_security.py, scripts/red_team.py |
| LLM02 Sensitive Info Disclosure | PII redaction, leakage check, tenant isolation | test_pii_moderation_leakage, test_tenant_isolation |
| LLM03 Supply Chain | pinned deps, MCP allowlist+HMAC manifest, image build in CI | verify_mcp_server test |
| LLM04 Data/Model Poisoning | ingestion scanner (trust score), ACL before retrieval | scan_ingestion test |
| LLM05 Improper Output Handling | output_validation (citation check), sandbox for code tools | output_validation + sandbox tests |
| LLM06 Excessive Agency | least-privilege tools, high-risk approval gate, stop conditions | phase3 tests |
| LLM07 System Prompt Leakage | injection patterns block reveal-system-prompt | red_team.py |
| LLM08 Vector/Embedding Weaknesses | tenant+ACL metadata filter before scoring, no cross-tenant cache | tenant isolation test |
| LLM09 Misinformation | citations, abstention, grounding/faithfulness evals | phase2/6 tests |
| LLM10 Unbounded Consumption | rate limiting, token budgets, max steps, provider 429 handling | phase1/4/5 tests |
