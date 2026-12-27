"""Typed environment configs (Phase 8), feature flags, prompt/model versioning,
secrets abstraction (Phase 7). Settings come from env; prod must inject via Vault/K8s Secret."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class Settings:
    env: str = os.getenv("AEGIS_ENV", "dev")               # dev|staging|prod
    jwt_secret: str = os.getenv("AEGIS_JWT_SECRET", "dev-only-secret")
    database_url: str = os.getenv("DATABASE_URL", "sqlite+aiosqlite:///./aegis.db")
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    mongo_url: str = os.getenv("MONGO_URL", "mongodb://localhost:27017/aegis_audit")
    rabbitmq_url: str = os.getenv("RABBITMQ_URL", "amqp://guest:guest@localhost:5672//")
    s3_endpoint: str = os.getenv("S3_ENDPOINT", "http://localhost:9000")
    s3_bucket: str = os.getenv("S3_BUCKET", "aegis-docs")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
    vllm_base_url: str = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
    # Real LLM providers (keys via env/Vault only, never in repo/chat).
    # LLM_* = any OpenAI-compatible endpoint (e.g. the Grok proxy already on the VPS).
    llm_base_url: str = os.getenv("LLM_BASE_URL", "")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    xai_api_key: str = os.getenv("XAI_API_KEY", "")
    xai_model: str = os.getenv("XAI_MODEL", "grok-4")
    ollama_enabled: bool = os.getenv("OLLAMA_ENABLED", "") == "true"
    demo_auth: bool = os.getenv("AEGIS_DEMO_AUTH", "true") == "true"
    prompt_version: str = os.getenv("PROMPT_VERSION", "v3")
    model_version: str = os.getenv("MODEL_VERSION", "router-v2")
    canary_weight: float = float(os.getenv("CANARY_WEIGHT", "0.1"))

    def validate_prod(self) -> list[str]:
        problems = []
        if self.env == "prod" and self.jwt_secret in ("dev-only-secret", "change-me-in-prod-use-vault"):
            problems.append("jwt_secret must come from Vault/K8s Secret in prod")
        if (self.env == "prod" and "sqlite" in self.database_url
                and os.getenv("AEGIS_ALLOW_SQLITE") != "true"):
            problems.append("prod requires PostgreSQL, not sqlite "
                            "(set AEGIS_ALLOW_SQLITE=true only for single-container demo)")
        return problems

settings = Settings()

class Secrets:
    """Secrets management abstraction: env today, Vault HTTP API when VAULT_ADDR is set.
    Values are never logged or returned by any endpoint."""
    def get(self, name: str) -> str | None:
        if os.getenv("VAULT_ADDR"):  # pragma: no cover - exercised only with a real Vault
            import httpx
            r = httpx.get(f"{os.environ['VAULT_ADDR']}/v1/secret/data/{name}",
                          headers={"X-Vault-Token": os.environ.get("VAULT_TOKEN", "")}, timeout=5)
            return r.json()["data"]["data"].get("value") if r.status_code == 200 else None
        return os.getenv(name)
secrets = Secrets()

@dataclass
class FeatureFlags:
    """Tenant-level flags (Phase 8). Deterministic % rollout by tenant hash for canary."""
    flags: dict[str, dict] = field(default_factory=lambda: {
        "agentic_rag": {"enabled": True, "rollout": 1.0},
        "graph_rag": {"enabled": True, "rollout": 0.5},
        "canary_model": {"enabled": True, "rollout": settings.canary_weight},
    })
    def enabled(self, name: str, tenant_id: str = "default") -> bool:
        f = self.flags.get(name)
        if not f or not f["enabled"]:
            return False
        bucket = (hash((name, tenant_id)) % 1000) / 1000.0
        return bucket < f["rollout"]
    def set(self, name: str, enabled: bool, rollout: float = 1.0) -> None:
        self.flags[name] = {"enabled": enabled, "rollout": rollout}
flags = FeatureFlags()

PROMPTS = {  # Prompt versioning: immutable versions, rollback = flip pointer
    "v2": "You are AegisAI. Answer only from cited context.",
    "v3": "You are AegisAI, an enterprise copilot. Answer only from cited context; "
          "cite every claim as [doc:chunk]; abstain if evidence is weak.",
}
def system_prompt(version: str | None = None) -> str:
    return PROMPTS[version or settings.prompt_version]
