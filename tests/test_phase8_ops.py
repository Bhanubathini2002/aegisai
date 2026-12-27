from pathlib import Path

from aegis.config import PROMPTS, flags, system_prompt

ROOT = Path(__file__).resolve().parents[1]

def test_infra_artifacts_exist_and_are_real():
    compose = (ROOT / "docker-compose.yml").read_text()
    for service in ("postgres", "redis", "mongo", "minio", "rabbitmq", "api", "worker",
                    "web", "prometheus", "grafana", "langfuse", "ollama"):
        assert service in compose, service
    assert "pgvector" in compose
    for path in ("apps/api/Dockerfile", "apps/web/Dockerfile", ".github/workflows/ci.yml",
                 "infra/k8s/deployment.yaml", "infra/k8s/hpa.yaml", "infra/k8s/ingress.yaml",
                 "infra/helm/aegisai/Chart.yaml", "infra/terraform/main.tf",
                 "infra/prometheus/alerts.yml", "infra/grafana/dashboard.json",
                 "infra/lambda/handler.py", "scripts/rollback.sh", "CONCEPTS_MAP.md"):
        assert (ROOT / path).exists(), path
    ci = (ROOT / ".github/workflows/ci.yml").read_text()
    assert "pytest" in ci and "eval" in ci.lower() and "red" in ci.lower()

def test_concepts_map_has_160():
    text = (ROOT / "CONCEPTS_MAP.md").read_text()
    rows = [l for l in text.splitlines() if l.startswith("| ") and l.split("|")[1].strip().isdigit()]
    assert len(rows) == 160, len(rows)

def test_flags_and_prompt_versioning():
    flags.set("test_flag", True, 1.0)
    assert flags.enabled("test_flag", "any-tenant")
    flags.set("test_flag", False)
    assert not flags.enabled("test_flag", "any-tenant")
    assert system_prompt("v2") != system_prompt("v3") and set(PROMPTS) == {"v2", "v3"}
