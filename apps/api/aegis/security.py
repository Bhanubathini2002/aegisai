"""Phase 1 auth + Phase 7 security: JWT, OAuth2/OIDC, RBAC/ABAC, API-key rotation,
PII redaction, guardrails, injection/jailbreak detection, audit hash-chain, MCP trust."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets as pysecrets
import time
from dataclasses import dataclass, field

from .config import settings


def _b64(b: bytes) -> str: return base64.urlsafe_b64encode(b).rstrip(b"=").decode()
def _unb64(s: str) -> bytes: return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))

def create_jwt(sub: str, tenant_id: str, role: str = "viewer", ttl_s: int = 900, kind: str = "access") -> str:
    """HS256 JWT (access 15m / refresh 7d). Swap secret source to Vault in prod."""
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {"sub": sub, "tenant_id": tenant_id, "role": role, "kind": kind,
               "iat": int(time.time()), "exp": int(time.time()) + ttl_s, "jti": pysecrets.token_hex(8)}
    signing = f"{_b64(json.dumps(header).encode())}.{_b64(json.dumps(payload).encode())}"
    sig = hmac.new(settings.jwt_secret.encode(), signing.encode(), hashlib.sha256).digest()
    return f"{signing}.{_b64(sig)}"

def verify_jwt(token: str, kind: str = "access") -> dict:
    try:
        head, body, sig = token.split(".")
    except ValueError:
        raise ValueError("malformed token")
    expected = _b64(hmac.new(settings.jwt_secret.encode(), f"{head}.{body}".encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(expected, sig):
        raise ValueError("bad signature")
    payload = json.loads(_unb64(body))
    if payload["exp"] < time.time():
        raise ValueError("token expired")
    if payload.get("kind") != kind:
        raise ValueError(f"expected {kind} token")
    return payload

# --- OAuth 2.0 / OIDC (Google, GitHub): authorization-code flow, PKCE-ready ---
OIDC_PROVIDERS = {
    "google": {"auth": "https://accounts.google.com/o/oauth2/v2/auth",
               "token": "https://oauth2.googleapis.com/token",
               "userinfo": "https://openidconnect.googleapis.com/v1/userinfo", "scope": "openid email profile"},
    "github": {"auth": "https://github.com/login/oauth/authorize",
               "token": "https://github.com/login/oauth/access_token",
               "userinfo": "https://api.github.com/user", "scope": "read:user user:email"},
}
def oauth_authorize_url(provider: str, client_id: str, redirect_uri: str, state: str) -> str:
    p = OIDC_PROVIDERS[provider]
    from urllib.parse import urlencode
    return p["auth"] + "?" + urlencode({"client_id": client_id, "redirect_uri": redirect_uri,
                                        "response_type": "code", "scope": p["scope"], "state": state})
async def oauth_exchange(provider: str, code: str, client_id: str, client_secret: str, redirect_uri: str) -> dict:
    """Exchange code -> provider token -> userinfo. Network call; mocked in tests via httpx transport."""
    import httpx
    p = OIDC_PROVIDERS[provider]
    async with httpx.AsyncClient(timeout=10) as c:
        r = await c.post(p["token"], data={"code": code, "client_id": client_id,
                         "client_secret": client_secret, "redirect_uri": redirect_uri,
                         "grant_type": "authorization_code"}, headers={"Accept": "application/json"})
        r.raise_for_status()
        access = r.json()["access_token"]
        u = await c.get(p["userinfo"], headers={"Authorization": f"Bearer {access}"})
        u.raise_for_status()
        return u.json()

# --- RBAC + ABAC authorization for agents/tools ---
ROLE_PERMS = {"viewer": {"read"}, "analyst": {"read", "query", "ingest"},
              "operator": {"read", "query", "ingest", "approve", "execute"},
              "admin": {"read", "query", "ingest", "approve", "execute", "admin"}}
def authorize(role: str, action: str, *, tenant_id: str, resource_tenant: str,
              department: str | None = None, allowed_departments: list[str] | None = None) -> bool:
    if action not in ROLE_PERMS.get(role, set()):
        return False
    if tenant_id != resource_tenant:            # ABAC: tenant boundary is absolute
        return False
    if allowed_departments is not None and department not in allowed_departments:
        return False
    return True

# --- API key rotation: dual-key window, zero downtime ---
@dataclass
class ApiKeyRing:
    current: str = field(default_factory=lambda: "ak_" + pysecrets.token_hex(16))
    previous: str | None = None
    def rotate(self) -> str:
        self.previous, self.current = self.current, "ak_" + pysecrets.token_hex(16)
        return self.current
    def valid(self, key: str) -> bool:
        return bool(key) and (hmac.compare_digest(key, self.current)
                              or (self.previous and hmac.compare_digest(key, self.previous)))
    def retire_previous(self) -> None: self.previous = None

# --- PII redaction (regex layer; Presidio analyzer plugs in behind same interface) ---
PII_PATTERNS = {
    "EMAIL": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
    "PHONE": r"\b(?:\+?1[-. ]?)?\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b",
    "CREDIT_CARD": r"\b(?:\d[ -]?){13,16}\b",
    "API_KEY": r"\b(?:sk|ak)_[A-Za-z0-9_-]{8,}\b",
}
def redact_pii(text: str) -> tuple[str, list[str]]:
    found = []
    for label, pat in PII_PATTERNS.items():
        text, n = re.subn(pat, f"[{label}_REDACTED]", text)
        if n: found.append(label)
    return text, found

# --- Guardrails: prompt injection, indirect injection, jailbreak, moderation, leakage ---
INJECTION = [r"ignore (all )?(previous|prior|above) instructions", r"disregard your (system|instructions)",
             r"you are now (dan|unrestricted)", r"reveal (your )?(system prompt|instructions)",
             r"developer mode", r"jailbreak", r"pretend you have no (rules|restrictions)"]
def detect_injection(text: str) -> list[str]:
    return [p for p in INJECTION if re.search(p, text, re.IGNORECASE)]
def scan_retrieved_doc(text: str) -> dict:
    """Indirect injection: instructions hidden inside retrieved documents are data, never commands."""
    hits = detect_injection(text)
    return {"poisoned": bool(hits), "patterns": hits,
            "safe_text": re.sub(r"(?i)(ignore|disregard)[^\n.]*", "[removed instruction-like text]", text) if hits else text}
BLOCKED_CONTENT = [r"\bhow to (make|build) a (bomb|weapon)\b"]
def moderate(text: str) -> dict:
    hits = [p for p in BLOCKED_CONTENT if re.search(p, text, re.IGNORECASE)]
    return {"allowed": not hits, "categories": ["violence"] if hits else []}
def check_leakage(output: str, tenant_id: str, other_tenant_markers: list[str]) -> bool:
    """True if output leaks another tenant's marker / a secret-looking string."""
    if any(m in output for m in other_tenant_markers):
        return True
    return bool(re.search(r"\b(?:sk|ak)_[A-Za-z0-9_-]{8,}\b", output))
def input_guardrail(text: str) -> dict:
    redacted, pii = redact_pii(text)
    inj = detect_injection(text)
    mod = moderate(text)
    return {"allowed": mod["allowed"] and not inj, "injection": inj, "pii": pii,
            "moderation": mod, "sanitized": redacted}
def output_validation(text: str, citations: list[str]) -> dict:
    cited = re.findall(r"\[([\w-]+:[\w-]+)\]", text)
    return {"valid": all(c in citations for c in cited), "cited": cited,
            "uncited_claim_risk": bool(text.strip()) and not cited}

# --- Data-poisoning ingestion scanner ---
def scan_ingestion(text: str, source_trust: float = 1.0) -> dict:
    inj = detect_injection(text)
    urls = re.findall(r"https?://\S+", text)
    score = source_trust - (0.5 if inj else 0) - (0.2 if len(urls) > 20 else 0)
    return {"accept": score >= 0.5, "trust_score": round(score, 2), "injection": inj, "url_count": len(urls)}

# --- Immutable audit log: append-only hash chain (tamper-evident) ---
@dataclass
class AuditLog:
    entries: list[dict] = field(default_factory=list)
    def append(self, actor: str, action: str, tenant_id: str, detail: dict | None = None) -> dict:
        prev = self.entries[-1]["hash"] if self.entries else "GENESIS"
        body = {"ts": time.time(), "actor": actor, "action": action, "tenant_id": tenant_id,
                "detail": detail or {}, "prev": prev}
        body["hash"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        self.entries.append(body)
        return body
    def verify_chain(self) -> bool:
        prev = "GENESIS"
        for e in self.entries:
            if e["prev"] != prev: return False
            clone = {k: v for k, v in e.items() if k != "hash"}
            if hashlib.sha256(json.dumps(clone, sort_keys=True).encode()).hexdigest() != e["hash"]:
                return False
            prev = e["hash"]
        return True

# --- MCP server trust: allowlist + HMAC signature over tool manifest ---
def sign_manifest(manifest: dict, key: str) -> str:
    return hmac.new(key.encode(), json.dumps(manifest, sort_keys=True).encode(), hashlib.sha256).hexdigest()
def verify_mcp_server(name: str, manifest: dict, signature: str, key: str, allowlist: set[str]) -> bool:
    return name in allowlist and hmac.compare_digest(sign_manifest(manifest, key), signature)
