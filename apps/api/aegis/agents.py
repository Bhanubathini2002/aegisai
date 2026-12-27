"""Phase 3 — Multi-agent orchestration: tool calling, ReAct loop, planning, reflection,
memory, MCP server/client, skills, handoffs, orchestrator-worker, LangGraph-style state +
checkpoints, OpenAI Agents SDK adapter, human-in-the-loop, context compaction, stop
conditions, A2A protocol, least-privilege + sandboxed tools."""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .rag import answer_with_citations, cosine, embed, retrieve
from .security import authorize


# --- Tool calling registry with least-privilege scopes ---
@dataclass
class Tool:
    name: str; description: str; fn: object; required_action: str = "query"; high_risk: bool = False
class ToolRegistry:
    def __init__(self): self.tools: dict[str, Tool] = {}
    def register(self, tool: Tool): self.tools[tool.name] = tool
    def schemas(self) -> list[dict]:
        return [{"type": "function", "function": {"name": t.name, "description": t.description,
                 "parameters": {"type": "object", "properties": {"input": {"type": "string"}},
                                "required": ["input"]}}} for t in self.tools.values()]
    async def call(self, name: str, arg: str, *, role: str, tenant_id: str) -> dict:
        tool = self.tools.get(name)
        if not tool: return {"error": f"unknown tool {name}"}
        if not authorize(role, tool.required_action, tenant_id=tenant_id, resource_tenant=tenant_id):
            return {"error": "forbidden", "tool": name}
        if tool.high_risk:
            return {"status": "approval_required", "tool": name, "input": arg}  # human approval gate
        result = tool.fn(arg)
        if asyncio.iscoroutine(result): result = await result
        return {"tool": name, "result": result}

def sandboxed_run(code: str, timeout_s: float = 2.0) -> dict:
    """Tool sandboxing: isolated subprocess, no env secrets, CPU/time limits (container in prod)."""
    try:
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           timeout=timeout_s, env={"PATH": os.environ.get("PATH", "")})
        return {"stdout": p.stdout[:2000], "stderr": p.stderr[:500], "returncode": p.returncode}
    except subprocess.TimeoutExpired:
        return {"error": "sandbox timeout", "returncode": -1}

# --- Planning / reflection / stop conditions ---
def plan(goal: str) -> list[str]:
    steps = [f"Understand goal: {goal}", "Retrieve relevant enterprise knowledge",
             "Execute required tools", "Verify result against evidence", "Summarize with citations"]
    if any(w in goal.lower() for w in ("delete", "send", "pay", "deploy")):
        steps.insert(3, "Request human approval (high-risk action)")
    return steps
def reflect(answer: str, citations: list[str]) -> dict:
    issues = []
    if not citations: issues.append("no citations")
    if len(answer) < 20: issues.append("answer too short")
    return {"ok": not issues, "issues": issues, "action": "accept" if not issues else "retry_with_more_context"}
@dataclass
class StopConditions:
    max_steps: int = 8; token_budget: int = 20000; spent_tokens: int = 0
    seen_actions: list[str] = field(default_factory=list)
    def check(self, step: int, action: str) -> str | None:
        if step >= self.max_steps: return "max_steps"
        if self.spent_tokens > self.token_budget: return "token_budget"
        if self.seen_actions.count(action) >= 3: return "loop_detected"
        self.seen_actions.append(action)
        return None

# --- Memory: short-term session buffer + long-term semantic/episodic ---
class Memory:
    def __init__(self, store): self.store = store
    def remember(self, tenant_id: str, user_id: str, text: str, kind: str = "semantic"):
        entry = {"tenant_id": tenant_id, "user_id": user_id, "text": text, "kind": kind,
                 "embedding": embed(text)}
        self.store.memories.append(entry); return entry
    def recall(self, tenant_id: str, user_id: str, query: str, top_k: int = 3) -> list[str]:
        q = embed(query)
        mine = [m for m in self.store.memories if m["tenant_id"] == tenant_id and m["user_id"] == user_id]
        return [m["text"] for m in sorted(mine, key=lambda m: -cosine(q, m["embedding"]))[:top_k]]
    def session_append(self, session_id: str, role: str, content: str):
        self.store.sessions[session_id].append({"role": role, "content": content})
    def session(self, session_id: str) -> list[dict]: return self.store.sessions.get(session_id, [])

def compact_context(messages: list[dict], max_messages: int = 10) -> list[dict]:
    """Context compaction: summarize older turns into one system note, keep recent verbatim."""
    if len(messages) <= max_messages: return messages
    old, recent = messages[:-max_messages], messages[-max_messages:]
    summary = "Summary of earlier conversation: " + " ".join(
        m["content"][:80] for m in old if m["role"] == "user")[:600]
    return [{"role": "system", "content": summary}] + recent
def context_engineering(system: str, memories: list[str], chunks: list[dict], question: str) -> str:
    parts = [system]
    if memories: parts.append("Known about this user:\n" + "\n".join(f"- {m}" for m in memories))
    if chunks: parts.append("Evidence:\n" + "\n".join(f"{c['citation']} {c['text']}" for c in chunks))
    parts.append(f"Question: {question}")
    return "\n\n".join(parts)

# --- Agent Skills: modular SKILL.md loader ---
def load_skills(root: str | Path) -> list[dict]:
    skills = []
    for path in sorted(Path(root).glob("*/SKILL.md")):
        text = path.read_text()
        name = re.search(r"^name:\s*(.+)$", text, re.MULTILINE)
        desc = re.search(r"^description:\s*(.+)$", text, re.MULTILINE)
        skills.append({"name": name.group(1).strip() if name else path.parent.name,
                       "description": desc.group(1).strip() if desc else "", "path": str(path)})
    return skills

# --- MCP: internal server (JSON-RPC tools/list + tools/call) and client ---
class MCPServer:
    def __init__(self, registry: ToolRegistry, name: str = "aegis-enterprise-tools"):
        self.registry, self.name = registry, name
    def manifest(self) -> dict:
        return {"name": self.name, "tools": [t["function"]["name"] for t in self.registry.schemas()]}
    async def handle(self, request: dict, *, role: str = "analyst", tenant_id: str = "default") -> dict:
        method, params = request.get("method"), request.get("params", {})
        if method == "tools/list":
            result = {"tools": self.registry.schemas()}
        elif method == "tools/call":
            result = await self.registry.call(params["name"], params.get("arguments", {}).get("input", ""),
                                              role=role, tenant_id=tenant_id)
        else:
            return {"jsonrpc": "2.0", "id": request.get("id"),
                    "error": {"code": -32601, "message": f"method not found: {method}"}}
        return {"jsonrpc": "2.0", "id": request.get("id"), "result": result}
class MCPClient:
    """Consumes any MCP server dynamically — discovers tools, then calls them."""
    def __init__(self, server: MCPServer): self.server = server; self.tools: list[dict] = []
    async def discover(self) -> list[dict]:
        resp = await self.server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        self.tools = resp["result"]["tools"]; return self.tools
    async def call(self, name: str, arg: str, **kw) -> dict:
        resp = await self.server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                         "params": {"name": name, "arguments": {"input": arg}}}, **kw)
        return resp["result"]

# --- LangGraph-style state graph with checkpoints (langgraph adapter when installed) ---
@dataclass
class GraphState:
    goal: str; tenant_id: str; steps: list[str] = field(default_factory=list)
    results: list[dict] = field(default_factory=list); status: str = "running"
    approval: dict | None = None; answer: str = ""
class CheckpointStore:
    """Postgres checkpointer in prod (langgraph-checkpoint-postgres); dict here, same contract."""
    def __init__(self): self.data: dict[str, dict] = {}
    def save(self, thread_id: str, state: GraphState):
        self.data[thread_id] = json.loads(json.dumps(state.__dict__))
    def load(self, thread_id: str) -> GraphState | None:
        raw = self.data.get(thread_id)
        return GraphState(**raw) if raw else None

WORKERS = {  # Orchestrator-Worker pattern
    "researcher": "Searches enterprise knowledge and returns cited evidence",
    "data_analyst": "Runs read-only SQL/analytics over tenant data",
    "ops_executor": "Executes approved operational actions (high-risk gated)",
    "security_reviewer": "Reviews actions/outputs for policy, PII and leakage",
}
def handoff(goal: str) -> str:
    """Multi-agent handoff / triage routing (OpenAI Agents SDK handoffs mirror this)."""
    g = goal.lower()
    if any(w in g for w in ("sql", "count", "revenue", "metric", "table")): return "data_analyst"
    if any(w in g for w in ("delete", "send", "deploy", "execute", "create ticket")): return "ops_executor"
    if any(w in g for w in ("audit", "policy", "pii", "security", "compliance")): return "security_reviewer"
    return "researcher"

def openai_agents_adapter():  # pragma: no cover - optional dependency
    """OpenAI Agents SDK triage agent with handoffs, when `openai-agents` is installed."""
    from agents import Agent  # type: ignore
    specialists = [Agent(name=name, instructions=desc) for name, desc in WORKERS.items()]
    return Agent(name="aegis-triage", instructions="Route to the right specialist.", handoffs=specialists)

# --- The agent loop: ReAct (Thought -> Action -> Observation) + HITL pause/resume ---
async def run_agent(goal: str, *, store, tenant_id: str, role: str = "analyst",
                    thread_id: str = "t1", checkpoints: CheckpointStore | None = None,
                    approved: bool = False) -> dict:
    checkpoints = checkpoints or CheckpointStore()
    state = checkpoints.load(thread_id) or GraphState(goal=goal, tenant_id=tenant_id)
    if state.status == "awaiting_approval" and not approved:
        return {"status": "awaiting_approval", "thread_id": thread_id, "approval": state.approval}
    worker = handoff(goal)
    state.steps = plan(goal)
    stop = StopConditions()
    trace = []
    for step in range(4):
        action = f"{worker}:retrieve" if step == 0 else f"{worker}:verify"
        reason = stop.check(step, action)
        if reason:
            trace.append({"step": step, "stopped": reason}); break
        chunks = store.tenant_chunks(tenant_id)
        results = retrieve(goal, chunks, top_k=5)
        ans = answer_with_citations(goal, results)
        trace.append({"step": step, "thought": f"delegate to {worker}, retrieve evidence",
                      "action": action, "observation": f"{len(results)} chunks, abstained={ans['abstained']}"})
        review = reflect(ans["answer"], ans["citations"])
        if review["ok"] or step == 3:
            state.answer, state.results = ans["answer"], results
            break
        trace.append({"step": step, "reflection": review})
    if worker == "ops_executor" and not approved:
        state.status = "awaiting_approval"      # Human-in-the-loop checkpoint pause
        state.approval = {"action": goal, "worker": worker, "risk": "high"}
        checkpoints.save(thread_id, state)
        return {"status": "awaiting_approval", "thread_id": thread_id, "approval": state.approval,
                "trace": trace, "worker": worker}
    state.status = "completed"
    checkpoints.save(thread_id, state)
    return {"status": "completed", "thread_id": thread_id, "worker": worker, "answer": state.answer,
            "citations": [r["citation"].strip("[]") for r in state.results], "trace": trace,
            "plan": state.steps}

# --- A2A protocol: agent card + JSON-RPC task delegation ---
AGENT_CARD = {"name": "AegisAI", "description": "Enterprise knowledge & operations agent",
              "url": "/a2a", "version": "0.1.0",
              "capabilities": {"streaming": True, "pushNotifications": False},
              "skills": [{"id": k, "name": k, "description": v} for k, v in WORKERS.items()]}
async def a2a_handle(request: dict, *, store, tenant_id: str) -> dict:
    if request.get("method") == "tasks/send":
        goal = request["params"]["message"]["parts"][0]["text"]
        result = await run_agent(goal, store=store, tenant_id=tenant_id,
                                 thread_id=request["params"].get("id", "a2a-1"))
        return {"jsonrpc": "2.0", "id": request.get("id"), "result": {"status": result["status"],
                "artifacts": [{"parts": [{"type": "text", "text": result.get("answer", "")}]}]}}
    return {"jsonrpc": "2.0", "id": request.get("id"),
            "error": {"code": -32601, "message": "method not found"}}
