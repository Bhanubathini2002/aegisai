import pytest
from aegis.agents import (
    AGENT_CARD,
    MCPClient,
    MCPServer,
    Memory,
    StopConditions,
    Tool,
    ToolRegistry,
    a2a_handle,
    compact_context,
    handoff,
    load_skills,
    plan,
    reflect,
    run_agent,
    sandboxed_run,
)
from aegis.rag import embed
from aegis.store import Store


def _store():
    s = Store()
    s.documents["doc_hr"] = {"id": "doc_hr", "tenant_id": "default", "title": "HR", "body": "leave"}
    s.chunks.append({"id": "c0", "doc_id": "doc_hr", "tenant_id": "default",
                     "text": "Employees get 20 days of annual leave.",
                     "embedding": embed("Employees get 20 days of annual leave.")})
    return s

@pytest.mark.asyncio
async def test_tools_mcp_least_privilege_and_approval_gate():
    reg = ToolRegistry()
    reg.register(Tool("search", "search", lambda q: {"hits": [q]}))
    reg.register(Tool("wipe", "wipe", lambda q: {}, required_action="execute", high_risk=True))
    assert (await reg.call("search", "leave", role="viewer", tenant_id="t"))["error"] == "forbidden"
    assert (await reg.call("wipe", "x", role="operator", tenant_id="t"))["status"] == "approval_required"
    client = MCPClient(MCPServer(reg))
    assert len(await client.discover()) == 2
    assert (await client.call("search", "leave", role="analyst", tenant_id="t"))["result"]["hits"] == ["leave"]

@pytest.mark.asyncio
async def test_agent_loop_hitl_and_a2a():
    store = _store()
    result = await run_agent("how many days annual leave", store=store, tenant_id="default")
    assert result["status"] == "completed" and result["worker"] == "researcher" and result["citations"]
    paused = await run_agent("delete the old policy document", store=store, tenant_id="default",
                             thread_id="hitl-1")
    assert paused["status"] == "awaiting_approval"
    resumed = await run_agent("delete the old policy document", store=store, tenant_id="default",
                              thread_id="hitl-1", approved=True)
    assert resumed["status"] == "completed"
    a2a = await a2a_handle({"id": 1, "method": "tasks/send",
                            "params": {"id": "a1", "message": {"parts": [{"text": "annual leave days"}]}}},
                           store=store, tenant_id="default")
    assert a2a["result"]["status"] == "completed" and AGENT_CARD["skills"]

def test_planning_reflection_stop_memory_skills_sandbox():
    assert any("approval" in s for s in plan("delete production data"))
    assert reflect("short", [])["ok"] is False
    stop = StopConditions(max_steps=2)
    assert stop.check(0, "a") is None and stop.check(2, "b") == "max_steps"
    store = _store(); mem = Memory(store)
    mem.remember("default", "u1", "User prefers concise answers about leave policy")
    assert mem.recall("default", "u1", "leave policy answers")
    assert mem.recall("other-tenant", "u1", "leave") == []          # tenant isolation
    msgs = [{"role": "user", "content": f"msg {i}"} for i in range(20)]
    assert len(compact_context(msgs, 5)) == 6
    assert {s["name"] for s in load_skills("skills")} >= {"research", "sql-analyst"}
    assert handoff("count revenue by table") == "data_analyst"
    assert sandboxed_run("print(2+2)")["stdout"].strip() == "4"
