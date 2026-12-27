async function health() {
  try { const r = await fetch(`${process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000"}/readyz`,
    { cache: "no-store" }); return await r.json(); } catch { return { status: "api unreachable" }; }
}
export default async function Dashboard() {
  const h = await health();
  return (<section><h1>Enterprise AI Knowledge &amp; Autonomous Operations</h1>
    <p>Multi-tenant document RAG, multi-agent workflows, LLMOps / evals / security control plane.</p>
    <pre>{JSON.stringify(h, null, 2)}</pre>
    <ul><li><a href="/chat">Ask with citations (SSE streaming)</a></li>
    <li><a href="/labeling">Human labeling queue</a></li>
    <li><a href="/approvals">Human-in-the-loop approvals</a></li>
    <li><a href="/costs">Cost, p95 latency, token budgets</a></li></ul></section>);
}
