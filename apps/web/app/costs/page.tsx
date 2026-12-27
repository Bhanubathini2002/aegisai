export default function Costs() {
  return (<section><h1>Cost optimization</h1>
    <p>Per-tenant cost/request, p95 latency and token-budget burn-down come from GET /costs;
    GPU-vs-API breakeven from GET /serving/cost-calculator. Grafana dashboard: infra/grafana.</p></section>);
}
