export default function Approvals() {
  return (<section><h1>Human-in-the-loop approvals</h1>
    <p>High-risk agent actions pause at a checkpoint (POST /agents/run → awaiting_approval).
    An operator approves or rejects via POST /approvals/{"{id}"}; every decision is audit-logged.</p></section>);
}
