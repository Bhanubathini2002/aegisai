"use client";
import { useState } from "react";
const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
export default function Chat() {
  const [q, setQ] = useState("How many days of annual leave do employees get?");
  const [out, setOut] = useState("");
  async function ask() {
    const login = await (await fetch(`${API}/auth/login`, { method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: "web-user", tenant_id: "default", role: "analyst" }) })).json();
    const r = await fetch(`${API}/chat`, { method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${login.access_token}` },
      body: JSON.stringify({ question: q }) });
    const data = await r.json();
    setOut(`${data.answer}\n\nCitations: ${(data.citations ?? []).join(", ")}\nModel: ${data.model} · TTFT ${data.ttft_ms}ms`);
  }
  return (<section><h1>Enterprise chat</h1>
    <input value={q} onChange={(e) => setQ(e.target.value)} style={{ width: "70%" }} />
    <button onClick={ask}>Ask</button><pre style={{ whiteSpace: "pre-wrap" }}>{out}</pre></section>);
}
