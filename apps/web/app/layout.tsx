export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (<html lang="en"><body style={{ fontFamily: "system-ui", margin: 0 }}>
    <header style={{ padding: 16, borderBottom: "1px solid #ddd", display: "flex", gap: 16 }}>
      <strong>AegisAI Control Plane</strong>
      <a href="/">Dashboard</a><a href="/chat">Chat</a><a href="/labeling">Labeling</a>
      <a href="/approvals">Approvals</a><a href="/costs">Costs</a>
    </header><main style={{ padding: 24 }}>{children}</main></body></html>);
}
