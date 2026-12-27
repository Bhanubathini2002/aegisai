"""DB indexing benchmark: EXPLAIN plan + timing with/without index (sqlite locally,
same query shape as Postgres B-tree/GIN/partial indexes in aegis/db.py PGVECTOR_DDL)."""
import sqlite3
import time

conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE chunks (id TEXT, tenant_id TEXT, department TEXT, text TEXT)")
conn.executemany("INSERT INTO chunks VALUES (?,?,?,?)",
                 [(f"c{i}", f"t{i % 50}", "hr", "leave policy text") for i in range(20000)])
for label in ("no index", "with index"):
    if label == "with index":
        conn.execute("CREATE INDEX ix_tenant_dept ON chunks (tenant_id, department)")
    plan = conn.execute("EXPLAIN QUERY PLAN SELECT * FROM chunks WHERE tenant_id='t7' AND department='hr'").fetchall()
    t0 = time.perf_counter()
    rows = conn.execute("SELECT * FROM chunks WHERE tenant_id='t7' AND department='hr'").fetchall()
    print(label, f"{(time.perf_counter()-t0)*1000:.2f}ms", len(rows), "rows |", plan[0][-1])
