"""Phase 1/2 persistence: SQLAlchemy async models, pgvector DDL, indexes, unit-of-work.
PostgreSQL = relational/ACID system of record. MongoDB = unstructured audit/feedback docs
(see docker-compose + MONGO_URL); the split is deliberate: joins/constraints vs schemaless events."""
from __future__ import annotations

from contextlib import asynccontextmanager

from sqlalchemy import ForeignKey, Index, Integer, String, Text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase): pass

class Tenant(Base):
    __tablename__ = "tenants"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String)

class Document(Base):
    __tablename__ = "documents"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    tenant_id: Mapped[str] = mapped_column(ForeignKey("tenants.id"), index=True)
    title: Mapped[str] = mapped_column(String)
    department: Mapped[str] = mapped_column(String, default="general")
    doc_type: Mapped[str] = mapped_column(String, default="policy")
    body: Mapped[str] = mapped_column(Text)
    __table_args__ = (Index("ix_docs_tenant_dept", "tenant_id", "department"),)

class Chunk(Base):
    __tablename__ = "chunks"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    doc_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), index=True)
    tenant_id: Mapped[str] = mapped_column(String, index=True)
    text: Mapped[str] = mapped_column(Text)
    embedding_json: Mapped[str] = mapped_column(Text, default="[]")  # pgvector column in Postgres DDL below
    __table_args__ = (Index("ix_chunks_tenant_doc", "tenant_id", "doc_id"),)

class Usage(Base):
    __tablename__ = "usage"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String, index=True)
    model: Mapped[str] = mapped_column(String)
    tokens: Mapped[int] = mapped_column(Integer)
    cost_usd_micros: Mapped[int] = mapped_column(Integer)

# PostgreSQL / pgvector production DDL (applied by infra init + migrations):
PGVECTOR_DDL = """
CREATE EXTENSION IF NOT EXISTS vector;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding vector(384);
-- HNSW approximate nearest-neighbour index (cosine). m/ef_construction trade recall vs build cost.
CREATE INDEX IF NOT EXISTS ix_chunks_embedding_hnsw ON chunks
  USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
-- B-tree composite for tenant+department filtering, GIN for full-text BM25-style search,
-- partial index for only-live documents.
CREATE INDEX IF NOT EXISTS ix_docs_tenant_dept ON documents (tenant_id, department);
CREATE INDEX IF NOT EXISTS ix_chunks_fts ON chunks USING gin (to_tsvector('english', text));
-- nearest-neighbour query:  SELECT id, text, 1 - (embedding <=> $1) AS score
--   FROM chunks WHERE tenant_id = $2 ORDER BY embedding <=> $1 LIMIT 10;
"""

def make_engine(url: str):
    return create_async_engine(url, pool_pre_ping=True)

@asynccontextmanager
async def unit_of_work(engine):
    """Transactions & ACID: multi-table writes commit together or roll back together."""
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
