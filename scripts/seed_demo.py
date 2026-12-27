"""Seed demo tenant documents through the real ingest path."""
import sys

sys.path.insert(0, "apps/api")
from aegis.main import store

print("seeded docs:", list(store.documents), "chunks:", len(store.chunks))
