"""FastAPI application — the HTTP layer.

Routes:
  POST /v1/ingest   — upload and index a document
  POST /v1/query    — retrieve + generate an answer
  GET  /health      — liveness check
"""

from __future__ import annotations

from fastapi import FastAPI

app = FastAPI(
    title="rag-platform",
    version="0.1.0",
    description="Production RAG-as-a-Service API",
)


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}
