"""FastAPI application — the HTTP layer.

Routes:
  POST /v1/ingest   — upload and index a document
  POST /v1/query    — retrieve chunks for a query
  GET  /health      — liveness check
"""

from __future__ import annotations

import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_platform.config import settings
from rag_platform.ingestion.chunker import RecursiveChunker
from rag_platform.ingestion.embedder import Embedder
from rag_platform.models import Document, QueryRequest, QueryResponse, RetrievedChunk
from rag_platform.retrieval.dense import DenseRetriever
from rag_platform.retrieval.hybrid import HybridRetriever
from rag_platform.retrieval.sparse import BM25Retriever

app = FastAPI(
    title="rag-platform",
    version="0.1.0",
    description="Production RAG-as-a-Service API",
)

# --- Lazy-initialized components ---
# These are created on first request, not at import time.
# This avoids loading heavy models (sentence-transformers) on startup
# unless someone actually calls the API.
_embedder: Embedder | None = None
_retriever: HybridRetriever | None = None
_chunker: RecursiveChunker | None = None


def _get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder(model_name=settings.embedding_model)
    return _embedder


def _get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        embedder = _get_embedder()
        dense = DenseRetriever(
            embedder=embedder,
            qdrant_url=settings.qdrant_url,
            collection_name=settings.qdrant_collection,
        )
        sparse = BM25Retriever()
        _retriever = HybridRetriever(dense=dense, sparse=sparse)
    return _retriever


def _get_chunker() -> RecursiveChunker:
    global _chunker
    if _chunker is None:
        _chunker = RecursiveChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
    return _chunker


# --- Request/Response models ---


class IngestRequest(BaseModel):
    """Request body for document ingestion."""

    content: str = Field(description="Raw text content to ingest.")
    metadata: dict[str, str] = Field(
        default={},
        description="Optional metadata (source, author, etc.).",
    )


class IngestResponse(BaseModel):
    """Response from document ingestion."""

    document_id: str
    chunks_created: int
    chunks_indexed: dict[str, int]


# --- Routes ---


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}


@app.post("/v1/ingest", response_model=IngestResponse)
async def ingest(request: IngestRequest) -> IngestResponse:
    """Ingest a document: chunk it, embed it, store it.

    Flow:
      1. Create a Document from the request
      2. Split into chunks using recursive chunker
      3. Embed chunks and store in Qdrant (dense)
      4. Index chunks in BM25 (sparse)
    """
    if not request.content.strip():
        raise HTTPException(status_code=400, detail="Content cannot be empty.")

    doc = Document(content=request.content, metadata=request.metadata)
    chunker = _get_chunker()
    chunks = chunker.chunk(doc)

    if not chunks:
        raise HTTPException(status_code=400, detail="No chunks produced from content.")

    retriever = _get_retriever()
    index_counts = retriever.index(chunks)

    return IngestResponse(
        document_id=doc.id,
        chunks_created=len(chunks),
        chunks_indexed=index_counts,
    )


@app.post("/v1/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Query the RAG system: retrieve relevant chunks.

    Generation is added in Week 4. For now, returns retrieved
    chunks without LLM-generated answers.
    """
    start = time.perf_counter()
    retriever = _get_retriever()

    results: list[RetrievedChunk] = retriever.search(
        query=request.query,
        top_k=request.top_k,
    )

    elapsed_ms = (time.perf_counter() - start) * 1000

    # Build context from retrieved chunks (for future generation)
    context_parts = [r.chunk.content for r in results]
    if context_parts:
        context_text = "\n\n---\n\n".join(context_parts)
    else:
        context_text = "No relevant context found."

    answer = (
        f"[Generation coming in Week 4] "
        f"Retrieved {len(results)} chunks.\n\nContext:\n{context_text}"
    )

    return QueryResponse(
        answer=answer,
        sources=results,
        latency_ms=round(elapsed_ms, 2),
    )
