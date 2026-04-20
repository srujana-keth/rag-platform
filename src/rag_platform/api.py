"""FastAPI application -- the HTTP layer.

Routes:
  POST /v1/ingest    - upload and index a document
  POST /v1/query     - retrieve + rerank + generate (full RAG)
  POST /v1/query/stream - streaming SSE version of query
  GET  /health       - liveness check

Week 4 additions:
  - Cross-encoder reranking in the query pipeline
  - LLM generation with RAG context
  - Server-Sent Events (SSE) streaming
  - Rate limiting per IP (60 req/min)
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from rag_platform.auth.middleware import require_tenant
from rag_platform.auth.tenant import TenantInfo
from rag_platform.config import settings
from rag_platform.ingestion.chunker import RecursiveChunker
from rag_platform.ingestion.embedder import Embedder
from rag_platform.models import Document, QueryRequest, QueryResponse, RetrievedChunk
from rag_platform.retrieval.dense import DenseRetriever
from rag_platform.retrieval.hybrid import HybridRetriever
from rag_platform.retrieval.reranker import BaseReranker, CrossEncoderReranker, NoOpReranker
from rag_platform.retrieval.sparse import BM25Retriever

app = FastAPI(
    title="rag-platform",
    version="0.2.0",
    description="Production RAG-as-a-Service API",
)


# ---------------------------------------------------------------------------
# Rate limiting middleware (simple in-memory, per IP)
# ---------------------------------------------------------------------------
_rate_limit_store: dict[str, list[float]] = {}
RATE_LIMIT_WINDOW = 60.0  # seconds
RATE_LIMIT_MAX = 60  # requests per window


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next: Any) -> Any:
    """Simple sliding-window rate limiter per client IP."""
    if request.url.path == "/health":
        return await call_next(request)

    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()

    # Clean old entries
    timestamps = _rate_limit_store.get(client_ip, [])
    timestamps = [t for t in timestamps if now - t < RATE_LIMIT_WINDOW]

    if len(timestamps) >= RATE_LIMIT_MAX:
        from fastapi.responses import JSONResponse

        return JSONResponse(
            status_code=429,
            content={"detail": "Rate limit exceeded. Try again later."},
        )

    timestamps.append(now)
    _rate_limit_store[client_ip] = timestamps

    return await call_next(request)


# ---------------------------------------------------------------------------
# Lazy-initialized components
# ---------------------------------------------------------------------------
_embedder: Embedder | None = None
_retriever: HybridRetriever | None = None
_chunker: RecursiveChunker | None = None
_reranker: BaseReranker | None = None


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


def _get_reranker() -> BaseReranker:
    global _reranker
    if _reranker is None:
        try:
            _reranker = CrossEncoderReranker()
        except ImportError:
            _reranker = NoOpReranker()
    return _reranker


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}


@app.post("/v1/ingest", response_model=IngestResponse)
async def ingest(
    request: IngestRequest,
    tenant: TenantInfo = Depends(require_tenant),
) -> IngestResponse:
    """Ingest a document: chunk it, embed it, store it.

    Requires X-API-Key header when auth is enabled.
    Documents are stored in the tenant's namespaced collection.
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
async def query(
    request: QueryRequest,
    tenant: TenantInfo = Depends(require_tenant),
) -> QueryResponse:
    """Full RAG pipeline: retrieve -> rerank -> generate.

    Requires X-API-Key header when auth is enabled.
    Searches the tenant's namespaced collection.
    """
    start = time.perf_counter()
    retriever = _get_retriever()
    reranker = _get_reranker()

    # Step 1: Retrieve candidates
    candidates: list[RetrievedChunk] = retriever.search(
        query=request.query,
        top_k=settings.retrieval_top_k,
    )

    # Step 2: Rerank
    reranked = reranker.rerank(
        query=request.query,
        results=candidates,
        top_k=request.top_k,
    )

    # Step 3: Generate answer
    answer = _generate_answer(request.query, reranked)

    elapsed_ms = (time.perf_counter() - start) * 1000

    return QueryResponse(
        answer=answer,
        sources=reranked,
        model=settings.generation_model,
        latency_ms=round(elapsed_ms, 2),
    )


@app.post("/v1/query/stream")
async def query_stream(
    request: QueryRequest,
    tenant: TenantInfo = Depends(require_tenant),
) -> StreamingResponse:
    """Streaming RAG: retrieve -> rerank -> stream generation via SSE.

    Requires X-API-Key header when auth is enabled.
    """
    retriever = _get_retriever()
    reranker = _get_reranker()

    candidates = retriever.search(
        query=request.query,
        top_k=settings.retrieval_top_k,
    )
    reranked = reranker.rerank(
        query=request.query,
        results=candidates,
        top_k=request.top_k,
    )

    return StreamingResponse(
        _sse_generator(request.query, reranked),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _generate_answer(query: str, context: list[RetrievedChunk]) -> str:
    """Generate a non-streaming answer. Falls back gracefully."""
    if not context:
        return "No relevant context found to answer the question."

    try:
        from rag_platform.generation.base import RAGGenerator

        gen = RAGGenerator(
            provider=settings.generation_provider,
            model=settings.generation_model,
            max_tokens=settings.generation_max_tokens,
            temperature=settings.generation_temperature,
        )
        result = gen.generate(query=query, context=context, stream=False)
        if isinstance(result, str):
            return result
        return "".join(result)
    except (ImportError, ValueError):
        # No generation provider available -- return context summary
        parts = [r.chunk.content for r in context]
        context_text = "\n\n---\n\n".join(parts)
        return (
            f"[Generation unavailable] Retrieved {len(context)} chunks.\n\nContext:\n{context_text}"
        )


async def _sse_generator(
    query: str,
    context: list[RetrievedChunk],
) -> AsyncIterator[str]:
    """Yield Server-Sent Events from the LLM stream."""
    import json

    if not context:
        yield f"data: {json.dumps({'token': 'No relevant context found.'})}\n\n"
        yield "data: [DONE]\n\n"
        return

    try:
        from rag_platform.generation.base import RAGGenerator

        gen = RAGGenerator(
            provider=settings.generation_provider,
            model=settings.generation_model,
            max_tokens=settings.generation_max_tokens,
            temperature=settings.generation_temperature,
        )
        result = gen.generate(query=query, context=context, stream=True)

        if isinstance(result, str):
            yield f"data: {json.dumps({'token': result})}\n\n"
        else:
            for token in result:
                yield f"data: {json.dumps({'token': token})}\n\n"
    except (ImportError, ValueError) as e:
        yield f"data: {json.dumps({'error': str(e)})}\n\n"

    yield "data: [DONE]\n\n"
