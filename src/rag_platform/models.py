"""Core data models for the RAG platform.

These define the shape of documents, chunks, queries, and results
flowing through the system.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A raw document before chunking.

    This is what arrives via the /v1/ingest endpoint.
    Could be the contents of a PDF, markdown file, or plain text.
    """

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    content: str = Field(description="Raw text content of the document.")
    metadata: dict[str, str] = Field(
        default={},
        description="Arbitrary metadata (source, author, date, etc.).",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Chunk(BaseModel):
    """A piece of a document after chunking.

    Each chunk is what gets embedded and stored in the vector DB.
    It maintains a link back to its parent document.
    """

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    document_id: str = Field(description="ID of the parent document.")
    content: str = Field(description="The chunk text.")
    index: int = Field(description="Position of this chunk within the document (0-based).")
    metadata: dict[str, str] = Field(
        default={},
        description="Inherited from document + chunk-specific metadata.",
    )


class RetrievedChunk(BaseModel):
    """A chunk returned by the retriever, with relevance score.

    The score depends on the retrieval method:
    - Dense: cosine similarity (0.0-1.0)
    - BM25: TF-IDF relevance score (unbounded, higher = better)
    - Hybrid: fused score from Reciprocal Rank Fusion
    """

    chunk: Chunk
    score: float = Field(description="Relevance score (higher = more relevant).")
    source: str = Field(
        default="dense",
        description="Which retriever produced this result (dense, bm25, hybrid).",
    )


class QueryRequest(BaseModel):
    """Incoming query from the user."""

    query: str = Field(description="The user's question.")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of results to return.")
    collection: str = Field(default="rag_documents", description="Which collection to search.")


class QueryResponse(BaseModel):
    """Response returned to the user."""

    answer: str = Field(description="Generated answer based on retrieved context.")
    sources: list[RetrievedChunk] = Field(
        default=[],
        description="Retrieved chunks used as context for generation.",
    )
    model: str = Field(default="", description="Model used for generation.")
    latency_ms: float = Field(default=0.0, description="Total query latency in ms.")
