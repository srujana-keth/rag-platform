# ADR-0001: Use hybrid retrieval with Reciprocal Rank Fusion

Date: 2026-04-17
Status: Accepted

## Context

Dense retrieval (vector search) excels at semantic similarity but misses
exact keyword matches. BM25 excels at keywords but has no semantic
understanding. Production RAG systems need both.

We need a method to combine results from multiple retrievers into a
single ranked list.

## Decision

Use hybrid retrieval combining Qdrant (dense) + BM25 (sparse), fused
with Reciprocal Rank Fusion (RRF, k=60).

## Alternatives Considered

- **Dense only**: Simpler but misses keyword matches. Failed on our
  test case "error code XY-123" where exact match matters.

- **Weighted score fusion**: Normalize and weight scores (e.g., 0.7 *
  dense + 0.3 * BM25). Requires careful tuning per domain and breaks
  when score distributions shift. Rejected for fragility.

- **Learned fusion (cross-encoder re-scoring)**: Best quality but adds
  latency. We use this as a separate reranking step instead.

- **Qdrant's native sparse vectors**: Production-ready but locks us
  into Qdrant's sparse format. In-memory BM25 is simpler for
  benchmarking and prototyping.

## Consequences

+ Covers both semantic and lexical retrieval
+ RRF is score-agnostic — no normalization needed
+ k=60 works well without per-domain tuning
- Two retrieval systems to maintain (Qdrant + in-memory BM25)
- BM25 index lives in memory (not persisted across restarts)
