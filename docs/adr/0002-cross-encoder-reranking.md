# ADR-0002: Cross-Encoder Reranking

## Status

Accepted

## Context

First-stage retrieval (hybrid dense + BM25) returns ~20 candidates quickly but imprecisely. Dense retrieval uses bi-encoders that embed query and document independently -- fast but unable to model fine-grained query-document interactions. We need a second stage to improve precision before generation.

## Decision

Add a cross-encoder reranker as a second stage between retrieval and generation:

1. **Model**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (22M params, ~10ms per pair on CPU)
2. **Pipeline**: retrieve 2x candidates -> rerank -> return top_k
3. **Fallback**: NoOpReranker when sentence-transformers is not installed
4. **Abstraction**: BaseReranker ABC allows swapping implementations

### Why cross-encoder over alternatives?

- **ColBERT/late interaction**: Better accuracy but requires custom indexing infrastructure
- **LLM-as-reranker**: Highest quality but too slow and expensive for every query
- **Learned sparse (SPLADE)**: Good but adds Elasticsearch/Lucene dependency
- **Cross-encoder**: Best quality/latency tradeoff for our scale

### Why ms-marco-MiniLM over bge-reranker-v2-m3?

- 10x faster inference (22M vs 568M params)
- Sufficient quality for most RAG workloads
- Can swap to bge-reranker-v2-m3 via config for higher quality

## Consequences

- **Better**: Measurably better retrieval precision (MRR, nDCG improvements)
- **Better**: Clean pipeline: retrieve(fast) -> rerank(precise) -> generate(expensive)
- **Tradeoff**: Adds ~50-100ms latency per query (acceptable for RAG)
- **Risk**: Model download on first request (~85MB) -- mitigated by lazy loading
