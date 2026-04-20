# ADR-0003: HyDE Query Expansion

## Status

Accepted

## Context

Users ask questions ("What causes memory leaks?") but documents contain statements ("Circular references prevent garbage collection"). The embedding spaces for questions and answers are different, causing retrieval misses even when relevant documents exist.

## Decision

Implement HyDE (Hypothetical Document Embeddings) as an optional query expansion strategy:

1. Given a user query, generate a hypothetical answer paragraph using an LLM
2. Embed the hypothetical answer (not the original query)
3. Use this "answer-like" embedding for dense retrieval

The hypothetical answer doesn't need to be correct -- it just needs to be semantically similar to what real answers look like.

### Why HyDE over other query expansion methods?

- **Query2Doc**: Similar idea but less studied, HyDE has stronger empirical results
- **Pseudo-relevance feedback**: Requires an initial retrieval round, adds latency
- **Query rewriting**: Stays in "question space" rather than bridging to "answer space"

### When NOT to use HyDE

- Keyword-specific queries ("error code XY-123") -- BM25 handles these
- Very short queries with clear intent -- direct embedding works fine
- Cost-sensitive deployments -- HyDE adds one LLM call per query

## Consequences

- **Better**: Improved recall for conceptual/semantic queries
- **Better**: Works with any embedding model without retraining
- **Tradeoff**: Adds ~500ms latency (one LLM call) and API cost
- **Design**: Made optional -- callers choose when to enable HyDE
