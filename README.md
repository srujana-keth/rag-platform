# rag-platform

> Production RAG-as-a-Service: ingest documents, retrieve with hybrid search, generate answers with full observability.

**Status:** Active development (Week 3-5)

## Why this exists

Most RAG demos use naive dense retrieval and call it done. In production you need:
- **Hybrid retrieval** (BM25 + dense + reranker) because dense search alone misses keyword matches
- **Chunking strategy benchmarks** because chunk size silently controls quality
- **Per-tenant isolation** because multi-tenant is the real-world default
- **Observability** because "it sometimes gives bad answers" isn't a bug report

This platform does all of that and publishes honest retrieval quality benchmarks.

## Architecture

```mermaid
graph LR
    Client -->|POST /ingest| API[FastAPI]
    Client -->|POST /query| API
    API --> Chunker[Chunking Engine]
    Chunker --> Embedder[Embedding Model]
    Embedder --> Qdrant[(Qdrant Vector DB)]
    API --> Retriever[Hybrid Retriever]
    Retriever --> Qdrant
    Retriever --> BM25[BM25 Index]
    Retriever --> Reranker[Cross-Encoder]
    Reranker --> Generator[LLM Generation]
    Generator -->|Stream| Client
    API -.->|traces| OTel[OpenTelemetry]
```

## Quickstart

```bash
git clone https://github.com/srujanaketh/rag-platform.git
cd rag-platform
cp .env.example .env        # add your API keys
make setup                   # install dependencies
make serve                   # start the API server

# In another terminal:
curl -X POST http://localhost:8000/v1/ingest \
  -F "file=@docs/example.md"

curl -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is this document about?"}'
```

## Roadmap

- [x] Project scaffold
- [ ] Document ingestion (PDF, MD, TXT)
- [ ] Chunking strategies (recursive, semantic)
- [ ] Dense retrieval (Qdrant + sentence-transformers)
- [ ] BM25 sparse retrieval
- [ ] Hybrid fusion (RRF)
- [ ] Cross-encoder reranking
- [ ] HyDE query expansion
- [ ] Streaming generation (OpenAI / Anthropic)
- [ ] OpenAI-compatible API
- [ ] Per-tenant isolation and budgets
- [ ] Retrieval quality benchmarks (nDCG, recall@k, MRR)
- [ ] Helm chart for K8s

## Design Decisions

See [docs/adr/](docs/adr/) for architecture decision records.

## License

MIT
