"""Application configuration using pydantic-settings.

Reads from environment variables and .env files. Every config value
has a sensible default so the app works out of the box for local dev.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Global application settings.

    Values are read from environment variables (uppercase).
    A .env file in the project root is loaded automatically.
    """

    # --- LLM Providers ---
    openai_api_key: str = ""
    anthropic_api_key: str = ""

    # --- Qdrant ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "rag_documents"

    # --- Embedding ---
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384  # dimension for all-MiniLM-L6-v2

    # --- Chunking ---
    chunk_size: int = 512
    chunk_overlap: int = 64

    # --- Retrieval ---
    retrieval_top_k: int = 10  # candidates from each retriever
    rerank_top_k: int = 5  # final results after reranking
    bm25_weight: float = 0.3  # weight in hybrid fusion (dense = 1 - this)

    # --- Generation ---
    generation_model: str = "gpt-4o-mini"
    generation_provider: str = "openai"
    generation_max_tokens: int = 1024
    generation_temperature: float = 0.1

    # --- Auth ---
    require_auth: bool = False  # set True in production

    # --- Server ---
    rag_host: str = "0.0.0.0"
    rag_port: int = 8000

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


# Singleton — import this everywhere
settings = Settings()
