"""Embedding service — converts text to vectors.

Uses sentence-transformers for local embedding (free, fast, no API key needed).
The all-MiniLM-L6-v2 model produces 384-dimensional vectors and is the
standard baseline for RAG prototypes.

Why local instead of OpenAI embeddings?
  - Free (no API cost per embedding)
  - Fast (~1ms per text on CPU, much faster on GPU)
  - No rate limits
  - Works offline
  - Deterministic (same input = same vector every time)

The tradeoff is lower quality than text-embedding-3-large, but for
most RAG use cases the retrieval quality difference is small.
"""

from __future__ import annotations

from typing import Any

from rag_platform.config import settings


class Embedder:
    """Embeds text into dense vectors using sentence-transformers.

    Lazy-loads the model on first call to avoid slow import at startup.

    Usage:
        embedder = Embedder()
        vectors = embedder.embed(["hello world", "how are you"])
        # vectors: list of 384-dim float lists
    """

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.embedding_model
        self._model: Any = None

    def _load_model(self) -> Any:
        """Lazy-load the sentence-transformer model."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ImportError(
                    "Embedder requires sentence-transformers. "
                    "Install with: pip install rag-platform[retrieval]"
                ) from e

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into vectors.

        Args:
            texts: List of strings to embed.

        Returns:
            List of float vectors, one per input text.
        """
        if not texts:
            return []

        model = self._load_model()
        embeddings = model.encode(texts, show_progress_bar=False)
        return [vec.tolist() for vec in embeddings]

    def embed_single(self, text: str) -> list[float]:
        """Embed a single text string."""
        results = self.embed([text])
        return results[0]

    @property
    def dimension(self) -> int:
        """Return the embedding dimension for the loaded model."""
        model = self._load_model()
        dim: int = model.get_sentence_embedding_dimension()
        return dim
