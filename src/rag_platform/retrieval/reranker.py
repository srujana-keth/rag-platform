"""Cross-encoder reranker for second-stage ranking.

Retrieval (BM25 + dense) is fast but imprecise. It treats query and
document independently. A cross-encoder scores them jointly -- the
query and document are concatenated and fed through a transformer,
producing a much more accurate relevance score.

The tradeoff: cross-encoders are slow (can't pre-compute document
embeddings), so we only run them on the top-k candidates from the
first-stage retrieval.

Pipeline:
  query -> retrieve 20 candidates -> rerank with cross-encoder -> top 5

We use cross-encoder/ms-marco-MiniLM-L-6-v2 as the default because:
  - Small and fast (22M params, ~10ms per pair on CPU)
  - Trained on MS MARCO passage ranking (exactly our use case)
  - Good quality for its size
  - For higher quality, swap to BAAI/bge-reranker-v2-m3
"""

from __future__ import annotations

import abc
from typing import Any

from rag_platform.config import settings
from rag_platform.models import RetrievedChunk


class BaseReranker(abc.ABC):
    """Abstract base for reranking strategies."""

    @abc.abstractmethod
    def rerank(
        self,
        query: str,
        results: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Rerank retrieved chunks by relevance to the query."""
        ...


class CrossEncoderReranker(BaseReranker):
    """Reranks results using a cross-encoder model.

    Lazy-loads the model on first call to avoid slow startup.
    """

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or "cross-encoder/ms-marco-MiniLM-L-6-v2"
        self._model: Any = None

    def _load_model(self) -> Any:
        """Lazy-load the cross-encoder model."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as e:
                raise ImportError(
                    "CrossEncoderReranker requires sentence-transformers. "
                    "Install with: pip install rag-platform[reranking]"
                ) from e

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        results: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Rerank results using cross-encoder scores.

        Args:
            query: The user's search query.
            results: Candidates from first-stage retrieval.
            top_k: Number of results to return. Defaults to settings.rerank_top_k.

        Returns:
            Reranked list of RetrievedChunk, highest relevance first.
        """
        if not results:
            return []

        final_k = top_k if top_k is not None else settings.rerank_top_k

        model = self._load_model()

        # Build query-document pairs for the cross-encoder
        pairs = [[query, r.chunk.content] for r in results]

        # Score all pairs in one batch
        scores: list[float] = model.predict(pairs).tolist()

        # Attach cross-encoder scores and sort
        scored = list(zip(results, scores, strict=True))
        scored.sort(key=lambda x: x[1], reverse=True)

        return [
            RetrievedChunk(
                chunk=result.chunk,
                score=score,
                source="reranked",
            )
            for result, score in scored[:final_k]
        ]


class NoOpReranker(BaseReranker):
    """Pass-through reranker that returns results unchanged.

    Used when no cross-encoder model is available or in tests.
    """

    def rerank(
        self,
        query: str,
        results: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        return results[:top_k]
