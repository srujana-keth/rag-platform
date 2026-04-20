"""Tests for reranker module."""

import pytest

from rag_platform.models import Chunk, RetrievedChunk
from rag_platform.retrieval.reranker import NoOpReranker


def _make_results(texts: list[str], scores: list[float]) -> list[RetrievedChunk]:
    """Helper to create RetrievedChunk list from texts and scores."""
    return [
        RetrievedChunk(
            chunk=Chunk(id=f"c{i}", document_id="doc1", content=text, index=i),
            score=score,
            source="hybrid",
        )
        for i, (text, score) in enumerate(zip(texts, scores, strict=True))
    ]


@pytest.mark.unit
class TestNoOpReranker:
    """Test the pass-through reranker."""

    def setup_method(self) -> None:
        self.reranker = NoOpReranker()

    def test_empty_results(self) -> None:
        results = self.reranker.rerank("query", [], top_k=5)
        assert results == []

    def test_passes_through_unchanged(self) -> None:
        """NoOp reranker should preserve original order."""
        results = _make_results(
            ["first", "second", "third"],
            [0.9, 0.7, 0.5],
        )
        reranked = self.reranker.rerank("query", results, top_k=3)
        assert len(reranked) == 3
        assert reranked[0].chunk.content == "first"
        assert reranked[1].chunk.content == "second"
        assert reranked[2].chunk.content == "third"

    def test_top_k_limits_output(self) -> None:
        """NoOp reranker should respect top_k."""
        results = _make_results(
            ["a", "b", "c", "d", "e"],
            [0.9, 0.8, 0.7, 0.6, 0.5],
        )
        reranked = self.reranker.rerank("query", results, top_k=2)
        assert len(reranked) == 2

    def test_top_k_larger_than_results(self) -> None:
        """When top_k > len(results), return all results."""
        results = _make_results(["a", "b"], [0.9, 0.8])
        reranked = self.reranker.rerank("query", results, top_k=10)
        assert len(reranked) == 2

    def test_preserves_chunk_fields(self) -> None:
        """Reranker should not alter chunk data."""
        results = _make_results(["hello world"], [0.95])
        reranked = self.reranker.rerank("test", results, top_k=1)
        assert reranked[0].chunk.document_id == "doc1"
        assert reranked[0].chunk.content == "hello world"
