"""Tests for hybrid retrieval and RRF fusion."""

import pytest

from rag_platform.models import Chunk, RetrievedChunk
from rag_platform.retrieval.hybrid import reciprocal_rank_fusion


def _make_result(chunk_id: str, score: float, source: str) -> RetrievedChunk:
    """Helper to create a RetrievedChunk for testing."""
    chunk = Chunk(id=chunk_id, document_id="doc1", content=f"Content {chunk_id}", index=0)
    return RetrievedChunk(chunk=chunk, score=score, source=source)


@pytest.mark.unit
class TestReciprocalRankFusion:
    """Test the RRF algorithm."""

    def test_single_retriever(self) -> None:
        """RRF with one list should preserve order."""
        results = [
            _make_result("A", 0.9, "dense"),
            _make_result("B", 0.7, "dense"),
            _make_result("C", 0.5, "dense"),
        ]
        fused = reciprocal_rank_fusion([results])
        assert [r.chunk.id for r in fused] == ["A", "B", "C"]

    def test_two_retrievers_agreement(self) -> None:
        """When both retrievers agree on ranking, RRF preserves it."""
        dense = [
            _make_result("A", 0.9, "dense"),
            _make_result("B", 0.7, "dense"),
        ]
        bm25 = [
            _make_result("A", 5.0, "bm25"),
            _make_result("B", 3.0, "bm25"),
        ]
        fused = reciprocal_rank_fusion([dense, bm25])
        assert fused[0].chunk.id == "A"

    def test_two_retrievers_disagreement(self) -> None:
        """When retrievers disagree, both-ranked items score higher."""
        # A is #1 in dense, #2 in bm25
        # B is #1 in bm25 only
        # C is #2 in dense only
        dense = [_make_result("A", 0.9, "dense"), _make_result("C", 0.5, "dense")]
        bm25 = [_make_result("B", 5.0, "bm25"), _make_result("A", 3.0, "bm25")]
        fused = reciprocal_rank_fusion([dense, bm25])
        # A appears in both lists, so it should rank highest
        assert fused[0].chunk.id == "A"

    def test_source_is_hybrid(self) -> None:
        """Fused results should be labeled as hybrid."""
        results = [_make_result("A", 0.9, "dense")]
        fused = reciprocal_rank_fusion([results])
        assert fused[0].source == "hybrid"

    def test_empty_lists(self) -> None:
        fused = reciprocal_rank_fusion([[], []])
        assert fused == []

    def test_deduplication(self) -> None:
        """Same chunk in multiple lists should appear only once."""
        list1 = [_make_result("A", 0.9, "dense")]
        list2 = [_make_result("A", 5.0, "bm25")]
        fused = reciprocal_rank_fusion([list1, list2])
        assert len(fused) == 1
        # Score should be higher than single-list score
        single = reciprocal_rank_fusion([list1])
        assert fused[0].score > single[0].score
