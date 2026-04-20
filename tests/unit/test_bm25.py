"""Tests for BM25 sparse retrieval."""

import pytest

from rag_platform.models import Chunk
from rag_platform.retrieval.sparse import BM25Retriever


def _make_chunks(texts: list[str]) -> list[Chunk]:
    """Helper to create chunks from plain text."""
    return [
        Chunk(id=f"c{i}", document_id="doc1", content=text, index=i) for i, text in enumerate(texts)
    ]


@pytest.mark.unit
class TestBM25Retriever:
    """Test BM25 sparse retrieval."""

    def setup_method(self) -> None:
        self.retriever = BM25Retriever()

    def test_not_indexed_initially(self) -> None:
        assert not self.retriever.is_indexed

    def test_index_chunks(self) -> None:
        chunks = _make_chunks(["hello world", "goodbye moon"])
        count = self.retriever.index_chunks(chunks)
        assert count == 2
        assert self.retriever.is_indexed

    def test_search_empty_index(self) -> None:
        results = self.retriever.search("hello")
        assert results == []

    def test_exact_keyword_match(self) -> None:
        """BM25 should rank exact keyword matches highest."""
        chunks = _make_chunks(
            [
                "Python is a programming language",
                "Java is also a programming language",
                "The weather is sunny today",
            ]
        )
        self.retriever.index_chunks(chunks)
        results = self.retriever.search("Python programming", top_k=2)
        assert len(results) >= 1
        assert "Python" in results[0].chunk.content

    def test_no_match_returns_empty(self) -> None:
        """Query with no matching terms should return empty."""
        chunks = _make_chunks(["apples and oranges", "cats and dogs"])
        self.retriever.index_chunks(chunks)
        results = self.retriever.search("xyznonexistent", top_k=5)
        assert len(results) == 0

    def test_source_is_bm25(self) -> None:
        # BM25 needs multiple docs with differing term frequencies
        chunks = _make_chunks(
            [
                "Python is a great programming language for data science",
                "Java is used in enterprise software development",
                "The weather is sunny and warm today in California",
            ]
        )
        self.retriever.index_chunks(chunks)
        results = self.retriever.search("Python data science")
        assert len(results) >= 1
        assert results[0].source == "bm25"

    def test_top_k_limits_results(self) -> None:
        chunks = _make_chunks([f"document number {i}" for i in range(20)])
        self.retriever.index_chunks(chunks)
        results = self.retriever.search("document number", top_k=3)
        assert len(results) <= 3
