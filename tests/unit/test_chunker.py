"""Tests for document chunking strategies."""

import pytest

from rag_platform.ingestion.chunker import RecursiveChunker, SentenceChunker
from rag_platform.models import Document


@pytest.mark.unit
class TestRecursiveChunker:
    """Test the recursive character splitter."""

    def setup_method(self) -> None:
        self.chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)

    def test_short_document_single_chunk(self) -> None:
        """A document shorter than chunk_size produces one chunk."""
        doc = Document(content="Hello world.")
        chunks = self.chunker.chunk(doc)
        assert len(chunks) == 1
        assert chunks[0].content == "Hello world."
        assert chunks[0].document_id == doc.id
        assert chunks[0].index == 0

    def test_empty_document_no_chunks(self) -> None:
        doc = Document(content="")
        chunks = self.chunker.chunk(doc)
        assert len(chunks) == 0

    def test_long_document_multiple_chunks(self) -> None:
        """A long document should be split into multiple chunks."""
        doc = Document(content="This is a sentence. " * 50)
        chunks = self.chunker.chunk(doc)
        assert len(chunks) > 1
        # Each chunk should be within chunk_size (with some tolerance for boundaries)
        for chunk in chunks:
            assert len(chunk.content) <= self.chunker.chunk_size + 50

    def test_chunks_preserve_document_id(self) -> None:
        doc = Document(id="doc-001", content="A " * 200)
        chunks = self.chunker.chunk(doc)
        for chunk in chunks:
            assert chunk.document_id == "doc-001"

    def test_chunks_have_sequential_indices(self) -> None:
        doc = Document(content="Word " * 200)
        chunks = self.chunker.chunk(doc)
        for i, chunk in enumerate(chunks):
            assert chunk.index == i

    def test_metadata_inherited(self) -> None:
        doc = Document(content="Hello world.", metadata={"source": "test"})
        chunks = self.chunker.chunk(doc)
        assert chunks[0].metadata["source"] == "test"

    def test_paragraph_boundary_preserved(self) -> None:
        """Should prefer splitting on paragraph boundaries."""
        doc = Document(content="Paragraph one.\n\nParagraph two.\n\nParagraph three.")
        chunker = RecursiveChunker(chunk_size=50, chunk_overlap=0)
        chunks = chunker.chunk(doc)
        # Should split on \n\n rather than mid-sentence
        assert any("Paragraph one." in c.content for c in chunks)


@pytest.mark.unit
class TestSentenceChunker:
    """Test the sentence-based chunker."""

    def setup_method(self) -> None:
        self.chunker = SentenceChunker(chunk_size=100, chunk_overlap=1)

    def test_short_document(self) -> None:
        doc = Document(content="Hello world.")
        chunks = self.chunker.chunk(doc)
        assert len(chunks) == 1

    def test_splits_on_sentence_boundaries(self) -> None:
        doc = Document(content="First sentence. Second sentence. Third sentence. Fourth sentence.")
        chunker = SentenceChunker(chunk_size=40, chunk_overlap=0)
        chunks = chunker.chunk(doc)
        assert len(chunks) >= 2
        # No chunk should contain a partial sentence
        for chunk in chunks:
            assert chunk.content.endswith(".")

    def test_empty_document(self) -> None:
        doc = Document(content="   ")
        chunks = self.chunker.chunk(doc)
        assert len(chunks) == 0
