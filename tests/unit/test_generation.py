"""Tests for the generation module."""

import pytest

from rag_platform.generation.base import (
    RAG_SYSTEM_PROMPT,
    RAG_USER_TEMPLATE,
    RAGGenerator,
    format_context,
)
from rag_platform.models import Chunk, RetrievedChunk


def _make_context(texts: list[str]) -> list[RetrievedChunk]:
    """Helper to create RetrievedChunk list."""
    return [
        RetrievedChunk(
            chunk=Chunk(id=f"c{i}", document_id="doc1", content=text, index=i),
            score=0.9 - i * 0.1,
            source="reranked",
        )
        for i, text in enumerate(texts)
    ]


@pytest.mark.unit
class TestFormatContext:
    """Test context formatting for the RAG prompt."""

    def test_empty_context(self) -> None:
        assert format_context([]) == ""

    def test_single_chunk(self) -> None:
        context = _make_context(["Hello world"])
        result = format_context(context)
        assert "[1] Hello world" in result

    def test_multiple_chunks_numbered(self) -> None:
        context = _make_context(["First", "Second", "Third"])
        result = format_context(context)
        assert "[1] First" in result
        assert "[2] Second" in result
        assert "[3] Third" in result

    def test_chunks_separated_by_newlines(self) -> None:
        context = _make_context(["A", "B"])
        result = format_context(context)
        assert "\n\n" in result


@pytest.mark.unit
class TestRAGPrompts:
    """Test that RAG prompt templates are well-formed."""

    def test_system_prompt_has_rules(self) -> None:
        assert "ONLY use information" in RAG_SYSTEM_PROMPT
        assert "context" in RAG_SYSTEM_PROMPT.lower()

    def test_user_template_has_placeholders(self) -> None:
        assert "{context}" in RAG_USER_TEMPLATE
        assert "{query}" in RAG_USER_TEMPLATE

    def test_user_template_formats(self) -> None:
        result = RAG_USER_TEMPLATE.format(
            context="[1] Some passage",
            query="What is RAG?",
        )
        assert "What is RAG?" in result
        assert "[1] Some passage" in result


@pytest.mark.unit
class TestRAGGenerator:
    """Test the RAGGenerator dispatch logic."""

    def test_default_provider(self) -> None:
        gen = RAGGenerator()
        assert gen.provider == "openai"
        assert gen.model == "gpt-4o-mini"

    def test_custom_provider(self) -> None:
        gen = RAGGenerator(provider="anthropic", model="claude-3-haiku-20240307")
        assert gen.provider == "anthropic"

    def test_unsupported_provider_raises(self) -> None:
        gen = RAGGenerator(provider="unsupported")
        context = _make_context(["test"])
        with pytest.raises(ValueError, match="Unsupported generation provider"):
            gen.generate(query="test", context=context)
