"""Tests for HyDE query expansion."""

import pytest

from rag_platform.retrieval.hyde import HYDE_PROMPT, HyDEExpander


@pytest.mark.unit
class TestHyDEExpander:
    """Test the HyDE query expansion module."""

    def test_prompt_template_contains_placeholder(self) -> None:
        """The HyDE prompt should have a {query} placeholder."""
        assert "{query}" in HYDE_PROMPT

    def test_prompt_template_formats_correctly(self) -> None:
        """Verify the prompt template formats without error."""
        formatted = HYDE_PROMPT.format(query="What is RAG?")
        assert "What is RAG?" in formatted
        assert "{query}" not in formatted

    def test_default_provider_and_model(self) -> None:
        """Should use settings defaults when no provider/model given."""
        expander = HyDEExpander()
        assert expander.provider is not None
        assert expander.model is not None

    def test_custom_provider_and_model(self) -> None:
        """Should accept custom provider and model."""
        expander = HyDEExpander(provider="anthropic", model="claude-3-haiku-20240307")
        assert expander.provider == "anthropic"
        assert expander.model == "claude-3-haiku-20240307"

    def test_unsupported_provider_raises(self) -> None:
        """Should raise ValueError for unknown providers."""
        expander = HyDEExpander(provider="unsupported", model="test")
        with pytest.raises(ValueError, match="Unsupported HyDE provider"):
            expander.expand("test query")
