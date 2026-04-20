"""RAG generation -- turns retrieved context into answers.

The generation step takes the user's query and the retrieved chunks
and produces a grounded answer. The key design decisions:

1. System prompt instructs the model to ONLY use the provided context
2. Context is formatted as numbered passages for easy citation
3. Streaming is the default -- users see tokens as they arrive
4. Provider abstraction lets us swap between OpenAI and Anthropic

The RAG prompt template matters more than the model choice.
A well-prompted GPT-4o-mini often beats a poorly-prompted GPT-4.
"""

from __future__ import annotations

import abc
from collections.abc import Iterator

from rag_platform.models import RetrievedChunk

RAG_SYSTEM_PROMPT = """\
You are a helpful assistant that answers questions based on the provided context.

Rules:
- ONLY use information from the context passages below to answer
- If the context doesn't contain enough information, say so clearly
- Cite passage numbers when referencing specific information (e.g., [1], [2])
- Be concise and direct
"""

RAG_USER_TEMPLATE = """\
Context passages:
{context}

Question: {query}

Answer based only on the context above:"""


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks as numbered passages for the LLM."""
    parts: list[str] = []
    for i, rc in enumerate(chunks, start=1):
        parts.append(f"[{i}] {rc.chunk.content}")
    return "\n\n".join(parts)


class BaseGenerator(abc.ABC):
    """Abstract base for LLM generators."""

    @abc.abstractmethod
    def generate(
        self,
        query: str,
        context: list[RetrievedChunk],
        stream: bool = False,
    ) -> str | Iterator[str]:
        """Generate an answer from query + retrieved context.

        Args:
            query: The user's question.
            context: Retrieved chunks providing grounding.
            stream: If True, return an iterator of token chunks.

        Returns:
            Complete answer string, or iterator of token strings if streaming.
        """
        ...


class RAGGenerator:
    """Dispatches to the appropriate provider-specific generator.

    Usage:
        gen = RAGGenerator(provider="openai", model="gpt-4o-mini")
        answer = gen.generate(query="What is RAG?", context=chunks)
    """

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        max_tokens: int = 1024,
        temperature: float = 0.1,
    ) -> None:
        self.provider = provider
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def generate(
        self,
        query: str,
        context: list[RetrievedChunk],
        stream: bool = False,
    ) -> str | Iterator[str]:
        """Generate a grounded answer."""
        context_text = format_context(context)
        user_message = RAG_USER_TEMPLATE.format(context=context_text, query=query)

        if self.provider == "openai":
            return self._openai_generate(user_message, stream=stream)
        if self.provider == "anthropic":
            return self._anthropic_generate(user_message, stream=stream)

        raise ValueError(f"Unsupported generation provider: {self.provider}")

    def _openai_generate(
        self,
        user_message: str,
        stream: bool = False,
    ) -> str | Iterator[str]:
        """Generate via OpenAI."""
        from openai import OpenAI

        from rag_platform.config import settings

        client = OpenAI(api_key=settings.openai_api_key)

        if stream:
            return self._openai_stream(client, user_message)

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return response.choices[0].message.content or ""

    def _openai_stream(
        self,
        client: object,
        user_message: str,
    ) -> Iterator[str]:
        """Stream tokens from OpenAI."""
        from openai import OpenAI

        assert isinstance(client, OpenAI)
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stream=True,
        )
        for chunk in response:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content

    def _anthropic_generate(
        self,
        user_message: str,
        stream: bool = False,
    ) -> str | Iterator[str]:
        """Generate via Anthropic."""
        from anthropic import Anthropic

        from rag_platform.config import settings

        client = Anthropic(api_key=settings.anthropic_api_key)

        if stream:
            return self._anthropic_stream(client, user_message)

        response = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=RAG_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
        block = response.content[0]
        if hasattr(block, "text"):
            return str(block.text)
        return str(block)

    def _anthropic_stream(
        self,
        client: object,
        user_message: str,
    ) -> Iterator[str]:
        """Stream tokens from Anthropic."""
        from anthropic import Anthropic

        assert isinstance(client, Anthropic)
        with client.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            system=RAG_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        ) as stream:
            yield from stream.text_stream
