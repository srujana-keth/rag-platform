"""HyDE -- Hypothetical Document Embeddings for query expansion.

Problem: Users ask questions, but documents contain statements.
  Query:    "What causes memory leaks in Python?"
  Document: "Circular references prevent garbage collection..."

The query embedding and document embedding are in different semantic
spaces. HyDE bridges this gap by:
  1. Use an LLM to generate a hypothetical answer to the query
  2. Embed the hypothetical answer (not the original query)
  3. Search with this "answer-like" vector

The hypothetical answer doesn't need to be factually correct --
it just needs to be in the same semantic space as real answers.

Reference: Gao et al., "Precise Zero-Shot Dense Retrieval without
Relevance Labels" (2022). https://arxiv.org/abs/2212.10496
"""

from __future__ import annotations

from rag_platform.config import settings

HYDE_PROMPT = """\
Given the following question, write a short paragraph that could be \
a passage from a document answering this question. \
Do not include any preamble or explanation -- just write the passage.

Question: {query}

Passage:"""


class HyDEExpander:
    """Expands a query into a hypothetical document using an LLM.

    This hypothetical document is then embedded and used for retrieval
    instead of the raw query, improving semantic match quality.
    """

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
    ) -> None:
        self.provider = provider or settings.generation_provider
        self.model = model or settings.generation_model

    def expand(self, query: str) -> str:
        """Generate a hypothetical document for the query.

        Args:
            query: The user's search query.

        Returns:
            A hypothetical passage that answers the query.
        """
        prompt = HYDE_PROMPT.format(query=query)

        if self.provider == "openai":
            return self._call_openai(prompt)
        if self.provider == "anthropic":
            return self._call_anthropic(prompt)

        raise ValueError(f"Unsupported HyDE provider: {self.provider}")

    def _call_openai(self, prompt: str) -> str:
        """Generate hypothetical document via OpenAI."""
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError(
                "HyDE with OpenAI requires: pip install rag-platform[generation]"
            ) from e

        client = OpenAI(api_key=settings.openai_api_key)
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.7,
        )
        return response.choices[0].message.content or ""

    def _call_anthropic(self, prompt: str) -> str:
        """Generate hypothetical document via Anthropic."""
        try:
            from anthropic import Anthropic
        except ImportError as e:
            raise ImportError(
                "HyDE with Anthropic requires: pip install rag-platform[generation]"
            ) from e

        client = Anthropic(api_key=settings.anthropic_api_key)
        response = client.messages.create(
            model=self.model,
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        block = response.content[0]
        if hasattr(block, "text"):
            return str(block.text)
        return str(block)
