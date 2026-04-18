"""Document chunking strategies.

Chunking is the most underrated part of RAG. The chunk size and
strategy directly control retrieval quality:
  - Too small: chunks lack context, retriever finds fragments
  - Too large: chunks dilute the signal, embedding quality drops
  - Wrong boundaries: sentences get split mid-thought

We implement recursive character splitting (the LangChain default)
as the baseline, with clean abstractions for adding semantic chunking later.

Recursive splitting works by:
  1. Try to split on double newlines (paragraph boundaries)
  2. If chunks are still too big, split on single newlines
  3. If still too big, split on sentences (periods)
  4. Last resort: split on spaces (word boundaries)

This preserves natural text structure as much as possible.
"""

from __future__ import annotations

import abc
import re

from rag_platform.models import Chunk, Document


class BaseChunker(abc.ABC):
    """Abstract base class for chunking strategies."""

    @abc.abstractmethod
    def chunk(self, document: Document) -> list[Chunk]:
        """Split a document into chunks.

        Args:
            document: The document to chunk.

        Returns:
            List of Chunk objects, each linked to the document.
        """
        ...


class RecursiveChunker(BaseChunker):
    """Recursive character text splitter.

    Tries to split on natural boundaries (paragraphs, then sentences,
    then words) while keeping chunks within the size limit.

    Args:
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Number of characters to overlap between consecutive
                      chunks. Overlap helps the retriever when relevant
                      information spans a chunk boundary.
        separators: Ordered list of separators to try. First match wins.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        separators: list[str] | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " "]

    def chunk(self, document: Document) -> list[Chunk]:
        """Split a document into overlapping chunks."""
        text = document.content.strip()
        if not text:
            return []

        raw_chunks = self._split_text(text)

        return [
            Chunk(
                document_id=document.id,
                content=chunk_text,
                index=i,
                metadata={**document.metadata},
            )
            for i, chunk_text in enumerate(raw_chunks)
            if chunk_text.strip()  # skip empty chunks
        ]

    def _split_text(self, text: str) -> list[str]:
        """Recursively split text using the separator hierarchy."""
        # If the text fits in one chunk, return it
        if len(text) <= self.chunk_size:
            return [text]

        # Find the best separator for this text
        separator = self._find_best_separator(text)

        # Split on the separator
        if separator:
            pieces = text.split(separator)
        else:
            # Last resort: split on character boundary
            pieces = [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]
            return pieces

        # Merge pieces into chunks that fit within chunk_size
        return self._merge_pieces(pieces, separator)

    def _find_best_separator(self, text: str) -> str | None:
        """Find the first separator that actually appears in the text."""
        for sep in self.separators:
            if sep in text:
                return sep
        return None

    def _merge_pieces(self, pieces: list[str], separator: str) -> list[str]:
        """Merge small pieces into chunks up to chunk_size, with overlap.

        The overlap is achieved by keeping the last `chunk_overlap`
        characters of the previous chunk and prepending them to the
        next chunk.
        """
        chunks: list[str] = []
        current = ""

        for piece in pieces:
            candidate = current + separator + piece if current else piece

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current.strip())
                    # Carry overlap into the next chunk
                    if self.chunk_overlap > 0 and len(current) > self.chunk_overlap:
                        overlap_text = current[-self.chunk_overlap :]
                        # Find a clean word boundary in the overlap
                        space_idx = overlap_text.find(" ")
                        if space_idx > 0:
                            overlap_text = overlap_text[space_idx + 1 :]
                        current = overlap_text + separator + piece
                    else:
                        current = piece
                else:
                    # Single piece is bigger than chunk_size — force split
                    sub_chunks = self._force_split(piece)
                    chunks.extend(sub_chunks[:-1])
                    current = sub_chunks[-1] if sub_chunks else ""

        if current.strip():
            chunks.append(current.strip())

        return chunks

    def _force_split(self, text: str) -> list[str]:
        """Split text that exceeds chunk_size with no suitable separator.

        Tries to split on word boundaries to avoid cutting words.
        """
        chunks: list[str] = []
        while len(text) > self.chunk_size:
            # Find the last space within chunk_size
            split_at = text.rfind(" ", 0, self.chunk_size)
            if split_at == -1:
                split_at = self.chunk_size  # no space found, hard cut

            chunks.append(text[:split_at].strip())
            text = text[split_at:].strip()

        if text:
            chunks.append(text)
        return chunks


class SentenceChunker(BaseChunker):
    """Sentence-based chunker — splits on sentence boundaries.

    Groups complete sentences into chunks up to chunk_size.
    Better than recursive for prose-heavy documents (articles, docs).
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 1) -> None:
        """Args:
        chunk_size: Max characters per chunk.
        chunk_overlap: Number of sentences to overlap.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, document: Document) -> list[Chunk]:
        text = document.content.strip()
        if not text:
            return []

        sentences = self._split_sentences(text)
        raw_chunks = self._group_sentences(sentences)

        return [
            Chunk(
                document_id=document.id,
                content=chunk_text,
                index=i,
                metadata={**document.metadata},
            )
            for i, chunk_text in enumerate(raw_chunks)
            if chunk_text.strip()
        ]

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences using regex."""
        # Split on period, exclamation, or question mark followed by space
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    def _group_sentences(self, sentences: list[str]) -> list[str]:
        """Group sentences into chunks respecting chunk_size."""
        chunks: list[str] = []
        current_sentences: list[str] = []
        current_len = 0

        for sentence in sentences:
            if current_len + len(sentence) + 1 > self.chunk_size and current_sentences:
                chunks.append(" ".join(current_sentences))
                # Keep overlap sentences
                overlap = current_sentences[-self.chunk_overlap :] if self.chunk_overlap > 0 else []
                current_sentences = list(overlap)
                current_len = sum(len(s) + 1 for s in current_sentences)

            current_sentences.append(sentence)
            current_len += len(sentence) + 1

        if current_sentences:
            chunks.append(" ".join(current_sentences))

        return chunks
