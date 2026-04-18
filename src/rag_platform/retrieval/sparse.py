"""BM25 sparse retrieval.

BM25 (Best Match 25) is a bag-of-words ranking function. It scores
documents based on exact term frequency, adjusted for document length.

Strengths: exact keyword matching ("error XY-123" finds "error XY-123")
Weaknesses: no semantic understanding ("dog" won't find "puppy")

This is the perfect complement to dense retrieval. Together they
cover both semantic and lexical matching.

Implementation note:
  We keep the BM25 index in memory. For a production system with
  millions of chunks, you'd use Elasticsearch or Qdrant's built-in
  sparse vectors. For our benchmarking purposes, in-memory BM25
  is simple and sufficient.
"""

from __future__ import annotations

from rank_bm25 import BM25Okapi

from rag_platform.models import Chunk, RetrievedChunk


class BM25Retriever:
    """In-memory BM25 retriever over a collection of chunks.

    Build the index once with `index_chunks()`, then search many times.
    The index must be rebuilt if chunks change.
    """

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._index: BM25Okapi | None = None

    @property
    def is_indexed(self) -> bool:
        """Whether the index has been built."""
        return self._index is not None

    def index_chunks(self, chunks: list[Chunk]) -> int:
        """Build the BM25 index from a list of chunks.

        Tokenizes each chunk's content into words (simple whitespace split).
        BM25 uses word frequency and document length for scoring.

        Args:
            chunks: Chunks to index.

        Returns:
            Number of chunks indexed.
        """
        if not chunks:
            return 0

        self._chunks = list(chunks)

        # Tokenize: lowercase and split on whitespace
        # A production system would use a proper tokenizer (spaCy, nltk)
        # but simple splitting works well enough for English text.
        tokenized = [chunk.content.lower().split() for chunk in chunks]

        self._index = BM25Okapi(tokenized)
        return len(chunks)

    def search(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        """Search using BM25 scoring.

        Args:
            query: The search query.
            top_k: Number of top results to return.

        Returns:
            List of RetrievedChunk sorted by BM25 score (highest first).
        """
        if not self._index or not self._chunks:
            return []

        # Tokenize the query the same way we tokenized documents
        query_tokens = query.lower().split()

        # Get BM25 scores for all documents
        scores = self._index.get_scores(query_tokens)

        # Get top-k indices sorted by score (descending)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results: list[RetrievedChunk] = []
        for idx in top_indices:
            if scores[idx] > 0:  # skip zero-score results
                results.append(
                    RetrievedChunk(
                        chunk=self._chunks[idx],
                        score=float(scores[idx]),
                        source="bm25",
                    )
                )

        return results
