"""Hybrid retrieval using Reciprocal Rank Fusion (RRF).

Hybrid retrieval combines dense (semantic) and sparse (BM25) results.
The challenge: their scores are on different scales.
  - Dense cosine similarity: 0.0 to 1.0
  - BM25 scores: 0 to ~30+

You can't just add them. Instead, we use Reciprocal Rank Fusion (RRF):

  RRF_score(doc) = sum(1 / (k + rank_i(doc))) for each retriever i

Where rank_i(doc) is the rank of the document in retriever i's results,
and k is a constant (default 60, from the original RRF paper).

Why RRF over other fusion methods?
  - Score-agnostic: works regardless of score scales
  - No tuning needed: k=60 works well across domains
  - Simple to implement and debug
  - Used by Elasticsearch, Qdrant, and most production RAG systems

Example:
  Dense ranks:   [A:1, B:2, C:3, D:4]
  BM25 ranks:    [C:1, A:2, D:3, B:4]

  RRF(A) = 1/(60+1) + 1/(60+2) = 0.0164 + 0.0161 = 0.0325
  RRF(B) = 1/(60+2) + 1/(60+4) = 0.0161 + 0.0156 = 0.0317
  RRF(C) = 1/(60+3) + 1/(60+1) = 0.0159 + 0.0164 = 0.0323
  RRF(D) = 1/(60+4) + 1/(60+3) = 0.0156 + 0.0159 = 0.0315

  Final ranking: A > C > B > D
  (A wins because it ranks well in BOTH retrievers)
"""

from __future__ import annotations

from collections import defaultdict

from rag_platform.models import Chunk, RetrievedChunk
from rag_platform.retrieval.dense import DenseRetriever
from rag_platform.retrieval.sparse import BM25Retriever


def reciprocal_rank_fusion(
    result_lists: list[list[RetrievedChunk]],
    k: int = 60,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked result lists using RRF.

    Args:
        result_lists: List of ranked result lists (one per retriever).
        k: RRF constant. Higher k reduces the influence of top ranks.
           Default 60 is from the original Cormack et al. paper.

    Returns:
        Fused list of RetrievedChunk, sorted by RRF score (highest first).
    """
    # Accumulate RRF scores by chunk ID
    rrf_scores: dict[str, float] = defaultdict(float)
    chunk_map: dict[str, Chunk] = {}

    for result_list in result_lists:
        for rank, result in enumerate(result_list, start=1):
            chunk_id = result.chunk.id
            rrf_scores[chunk_id] += 1.0 / (k + rank)
            chunk_map[chunk_id] = result.chunk

    # Sort by fused score
    sorted_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)

    return [
        RetrievedChunk(
            chunk=chunk_map[cid],
            score=rrf_scores[cid],
            source="hybrid",
        )
        for cid in sorted_ids
    ]


class HybridRetriever:
    """Combines dense and BM25 retrieval with RRF fusion.

    Usage:
        retriever = HybridRetriever(dense, bm25)
        retriever.index(chunks)
        results = retriever.search("What is RAG?", top_k=5)
    """

    def __init__(
        self,
        dense: DenseRetriever,
        sparse: BM25Retriever,
        rrf_k: int = 60,
    ) -> None:
        self.dense = dense
        self.sparse = sparse
        self.rrf_k = rrf_k

    def index(self, chunks: list[Chunk]) -> dict[str, int]:
        """Index chunks in both retrievers.

        Returns:
            Dict with counts: {"dense": N, "bm25": N}
        """
        dense_count = self.dense.index_chunks(chunks)
        bm25_count = self.sparse.index_chunks(chunks)
        return {"dense": dense_count, "bm25": bm25_count}

    def search(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        """Search using both retrievers and fuse results with RRF.

        Each retriever returns top_k * 2 candidates to ensure good
        coverage before fusion narrows down to top_k.
        """
        # Fetch more candidates than needed — fusion will re-rank
        candidate_k = top_k * 2

        dense_results = self.dense.search(query, top_k=candidate_k)
        bm25_results = self.sparse.search(query, top_k=candidate_k)

        # Fuse and truncate
        fused = reciprocal_rank_fusion(
            [dense_results, bm25_results],
            k=self.rrf_k,
        )

        return fused[:top_k]
