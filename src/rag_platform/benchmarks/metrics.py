"""Information retrieval quality metrics.

These are the standard metrics used to evaluate retrieval systems.
They measure different aspects of retrieval quality:

- **Recall@k**: "Did we find the relevant documents?"
  Fraction of relevant documents that appear in the top-k results.
  High recall = low miss rate.

- **MRR (Mean Reciprocal Rank)**: "How quickly did we find the first relevant result?"
  1/rank of the first relevant result, averaged across queries.
  MRR=1.0 means the relevant doc is always rank 1.

- **nDCG@k (Normalized Discounted Cumulative Gain)**: "Are relevant docs ranked higher?"
  Accounts for graded relevance (not just binary) and penalizes
  relevant documents appearing lower in the ranking.
  nDCG=1.0 means perfect ranking.

Usage:
    from rag_platform.benchmarks.metrics import recall_at_k, ndcg_at_k, mrr

    # retrieved_ids: what the system returned (ordered)
    # relevant_ids: ground truth (the correct answers)
    r = recall_at_k(retrieved_ids=["a","b","c"], relevant_ids={"a","c"}, k=3)
    # r = 1.0 (found both relevant docs in top 3)
"""

from __future__ import annotations

import math


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int = 10,
) -> float:
    """Compute Recall@k.

    Args:
        retrieved_ids: Ordered list of retrieved document IDs.
        relevant_ids: Set of ground-truth relevant document IDs.
        k: Cutoff rank.

    Returns:
        Fraction of relevant documents found in top-k (0.0 to 1.0).
    """
    if not relevant_ids:
        return 1.0  # no relevant docs = trivially perfect recall

    top_k = set(retrieved_ids[:k])
    found = top_k & relevant_ids
    return len(found) / len(relevant_ids)


def mean_reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: set[str],
) -> float:
    """Compute Reciprocal Rank for a single query.

    Returns 1/rank of the first relevant result, or 0.0 if none found.

    To compute MRR across multiple queries, average the per-query RR values.
    """
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def dcg_at_k(
    retrieved_ids: list[str],
    relevance_scores: dict[str, float],
    k: int = 10,
) -> float:
    """Compute Discounted Cumulative Gain at rank k.

    Args:
        retrieved_ids: Ordered list of retrieved document IDs.
        relevance_scores: Map from doc ID to relevance grade (e.g., 0, 1, 2, 3).
        k: Cutoff rank.

    Returns:
        DCG value (higher = better ranking).
    """
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        rel = relevance_scores.get(doc_id, 0.0)
        dcg += rel / math.log2(rank + 1)
    return dcg


def ndcg_at_k(
    retrieved_ids: list[str],
    relevance_scores: dict[str, float],
    k: int = 10,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at rank k.

    nDCG normalizes DCG by the ideal DCG (perfect ranking), giving
    a score between 0.0 and 1.0.

    Args:
        retrieved_ids: Ordered list of retrieved document IDs.
        relevance_scores: Map from doc ID to relevance grade.
        k: Cutoff rank.

    Returns:
        nDCG value (0.0 to 1.0, where 1.0 = perfect ranking).
    """
    actual_dcg = dcg_at_k(retrieved_ids, relevance_scores, k)

    # Ideal DCG: sort by relevance score descending
    ideal_order = sorted(relevance_scores, key=lambda d: relevance_scores[d], reverse=True)
    ideal_dcg = dcg_at_k(ideal_order, relevance_scores, k)

    if ideal_dcg == 0.0:
        return 0.0

    return actual_dcg / ideal_dcg
