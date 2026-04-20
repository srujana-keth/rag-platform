"""Benchmark runner for evaluating retrieval quality.

Runs a retrieval system against a golden dataset and computes
nDCG@k, Recall@k, and MRR metrics. Outputs a structured report.

Golden dataset format (YAML):
    queries:
      - query: "What is RAG?"
        relevant_ids: ["doc1_chunk3", "doc1_chunk4"]
        relevance_scores:  # optional, for nDCG
          doc1_chunk3: 3
          doc1_chunk4: 2
          doc2_chunk1: 1
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from rag_platform.benchmarks.metrics import mean_reciprocal_rank, ndcg_at_k, recall_at_k


@dataclass
class QueryResult:
    """Result for a single benchmark query."""

    query: str
    recall_at_5: float
    recall_at_10: float
    mrr: float
    ndcg_at_5: float
    ndcg_at_10: float


@dataclass
class BenchmarkReport:
    """Aggregated benchmark results across all queries."""

    query_results: list[QueryResult] = field(default_factory=list)

    @property
    def avg_recall_at_5(self) -> float:
        if not self.query_results:
            return 0.0
        return sum(r.recall_at_5 for r in self.query_results) / len(self.query_results)

    @property
    def avg_recall_at_10(self) -> float:
        if not self.query_results:
            return 0.0
        return sum(r.recall_at_10 for r in self.query_results) / len(self.query_results)

    @property
    def avg_mrr(self) -> float:
        if not self.query_results:
            return 0.0
        return sum(r.mrr for r in self.query_results) / len(self.query_results)

    @property
    def avg_ndcg_at_5(self) -> float:
        if not self.query_results:
            return 0.0
        return sum(r.ndcg_at_5 for r in self.query_results) / len(self.query_results)

    @property
    def avg_ndcg_at_10(self) -> float:
        if not self.query_results:
            return 0.0
        return sum(r.ndcg_at_10 for r in self.query_results) / len(self.query_results)

    def summary(self) -> dict[str, float]:
        """Return a summary dict of average metrics."""
        return {
            "recall@5": round(self.avg_recall_at_5, 4),
            "recall@10": round(self.avg_recall_at_10, 4),
            "mrr": round(self.avg_mrr, 4),
            "ndcg@5": round(self.avg_ndcg_at_5, 4),
            "ndcg@10": round(self.avg_ndcg_at_10, 4),
            "num_queries": len(self.query_results),
        }


def evaluate_retrieval(
    queries: list[dict[str, Any]],
    retrieve_fn: Callable[[str, int], list[str]],
    ks: tuple[int, ...] = (5, 10),
) -> BenchmarkReport:
    """Run benchmark evaluation on a set of queries.

    Args:
        queries: List of query dicts with keys:
            - query (str): The search query
            - relevant_ids (list[str]): Ground-truth relevant IDs
            - relevance_scores (dict[str, float]): Optional graded relevance
        retrieve_fn: Callable(query, top_k) -> ordered list of retrieved chunk IDs.
        ks: Rank cutoffs to evaluate.

    Returns:
        BenchmarkReport with per-query and aggregate metrics.
    """
    report = BenchmarkReport()
    max_k = max(ks)

    for q in queries:
        query_text: str = q["query"]
        relevant_ids: list[str] = q.get("relevant_ids", [])
        relevant: set[str] = set(relevant_ids)
        scores: dict[str, float] = q.get("relevance_scores", {})

        # If no graded scores, use binary (1.0 for relevant)
        if not scores:
            scores = {rid: 1.0 for rid in relevant}

        retrieved = retrieve_fn(query_text, max_k)

        result = QueryResult(
            query=query_text,
            recall_at_5=recall_at_k(retrieved, relevant, k=5),
            recall_at_10=recall_at_k(retrieved, relevant, k=10),
            mrr=mean_reciprocal_rank(retrieved, relevant),
            ndcg_at_5=ndcg_at_k(retrieved, scores, k=5),
            ndcg_at_10=ndcg_at_k(retrieved, scores, k=10),
        )
        report.query_results.append(result)

    return report
