"""Tests for retrieval quality benchmark metrics."""

import pytest

from rag_platform.benchmarks.metrics import (
    dcg_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    recall_at_k,
)
from rag_platform.benchmarks.runner import BenchmarkReport, QueryResult, evaluate_retrieval


@pytest.mark.unit
class TestRecallAtK:
    """Test Recall@k metric."""

    def test_perfect_recall(self) -> None:
        """All relevant docs found in top-k."""
        result = recall_at_k(["a", "b", "c"], {"a", "b"}, k=3)
        assert result == 1.0

    def test_partial_recall(self) -> None:
        """Only some relevant docs found."""
        result = recall_at_k(["a", "x", "y"], {"a", "b"}, k=3)
        assert result == 0.5

    def test_zero_recall(self) -> None:
        """No relevant docs found."""
        result = recall_at_k(["x", "y", "z"], {"a", "b"}, k=3)
        assert result == 0.0

    def test_k_cutoff(self) -> None:
        """Relevant doc exists but outside top-k."""
        result = recall_at_k(["x", "y", "a"], {"a"}, k=2)
        assert result == 0.0

    def test_empty_relevant_set(self) -> None:
        """No relevant docs = trivially perfect recall."""
        result = recall_at_k(["a", "b"], set(), k=5)
        assert result == 1.0


@pytest.mark.unit
class TestMRR:
    """Test Mean Reciprocal Rank metric."""

    def test_relevant_at_rank_1(self) -> None:
        result = mean_reciprocal_rank(["a", "b", "c"], {"a"})
        assert result == 1.0

    def test_relevant_at_rank_2(self) -> None:
        result = mean_reciprocal_rank(["x", "a", "b"], {"a"})
        assert result == 0.5

    def test_relevant_at_rank_3(self) -> None:
        result = mean_reciprocal_rank(["x", "y", "a"], {"a"})
        assert result == pytest.approx(1 / 3)

    def test_no_relevant_found(self) -> None:
        result = mean_reciprocal_rank(["x", "y", "z"], {"a"})
        assert result == 0.0

    def test_multiple_relevant_returns_first(self) -> None:
        """MRR uses the rank of the FIRST relevant result."""
        result = mean_reciprocal_rank(["x", "a", "b"], {"a", "b"})
        assert result == 0.5


@pytest.mark.unit
class TestNDCG:
    """Test nDCG@k metric."""

    def test_perfect_ranking(self) -> None:
        """Docs in optimal order should give nDCG = 1.0."""
        scores = {"a": 3.0, "b": 2.0, "c": 1.0}
        result = ndcg_at_k(["a", "b", "c"], scores, k=3)
        assert result == pytest.approx(1.0)

    def test_reversed_ranking(self) -> None:
        """Worst-case order should give nDCG < 1.0."""
        scores = {"a": 3.0, "b": 2.0, "c": 1.0}
        result = ndcg_at_k(["c", "b", "a"], scores, k=3)
        assert result < 1.0
        assert result > 0.0

    def test_no_relevant_docs(self) -> None:
        """All retrieved docs have zero relevance."""
        scores = {"a": 3.0}
        result = ndcg_at_k(["x", "y", "z"], scores, k=3)
        assert result == 0.0

    def test_empty_scores(self) -> None:
        result = ndcg_at_k(["a", "b"], {}, k=2)
        assert result == 0.0

    def test_dcg_manual_calculation(self) -> None:
        """Verify DCG matches manual calculation."""
        import math

        scores = {"a": 3.0, "b": 1.0}
        result = dcg_at_k(["a", "b"], scores, k=2)
        expected = 3.0 / math.log2(2) + 1.0 / math.log2(3)
        assert result == pytest.approx(expected)


@pytest.mark.unit
class TestBenchmarkReport:
    """Test BenchmarkReport aggregation."""

    def test_empty_report(self) -> None:
        report = BenchmarkReport()
        summary = report.summary()
        assert summary["num_queries"] == 0
        assert summary["mrr"] == 0.0

    def test_single_query_report(self) -> None:
        report = BenchmarkReport(
            query_results=[
                QueryResult(
                    query="test",
                    recall_at_5=1.0,
                    recall_at_10=1.0,
                    mrr=1.0,
                    ndcg_at_5=0.8,
                    ndcg_at_10=0.9,
                ),
            ]
        )
        summary = report.summary()
        assert summary["num_queries"] == 1
        assert summary["recall@5"] == 1.0
        assert summary["ndcg@5"] == 0.8

    def test_averaged_across_queries(self) -> None:
        report = BenchmarkReport(
            query_results=[
                QueryResult("q1", 1.0, 1.0, 1.0, 1.0, 1.0),
                QueryResult("q2", 0.0, 0.5, 0.5, 0.0, 0.5),
            ]
        )
        assert report.avg_recall_at_5 == pytest.approx(0.5)
        assert report.avg_mrr == pytest.approx(0.75)


@pytest.mark.unit
class TestEvaluateRetrieval:
    """Test the benchmark evaluation runner."""

    def test_perfect_retrieval(self) -> None:
        """Retriever that always returns the right answer."""
        queries = [
            {"query": "what is RAG?", "relevant_ids": ["doc1"]},
            {"query": "how does BM25 work?", "relevant_ids": ["doc2"]},
        ]

        def perfect_retriever(query: str, top_k: int) -> list[str]:
            if "RAG" in query:
                return ["doc1", "doc3"]
            return ["doc2", "doc4"]

        report = evaluate_retrieval(queries, perfect_retriever)
        assert report.avg_recall_at_5 == 1.0
        assert report.avg_mrr == 1.0

    def test_no_matches(self) -> None:
        """Retriever that never finds the right answer."""
        queries = [
            {"query": "test", "relevant_ids": ["doc1"]},
        ]

        def bad_retriever(query: str, top_k: int) -> list[str]:
            return ["wrong1", "wrong2"]

        report = evaluate_retrieval(queries, bad_retriever)
        assert report.avg_recall_at_5 == 0.0
        assert report.avg_mrr == 0.0
