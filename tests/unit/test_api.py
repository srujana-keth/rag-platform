"""Tests for the FastAPI application layer."""

import pytest
from fastapi.testclient import TestClient

from rag_platform.api import app


@pytest.mark.unit
class TestAPIEndpoints:
    """Test API routes and middleware."""

    def setup_method(self) -> None:
        self.client = TestClient(app)

    def test_health_endpoint(self) -> None:
        response = self.client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    def test_ingest_empty_content_returns_400(self) -> None:
        response = self.client.post(
            "/v1/ingest",
            json={"content": "   ", "metadata": {}},
        )
        assert response.status_code == 400
        assert "empty" in response.json()["detail"].lower()

    def test_ingest_missing_content_returns_422(self) -> None:
        response = self.client.post("/v1/ingest", json={"metadata": {}})
        assert response.status_code == 422

    def test_query_missing_query_returns_422(self) -> None:
        response = self.client.post("/v1/query", json={})
        assert response.status_code == 422

    def test_query_invalid_top_k_returns_422(self) -> None:
        response = self.client.post(
            "/v1/query",
            json={"query": "test", "top_k": 0},
        )
        assert response.status_code == 422

    def test_stream_endpoint_exists(self) -> None:
        """Verify the streaming endpoint is registered."""
        routes = [r.path for r in app.routes]  # type: ignore[union-attr]
        assert "/v1/query/stream" in routes

    def test_openapi_schema_loads(self) -> None:
        """OpenAPI schema should generate without errors."""
        response = self.client.get("/openapi.json")
        assert response.status_code == 200
        schema = response.json()
        assert "/v1/ingest" in schema["paths"]
        assert "/v1/query" in schema["paths"]
        assert "/v1/query/stream" in schema["paths"]
