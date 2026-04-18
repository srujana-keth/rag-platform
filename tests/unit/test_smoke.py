"""Smoke test — proves the package imports and API starts."""

import pytest
from fastapi.testclient import TestClient


@pytest.mark.unit
def test_package_imports() -> None:
    import rag_platform

    assert rag_platform.__version__ == "0.1.0"


@pytest.mark.unit
def test_health_endpoint() -> None:
    from rag_platform.api import app

    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
