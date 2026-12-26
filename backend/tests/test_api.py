import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.config import Settings
from app.search import SearchService


@pytest.fixture
def client(store, embedder, chunks, stats):
    # The lifespan hook would load the real models, so the stub service is injected directly.
    app.state.service = SearchService(
        store, embedder, chunks, stats, Settings(top_k=2, fuse_limit=3, candidates=3)
    )
    return TestClient(app)


def test_search_returns_results_with_explanations(client):
    response = client.get("/search", params={"q": "data leakage"})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == len(body["results"]) > 0
    assert body["results"][0]["why"]
    assert body["results"][0]["scores"]["fusion"] >= 0


def test_mode_is_honoured(client):
    body = client.get("/search", params={"q": "data leakage", "mode": "dense"}).json()
    assert "rerank" not in body["results"][0]["scores"]


def test_unknown_mode_is_a_400(client):
    response = client.get("/search", params={"q": "data leakage", "mode": "nope"})
    assert response.status_code == 400
    assert "unknown mode" in response.json()["detail"]


def test_missing_query_is_a_422(client):
    assert client.get("/search").status_code == 422


def test_health_reports_the_collection(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["passages"] == 5
