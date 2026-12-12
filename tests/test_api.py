import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import main as api


@pytest.fixture(scope="module")
def client():
    # Use a fake query encoder so tests don't download the embedding model.
    rng = np.random.default_rng(0)
    real = api.E.embed_query
    api.E.embed_query = lambda q, key=None: (v := rng.normal(size=384).astype(np.float32)) / np.linalg.norm(v)
    with TestClient(api.app) as c:
        yield c
    api.E.embed_query = real


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["books"] > 400


def test_books_filter_and_search(client):
    rows = client.get("/books", params={"q": "tolkien", "limit": 50}).json()
    assert rows and all("tolkien" in (r["title"] + r["author_name"]).lower() for r in rows)
    rows = client.get("/books", params={"category": "horror", "min_rating": 4}).json()
    assert all(r["category"] == "Horror" and r["rating"] >= 4 for r in rows)


@pytest.mark.parametrize("method", ["semantic", "keyword"])
def test_recommend(client, method):
    rows = client.get("/recommend", params={
        "title": "The Hunger Games (The Hunger Games, #1)", "k": 3, "method": method,
    }).json()
    assert len(rows) == 3
    assert any("Catching Fire" in r["title"] or "Mockingjay" in r["title"] for r in rows)


def test_recommend_unknown_title_is_404(client):
    assert client.get("/recommend", params={"title": "Not a real book"}).status_code == 404


def test_search_keyword(client):
    rows = client.get("/search", params={"q": "detective murder", "method": "keyword", "k": 5}).json()
    assert len(rows) == 5 and all("score" in r for r in rows)


def test_validation_errors(client):
    assert client.get("/search", params={"q": "x"}).status_code == 422
    assert client.get("/recommend", params={"title": "x", "k": 999}).status_code == 422


def test_category_stats_from_sql_view(client):
    rows = client.get("/stats/categories").json()
    assert {"category", "books", "avg_rating"} <= rows[0].keys()
