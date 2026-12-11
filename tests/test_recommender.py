import pandas as pd
import pytest

from goodreads.recommender import BookRecommender


@pytest.fixture
def rec():
    books = pd.DataFrame({
        "title": ["Dragon Fire", "Dragon Ice", "Murder at Noon", "Murder at Dawn", "Cooking Basics"],
        "description": [
            "A young dragon rider fights an ancient dragon empire with magic.",
            "The dragon rider returns to fight the ice dragon empire with magic.",
            "A detective investigates a murder in a small village.",
            "The detective investigates another murder in the village at dawn.",
            "Simple recipes for cooking at home.",
        ],
        "author_name": ["A", "A", "B", "C", "D"],
        "category": ["Fantasy", "Fantasy", "Mystery", "Mystery", "List Import"],
        "rating": [4.0, 4.5, 3.8, 4.2, 3.5],
    })
    return BookRecommender(books)


def test_recommend_returns_most_similar_book_first(rec):
    out = rec.recommend("Dragon Fire", k=2)
    assert out.iloc[0]["title"] == "Dragon Ice"
    assert "Dragon Fire" not in out["title"].tolist()


def test_title_lookup_is_case_insensitive(rec):
    assert rec.recommend("murder at noon", k=1).iloc[0]["title"] == "Murder at Dawn"


def test_unknown_title_raises(rec):
    with pytest.raises(KeyError):
        rec.recommend("Nope")


def test_search_finds_matching_text(rec):
    assert rec.search("detective murder", k=2)["title"].tolist()[0].startswith("Murder")


def test_quality_weight_one_ranks_by_rating(rec):
    out = rec.search("anything", k=5, quality_weight=1.0)
    assert out["rating"].tolist() == sorted(out["rating"], reverse=True)


def test_embedding_mode_uses_given_vectors_and_query_encoder():
    import numpy as np

    books = pd.DataFrame({
        "title": ["Space", "Stars", "Cake"],
        "description": ["", "", ""],
        "author_name": ["A", "B", "C"],
        "category": ["List Import"] * 3,
        "rating": [4.0, 4.0, 4.0],
    })
    vectors = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    rec = BookRecommender(books, vectors=vectors, embed_query=lambda q: np.array([0.0, 1.0]))

    assert rec.method == "embeddings"
    assert rec.recommend("Space", k=1).iloc[0]["title"] == "Stars"
    assert rec.search("dessert", k=1).iloc[0]["title"] == "Cake"
