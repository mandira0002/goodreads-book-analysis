from types import SimpleNamespace

import pandas as pd
import pytest

from goodreads import explain as X
from goodreads import insights as I


@pytest.fixture
def books():
    rows = []
    for cat, rating, ratings, votes in [("Horror", 3.7, 90_000, 500), ("Memoir", 4.3, 2_000, 900),
                                        ("Romance", 4.0, 40_000, 2_000)]:
        for k in range(3):
            rows.append({
                "title": f"{cat} {k}", "author_name": f"A{k}", "category": cat, "rating": rating + k * 0.01,
                "ratings": ratings + k, "votes": votes + k, "pages": 200 + 120 * k,
                "description": f"{cat.lower()} story about grief and courage number {k}",
                "sentiment": ["Positive", "Neutral", "Negative"][k], "book_url": f"/{cat}{k}",
            })
    rows.append({"title": "Classic", "author_name": "Old", "category": "List Import", "rating": 4.2,
                 "ratings": 1_000_000, "votes": 0, "pages": 300, "description": "classic",
                 "sentiment": "Neutral", "book_url": "/c"})
    return pd.DataFrame(rows)


def test_opportunity_ranks_loved_niche_first(books):
    card = I.category_scorecard(books)
    assert card.index[0] == "Memoir" and card.index[-1] == "Horror"
    assert "List Import" not in card.index


def test_findings_mention_real_numbers(books):
    text = " ".join(I.headline_findings(books))
    assert "Memoir" in text and "Horror" in text and "Romance" in text


def test_rule_based_explanation():
    sig = {"shared_words": ["grief", "courage"], "same_author": True, "same_genre": True, "genre": "Memoir",
           "same_theme": False, "rating": 4.3, "rating_diff": 0.2}
    text = X.rule_based(sig, "Liked Book")
    assert "same author" in text and "grief, courage" in text and "0.20 higher than Liked Book" in text


class FakeMessages:
    def __init__(self, response):
        self.response, self.calls = response, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def _client(response):
    return SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(response)))


def _row(title):
    return pd.Series({"title": title, "author_name": "A", "description": "d"})


def test_llm_explanation_uses_text_and_fallbacks():
    response = SimpleNamespace(stop_reason="end_turn", content=[
        SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text="You'll love it."),
    ])
    client = _client(response)
    sig = {"shared_words": [], "same_author": False, "rating": 4.0, "rating_diff": 0.0}
    assert X.llm_explanation(_row("A"), _row("B"), sig, client=client) == "You'll love it."
    call = client.beta.messages.calls[0]
    assert call["model"] == X.MODEL and call["fallbacks"] == "default"


def test_llm_explanation_handles_refusal():
    client = _client(SimpleNamespace(stop_reason="refusal", content=[]))
    sig = {"shared_words": [], "same_author": False, "rating": 4.0, "rating_diff": 0.0}
    assert X.llm_explanation(_row("A"), _row("B"), sig, client=client) is None
