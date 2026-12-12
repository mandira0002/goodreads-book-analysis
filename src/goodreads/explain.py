"""'Why was this recommended?' explanations.

`signals()` computes the evidence (shared distinctive words, same author, genre,
theme, rating). `rule_based()` turns it into a sentence with no external calls.
`llm_explanation()` asks Claude to write a short, friendlier explanation grounded
in the same evidence and both descriptions. It is used only when an Anthropic API
key is configured.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from .ml import BLURB_WORDS
from .recommender import NO_GENRE

EXTRA_STOP = {"isbn", "edition", "editions", "cover", "alternate", "previously", "published", "paperback",
              "hardcover", "kindle", "copy", "copies", "page", "pages", "listing"}

MODEL = "claude-opus-5-5"
SYSTEM = (
    "You explain book recommendations on a book-discovery website. Given a book the reader liked, a "
    "recommended book, both descriptions and the similarity evidence, write 2 short sentences (under 60 "
    "words total) on why the reader might enjoy the recommendation: shared themes, tone, setting or "
    "audience. Use only facts present in the input, don't reveal plot twists, and don't invent details. "
    "Plain text, no lists, no preamble."
)


class SharedTerms:
    """Finds the distinctive words two book descriptions have in common."""

    def __init__(self, books: pd.DataFrame):
        self.books = books.reset_index(drop=True)
        stop = sorted(ENGLISH_STOP_WORDS | BLURB_WORDS | EXTRA_STOP)
        self.vectorizer = TfidfVectorizer(stop_words=stop, min_df=2, max_df=0.2,
                                          token_pattern=r"(?u)\b[a-zA-Z]{4,}\b")
        self.matrix = self.vectorizer.fit_transform(
            self.books["title"].fillna("") + ". " + self.books["description"].fillna("")
        )
        self.vocab = np.array(self.vectorizer.get_feature_names_out())

    def between(self, i: int, j: int, n: int = 4) -> list[str]:
        overlap = self.matrix[i].multiply(self.matrix[j]).toarray().ravel()
        top = np.argsort(-overlap)[:n]
        return [str(self.vocab[t]) for t in top if overlap[t] > 0]


def signals(books: pd.DataFrame, terms: SharedTerms, src: int, tgt: int) -> dict:
    a, b = books.iloc[src], books.iloc[tgt]
    return {
        "shared_words": terms.between(src, tgt),
        "same_author": a["author_name"] == b["author_name"],
        "same_genre": a["category"] == b["category"] and a["category"] != NO_GENRE,
        "genre": b["category"] if b["category"] != NO_GENRE else None,
        "same_theme": "topic" in books and pd.notna(a.get("topic")) and a.get("topic") == b.get("topic"),
        "rating": float(b["rating"]),
        "rating_diff": float(b["rating"] - a["rating"]),
    }


def rule_based(sig: dict, liked_title: str) -> str:
    reasons = []
    if sig["same_author"]:
        reasons.append("it's by the same author")
    if sig["same_genre"]:
        reasons.append(f"it's also a {sig['genre']} pick")
    if sig["shared_words"]:
        reasons.append("both descriptions talk about " + ", ".join(sig["shared_words"]))
    if sig["same_theme"]:
        reasons.append("it sits in the same discovered theme")
    if not reasons:
        reasons.append("its description is close in overall meaning")
    rating = f"Readers rate it {sig['rating']:.2f}"
    if abs(sig["rating_diff"]) >= 0.05:
        direction = "higher" if sig["rating_diff"] > 0 else "lower"
        rating += f", {abs(sig['rating_diff']):.2f} {direction} than {liked_title}"
    return f"Because {'; '.join(reasons)}. {rating}."


def llm_available() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def llm_explanation(liked: pd.Series, rec: pd.Series, sig: dict, client=None) -> str | None:
    """Ask Claude for a short explanation. Returns None if the call fails or is declined."""
    import anthropic

    client = client or anthropic.Anthropic()
    evidence = {k: v for k, v in sig.items() if k != "rating_diff"}
    prompt = (
        f"<liked_book>\nTitle: {liked['title']}\nAuthor: {liked['author_name']}\n"
        f"Description: {str(liked['description'])[:1500]}\n</liked_book>\n\n"
        f"<recommended_book>\nTitle: {rec['title']}\nAuthor: {rec['author_name']}\n"
        f"Description: {str(rec['description'])[:1500]}\n</recommended_book>\n\n"
        f"<evidence>{evidence}</evidence>"
    )
    try:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=2000,
            system=SYSTEM,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": prompt}],
        )
    except anthropic.RateLimitError:
        return None
    except anthropic.APIStatusError:
        return None
    except anthropic.APIConnectionError:
        return None
    if response.stop_reason == "refusal":
        return None
    text = " ".join(b.text for b in response.content if b.type == "text").strip()
    return text or None
