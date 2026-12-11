"""Content-based book recommender.

Each book is represented either by a TF-IDF vector of its title and description
(keyword matching) or by a sentence embedding (meaning matching). Similarity between two books blends:

* text similarity (cosine of TF-IDF vectors)
* a bonus for sharing an author
* a bonus for sharing a Choice Awards genre

and an optional "quality" weight nudges higher-rated books up the list.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

NO_GENRE = "List Import"


@dataclass
class Weights:
    text: float = 0.8
    author: float = 0.1
    genre: float = 0.1


class BookRecommender:
    def __init__(
        self,
        books: pd.DataFrame,
        weights: Weights | None = None,
        vectors: np.ndarray | None = None,
        embed_query: Callable[[str], np.ndarray] | None = None,
    ):
        """Pass `vectors` (one unit-length row per book) and `embed_query` to use
        embeddings; leave them out to use TF-IDF."""
        self.books = books.reset_index(drop=True)
        self.weights = weights or Weights()
        self.embed_query = embed_query
        if vectors is not None:
            self.method = "embeddings"
            self.matrix = vectors
        else:
            self.method = "tfidf"
            self.vectorizer = TfidfVectorizer(
                stop_words="english", ngram_range=(1, 2), min_df=2, sublinear_tf=True
            )
            corpus = self.books["title"].fillna("") + ". " + self.books["description"].fillna("")
            self.matrix = self.vectorizer.fit_transform(corpus)
        self.text_sim = cosine_similarity(self.matrix)

        authors = self.books["author_name"].to_numpy()
        self.same_author = (authors[:, None] == authors[None, :]).astype(float)

        genres = self.books["category"].to_numpy()
        has_genre = genres != NO_GENRE
        self.same_genre = (
            (genres[:, None] == genres[None, :]) & has_genre[:, None] & has_genre[None, :]
        ).astype(float)

        rating = self.books["rating"].astype(float)
        span = rating.max() - rating.min()
        if span:
            self.quality = ((rating - rating.min()) / span).fillna(0).to_numpy()
        else:
            self.quality = np.zeros(len(rating))

    # ------------------------------------------------------------------ #
    def index_of(self, title: str) -> int:
        matches = self.books.index[self.books["title"].str.lower() == title.lower()]
        if len(matches) == 0:
            raise KeyError(f"No book titled {title!r}")
        return int(matches[0])

    def similarity_row(self, idx: int) -> np.ndarray:
        w = self.weights
        return (
            w.text * self.text_sim[idx]
            + w.author * self.same_author[idx]
            + w.genre * self.same_genre[idx]
        )

    def _rank(self, scores: np.ndarray, k: int, quality_weight: float, exclude=None):
        """Blend similarity with rating and return the top-k books.

        `exclude` is an index or boolean mask of books to leave out.
        """
        keep = np.ones(len(scores), dtype=bool)
        if exclude is not None:
            keep[exclude] = False
        # rescale so the best match is 1.0; otherwise weak query matches (~0.1)
        # would be swamped by the rating term
        best = scores[keep].max(initial=0.0)
        relevance = scores / best if best > 0 else scores
        final = np.where(keep, (1 - quality_weight) * relevance + quality_weight * self.quality, -np.inf)
        top = np.argsort(-final)[:k]
        result = self.books.iloc[top].copy()
        result["similarity"] = scores[top].round(3)
        result["score"] = final[top].round(3)
        return result

    def recommend(self, title: str, k: int = 5, quality_weight: float = 0.0) -> pd.DataFrame:
        """Books most similar to `title`, optionally favouring higher-rated ones."""
        idx = self.index_of(title)
        # the same book can be nominated in two categories (e.g. Fiction and Audiobook)
        same_book = self.books["title"].str.lower().to_numpy() == title.lower()
        return self._rank(self.similarity_row(idx), k, quality_weight, exclude=same_book)

    def search(self, query: str, k: int = 10, quality_weight: float = 0.0) -> pd.DataFrame:
        """Free-text search, e.g. 'dragons and a reluctant hero'."""
        if self.method == "embeddings":
            if self.embed_query is None:
                raise ValueError("embed_query is required to search with embeddings")
            query_vec = self.embed_query(query).reshape(1, -1)
        else:
            query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix).ravel()
        return self._rank(scores, k, quality_weight)


def genre_precision_at_k(rec: BookRecommender, k: int = 5) -> float:
    """How often the top-k text-only neighbours of a Choice Awards book share its genre.

    Uses text similarity only, so the genre bonus can't leak into the score.
    """
    genres = rec.books["category"].to_numpy()
    labelled = np.flatnonzero(genres != NO_GENRE)
    hits = []
    for idx in labelled:
        sims = rec.text_sim[idx, labelled].copy()
        sims[labelled == idx] = -np.inf
        top = labelled[np.argsort(-sims)[:k]]
        hits.append(np.mean(genres[top] == genres[idx]))
    return float(np.mean(hits))


def random_baseline(rec: BookRecommender) -> float:
    """Expected precision@k if neighbours were picked at random among labelled books."""
    genres = rec.books.loc[rec.books["category"] != NO_GENRE, "category"]
    shares = genres.value_counts(normalize=True)
    n = len(genres)
    counts = shares * n
    return float(((counts - 1) / (n - 1) * shares).sum())
