"""REST API for the Goodreads book recommender.

Run locally:  uvicorn api.main:app --reload
Docs:         http://localhost:8000/docs
"""

from __future__ import annotations

import os
import sqlite3
import sys
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from goodreads import embeddings as E  # noqa: E402
from goodreads.config import DB_PATH  # noqa: E402
from goodreads.data import load_books  # noqa: E402
from goodreads.recommender import BookRecommender  # noqa: E402


class Method(str, Enum):
    semantic = "semantic"
    keyword = "keyword"


class Book(BaseModel):
    title: str
    author_name: str
    category: str
    rating: float
    ratings: int
    pages: float | None = None
    description: str
    book_url: str
    img_url: str | None = None


class ScoredBook(Book):
    similarity: float
    score: float


class CategoryStats(BaseModel):
    category: str
    books: int
    avg_rating: float
    avg_pages: float | None
    total_votes: int | None


state: dict = {}


def _build(method: Method) -> BookRecommender:
    books = state["books"]
    if method is Method.keyword:
        return BookRecommender(books)
    return BookRecommender(books, vectors=E.load_for(books, E.DEFAULT_MODEL), embed_query=E.embed_query)


def recommender(method: Method) -> BookRecommender:
    if method not in state["recs"]:
        state["recs"][method] = _build(method)
    return state["recs"][method]


@asynccontextmanager
async def lifespan(_: FastAPI):
    books = load_books()
    state["books"] = books.drop_duplicates("title").reset_index(drop=True)
    state["recs"] = {}
    if os.getenv("PRELOAD_MODEL", "0") == "1":
        recommender(Method.semantic).search("warm up")
    yield
    state.clear()


app = FastAPI(
    title="Goodreads Book Recommender API",
    version="1.0.0",
    description="Recommendations, semantic search and statistics over ~500 scraped Goodreads books.",
    lifespan=lifespan,
)


def _records(df) -> list[dict]:
    cols = list(ScoredBook.model_fields) if "score" in df else list(Book.model_fields)
    out = df[cols].astype(object).where(df[cols].notna(), None)
    return out.to_dict(orient="records")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "books": len(state["books"])}


@app.get("/books", response_model=list[Book])
def list_books(
    category: str | None = None,
    min_rating: float = Query(0, ge=0, le=5),
    q: str | None = Query(None, description="case-insensitive title or author contains"),
    limit: int = Query(20, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    df = state["books"]
    df = df[df["rating"] >= min_rating]
    if category:
        df = df[df["category"].str.lower() == category.lower()]
    if q:
        needle = q.lower()
        df = df[df["title"].str.lower().str.contains(needle, regex=False)
                | df["author_name"].str.lower().str.contains(needle, regex=False)]
    return _records(df.sort_values("ratings", ascending=False).iloc[offset: offset + limit])


@app.get("/recommend", response_model=list[ScoredBook])
def recommend(
    title: str,
    k: int = Query(5, ge=1, le=50),
    method: Method = Method.semantic,
    quality_weight: float = Query(0.1, ge=0, le=1),
):
    try:
        return _records(recommender(method).recommend(title, k=k, quality_weight=quality_weight))
    except KeyError as exc:
        raise HTTPException(404, f"No book titled {title!r}. Try /books?q=...") from exc


@app.get("/search", response_model=list[ScoredBook])
def search(
    q: str = Query(..., min_length=2),
    k: int = Query(10, ge=1, le=50),
    method: Method = Method.semantic,
    quality_weight: float = Query(0.1, ge=0, le=1),
):
    return _records(recommender(method).search(q, k=k, quality_weight=quality_weight))


@app.get("/stats/categories", response_model=list[CategoryStats])
def category_stats():
    """Served straight from the v_category_stats SQL view."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute("SELECT * FROM v_category_stats ORDER BY avg_rating DESC").fetchall()
        except sqlite3.OperationalError as exc:
            raise HTTPException(503, "Run `python main.py build-db` first") from exc
    return [dict(r) for r in rows]
