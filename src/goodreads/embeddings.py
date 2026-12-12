"""Sentence embeddings for book descriptions.

Uses `fastembed` (ONNX runtime, no PyTorch), which keeps the deployed app small
enough for free hosting. Book vectors are computed once and cached in
data/embeddings_<model>.npz, so the app only embeds the user's search query.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT

MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-small": "BAAI/bge-small-en-v1.5",
}
DEFAULT_MODEL = "bge-small"
DATA_DIR = PROJECT_ROOT / "data"


def book_text(books: pd.DataFrame) -> pd.Series:
    return books["title"].fillna("") + ". " + books["description"].fillna("")


@lru_cache(maxsize=2)
def get_model(key: str = DEFAULT_MODEL):
    from fastembed import TextEmbedding  # imported lazily: only needed for new text

    return TextEmbedding(MODELS[key], cache_dir=os.getenv("FASTEMBED_CACHE_PATH"))


def embed(texts: list[str], key: str = DEFAULT_MODEL) -> np.ndarray:
    vectors = np.array(list(get_model(key).embed(texts)), dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def embed_query(query: str, key: str = DEFAULT_MODEL) -> np.ndarray:
    """Embed a search query (bge models prepend a retrieval instruction)."""
    vector = np.array(next(iter(get_model(key).query_embed(query))), dtype=np.float32)
    return vector / np.linalg.norm(vector)


def cache_path(key: str) -> Path:
    return DATA_DIR / f"embeddings_{key}.npz"


def build_cache(books: pd.DataFrame, key: str = DEFAULT_MODEL) -> Path:
    """Embed every book and save vectors keyed by book_url."""
    vectors = embed(book_text(books).tolist(), key)
    path = cache_path(key)
    np.savez_compressed(path, urls=books["book_url"].to_numpy(dtype=str), vectors=vectors.astype(np.float16))
    return path


def load_for(books: pd.DataFrame, key: str = DEFAULT_MODEL) -> np.ndarray:
    """Cached vectors aligned to `books` row order (embedding any missing books)."""
    path = cache_path(key)
    if not path.exists():
        build_cache(books, key)
    data = np.load(path)
    lookup = dict(zip(data["urls"], data["vectors"].astype(np.float32), strict=True))
    missing = [i for i, url in enumerate(books["book_url"]) if url not in lookup]
    if missing:
        fresh = embed(book_text(books.iloc[missing]).tolist(), key)
        for i, vec in zip(missing, fresh, strict=True):
            lookup[books["book_url"].iloc[i]] = vec
    return np.vstack([lookup[url] for url in books["book_url"]])
