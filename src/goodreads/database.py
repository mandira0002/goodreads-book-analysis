"""Normalised SQLite schema built on top of the raw scraped `books` table.

The scraper writes one flat row per (book, list/category) to `books`. This module
turns that into a small relational model that is easier to query and keeps a
history of ratings over time:

    authors 1─* catalog *─* categories      (via book_categories, with votes)
                  │
                  └─* rating_snapshots       (one row per book per refresh)

plus analytics views (v_book_latest, v_category_stats, v_author_stats,
v_rating_trend) that the API serves.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from .config import DB_PATH

# The original scrape is undated; the course presentation built from it was last
# edited in May 2025, so its ratings are recorded as a May 2025 baseline.
BASELINE_DATE = "2025-05-01"

SCHEMA = """
CREATE TABLE IF NOT EXISTS authors (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    about       TEXT,
    avatar_url  TEXT
);

CREATE TABLE IF NOT EXISTS categories (
    id    INTEGER PRIMARY KEY,
    name  TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS catalog (
    id                INTEGER PRIMARY KEY,
    book_url          TEXT NOT NULL UNIQUE,
    title             TEXT NOT NULL,
    author_id         INTEGER REFERENCES authors(id),
    description       TEXT,
    pages             INTEGER,
    publication_info  TEXT,
    img_url           TEXT
);

CREATE TABLE IF NOT EXISTS book_categories (
    book_id      INTEGER NOT NULL REFERENCES catalog(id),
    category_id  INTEGER NOT NULL REFERENCES categories(id),
    votes        INTEGER,
    PRIMARY KEY (book_id, category_id)
);

CREATE TABLE IF NOT EXISTS rating_snapshots (
    book_url    TEXT NOT NULL,
    scraped_at  TEXT NOT NULL,           -- ISO date
    rating      REAL NOT NULL,
    ratings     INTEGER,
    reviews     INTEGER,
    PRIMARY KEY (book_url, scraped_at)
);

CREATE INDEX IF NOT EXISTS idx_catalog_author ON catalog(author_id);
CREATE INDEX IF NOT EXISTS idx_book_categories_category ON book_categories(category_id);

DROP VIEW IF EXISTS v_book_latest;
CREATE VIEW v_book_latest AS
SELECT c.id, c.title, a.name AS author_name, c.description, c.pages, c.publication_info,
       c.img_url, c.book_url, s.rating, s.ratings, s.reviews, s.scraped_at
FROM catalog c
JOIN authors a ON a.id = c.author_id
JOIN rating_snapshots s ON s.book_url = c.book_url
WHERE s.scraped_at = (SELECT MAX(scraped_at) FROM rating_snapshots WHERE book_url = c.book_url);

DROP VIEW IF EXISTS v_category_stats;
CREATE VIEW v_category_stats AS
SELECT cat.name AS category,
       COUNT(*) AS books,
       ROUND(AVG(b.rating), 3) AS avg_rating,
       ROUND(AVG(b.pages), 0) AS avg_pages,
       SUM(bc.votes) AS total_votes
FROM book_categories bc
JOIN categories cat ON cat.id = bc.category_id
JOIN v_book_latest b ON b.id = bc.book_id
GROUP BY cat.name;

DROP VIEW IF EXISTS v_author_stats;
CREATE VIEW v_author_stats AS
SELECT author_name, COUNT(*) AS books, ROUND(AVG(rating), 3) AS avg_rating, SUM(ratings) AS total_ratings
FROM v_book_latest
GROUP BY author_name;

DROP VIEW IF EXISTS v_rating_trend;
CREATE VIEW v_rating_trend AS
SELECT c.id, c.title, s.scraped_at, s.rating, s.ratings,
       s.rating - LAG(s.rating) OVER w AS rating_change,
       s.ratings - LAG(s.ratings) OVER w AS new_ratings
FROM rating_snapshots s
JOIN catalog c ON c.book_url = s.book_url
WINDOW w AS (PARTITION BY s.book_url ORDER BY s.scraped_at);
"""


def _id(conn: sqlite3.Connection, table: str, name: str) -> int:
    conn.execute(f"INSERT OR IGNORE INTO {table} (name) VALUES (?)", (name,))
    return conn.execute(f"SELECT id FROM {table} WHERE name = ?", (name,)).fetchone()[0]


def record_snapshot(conn, book_url, scraped_at, rating, ratings, reviews) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO rating_snapshots VALUES (?, ?, ?, ?, ?)",
        (book_url, scraped_at, rating, ratings, reviews),
    )


def build(db_path: Path = DB_PATH) -> dict:
    """(Re)build the normalised tables from the raw `books` table. Safe to re-run."""
    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA)
        rows = conn.execute(
            "SELECT category, votes, title, description, author_name, author_about, avatar_url, "
            "pages, rating, ratings, reviews, publication_info, img_url, book_url FROM books ORDER BY id"
        ).fetchall()
        for (category, votes, title, description, author, about, avatar, pages, rating, ratings,
             reviews, publication, img, url) in rows:
            conn.execute("INSERT OR IGNORE INTO authors (name) VALUES (?)", (author,))
            if about and not about.startswith("No description"):
                conn.execute("UPDATE authors SET about = ?, avatar_url = ? WHERE name = ?",
                             (about, avatar, author))
            author_id = conn.execute("SELECT id FROM authors WHERE name = ?", (author,)).fetchone()[0]
            pages_int = int(pages) if str(pages).isdigit() and int(pages) > 0 else None
            conn.execute(
                "INSERT OR IGNORE INTO catalog (book_url, title, author_id, description, pages, "
                "publication_info, img_url) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (url, title, author_id, description, pages_int, publication, img),
            )
            book_id = conn.execute("SELECT id FROM catalog WHERE book_url = ?", (url,)).fetchone()[0]
            conn.execute(
                "INSERT OR IGNORE INTO book_categories VALUES (?, ?, ?)",
                (book_id, _id(conn, "categories", category), votes or None),
            )
            conn.execute(
                "INSERT OR IGNORE INTO rating_snapshots VALUES (?, ?, ?, ?, ?)",
                (url, BASELINE_DATE, rating, ratings, reviews),
            )
        conn.commit()
        return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ["catalog", "authors", "categories", "book_categories", "rating_snapshots"]}
