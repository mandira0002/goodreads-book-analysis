import sqlite3

from goodreads import database
from goodreads.scraper import CREATE_TABLE_SQL


def _make_raw(path):
    conn = sqlite3.connect(path)
    conn.execute(CREATE_TABLE_SQL)
    rows = [
        ("Fantasy", 100, "A", "d", "Ann", "about Ann", "", "300", 4.0, 10, 1, "2024", "", "/a"),
        ("Audiobook", 50, "A", "d", "Ann", "", "", "300", 4.0, 10, 1, "2024", "", "/a"),
        ("List Import", 0, "B", "d", "Bob", "", "", "0", 3.0, 5, 1, "1990", "", "/b"),
    ]
    conn.executemany(
        "INSERT INTO books (category, votes, title, description, author_name, author_about, avatar_url, "
        "pages, rating, ratings, reviews, publication_info, img_url, book_url) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()


def test_build_normalises_and_is_idempotent(tmp_path):
    db = tmp_path / "t.db"
    _make_raw(db)
    first = database.build(db)
    assert first == database.build(db)
    assert first["catalog"] == 2 and first["authors"] == 2 and first["book_categories"] == 3

    conn = sqlite3.connect(db)
    assert conn.execute("SELECT pages FROM catalog WHERE book_url='/b'").fetchone()[0] is None
    assert conn.execute("SELECT about FROM authors WHERE name='Ann'").fetchone()[0] == "about Ann"


def test_rating_trend_view_tracks_changes(tmp_path):
    db = tmp_path / "t.db"
    _make_raw(db)
    database.build(db)
    conn = sqlite3.connect(db)
    database.record_snapshot(conn, "/a", "2026-01-01", 4.2, 25, 3)
    conn.commit()
    latest = conn.execute("SELECT rating FROM v_book_latest WHERE book_url='/a'").fetchone()[0]
    change, new = conn.execute(
        "SELECT rating_change, new_ratings FROM v_rating_trend WHERE title='A' AND scraped_at='2026-01-01'"
    ).fetchone()
    assert latest == 4.2 and round(change, 2) == 0.2 and new == 15
