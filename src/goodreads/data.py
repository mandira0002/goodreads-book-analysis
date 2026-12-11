"""Loading and cleaning the scraped books table."""

import sqlite3
from pathlib import Path

import pandas as pd

from .config import DB_PATH

NUMERIC_COLUMNS = ["votes", "pages", "rating", "ratings", "reviews"]
PLACEHOLDER_TEXT = {"No description", "No description found", ""}


def load_raw(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return the books table exactly as it is stored in SQLite."""
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM books", conn)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return an analysis-ready copy of the books table.

    - casts numeric columns (pages is stored as text by the scraper)
    - treats 0 pages as unknown
    - blanks out placeholder descriptions
    - removes books that appear in more than one Goodreads list
    """
    df = df.copy()
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.loc[df["pages"] <= 0, "pages"] = pd.NA

    df["description"] = df["description"].fillna("").astype(str)
    df.loc[df["description"].str.strip().isin(PLACEHOLDER_TEXT), "description"] = ""

    # Choice Awards rows come first and carry votes + a real genre, so keep them.
    df = df.drop_duplicates(subset="book_url", keep="first").reset_index(drop=True)
    return df


def load_books(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Load and clean the books table in one step."""
    return clean(load_raw(db_path))
