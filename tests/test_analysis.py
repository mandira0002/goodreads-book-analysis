import pandas as pd

from goodreads.data import clean
from goodreads.sentiment import classify


def _raw():
    return pd.DataFrame({
        "category": ["Fantasy", "List Import", "List Import"],
        "votes": [100, 0, 0],
        "title": ["A", "A", "B"],
        "description": ["Great book", "Great book", "No description"],
        "author_name": ["X", "X", "Y"],
        "pages": ["300", "300", "0"],
        "rating": [4.1, 4.1, 3.9],
        "ratings": [10, 10, 5],
        "reviews": [2, 2, 1],
        "book_url": ["/a", "/a", "/b"],
    })


def test_clean_drops_duplicates_keeping_choice_awards_row():
    df = clean(_raw())
    assert len(df) == 2
    assert df.loc[df["book_url"] == "/a", "category"].item() == "Fantasy"


def test_clean_casts_types_and_blanks_placeholders():
    df = clean(_raw())
    b = df[df["book_url"] == "/b"].iloc[0]
    assert pd.isna(b["pages"])
    assert b["description"] == ""
    assert df["pages"].dtype.kind == "f"


def test_classify_thresholds():
    assert classify(0.5) == "Positive"
    assert classify(0.05) == "Neutral"
    assert classify(-0.3) == "Negative"
