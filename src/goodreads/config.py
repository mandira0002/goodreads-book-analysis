"""Shared paths and settings used by every part of the project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "books.db"
IMAGES_DIR = PROJECT_ROOT / "images"

BASE_URL = "https://www.goodreads.com"
CHOICE_AWARDS_URL = f"{BASE_URL}/choiceawards/best-books-2024"
LIST_URLS = [
    f"{BASE_URL}/list/show/1.Best_Books_Ever",
    f"{BASE_URL}/list/show/7.Best_Books_of_the_21st_Century",
    f"{BASE_URL}/list/show/264.Best_Books_of_the_Decade_2000s",
]

# Seconds to wait between HTTP requests so we don't hammer Goodreads.
REQUEST_DELAY = 1.5
REQUEST_TIMEOUT = 20

# Polarity thresholds for labelling a description Positive / Negative.
SENTIMENT_THRESHOLD = 0.1
