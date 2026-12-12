"""Scrape Goodreads Choice Awards 2024 and popular Goodreads lists into SQLite.

Goodreads changes its HTML from time to time, so CSS selectors here may need
updating if the scraper starts skipping every book.
"""

import logging
import re
import sqlite3
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from .config import (
    BASE_URL,
    CHOICE_AWARDS_URL,
    DB_PATH,
    LIST_URLS,
    REQUEST_DELAY,
    REQUEST_TIMEOUT,
)

log = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Accept-Language": "en-US, en;q=0.5",
}

COLUMNS = [
    "category", "votes", "title", "description", "author_name", "author_about",
    "avatar_url", "pages", "rating", "ratings", "reviews", "publication_info",
    "img_url", "book_url",
]

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS books (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT,
    votes INTEGER,
    title TEXT,
    description TEXT,
    author_name TEXT,
    author_about TEXT,
    avatar_url TEXT,
    pages TEXT,
    rating REAL,
    ratings INTEGER,
    reviews INTEGER,
    publication_info TEXT,
    img_url TEXT,
    book_url TEXT
)
"""


# --------------------------------------------------------------------------- #
# Pure parsing helpers (unit tested in tests/test_scraper.py)
# --------------------------------------------------------------------------- #
def clean_string(text: str) -> str:
    """Collapse runs of whitespace into single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def parse_ratings_reviews(text: str) -> tuple[int, int]:
    """Parse '1,234 ratings and 56 reviews' into (1234, 56)."""
    ratings = re.search(r"([\d,]+)\s+ratings", text)
    reviews = re.search(r"([\d,]+)\s+reviews", text)
    to_int = lambda m: int(m.group(1).replace(",", "")) if m else 0  # noqa: E731
    return to_int(ratings), to_int(reviews)


def split_title_author(alt_text: str) -> tuple[str, str]:
    """Split 'Title by Author' on the last ' by ' so titles like 'Abby' survive."""
    title, sep, author = clean_string(alt_text).rpartition(" by ")
    if not sep:
        return clean_string(alt_text), ""
    return title.strip(), author.strip()


def parse_pages(text: str | None) -> str:
    """Pull the page count out of '384 pages, Hardcover'."""
    if not text:
        return "0"
    match = re.search(r"(\d[\d,]*)\s+pages", text)
    return match.group(1).replace(",", "") if match else "0"


def parse_publication(text: str | None) -> str:
    """Strip the 'First published ' prefix from the publication line."""
    if not text:
        return "No publication found"
    return re.sub(r"^\s*First published\s*", "", text).strip()


def parse_book_page(soup: BeautifulSoup) -> dict:
    """Extract rating, counts, description and metadata from a Goodreads book page."""
    rating_el = soup.find(class_="RatingStatistics__rating")
    meta_el = soup.find(class_="RatingStatistics__meta")
    ratings, reviews = parse_ratings_reviews(meta_el.get("aria-label", "")) if meta_el else (0, 0)

    desc = soup.select_one(".BookPageMetadataSection__description .Formatted")
    avatar = soup.select_one(".PageSection .AuthorPreview a.Avatar img.Avatar__image")
    about = soup.select_one(".PageSection > .TruncatedContent .Formatted")
    pages = soup.select_one("p[data-testid='pagesFormat']")
    pub = soup.select_one("p[data-testid='publicationInfo']")
    cover = soup.select_one("img.ResponsiveImage")

    return {
        "rating": float(rating_el.text.strip()) if rating_el else None,
        "ratings": ratings,
        "reviews": reviews,
        "description": desc.text.strip() if desc else "No description",
        "avatar_url": avatar.get("src") if avatar else "",
        "author_about": about.text.strip() if about else "",
        "pages": parse_pages(pages.text if pages else None),
        "publication_info": parse_publication(pub.text if pub else None),
        "img_url": cover.get("src") if cover else "",
    }


# --------------------------------------------------------------------------- #
# Network + database
# --------------------------------------------------------------------------- #
class GoodreadsScraper:
    def __init__(self, conn: sqlite3.Connection, delay: float = REQUEST_DELAY):
        self.conn = conn
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.conn.execute(CREATE_TABLE_SQL)
        self.conn.commit()

    def get_soup(self, url: str) -> BeautifulSoup:
        time.sleep(self.delay)
        res = self.session.get(url, timeout=REQUEST_TIMEOUT)
        res.raise_for_status()
        return BeautifulSoup(res.text, "html.parser")

    def already_saved(self, book_url: str) -> bool:
        row = self.conn.execute("SELECT 1 FROM books WHERE book_url = ?", (book_url,))
        return row.fetchone() is not None

    def save(self, book: dict) -> None:
        placeholders = ", ".join("?" for _ in COLUMNS)
        self.conn.execute(
            f"INSERT INTO books ({', '.join(COLUMNS)}) VALUES ({placeholders})",
            tuple(book[c] for c in COLUMNS),
        )
        self.conn.commit()

    def scrape_book_page(self, book_url: str) -> dict:
        """Fields that only exist on an individual book's page."""
        return parse_book_page(self.get_soup(book_url))

    def refresh_ratings(self, scraped_at: str | None = None) -> int:
        """Re-visit every saved book and log today's rating in rating_snapshots."""
        from .database import record_snapshot

        scraped_at = scraped_at or time.strftime("%Y-%m-%d")
        urls = [r[0] for r in self.conn.execute("SELECT DISTINCT book_url FROM books")]
        saved = 0
        for i, url in enumerate(urls, 1):
            try:
                page = self.scrape_book_page(url)
                if page["rating"] is None:
                    continue
                record_snapshot(self.conn, url, scraped_at, page["rating"], page["ratings"], page["reviews"])
                saved += 1
                if i % 50 == 0:
                    log.info("  refreshed %d/%d", i, len(urls))
            except Exception as exc:
                log.warning("  could not refresh %s: %s", url, exc)
        self.conn.commit()
        return saved

    def scrape_choice_awards(self) -> int:
        log.info("Scraping Goodreads Choice Awards 2024")
        saved = 0
        for category in self.get_soup(CHOICE_AWARDS_URL).select(".category"):
            genre = clean_string(category.select_one("h4.category__copy").text)
            category_url = BASE_URL + category.select_one("a")["href"]
            log.info("Category: %s", genre)

            for link in self.get_soup(category_url).select(".resultShown a.pollAnswer__bookLink"):
                try:
                    book_url = BASE_URL + link["href"]
                    if self.already_saved(book_url):
                        continue
                    votes_text = link.find_parent(class_="resultShown").find(class_="result").text
                    img = link.find("img")
                    title, author = split_title_author(img.get("alt", ""))

                    book = {
                        "category": genre,
                        "votes": int(clean_string(votes_text).split(" ")[0].replace(",", "")),
                        "title": title,
                        "author_name": author,
                        "book_url": book_url,
                        **self.scrape_book_page(book_url),
                        "img_url": img.get("src", ""),
                    }
                    self.save(book)
                    saved += 1
                    log.info("  saved %s by %s", title, author)
                except Exception as exc:  # one bad book shouldn't stop the run
                    log.warning("  skipped a book: %s", exc)
        return saved

    def scrape_list(self, url: str, max_books: int = 100) -> int:
        log.info("Scraping list %s", url)
        saved = 0
        for row in self.get_soup(url).select('tr[itemtype="http://schema.org/Book"]'):
            if saved >= max_books:
                break
            try:
                title_tag = row.select_one("a.bookTitle")
                book_url = BASE_URL + title_tag["href"]
                if self.already_saved(book_url):
                    continue
                details = self.scrape_book_page(book_url)
                book = {
                    "category": "List Import",
                    "votes": 0,
                    "title": clean_string(title_tag.text),
                    "author_name": clean_string(row.select_one("a.authorName").text),
                    "book_url": book_url,
                    **details,
                }
                self.save(book)
                saved += 1
                log.info("  %d: %s", saved, book["title"])
            except Exception as exc:
                log.warning("  skipped a list book: %s", exc)
        return saved


def refresh(db_path: Path = DB_PATH) -> None:
    """Log current ratings for every saved book (used by the monthly GitHub Action)."""
    with sqlite3.connect(db_path) as conn:
        n = GoodreadsScraper(conn).refresh_ratings()
    log.info("Logged %d rating snapshots", n)


def run(db_path: Path = DB_PATH, max_books_per_list: int = 100) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        scraper = GoodreadsScraper(conn)
        total = scraper.scrape_choice_awards()
        for url in LIST_URLS:
            total += scraper.scrape_list(url, max_books=max_books_per_list)
    log.info("Saved %d new books to %s", total, db_path)
