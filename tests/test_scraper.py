import pytest

from goodreads.scraper import (
    clean_string,
    parse_pages,
    parse_publication,
    parse_ratings_reviews,
    split_title_author,
)


def test_clean_string_collapses_whitespace():
    assert clean_string("  The\n  Hobbit \t") == "The Hobbit"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("1,234,567 ratings and 89,012 reviews", (1234567, 89012)),
        ("12 ratings and 0 reviews", (12, 0)),
        ("", (0, 0)),
    ],
)
def test_parse_ratings_reviews(text, expected):
    assert parse_ratings_reviews(text) == expected


@pytest.mark.parametrize(
    "alt, expected",
    [
        ("James by Percival Everett", ("James", "Percival Everett")),
        # the old split('by') version broke on titles containing "by"
        ("Abby's Baby by Jane Doe", ("Abby's Baby", "Jane Doe")),
        ("Stand by Me by Ben E. King", ("Stand by Me", "Ben E. King")),
        ("No author here", ("No author here", "")),
    ],
)
def test_split_title_author(alt, expected):
    assert split_title_author(alt) == expected


def test_parse_pages():
    assert parse_pages("384 pages, Hardcover") == "384"
    assert parse_pages("1,216 pages, Paperback") == "1216"
    assert parse_pages("Kindle Edition") == "0"
    assert parse_pages(None) == "0"


def test_parse_publication():
    assert parse_publication("First published March 19, 2024") == "March 19, 2024"
    assert parse_publication(None) == "No publication found"


def test_parse_book_page_from_html():
    from bs4 import BeautifulSoup

    from goodreads.scraper import parse_book_page

    html = """
    <div class="RatingStatistics__rating">4.31</div>
    <div class="RatingStatistics__meta" aria-label="1,024 ratings and 87 reviews"></div>
    <div class="BookPageMetadataSection__description"><span class="Formatted">A great story.</span></div>
    <p data-testid="pagesFormat">412 pages, Hardcover</p>
    <p data-testid="publicationInfo">First published May 2, 2024</p>
    <img class="ResponsiveImage" src="https://example.com/cover.jpg">
    """
    page = parse_book_page(BeautifulSoup(html, "html.parser"))
    assert page["rating"] == 4.31
    assert (page["ratings"], page["reviews"]) == (1024, 87)
    assert page["description"] == "A great story."
    assert page["pages"] == "412"
    assert page["publication_info"] == "May 2, 2024"
    assert page["img_url"].endswith("cover.jpg")
