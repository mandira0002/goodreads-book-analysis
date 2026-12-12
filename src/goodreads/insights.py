"""Business insights for a publisher, built from the scraped Goodreads data.

Engagement is measured by the number of Goodreads ratings (how many people read
and rated a book) and, for 2024 nominees, Choice Awards votes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .recommender import NO_GENRE

LENGTH_BINS = [0, 250, 350, 450, 10_000]
LENGTH_LABELS = ["< 250 pages", "250–349", "350–449", "450+"]


def nominees(books: pd.DataFrame) -> pd.DataFrame:
    return books[books["category"] != NO_GENRE]


def category_scorecard(books: pd.DataFrame) -> pd.DataFrame:
    """One row per Choice Awards category with satisfaction, engagement and an opportunity score.

    Opportunity = high reader satisfaction (avg rating) but low saturation
    (median ratings per book), both as z-scores. A high score suggests readers love
    the genre but fewer books reach a mass audience: room for more titles.
    """
    df = nominees(books)
    card = df.groupby("category").agg(
        books=("title", "size"),
        avg_rating=("rating", "mean"),
        median_ratings=("ratings", "median"),
        total_votes=("votes", "sum"),
        median_pages=("pages", "median"),
    )
    if "sentiment" in df:
        card["positive_blurbs"] = df.groupby("category")["sentiment"].apply(lambda s: (s == "Positive").mean())
    z = lambda s: (s - s.mean()) / s.std(ddof=0)  # noqa: E731
    card["opportunity"] = z(card["avg_rating"]) - z(np.log10(card["median_ratings"]))
    return card.sort_values("opportunity", ascending=False)


def length_effect(books: pd.DataFrame) -> pd.DataFrame:
    """Rating and engagement by book length (2024 nominees, so books are of the same age)."""
    df = nominees(books).dropna(subset=["pages"])
    df = df[df["category"] != "Audiobook"]  # audiobook "pages" are not comparable
    bins = pd.cut(df["pages"], LENGTH_BINS, labels=LENGTH_LABELS, right=False)
    return df.groupby(bins, observed=True).agg(
        books=("title", "size"),
        avg_rating=("rating", "mean"),
        median_ratings=("ratings", "median"),
        median_votes=("votes", "median"),
    )


def tone_effect(books: pd.DataFrame) -> pd.DataFrame:
    """Rating and engagement by description sentiment (needs a `sentiment` column)."""
    df = nominees(books)
    return df.groupby("sentiment").agg(
        books=("title", "size"),
        avg_rating=("rating", "mean"),
        median_ratings=("ratings", "median"),
        median_votes=("votes", "median"),
    ).reindex(["Positive", "Neutral", "Negative"]).dropna(how="all")


def classics_vs_new(books: pd.DataFrame) -> pd.DataFrame:
    """All-time list books vs 2024 nominees."""
    group = np.where(books["category"] == NO_GENRE, "All-time lists", "2024 nominees")
    return books.groupby(group).agg(
        books=("title", "size"),
        avg_rating=("rating", "mean"),
        median_ratings=("ratings", "median"),
        median_pages=("pages", "median"),
    )


def headline_findings(books: pd.DataFrame) -> list[str]:
    """Plain-English findings with the numbers filled in from the data."""
    card = category_scorecard(books)
    length = length_effect(books)
    eras = classics_vs_new(books)
    top, bottom = card.index[0], card.index[-1]
    most_votes = card["total_votes"].idxmax()
    best_len = length["avg_rating"].idxmax()
    most_engaged_len = length["median_votes"].idxmax()

    findings = [
        f"**Biggest opportunity: {top}.** Readers rate it {card.loc[top, 'avg_rating']:.2f} on average, "
        f"yet the median book has only {card.loc[top, 'median_ratings']:,.0f} ratings: readers are very "
        f"satisfied but the audience per title is still small, which leaves room for more titles.",
        f"**Most saturated: {bottom}.** Median {card.loc[bottom, 'median_ratings']:,.0f} ratings per book "
        f"but an average rating of {card.loc[bottom, 'avg_rating']:.2f}: crowded, and harder to delight.",
        f"**Where the fans are: {most_votes}** drew the most Choice Awards votes "
        f"({card.loc[most_votes, 'total_votes']:,.0f}).",
        f"**Length:** {best_len} books rate highest ({length.loc[best_len, 'avg_rating']:.2f}); "
        f"{most_engaged_len} books get the most votes (median "
        f"{length.loc[most_engaged_len, 'median_votes']:,.0f}).",
        f"**Classics vs new:** all-time list books have "
        f"{eras.loc['All-time lists', 'median_ratings'] / eras.loc['2024 nominees', 'median_ratings']:,.0f}× "
        f"the ratings of 2024 nominees but similar average scores "
        f"({eras.loc['All-time lists', 'avg_rating']:.2f} vs {eras.loc['2024 nominees', 'avg_rating']:.2f}).",
    ]
    if "sentiment" in books:
        tone = tone_effect(books)
        if {"Positive", "Negative"} <= set(tone.index):
            findings.append(
                f"**Tone:** books with negative-sounding blurbs get median "
                f"{tone.loc['Negative', 'median_votes']:,.0f} votes vs "
                f"{tone.loc['Positive', 'median_votes']:,.0f} for positive ones "
                f"(only {int(tone.loc['Negative', 'books'])} negative blurbs, so treat as a hint)."
            )
    return findings
