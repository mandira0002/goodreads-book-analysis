"""What predicts a book's average Goodreads rating?

Ratings and review counts are heavily right-skewed (a few books have millions),
so they enter the model as log(1 + x).
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm


def fit(df: pd.DataFrame, use_votes: bool = False):
    data = pd.DataFrame({
        "rating": df["rating"],
        "pages": df["pages"],
        "log_ratings": np.log1p(df["ratings"]),
        "log_reviews": np.log1p(df["reviews"]),
    })
    if use_votes:
        data["log_votes"] = np.log1p(df["votes"])
    data = data.dropna()
    X = sm.add_constant(data.drop(columns="rating"))
    return sm.OLS(data["rating"], X).fit()


def run(df: pd.DataFrame) -> str:
    """Fit on all books, then on Choice Awards books (which have vote counts)."""
    all_books = fit(df)
    awards = fit(df[df["category"] != "List Import"], use_votes=True)
    return (
        "=== Model 1: all books ===\n"
        f"{all_books.summary()}\n\n"
        "=== Model 2: Choice Awards 2024 books (adds votes) ===\n"
        f"{awards.summary()}\n"
    )
