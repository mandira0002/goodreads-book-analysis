"""Descriptive statistics and charts for the scraped books."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .plotting import save


def summary(df: pd.DataFrame) -> dict:
    return {
        "Total books": len(df),
        "Unique categories": df["category"].nunique(),
        "Unique authors": df["author_name"].nunique(),
        "Average rating": round(df["rating"].mean(), 2),
        "Average pages": round(df["pages"].mean(), 1),
    }


def _barh(data: pd.Series, title: str, xlabel: str, palette: str, filename: str, xlim=None):
    frame = data.reset_index()
    frame.columns = ["label", "value"]
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=frame, x="value", y="label", hue="label", palette=palette, legend=False, ax=ax)
    ax.set(title=title, xlabel=xlabel, ylabel="")
    if xlim:
        ax.set_xlim(*xlim)
    return save(fig, filename)


def make_charts(df: pd.DataFrame) -> list:
    genres = df[df["category"] != "List Import"]
    paths = [
        _barh(df["category"].value_counts().head(10),
              "Top 10 Categories by Book Count", "Books", "Blues_d", "top_categories.png"),
        _barh(genres.groupby("category")["rating"].mean().sort_values(ascending=False).head(10),
              "Top 10 Choice Awards Categories by Average Rating", "Average rating",
              "Greens_d", "top_avg_rating.png", xlim=(3.5, 4.35)),
        _barh(df["author_name"].value_counts().head(10),
              "Top 10 Authors by Number of Books", "Books", "Purples_d", "top_authors.png"),
    ]

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(df["pages"].dropna(), bins=30, kde=True, ax=ax)
    ax.set(title="Distribution of Book Length", xlabel="Pages", ylabel="Books")
    paths.append(save(fig, "pages_distribution.png"))
    return paths
