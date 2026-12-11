"""Sentiment analysis of book descriptions with TextBlob."""

import matplotlib.pyplot as plt
import pandas as pd
from textblob import TextBlob

from .config import SENTIMENT_THRESHOLD
from .plotting import save

ORDER = ["Positive", "Neutral", "Negative"]
COLORS = {"Positive": "#2e7d32", "Neutral": "#9e9e9e", "Negative": "#c62828"}


def classify(score: float, threshold: float = SENTIMENT_THRESHOLD) -> str:
    if score > threshold:
        return "Positive"
    if score < -threshold:
        return "Negative"
    return "Neutral"


def add_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Add polarity (-1..1) and a Positive/Neutral/Negative label per book."""
    df = df[df["description"] != ""].copy()
    df["polarity"] = df["description"].map(lambda text: TextBlob(text).sentiment.polarity)
    df["sentiment"] = df["polarity"].map(classify)
    return df


def make_charts(df: pd.DataFrame) -> list:
    counts = df["sentiment"].value_counts().reindex(ORDER, fill_value=0)
    colors = [COLORS[s] for s in counts.index]
    paths = []

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=140, colors=colors)
    ax.set_title("Sentiment of Book Descriptions")
    paths.append(save(fig, "sentiment_pie_chart.png"))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(counts.index, counts.values, color=colors)
    ax.set(title="Books by Description Sentiment", xlabel="", ylabel="Books")
    paths.append(save(fig, "sentiment_bar_chart.png"))

    genres = df[df["category"] != "List Import"]
    share = pd.crosstab(genres["category"], genres["sentiment"], normalize="index")
    share = share.reindex(columns=ORDER, fill_value=0).sort_values("Positive")
    fig, ax = plt.subplots(figsize=(11, 7))
    share.mul(100).plot(kind="barh", stacked=True, color=[COLORS[s] for s in ORDER], ax=ax)
    ax.set(title="Description Sentiment by Choice Awards Category", xlabel="% of books", ylabel="")
    ax.legend(title="", loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    paths.append(save(fig, "sentiment_per_category.png"))
    return paths
