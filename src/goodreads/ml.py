"""Level 2 machine learning: model comparison, genre classifier and topic discovery."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from . import embeddings as E
from .config import PROJECT_ROOT
from .plotting import save
from .recommender import NO_GENRE, BookRecommender, genre_precision_at_k, random_baseline

TOPICS_PATH = PROJECT_ROOT / "data" / "topics.csv"

# Hand-written test queries that avoid naming the genre, to test meaning vs keywords.
SEARCH_QUERIES = {
    "Mystery & Thriller": ["a detective hunting a killer", "someone disappears and nobody can be trusted"],
    "Horror": ["a haunted house with something evil inside", "terrifying creatures in the dark"],
    "Romance": ["two people falling in love against the odds", "a second chance at love with an old flame"],
    "Science Fiction": ["space travel and alien worlds", "a future shaped by advanced technology"],
    "Memoir": ["a personal story of growing up and family", "the author recounts their own life"],
    "History & Biography": ["the life of a famous historical figure", "events of a war told through real people"],
    "Fantasy": ["magic kingdoms and an ancient prophecy", "a quest through a world of gods and monsters"],
    "Historical Fiction": ["a novel set during the second world war", "a family saga in the nineteenth century"],
    "Nonfiction": ["practical ideas about society and science", "an essay collection about modern life"],
    "Romantasy": ["a fae prince and forbidden love", "dragons, magic and a romance"],
}


def labelled(books: pd.DataFrame) -> pd.DataFrame:
    return books[books["category"] != NO_GENRE].reset_index(drop=True)


def recommenders(books: pd.DataFrame) -> dict[str, BookRecommender]:
    recs = {"TF-IDF": BookRecommender(books)}
    for key in E.MODELS:
        recs[key] = BookRecommender(
            books, vectors=E.load_for(books, key), embed_query=lambda q, key=key: E.embed_query(q, key)
        )
    return recs


def search_hit_rate(rec: BookRecommender, k: int = 5) -> float:
    """Share of top-k search results in the genre the query describes."""
    hits = [
        (rec.search(q, k=k)["category"] == genre).mean()
        for genre, queries in SEARCH_QUERIES.items()
        for q in queries
    ]
    return float(np.mean(hits))


def compare_models(books: pd.DataFrame) -> pd.DataFrame:
    """Recommendation and search quality for each text representation."""
    rows = []
    for name, rec in recommenders(books).items():
        rows.append({"model": name, "similar-book genre precision@5": genre_precision_at_k(rec)})
    for name, rec in recommenders(labelled(books)).items():
        rows[[r["model"] for r in rows].index(name)]["search genre hit@5"] = search_hit_rate(rec)
    table = pd.DataFrame(rows).set_index("model").round(3)
    table.loc["random baseline"] = [round(random_baseline(BookRecommender(books)), 3), np.nan]
    return table


# --------------------------------------------------------------------------- #
# Genre classifier
# --------------------------------------------------------------------------- #
def genre_classifier(books: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, list]:
    """5-fold cross-validated accuracy of predicting Choice Awards category from text."""
    data = labelled(books)
    y = data["category"].to_numpy()
    text = E.book_text(data)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    features = {"TF-IDF": None, **{k: E.load_for(data, k) for k in E.MODELS}}
    rows, predictions = [], {}
    for name, X in features.items():
        if X is None:
            model = make_pipeline(
                TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2),
                LogisticRegression(max_iter=2000),
            )
            pred = cross_val_predict(model, text, y, cv=cv)
        else:
            pred = cross_val_predict(LogisticRegression(max_iter=2000), X, y, cv=cv)
        predictions[name] = pred
        rows.append({"features": name, "accuracy": (pred == y).mean()})

    majority = pd.Series(y).value_counts(normalize=True).iloc[0]
    rows.append({"features": "majority-class baseline", "accuracy": majority})
    table = pd.DataFrame(rows).set_index("features").round(3)

    best = table.drop(index="majority-class baseline")["accuracy"].idxmax()
    fig, ax = plt.subplots(figsize=(11, 10))
    ConfusionMatrixDisplay.from_predictions(
        y, predictions[best], normalize="true", values_format=".1f", cmap="Blues",
        xticks_rotation=60, ax=ax, colorbar=False,
    )
    ax.set_title(f"Genre classifier confusion matrix ({best} features, share of each true genre)")
    ax.grid(False)
    paths = [save(fig, "genre_confusion_matrix.png")]
    return table, paths


# --------------------------------------------------------------------------- #
# Topic discovery
# --------------------------------------------------------------------------- #
# Words common to almost every blurb; they say nothing about a theme.
BLURB_WORDS = {
    "book", "books", "novel", "story", "stories", "life", "lives", "new", "world", "time", "years",
    "one", "first", "author", "bestselling", "bestseller", "york", "times", "readers", "reader",
    "series", "debut", "award", "winning", "acclaimed", "edition", "just", "like", "way", "make",
    "family", "finds", "find", "know", "come", "comes", "day", "year", "long", "big", "tale", "home",
    "que", "la", "el", "en", "los", "las", "del", "para", "una", "por", "con", "se", "su", "le",
}


def _label_topics(
    texts: pd.Series, clusters: np.ndarray, n_words: int = 4, min_df: int = 3, max_df: float = 0.3
) -> dict[int, str]:
    """c-TF-IDF: words frequent in one cluster but rare across the others."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    joined = texts.groupby(clusters).apply(" ".join)
    # drop proper nouns (character/author names): words that are almost always capitalised
    words = pd.Series(" ".join(texts).split()).str.strip(".,;:!?\"'()")
    words = words[words.str.isalpha()]
    capitalised = words.str[0].str.isupper().groupby(words.str.lower()).mean()
    names = set(capitalised[capitalised > 0.6].index)
    stop = sorted(ENGLISH_STOP_WORDS | BLURB_WORDS | names)
    counts = CountVectorizer(
        stop_words=stop, min_df=min_df, max_df=max_df, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b"
    ).fit(texts)
    tf = counts.transform(joined).toarray().astype(float)
    tf = tf / tf.sum(axis=1, keepdims=True)
    idf = np.log(1 + tf.shape[0] / (1 + (tf > 0).sum(axis=0)))
    scores = tf * idf
    vocab = np.array(counts.get_feature_names_out())
    return {c: ", ".join(vocab[np.argsort(-scores[i])[:n_words]]) for i, c in enumerate(joined.index)}


def discover_topics(books: pd.DataFrame, k_range=range(8, 16), seed: int = 42):
    """Cluster book embeddings into themes and name each theme by its keywords."""
    X = E.load_for(books, E.DEFAULT_MODEL)
    scores = {
        k: silhouette_score(X, KMeans(k, n_init=10, random_state=seed).fit_predict(X), metric="cosine")
        for k in k_range
    }
    best_k = max(scores, key=scores.get)
    clusters = KMeans(best_k, n_init=10, random_state=seed).fit_predict(X)
    labels = _label_topics(E.book_text(books), clusters)

    topics = pd.DataFrame({
        "book_url": books["book_url"],
        "topic_id": clusters,
        "topic": [labels[c] for c in clusters],
    })
    topics.to_csv(TOPICS_PATH, index=False)

    summary = (
        books.assign(topic=topics["topic"])
        .groupby("topic")
        .agg(books=("title", "size"), avg_rating=("rating", "mean"))
        .sort_values("avg_rating")
    )
    fig, ax = plt.subplots(figsize=(11, 0.5 * len(summary) + 1.5))
    sns.barplot(x=summary["avg_rating"], y=summary.index, hue=summary.index, palette="crest",
                legend=False, ax=ax)
    for i, (n, r) in enumerate(zip(summary["books"], summary["avg_rating"], strict=True)):
        ax.text(r + 0.005, i, f"{r:.2f}  ({n} books)", va="center", fontsize=9)
    ax.set(title=f"Themes discovered in book descriptions (k={best_k}) and their average rating",
           xlabel="Average rating", ylabel="")
    ax.set_xlim(3.6, summary["avg_rating"].max() + 0.15)
    paths = [save(fig, "topics_avg_rating.png")]
    return summary.round(3), best_k, paths
