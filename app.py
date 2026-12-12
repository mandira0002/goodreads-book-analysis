"""Streamlit app: explore Goodreads books and get recommendations.

Run locally with:  streamlit run app.py
"""

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from goodreads import embeddings as E  # noqa: E402
from goodreads.config import PROJECT_ROOT  # noqa: E402
from goodreads.data import load_books  # noqa: E402
from goodreads.ml import TOPICS_PATH  # noqa: E402
from goodreads.recommender import BookRecommender  # noqa: E402
from goodreads.sentiment import add_sentiment  # noqa: E402

st.set_page_config(page_title="Goodreads Book Explorer", page_icon="📚", layout="wide")


@st.cache_data
def get_books() -> pd.DataFrame:
    books = add_sentiment(load_books())
    books["year"] = pd.to_numeric(books["publication_info"].str.extract(r"(\d{4})")[0], errors="coerce")
    if TOPICS_PATH.exists():
        books = books.merge(pd.read_csv(TOPICS_PATH)[["book_url", "topic"]], on="book_url", how="left")
    # one row per title for browsing (a book can be nominated in two categories)
    return books.drop_duplicates("title").reset_index(drop=True)


METHODS = {
    "Semantic (bge-small embeddings)": "bge-small",
    "Keyword (TF-IDF)": "tfidf",
}


@st.cache_resource
def get_recommender(books: pd.DataFrame, method: str) -> BookRecommender:
    if method == "tfidf":
        return BookRecommender(books)
    return BookRecommender(
        books,
        vectors=E.load_for(books, method),
        embed_query=lambda q: E.embed_query(q, method),
    )


def book_cards(df: pd.DataFrame, show_score: bool = False, per_row: int = 5) -> None:
    rows = [df.iloc[i : i + per_row] for i in range(0, len(df), per_row)]
    for chunk in rows:
        cols = st.columns(per_row)
        for col, (_, b) in zip(cols, chunk.iterrows(), strict=False):
            with col:
                if isinstance(b["img_url"], str) and b["img_url"].startswith("http"):
                    st.image(b["img_url"], width=120)
                st.markdown(f"**[{b['title']}]({b['book_url']})**")
                st.caption(f"{b['author_name']}  \n⭐ {b['rating']:.2f} · {int(b['ratings']):,} ratings")
                if show_score:
                    st.caption(f"match score {b['score']:.2f}")
                with st.expander("Description"):
                    st.write(b["description"][:600] + ("…" if len(b["description"]) > 600 else ""))


books = get_books()

st.title("📚 Goodreads Book Explorer")
st.caption(
    f"{len(books)} books scraped from the Goodreads Choice Awards 2024 and three all-time "
    "'best books' lists. Recommendations use sentence embeddings (or TF-IDF) plus author and genre matches."
)

with st.sidebar:
    st.header("Filters")
    genres = sorted(g for g in books["category"].unique() if g != "List Import")
    chosen = st.multiselect("Choice Awards category", genres)
    themes = sorted(books["topic"].dropna().unique()) if "topic" in books else []
    chosen_themes = st.multiselect("Discovered theme", themes, help="Themes found by clustering embeddings")
    min_rating = st.slider("Minimum rating", 3.0, 5.0, 3.0, 0.1)
    max_pages = int(books["pages"].max())
    pages = st.slider("Pages", 0, max_pages, (0, max_pages), 50)
    st.divider()
    method_label = st.radio("Matching model", list(METHODS), help="Semantic understands meaning; "
                            "keyword matches exact words")
    quality = st.slider(
        "Favour higher-rated books", 0.0, 1.0, 0.1, 0.05,
        help="0 = pure similarity, 1 = just sort by rating",
    )


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    mask = df["rating"] >= min_rating
    mask &= df["pages"].fillna(0).between(*pages)
    if chosen:
        mask &= df["category"].isin(chosen)
    if chosen_themes:
        mask &= df["topic"].isin(chosen_themes)
    return df[mask]


API_URL = os.getenv("API_URL")  # set by docker-compose; unset on Streamlit Cloud


class ApiRecommender:
    """Same interface as BookRecommender, but calls the FastAPI service."""

    def __init__(self, base_url: str, method: str):
        self.base_url = base_url.rstrip("/")
        self.method = "keyword" if method == "tfidf" else "semantic"

    def _get(self, path: str, **params) -> pd.DataFrame:
        res = requests.get(f"{self.base_url}{path}", params={**params, "method": self.method}, timeout=60)
        res.raise_for_status()
        found = pd.DataFrame(res.json())
        extra = [c for c in ("topic", "year", "sentiment") if c in books]
        return found.merge(books[["book_url", *extra]], on="book_url", how="left") if len(found) else found

    def index_of(self, title: str) -> int:
        return int(books.index[books["title"] == title][0])

    def recommend(self, title: str, k: int, quality_weight: float) -> pd.DataFrame:
        return self._get("/recommend", title=title, k=min(k, 50), quality_weight=quality_weight)

    def search(self, query: str, k: int, quality_weight: float) -> pd.DataFrame:
        return self._get("/search", q=query, k=min(k, 50), quality_weight=quality_weight)


if API_URL:
    rec = ApiRecommender(API_URL, METHODS[method_label])
else:
    rec = get_recommender(books, METHODS[method_label])


tab_rec, tab_search, tab_explore, tab_models = st.tabs(
    ["🔁 More like this", "🔎 Search by idea", "📊 Explore", "🧠 How the models compare"]
)

with tab_rec:
    title = st.selectbox("Pick a book you liked", sorted(books["title"]), index=None,
                         placeholder="Start typing a title…")
    if title:
        picked = books.iloc[rec.index_of(title)]
        st.write(f"Because you liked **{picked['title']}** by {picked['author_name']}:")
        results = apply_filters(rec.recommend(title, k=60, quality_weight=quality)).head(10)
        if results.empty:
            st.info("No matches with the current filters. Try loosening them in the sidebar.")
        book_cards(results, show_score=True)

with tab_search:
    query = st.text_input("Describe what you want to read",
                          placeholder="e.g. a murder mystery in a small village")
    if query:
        results = apply_filters(rec.search(query, k=80, quality_weight=quality))
        results = results[results["similarity"] > 0].head(10)
        if results.empty:
            st.info("Nothing matched. Try different words or loosen the filters.")
        book_cards(results, show_score=True)

with tab_explore:
    view = apply_filters(books)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Books", len(view))
    c2.metric("Avg rating", f"{view['rating'].mean():.2f}" if len(view) else "–")
    c3.metric("Median pages", f"{view['pages'].median():.0f}" if len(view) else "–")
    c4.metric("Positive blurbs", f"{(view['sentiment'] == 'Positive').mean():.0%}" if len(view) else "–")

    left, right = st.columns(2)
    with left:
        fig = px.scatter(
            view, x="ratings", y="rating", color="category", log_x=True,
            hover_data=["title", "author_name"], title="Rating vs number of ratings",
            labels={"ratings": "Number of ratings (log)", "rating": "Average rating"},
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with right:
        genre_view = view[view["category"] != "List Import"]
        avg = genre_view.groupby("category")["rating"].mean().sort_values()
        fig = px.bar(avg, orientation="h", title="Average rating by category",
                     labels={"value": "Average rating", "category": ""})
        fig.update_layout(showlegend=False, xaxis_range=[3.5, 4.4])
        st.plotly_chart(fig, width="stretch")

    st.dataframe(
        view[[c for c in ["title", "author_name", "category", "topic", "rating", "ratings", "pages",
                          "year", "sentiment"] if c in view]],
        width="stretch", hide_index=True,
    )

with tab_models:
    reports = PROJECT_ROOT / "reports"
    st.subheader("Which text model works best?")
    st.write(
        "Each model is scored on two tasks. **Similar-book precision@5**: how often a book's 5 nearest "
        "neighbours share its Choice Awards category. **Search hit@5**: for 20 hand-written queries that "
        "describe a genre without naming it, how many of the top 5 results are in that genre."
    )
    if (reports / "model_comparison.csv").exists():
        st.dataframe(pd.read_csv(reports / "model_comparison.csv"), hide_index=True)
    st.subheader("Can the text predict the genre?")
    if (reports / "genre_classifier.csv").exists():
        st.dataframe(pd.read_csv(reports / "genre_classifier.csv"), hide_index=True)
    img = PROJECT_ROOT / "images"
    left, right = st.columns(2)
    if (img / "genre_confusion_matrix.png").exists():
        left.image(str(img / "genre_confusion_matrix.png"))
    if (img / "topics_avg_rating.png").exists():
        right.image(str(img / "topics_avg_rating.png"))
