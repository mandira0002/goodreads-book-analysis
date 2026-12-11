"""Streamlit app: explore Goodreads books and get recommendations.

Run locally with:  streamlit run app.py
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from goodreads.data import load_books  # noqa: E402
from goodreads.recommender import BookRecommender  # noqa: E402
from goodreads.sentiment import add_sentiment  # noqa: E402

st.set_page_config(page_title="Goodreads Book Explorer", page_icon="📚", layout="wide")


@st.cache_data
def get_books() -> pd.DataFrame:
    books = add_sentiment(load_books())
    books["year"] = pd.to_numeric(books["publication_info"].str.extract(r"(\d{4})")[0], errors="coerce")
    # one row per title for browsing (a book can be nominated in two categories)
    return books.drop_duplicates("title").reset_index(drop=True)


@st.cache_resource
def get_recommender(books: pd.DataFrame) -> BookRecommender:
    return BookRecommender(books)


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
rec = get_recommender(books)

st.title("📚 Goodreads Book Explorer")
st.caption(
    f"{len(books)} books scraped from the Goodreads Choice Awards 2024 and three all-time "
    "'best books' lists. Recommendations use TF-IDF text similarity plus author and genre matches."
)

with st.sidebar:
    st.header("Filters")
    genres = sorted(g for g in books["category"].unique() if g != "List Import")
    chosen = st.multiselect("Choice Awards category", genres)
    min_rating = st.slider("Minimum rating", 3.0, 5.0, 3.0, 0.1)
    max_pages = int(books["pages"].max())
    pages = st.slider("Pages", 0, max_pages, (0, max_pages), 50)
    st.divider()
    quality = st.slider(
        "Favour higher-rated books", 0.0, 1.0, 0.1, 0.05,
        help="0 = pure similarity, 1 = just sort by rating",
    )


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    mask = df["rating"] >= min_rating
    mask &= df["pages"].fillna(0).between(*pages)
    if chosen:
        mask &= df["category"].isin(chosen)
    return df[mask]


tab_rec, tab_search, tab_explore = st.tabs(["🔁 More like this", "🔎 Search by idea", "📊 Explore"])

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
        view[["title", "author_name", "category", "rating", "ratings", "pages", "year", "sentiment"]],
        width="stretch", hide_index=True,
    )
