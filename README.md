# Goodreads Book Analysis: Scraping, Sentiment and Ratings

[![CI](https://github.com/mandira0002/goodreads-book-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/mandira0002/goodreads-book-analysis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://goodreads-book-explorer.streamlit.app/)

An end-to-end data project built for the *Business Programming* course of my
Master's in Information Technology. It **scrapes ~500 books from Goodreads**,
stores them in **SQLite**, and analyses what separates highly rated books from
the rest using **descriptive statistics, NLP sentiment analysis and linear
regression**.

## 🔎 Live app: [Goodreads Book Explorer](https://goodreads-book-explorer.streamlit.app/)

**👉 Try it: [goodreads-book-explorer.streamlit.app](https://goodreads-book-explorer.streamlit.app/)**
(if it has been idle, click "wake up" and give it ~30 seconds)

An interactive web app (Streamlit) built on the scraped data:

- **More like this:** pick a book and get 10 similar ones, with covers and links
- **Search by idea:** describe what you want ("a murder mystery in a small village")
- **Explore:** filter by category, rating and length, with interactive charts and a data table
- A slider to trade off pure similarity against higher-rated books

Run it locally with `streamlit run app.py`.

**Questions explored**

1. Which genres and authors dominate the Goodreads Choice Awards and "best books" lists?
2. Do some genres get consistently higher ratings than others?
3. Is the tone of a book's description (positive / neutral / negative) related to its genre or rating?
4. Can popularity signals (number of ratings, reviews, votes) and length predict a book's average rating?

## Key findings

| | |
|---|---|
| Books analysed (after de-duplication) | **504** across 16 categories, 421 authors |
| Average rating | **4.06** / 5 (range 3.43 to 4.63) |
| Median length | **368 pages** |
| Description sentiment | 55% positive, 41% neutral, 5% negative |

- **Non-fiction outscores fiction.** Among 2024 Choice Awards nominees, Audiobook (4.24),
  Nonfiction (4.17) and History & Biography (4.14) have the highest average ratings, while
  Horror (3.77) and Mystery & Thriller (3.87) have the lowest.
- **Description tone tracks genre, not quality.** Memoir and Romance blurbs are the most
  positive, Horror and Romantasy the most negative, but average rating barely moves with
  sentiment (negative 3.94, neutral 4.05, positive 4.07).
- **Popularity predicts rating only weakly** (R² ≈ 0.11). Books with more ratings and more
  Choice Awards votes score slightly higher; holding ratings fixed, *more written reviews*
  is associated with a *lower* rating, which suggests that polarising books attract reviews.

<p align="center">
  <img src="images/top_avg_rating.png" width="49%">
  <img src="images/sentiment_per_category.png" width="49%">
</p>

<details>
<summary>More charts</summary>

<p align="center">
  <img src="images/top_categories.png" width="49%">
  <img src="images/top_authors.png" width="49%">
  <img src="images/pages_distribution.png" width="49%">
  <img src="images/sentiment_pie_chart.png" width="35%">
</p>
</details>

### Recommender

Each book is turned into a **TF-IDF vector** of its title and description. Similarity
between books is 80% text cosine similarity, 10% same author and 10% same Choice Awards
genre, optionally blended with a normalised rating score.

**Offline evaluation:** for the Choice Awards nominees, 24% of each book's top-5
text-only neighbours share its genre, against 6.5% for random picks, a **3.7× lift**
using descriptions alone. Run it with `python main.py evaluate`.

Full regression output is in [`reports/regression_summary.txt`](reports/regression_summary.txt).

## Tech stack

- **Scraping:** `requests`, `BeautifulSoup`
- **Storage:** SQLite
- **Analysis:** `pandas`, `numpy`, `statsmodels` (OLS regression), `TextBlob` (sentiment)
- **Machine learning:** `scikit-learn` (TF-IDF, cosine similarity recommender)
- **Visualisation and app:** `matplotlib`, `seaborn`, `plotly`, `streamlit`
- **Quality:** `pytest` unit tests, `ruff` linting, GitHub Actions CI

## Project structure

```
├── app.py                   # Streamlit web app
├── main.py                  # CLI: scrape / analyze / evaluate / all
├── src/goodreads/
│   ├── config.py            # paths, URLs, settings in one place
│   ├── scraper.py           # Goodreads scraper -> SQLite
│   ├── data.py              # load + clean (types, duplicates, placeholders)
│   ├── descriptive.py       # summary stats and charts
│   ├── sentiment.py         # TextBlob sentiment + charts
│   ├── regression.py        # OLS models for average rating
│   ├── recommender.py       # TF-IDF content-based recommender + evaluation
│   └── plotting.py          # shared chart styling
├── data/books.db            # the scraped dataset (600 rows, 504 unique books)
├── images/                  # generated charts
├── reports/                 # generated regression + sentiment tables
└── tests/                   # unit tests + app smoke test
```

## Run it yourself

```bash
git clone https://github.com/mandira0002/goodreads-book-analysis.git
cd goodreads-book-analysis
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m textblob.download_corpora lite

streamlit run app.py        # open the web app at http://localhost:8501
python main.py analyze      # rebuild every chart and report from data/books.db
python main.py evaluate     # score the recommender
python main.py scrape       # optional: re-scrape Goodreads (takes ~20 minutes)
```

Run the tests with `pip install -r requirements-dev.txt && pytest`.

## Method

1. **Data collection.** The scraper visits every category of the
   [Goodreads Choice Awards 2024](https://www.goodreads.com/choiceawards/best-books-2024)
   (15 categories × 20 nominees) and the top 100 books from three popular Goodreads lists,
   then opens each book page for rating, rating/review counts, pages, description and
   publication date. Requests are throttled and each book is saved independently, so one
   broken page never stops the run.
2. **Cleaning.** Pages are cast to numbers (0 treated as missing), placeholder descriptions
   are blanked, and 96 duplicate rows (books that appeared on more than one list) are removed, keeping
   the Choice Awards record because it carries genre and vote count.
3. **Sentiment.** TextBlob polarity (−1 to 1) on each description, labelled Positive
   (> 0.1), Negative (< −0.1) or Neutral.
4. **Regression.** OLS of average rating on pages, log(ratings) and log(reviews) for all
   books, plus log(votes) for Choice Awards nominees. Counts are log-transformed because
   they are heavily right-skewed.

## Limitations and next steps

- TextBlob is a lexicon model and reads plot words like "murder" as negative, so it
  measures the tone of a blurb, not reader opinion. Scoring actual user reviews with a
  transformer model would be a stronger test.
- The sample is curated "best" books, so ratings sit in a narrow 3.4 to 4.6 band, which
  limits how much any model can explain.
- TF-IDF only matches shared words, so recommendations beyond the top few can drift.
  Sentence-transformer embeddings would capture meaning ("small village" ≈ "quiet town").
- Goodreads changes its HTML over time; selectors in `scraper.py` may need updating.

## Data and ethics

Data was collected from publicly visible Goodreads pages for a one-off academic project,
at a slow request rate. Please respect Goodreads' terms of service if you re-run the
scraper.

## Author

**Mandy** · [GitHub @mandira0002](https://github.com/mandira0002)
