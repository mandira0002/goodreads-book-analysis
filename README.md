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
- **Search by idea:** semantic search, so "a detective hunting a killer" finds mysteries even
  when the blurb never uses those words
- **Explore:** filter by category, rating and length, with interactive charts and a data table
- **Discovered themes:** filter by topics found automatically by clustering the descriptions
- **Publisher insights:** which genres are under-served, and what length and tone go with engagement
- **"Why this book?":** every recommendation explains itself; with an API key, Claude writes a friendlier explanation
- **How the models compare:** the evaluation results below, live in the app
- A switch between semantic (embeddings) and keyword (TF-IDF) matching, and a slider to favour higher-rated books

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

## 🧠 Machine learning

### Recommender and semantic search

Books are represented in two ways and the app lets you switch between them:

- **TF-IDF** of title + description (keyword matching, scikit-learn)
- **Sentence embeddings** from `BAAI/bge-small-en-v1.5` (meaning matching), run through
  `fastembed` on ONNX Runtime, so the deployed app needs no PyTorch and fits free hosting.
  Book vectors are precomputed and cached in `data/`; only the user's query is embedded live.

Similarity is 80% text, 10% same author, 10% same Choice Awards genre, optionally blended
with a normalised rating score.

**Evaluation** (`python main.py ml`):

| Model | Similar-book genre precision@5 | Search genre hit@5 |
|---|---|---|
| Random baseline | 0.065 | – |
| TF-IDF | **0.243** | 0.29 |
| all-MiniLM-L6-v2 | 0.204 | 0.41 |
| **bge-small-en-v1.5** | 0.237 | **0.47** |

*Precision@5:* how often a nominee's 5 nearest neighbours share its category.
*Search hit@5:* 20 hand-written queries that describe a genre without naming it
("a haunted house with something evil inside"); share of top-5 results in that genre.

For book-to-book similarity, keywords and embeddings tie (both ~3.7× random), because
similar books share vocabulary. For **free-text search, embeddings win by 62%**
(0.47 vs 0.29), because users describe ideas in words the blurb doesn't use. That's why
semantic matching is the app's default.

### Genre classifier

Can a book's Choice Awards category be predicted from its description alone?
Logistic regression, 5-fold stratified cross-validation, 15 categories:

| Features | Accuracy |
|---|---|
| Majority-class baseline | 0.069 |
| TF-IDF | 0.381 |
| all-MiniLM-L6-v2 | 0.360 |
| **bge-small-en-v1.5** | **0.471** |

Embeddings reach **6.8× the baseline**. The confusion matrix shows where the model fails, and
it's mostly the labels' fault: *Audiobook*, *Debut Novel* and *Fiction* are formats or
career stages, not content genres, and *Young Adult Fantasy* vs *Romantasy* vs *Fantasy*
overlap heavily. Content genres such as Nonfiction, Romantasy, Horror and Mystery reach 70–80%.

### Topic discovery

K-means on the embeddings (k chosen by silhouette score) finds 12 themes. Each one is
named by its most distinctive words using class-based TF-IDF, BERTopic-style, with
character names filtered out. Classic children's and fantasy series, and big-idea
non-fiction (Gladwell-style), rate highest. Dark/horror and contemporary romance themes
rate lowest.

<p align="center">
  <img src="images/genre_confusion_matrix.png" width="49%">
  <img src="images/topics_avg_rating.png" width="49%">
</p>

### Rating regression

Full regression output is in [`reports/regression_summary.txt`](reports/regression_summary.txt).

## 💼 Business layer

### Publisher insights (`python main.py insights`, and the app's Insights tab)

Framed as *"what should a publisher acquire next?"* using the 2024 Choice Awards nominees.
Full tables in [`reports/publisher_insights.md`](reports/publisher_insights.md).

- **Biggest opportunity: History & Biography.** Average rating 4.12, but the median book
  has only ~4,800 ratings: a loyal, satisfied audience with room for more titles.
  (Opportunity score = satisfaction z-score minus audience-size z-score.)
- **Most saturated: Mystery & Thriller.** ~143,000 ratings per book but the second-lowest
  average rating (3.87): big, crowded, and harder to delight.
- **Where the fans are: Romance** drew the most Choice Awards votes (~753,000).
- **Length:** 350–449-page books get the most votes; 450+ pages rate highest (4.13).
- **Classics vs new:** all-time list books have 38× the ratings of 2024 nominees, with
  similar average scores (4.12 vs 3.99).
- **Tone (a hint, not a conclusion):** books with negative-sounding blurbs got about half
  the votes of positive ones, but there are only 15 of them.

### "Why this book?" explanations

Each recommendation gets an explanation built from evidence the recommender actually used:
distinctive words both descriptions share (TF-IDF overlap), same author, same genre, same
discovered theme, and the rating difference. No API key is needed for this.

If an `ANTHROPIC_API_KEY` is configured, an **"Explain with Claude"** button sends both
descriptions and that evidence to Claude (`claude-opus-5-5`, low effort), which writes a
two-sentence explanation grounded in the same facts. Cost and safety guards:

- answers are **cached per book pair**, so repeat clicks don't call the API again
- at most **10 AI explanations per visitor session**
- the prompt tells Claude to use only facts in the input and avoid spoilers
- refusals, rate limits and network errors fall back to the rule-based explanation, and
  server-side model fallbacks are enabled for refusals

To turn it on in Streamlit Cloud: **App → Settings → Secrets** and add
`ANTHROPIC_API_KEY = "sk-ant-..."`. Locally: `export ANTHROPIC_API_KEY=...`.

## 🏗️ Architecture

```mermaid
flowchart LR
    GR[(Goodreads)] -->|requests + BeautifulSoup| S[scraper.py]
    S --> RAW[(SQLite: raw books)]
    RAW -->|build-db| N[(Normalised tables<br/>catalog · authors · categories<br/>rating_snapshots + SQL views)]
    RAW --> ML[ML layer<br/>TF-IDF · bge-small embeddings<br/>classifier · topics]
    ML --> API[FastAPI<br/>/recommend /search /books /stats]
    N --> API
    API --> UI[Streamlit app]
    ML --> UI
    GHA[GitHub Action<br/>monthly cron] -->|refresh ratings| N
```

- **REST API (FastAPI):** `/recommend`, `/search`, `/books` (filters + pagination),
  `/stats/categories` (served from a SQL view) and `/health`, with typed Pydantic responses,
  input validation and auto-generated docs at `/docs`.
- **Docker:** one image runs both services; `docker compose up` starts the API and the app,
  and the app talks to the API over the internal network (`API_URL`). The embedding model
  is baked into the image, so containers start without downloading anything.
  On Streamlit Cloud, where only the app runs, it uses the same library in-process.
- **Relational model:** the raw scrape (one row per book per list) is normalised into
  `catalog`, `authors`, `categories`, a `book_categories` join table with votes, and
  `rating_snapshots`. Views (`v_book_latest`, `v_category_stats`, `v_author_stats`,
  `v_rating_trend` with `LAG()` window functions) power the API's statistics.
- **Data pipeline:** a scheduled GitHub Action re-visits every book on the 1st of each
  month, appends today's rating to `rating_snapshots`, and commits the database, so the
  project builds its own time series of how ratings change.
- **CI:** lint, 37 tests (unit, API, database, app smoke test), the analysis pipeline,
  and a Docker build plus container health check on every push.

### Run with Docker

```bash
docker compose up --build
# API:  http://localhost:8000/docs
# App:  http://localhost:8501
```

Example API calls:

```bash
curl "localhost:8000/search?q=a%20haunted%20house&k=5"
curl "localhost:8000/recommend?title=The%20Martian&method=keyword"
curl "localhost:8000/books?category=Horror&min_rating=4"
curl "localhost:8000/stats/categories"
```

## Tech stack

- **Scraping:** `requests`, `BeautifulSoup`
- **Storage:** SQLite
- **Analysis:** `pandas`, `numpy`, `statsmodels` (OLS regression), `TextBlob` (sentiment)
- **Machine learning:** `scikit-learn` (TF-IDF, logistic regression, k-means, cross-validation),
  `fastembed` / ONNX sentence embeddings (bge-small, MiniLM)
- **Visualisation and app:** `matplotlib`, `seaborn`, `plotly`, `streamlit`
- **LLM:** Anthropic Claude API (grounded explanations, caching, rate-limit guards)
- **Backend and ops:** FastAPI, Pydantic, Uvicorn, Docker / docker-compose, SQL views and window functions
- **Quality:** `pytest` (unit, API, database, app smoke tests), `ruff` linting, GitHub Actions CI + scheduled jobs

## Project structure

```
├── app.py                   # Streamlit web app (in-process, or via the API when API_URL is set)
├── api/main.py              # FastAPI service
├── Dockerfile, docker-compose.yml
├── main.py                  # CLI: scrape / analyze / evaluate / all
├── src/goodreads/
│   ├── config.py            # paths, URLs, settings in one place
│   ├── scraper.py           # Goodreads scraper -> SQLite
│   ├── data.py              # load + clean (types, duplicates, placeholders)
│   ├── database.py          # normalised schema, rating snapshots, SQL views
│   ├── descriptive.py       # summary stats and charts
│   ├── sentiment.py         # TextBlob sentiment + charts
│   ├── regression.py        # OLS models for average rating
│   ├── recommender.py       # content-based recommender (TF-IDF or embeddings)
│   ├── embeddings.py        # sentence embeddings + on-disk cache
│   ├── ml.py                # model comparison, genre classifier, topic discovery
│   ├── insights.py          # publisher scorecard, length/tone/era analysis
│   ├── explain.py           # "why this book?" (rule-based + Claude API)
│   └── plotting.py          # shared chart styling
├── .github/workflows/       # CI + monthly rating refresh
├── data/books.db            # raw scrape (600 rows, 504 unique books) + normalised tables
├── data/embeddings_*.npz    # cached book embeddings, data/topics.csv: theme per book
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
python main.py ml           # compare models, train genre classifier, discover topics
python main.py insights     # publisher insights report
python main.py build-db     # build normalised tables + SQL views
uvicorn api.main:app        # run the API (pip install -r requirements-api.txt)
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
- With ~500 books and 20 test queries, the evaluation numbers are indicative, not precise.
  A larger scrape and user click data would allow proper A/B-style evaluation.
- Topic labels come from keywords, so a few clusters (e.g. "man, work, women, war") are broad.
- The first rating snapshot is dated May 2025 as an approximation: the original scrape
  wasn't timestamped, and the course presentation built from it was last edited then.
- Goodreads changes its HTML over time; selectors in `scraper.py` may need updating.

## Data and ethics

Data was collected from publicly visible Goodreads pages for a one-off academic project,
at a slow request rate. Please respect Goodreads' terms of service if you re-run the
scraper.

## Author

**Mandy** · [GitHub @mandira0002](https://github.com/mandira0002) · [LinkedIn](https://www.linkedin.com/in/mandira-gutta-63b473199/) · [mandira0002@gmail.com](mailto:mandira0002@gmail.com)
