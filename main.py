"""Command-line entry point.

    python main.py analyze   # build charts + reports from data/books.db
    python main.py scrape    # (re)scrape Goodreads into data/books.db
    python main.py evaluate  # score the recommender
    python main.py ml        # embeddings: model comparison, genre classifier, topics
    python main.py insights  # publisher insights -> reports/publisher_insights.md
    python main.py build-db  # build normalised tables + SQL views from the raw scrape
    python main.py refresh   # re-visit every book and log today's rating (monthly job)
    python main.py all       # scrape, then analyze
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from goodreads import database, descriptive, insights, ml, regression, scraper, sentiment  # noqa: E402
from goodreads.config import PROJECT_ROOT  # noqa: E402
from goodreads.data import load_books  # noqa: E402
from goodreads.recommender import BookRecommender, genre_precision_at_k, random_baseline  # noqa: E402

REPORTS_DIR = PROJECT_ROOT / "reports"


def analyze() -> None:
    df = load_books()
    print("\n--- Dataset summary ---")
    for key, value in descriptive.summary(df).items():
        print(f"{key:>18}: {value}")

    charts = descriptive.make_charts(df)

    scored = sentiment.add_sentiment(df)
    charts += sentiment.make_charts(scored)
    print("\n--- Description sentiment ---")
    print(scored["sentiment"].value_counts().to_string())

    REPORTS_DIR.mkdir(exist_ok=True)
    report = regression.run(df)
    (REPORTS_DIR / "regression_summary.txt").write_text(report)
    scored.groupby("sentiment")["rating"].agg(["count", "mean"]).round(3).to_csv(
        REPORTS_DIR / "rating_by_sentiment.csv"
    )

    print(f"\nSaved {len(charts)} charts to images/ and reports to reports/")


def evaluate() -> None:
    rec = BookRecommender(load_books())
    p5, base = genre_precision_at_k(rec, k=5), random_baseline(rec)
    print(f"Genre precision@5: {p5:.3f}  (random baseline {base:.3f}, lift {p5 / base:.1f}x)")


def run_ml() -> None:
    df = load_books()
    REPORTS_DIR.mkdir(exist_ok=True)

    comparison = ml.compare_models(df)
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv")
    print("\n--- Recommender / search quality ---")
    print(comparison.to_string())

    classifier, _ = ml.genre_classifier(df)
    classifier.to_csv(REPORTS_DIR / "genre_classifier.csv")
    print("\n--- Genre classifier (5-fold CV accuracy) ---")
    print(classifier.to_string())

    topics, k, _ = ml.discover_topics(df)
    topics.to_csv(REPORTS_DIR / "topics.csv")
    print(f"\n--- {k} themes discovered ---")
    print(topics.to_string())


def run_insights() -> None:
    books = sentiment.add_sentiment(load_books()).drop_duplicates("title")  # same view as the app
    REPORTS_DIR.mkdir(exist_ok=True)
    card = insights.category_scorecard(books).round(3)
    lines = ["# Publisher insights", "", *[f"- {f}" for f in insights.headline_findings(books)], "",
             "## Category scorecard", "", card.to_markdown(), "",
             "## Book length (2024 nominees, excluding audiobooks)", "",
             insights.length_effect(books).round(2).to_markdown(), "",
             "## Blurb tone", "", insights.tone_effect(books).round(2).to_markdown(), ""]
    (REPORTS_DIR / "publisher_insights.md").write_text("\n".join(lines))
    print("\n".join(lines[:9]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Goodreads book scraping and analysis")
    parser.add_argument(
        "command",
        choices=["scrape", "analyze", "evaluate", "ml", "insights", "build-db", "refresh", "all"],
    )
    parser.add_argument("--max-books", type=int, default=100, help="books per Goodreads list")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command in ("scrape", "all"):
        scraper.run(max_books_per_list=args.max_books)
    if args.command in ("scrape", "build-db", "all"):
        print(database.build())
    if args.command == "refresh":
        database.build()
        scraper.refresh()
    if args.command in ("analyze", "all"):
        analyze()
    if args.command == "evaluate":
        evaluate()
    if args.command == "ml":
        run_ml()
    if args.command == "insights":
        run_insights()


if __name__ == "__main__":
    main()
