"""Read-only recent Alpaca headline sentiment preview; does not fit or trade."""
import argparse
import pandas as pd

from news_data import DEFAULT_NEWS_CACHE, fetch_news_pages, make_news_session
from sentiment_analysis import score_headlines


def recent_articles(session, symbols, now, days):
    if not 1 <= days <= 30:
        raise ValueError("Choose 1–30 days")
    # Accommodate the delayed news feed. Do not use these articles in the
    # historical training experiment.
    end = pd.Timestamp(now).tz_convert("UTC") - pd.Timedelta(minutes=20)
    start = end - pd.Timedelta(days=days)
    articles = fetch_news_pages(session, symbols, start, end)
    unique = {}
    for article in articles:
        available = pd.Timestamp(article["updated_at"])
        if not start <= available <= end or not set(symbols).intersection(article["symbols"]):
            continue
        key = article["id"]
        old = unique.get(key)
        if old is None or available > pd.Timestamp(old["updated_at"]):
            unique[key] = article
    return sorted(unique.values(), key=lambda a: (a["updated_at"], a["id"]), reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=["AAPL", "NVDA", "GOOGL"])
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--revision", default=None)
    args = parser.parse_args()
    if not 1 <= args.days <= 30 or args.batch_size < 1:
        parser.error("Choose 1–30 days and a positive batch size")
    symbols = sorted(set(s.strip().upper() for s in args.symbols))
    from config import API_KEY, SECRET_KEY
    with make_news_session(API_KEY, SECRET_KEY) as session:
        articles = recent_articles(session, symbols, pd.Timestamp.now(tz="UTC"), args.days)
    if not articles:
        raise ValueError("No recent news available for requested symbols and dates")
    scores = score_headlines([a["headline"] for a in articles],
                             DEFAULT_NEWS_CACHE / "live", revision=args.revision,
                             batch_size=args.batch_size)
    rows = [{"updated_at": a["updated_at"], "symbols": ",".join(a["symbols"]),
             "headline": a["headline"], **score,
             "net_sentiment": score["positive"] - score["negative"]}
            for a, score in zip(articles, scores)]
    frame = pd.DataFrame(rows)
    print(f"Scored {len(frame):,} current headlines (showing 10 most recent):")
    print(frame.head(10).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nRead-only preview; no predictions, orders or training data were produced.")


if __name__ == "__main__":
    main()
