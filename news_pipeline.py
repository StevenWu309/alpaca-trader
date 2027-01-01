"""Orchestrate optional news research without changing price-only experiments."""
from pathlib import Path

import pandas as pd

from news_data import load_historical_news, make_news_session
from news_features import assign_news_sessions, build_news_features, build_session_cutoffs
from sentiment_analysis import score_headlines


def add_historical_news(featured, spy, client, api_key, secret_key, start, end,
                        cache_dir, refresh=False, revision=None, batch_size=16):
    from alpaca.trading.requests import GetCalendarRequest
    symbols = sorted(featured["symbol"].unique())
    dates = spy["timestamp"].dt.tz_convert("America/New_York").dt.date
    calendar = client.get_calendar(GetCalendarRequest(start=dates.min(), end=dates.max()))
    schedule = build_session_cutoffs(spy, calendar)
    cache_dir = Path(cache_dir)
    with make_news_session(api_key, secret_key) as session:
        articles = load_historical_news(session, symbols, start, end, cache_dir, refresh)
    # Avoid scoring headlines after the last usable signal cutoff.
    articles = [a for a in articles if pd.Timestamp(a["updated_at"]) <= schedule["cutoff"].iloc[-1]]
    if not articles:
        raise ValueError("No accessible historical headlines in research interval")
    print(f"Unique usable news articles: {len(articles):,}", flush=True)
    scores = score_headlines([article["headline"] for article in articles],
                             cache_dir, revision=revision, batch_size=batch_size)
    events = assign_news_sessions(articles, scores, schedule, symbols)
    enriched = build_news_features(featured, schedule, events)
    if not enriched["has_news"].any():
        raise ValueError("No news aligned with observed stock sessions")
    coverage = enriched.groupby("symbol")["has_news"].agg(["sum", "mean"])
    print("\nNews coverage (sessions with news, fraction of observed sessions):")
    print(coverage.round(4).to_string())
    print(f"Total stock-session news coverage: {enriched['has_news'].mean():.2%}")
    if len(enriched) != len(featured):
        raise ValueError("News merge changed market row count")
    return enriched
