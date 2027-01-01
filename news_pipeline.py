"""Orchestrate optional news research without changing price-only experiments."""
from pathlib import Path

import pandas as pd

from news_data import load_historical_news, make_news_session
from news_features import assign_news_sessions, build_news_features, build_session_cutoffs
from sentiment_analysis import score_headlines


def add_historical_news(featured, spy, client, api_key, secret_key, start, end,
                        cache_dir, refresh=False, revision=None, batch_size=16,
                        source="alpaca", archive_path=None, *, verbose=True):
    from alpaca.trading.requests import GetCalendarRequest
    symbols = sorted(featured["symbol"].unique())
    dates = spy["timestamp"].dt.tz_convert("America/New_York").dt.date
    calendar = client.get_calendar(GetCalendarRequest(start=dates.min(), end=dates.max()))
    schedule = build_session_cutoffs(spy, calendar)
    cache_dir = Path(cache_dir)
    if source == "fnspid":
        from archive_news import load_archive_news, report_archive_coverage
        articles = load_archive_news(symbols, start, end, cache_dir,
                                     local_path=archive_path, refresh=refresh)
        report_archive_coverage(articles, symbols, start, end, verbose=verbose)
    elif source == "alpaca":
        with make_news_session(api_key, secret_key) as session:
            articles = load_historical_news(session, symbols, start, end, cache_dir, refresh)
    else:
        raise ValueError(f"Unknown news source: {source}")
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
    if verbose:
        print("\nNews coverage (sessions with news, fraction of observed sessions):")
        print(coverage.round(4).to_string())
    by_year = enriched.groupby(enriched["timestamp"].dt.year)["has_news"].agg(["sum", "mean"])
    if verbose:
        print("\nNews coverage by observed session year:")
        print(by_year.round(4).to_string())
    else:
        yearly = ", ".join(f"{year}: {fraction:.1%}" for year, fraction in by_year["mean"].items())
        print(f"Yearly news coverage: {yearly}")
        absent = coverage.index[coverage["sum"] == 0].tolist()
        if absent:
            print(f"No news for {len(absent)} stocks: {', '.join(absent[:5])}"
                  + (" (more omitted)" if len(absent) > 5 else ""))
    if (by_year["sum"] == 0).any():
        raise ValueError("At least one research year has no aligned news")
    print(f"Total stock-session news coverage: {enriched['has_news'].mean():.2%}")
    if len(enriched) != len(featured):
        raise ValueError("News merge changed market row count")
    return enriched
