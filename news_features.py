"""Align headline sentiment to actual exchange closes and build causal features."""
from datetime import datetime, time

import numpy as np
import pandas as pd

from news_data import normalize_article

MARKET_TZ = "America/New_York"
NEWS_FEATURE_COLUMNS = [
    "news_count_1d", "news_count_5d", "news_count_20d",
    "sentiment_mean_1d", "sentiment_mean_5d", "sentiment_change_5d",
    "positive_news_ratio_5d", "negative_news_ratio_5d",
    "sentiment_dispersion_5d", "relative_news_volume", "has_news"
]


def build_session_cutoffs(spy_df, calendar):
    """Match each SPY daily bar to its actual regular-session closing time.

    The bar's timestamp denotes a session date, not the moment of its close.
    Calendar handles early closings, holidays and Eastern daylight saving time.
    """
    timestamps = pd.DatetimeIndex(spy_df["timestamp"]).sort_values()
    if timestamps.empty or timestamps.tz is None or not timestamps.is_unique:
        raise ValueError("Expected unique timezone-aware benchmark bar timestamps")
    dates = timestamps.tz_convert(MARKET_TZ).date
    if len(set(dates)) != len(dates):
        raise ValueError("Expected one daily benchmark bar per session")
    closes = {}
    for session in calendar:
        day = pd.Timestamp(session.date).date()
        if not dates[0] <= day <= dates[-1]:
            continue
        if day in closes:
            raise ValueError("Duplicate calendar session")
        value = session.close
        if isinstance(value, time):
            value = datetime.combine(day, value)
        elif isinstance(value, str) and len(value) <= 8:
            value = f"{day} {value}"
        close = pd.Timestamp(value)
        if close.tzinfo is None:
            close = close.tz_localize(MARKET_TZ)
        if close.tz_convert(MARKET_TZ).date() != day:
            raise ValueError("Calendar closing time does not match its session date")
        closes[day] = close.tz_convert("UTC")
    if set(closes) != set(dates):
        raise ValueError("SPY sessions do not match the supplied exchange calendar")
    schedule = pd.DataFrame({
        "timestamp": timestamps, "cutoff": [closes[day] for day in dates]
    })
    if not schedule["cutoff"].is_monotonic_increasing:
        raise ValueError("Calendar closing times are not increasing")
    return schedule


def assign_news_sessions(articles, scores, schedule, symbols):
    """Expand articles only to matched symbols and the first close at/after update.

    Identical headlines for a ticker on the same session count once. Sentiment
    applies to the whole headline, not necessarily separately to each ticker.
    """
    if len(articles) != len(scores):
        raise ValueError("Article/score count mismatch")
    symbols = set(symbols)
    cutoffs = pd.DatetimeIndex(schedule["cutoff"])
    dates = pd.DatetimeIndex(schedule["timestamp"])
    if (cutoffs.empty or not cutoffs.is_unique or not cutoffs.is_monotonic_increasing
            or not dates.is_unique or cutoffs.tz is None or dates.tz is None):
        raise ValueError("Invalid session schedule")
    rows = []
    for article, score in zip(articles, scores):
        article = normalize_article(article)
        available_at = pd.Timestamp(article["updated_at"])
        position = cutoffs.searchsorted(available_at, side="left")
        if position == len(cutoffs):
            continue
        p, n, u = (float(score[label]) for label in ("positive", "negative", "neutral"))
        if not all(np.isfinite(x) and 0 <= x <= 1 for x in (p, n, u)) or not np.isclose(p+n+u, 1, atol=.001):
            raise ValueError("Invalid sentiment score")
        net = p - n
        for symbol in symbols.intersection(article["symbols"]):
            rows.append({
                "symbol": symbol, "timestamp": dates[position],
                "available_at": available_at, "id": article["id"],
                "headline_key": article["headline"].casefold(),
                "net": net, "net_squared": net ** 2,
                "positive": int(p > max(n, u)), "negative": int(n > max(p, u))
            })
    columns = ["symbol", "timestamp", "available_at", "id", "headline_key",
               "net", "net_squared", "positive", "negative"]
    if not rows:
        return pd.DataFrame(columns=columns)
    return (pd.DataFrame(rows).sort_values(["available_at", "id"])
            .drop_duplicates(["symbol", "timestamp", "headline_key"])
            .reset_index(drop=True))


def _safe_ratio(numerator, denominator):
    return numerator / denominator.where(denominator > 0)


def build_news_features(featured_df, schedule, events):
    """Generate daily and trailing-session aggregates without future rows.

    No coverage is encoded as count=0 and neutral-valued aggregate, with
    counts and has_news distinguishing no news from neutral news.
    """
    if featured_df.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("Duplicate stock sessions")
    symbols = sorted(featured_df["symbol"].unique())
    dates = pd.DatetimeIndex(schedule["timestamp"])
    if not featured_df["timestamp"].isin(dates).all():
        raise ValueError("Stock row without session cutoff")
    if events.empty:
        raise ValueError("No matched historical news; inspect data access and dates")
    if not set(events["symbol"]).issubset(symbols) or not events["timestamp"].isin(dates).all():
        raise ValueError("News event outside requested universe or calendar")
    index = pd.MultiIndex.from_product([symbols, dates], names=["symbol", "timestamp"])
    grouped = events.groupby(["symbol", "timestamp"]).agg(
        count=("id", "size"), total=("net", "sum"), squared=("net_squared", "sum"),
        positive=("positive", "sum"), negative=("negative", "sum")
    ).reindex(index, fill_value=0)
    frames = []
    for _, group in grouped.groupby(level="symbol", sort=False):
        count = group["count"]
        total = group["total"]
        rolling5 = group.rolling(5, min_periods=1).sum()
        average5 = _safe_ratio(rolling5["total"], rolling5["count"]).fillna(0)
        variance5 = (_safe_ratio(rolling5["squared"], rolling5["count"]) - average5 ** 2)
        prior20 = count.shift(1).rolling(20, min_periods=1).mean()
        result = pd.DataFrame(index=group.index)
        result["news_count_1d"] = count
        result["news_count_5d"] = rolling5["count"]
        result["news_count_20d"] = count.rolling(20, min_periods=1).sum()
        result["sentiment_mean_1d"] = _safe_ratio(total, count).fillna(0)
        result["sentiment_mean_5d"] = average5
        result["sentiment_change_5d"] = average5 - average5.shift(5).fillna(0)
        result["positive_news_ratio_5d"] = _safe_ratio(rolling5["positive"], rolling5["count"]).fillna(0)
        result["negative_news_ratio_5d"] = _safe_ratio(rolling5["negative"], rolling5["count"]).fillna(0)
        result["sentiment_dispersion_5d"] = np.sqrt(variance5.clip(lower=0)).fillna(0)
        # Add one to stabilize the ratio when prior coverage was zero.
        result["relative_news_volume"] = (count + 1) / (prior20.fillna(0) + 1)
        result["has_news"] = (count > 0).astype(int)
        frames.append(result)
    news = pd.concat(frames).reset_index()
    return featured_df.merge(news, on=["symbol", "timestamp"], how="left",
                             validate="one_to_one")
