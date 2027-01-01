"""Historical headline retrieval from Alpaca; raw caches stay local."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

NEWS_URL = "https://data.alpaca.markets/v1beta1/news"
DEFAULT_NEWS_CACHE = Path("data/news_cache")
CACHE_SCHEMA = 1


def _utc(value):
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError("Expected timezone-aware news timestamp")
    return timestamp.tz_convert("UTC")


def normalize_article(article):
    """Use latest update time, never pretend revised text was known earlier."""
    created = _utc(article["created_at"])
    updated = _utc(article["updated_at"])
    headline = article["headline"]
    symbols = article["symbols"]
    if not isinstance(headline, str) or not headline.strip():
        raise ValueError("Missing news headline")
    if not isinstance(symbols, list) or not all(
        isinstance(s, str) and s.strip() for s in symbols
    ):
        raise ValueError("Invalid article symbols")
    if updated < created:
        raise ValueError("Article updated before publication")
    article_id = article["id"]
    if not isinstance(article_id, int) or isinstance(article_id, bool):
        raise ValueError("Invalid news article ID")
    return {
        "id": article_id, "headline": " ".join(headline.split()),
        "created_at": created.isoformat(), "updated_at": updated.isoformat(),
        "symbols": sorted(set(s.upper() for s in symbols))
    }


def make_news_session(api_key, secret_key):
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    session = requests.Session()
    session.headers.update({
        "APCA-API-KEY-ID": api_key,
        "APCA-API-SECRET-KEY": secret_key
    })
    retry = Retry(total=5, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",), respect_retry_after_header=True)
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def fetch_news_pages(session, symbols, start, end):
    """Fetch every page. Never cache partial results or swallow API failures."""
    params = {
        "symbols": ",".join(symbols), "start": _utc(start).isoformat(),
        "end": _utc(end).isoformat(), "sort": "asc", "limit": 50,
        "include_content": "false", "exclude_contentless": "false"
    }
    records = []
    seen_tokens = set()
    while True:
        response = session.get(NEWS_URL, params=params, timeout=60)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload.get("news"), list) or "next_page_token" not in payload:
            raise ValueError("Unexpected Alpaca news response")
        records.extend(normalize_article(record) for record in payload["news"])
        token = payload["next_page_token"]
        if token is None:
            return records
        if not isinstance(token, str) or not token or token in seen_tokens:
            raise ValueError("Invalid or repeated news pagination token")
        seen_tokens.add(token)
        params["page_token"] = token


def _month_windows(start, end):
    cursor = start
    while cursor < end:
        boundary = (cursor.normalize().replace(day=1) + pd.offsets.MonthBegin(1))
        stop = min(boundary, end)
        yield cursor, stop
        cursor = stop


def _write_json_atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                encoding="utf-8") as handle:
            tmp = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False)
        os.replace(tmp, path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def load_historical_news(session, symbols, start, end,
                         cache_dir=DEFAULT_NEWS_CACHE, refresh=False):
    """Cache each completed monthly query; end is exclusive in our dataset.

    Alpaca's API end is inclusive and returns latest article revisions. Filter
    by update timestamps and deduplicate overlapping windows. A revised record
    available after end is excluded rather than backdated.
    """
    start, end = _utc(start), _utc(end)
    symbols = sorted(set(s.strip().upper() for s in symbols))
    if not symbols or not all(symbols) or start >= end:
        raise ValueError("Expected symbols and a nonempty news interval")
    cache_dir = Path(cache_dir)
    records = {}
    for lo, hi in _month_windows(start, end):
        query = {"schema": CACHE_SCHEMA, "url": NEWS_URL, "symbols": symbols,
                 "start": lo.isoformat(), "end": hi.isoformat()}
        key = hashlib.sha256(json.dumps(query, sort_keys=True).encode()).hexdigest()[:24]
        path = cache_dir / "raw" / f"{key}.json"
        if path.exists() and not refresh:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("query") != query or not isinstance(payload.get("articles"), list):
                raise ValueError(f"Invalid news cache {path}; rerun with --refresh-news")
            articles = [normalize_article(a) for a in payload["articles"]]
            status = "cached"
        else:
            articles = fetch_news_pages(session, symbols, lo, hi)
            _write_json_atomic(path, {"query": query, "articles": articles})
            status = "downloaded"
        print(f"News {lo.date()}–{hi.date()}: {len(articles):,} {status}", flush=True)
        for article in articles:
            old = records.get(article["id"])
            if old is None or _utc(article["updated_at"]) > _utc(old["updated_at"]):
                records[article["id"]] = article
            elif _utc(article["updated_at"]) == _utc(old["updated_at"]) and article != old:
                raise ValueError("Conflicting article versions with identical update time")

    # Only the latest retrieved text is available. Keep no rows outside this
    # research interval, even if a response includes them at an inclusive edge.
    result = [a for a in records.values()
              if start <= _utc(a["updated_at"]) < end
              and set(a["symbols"]).intersection(symbols)]
    return sorted(result, key=lambda a: (_utc(a["updated_at"]), a["id"]))


def main():
    """Small API smoke test; does not train models or download a full universe."""
    import argparse
    parser = argparse.ArgumentParser(description="Preview pre-holdout Alpaca headlines")
    parser.add_argument("--symbols", nargs="+", default=["AAPL"])
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2024-02-01")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    start, end = pd.to_datetime(args.start, utc=True), pd.to_datetime(args.end, utc=True)
    if end > pd.Timestamp("2025-01-01", tz="UTC"):
        parser.error("Preview must remain before the 2025 holdout")
    if start >= end:
        parser.error("Start must precede end")
    from config import API_KEY, SECRET_KEY
    with make_news_session(API_KEY, SECRET_KEY) as session:
        articles = load_historical_news(session, args.symbols, start, end,
                                       refresh=args.refresh)
    print(f"Unique usable articles: {len(articles):,}")
    if not articles:
        raise ValueError("No headlines returned; inspect API access and date coverage")
    for article in articles[:5]:
        print(article["updated_at"], ",".join(article["symbols"]), article["headline"])


if __name__ == "__main__":
    main()
