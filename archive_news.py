"""Read a pinned, headline-only FNSPID-derived archive for educational research.

All archive dates are treated as date-only, even if a time appears in the
source. A headline becomes eligible only after that calendar day ends in
New York. Historical scrape/revision bias cannot be eliminated by this lag.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

from news_data import DEFAULT_NEWS_CACHE, _write_json_atomic, normalize_article

ARCHIVE_REPO = "2084Collective/FNSPID_IMPROVED"
ARCHIVE_REVISION = "93e41a31dace5bd0a777683827a41923e5bc0f60"
ARCHIVE_SHARDS = [f"data/train-{i:05d}-of-00006.parquet" for i in range(6)]
ARCHIVE_START = "2020-01-01"
ARCHIVE_END = "2024-01-01"  # Original FNSPID covers through 2023, not 2024.
ARCHIVE_VALIDATION_YEARS = (2021, 2022, 2023)
ARCHIVE_SCHEMA = 1
MARKET_TZ = "America/New_York"
COLUMN_SETS = [("date", "title", "stock"), ("Date", "Article_title", "Stock_symbol")]


def _columns(names):
    for fields in COLUMN_SETS:
        if set(fields).issubset(names):
            return list(fields)
    raise ValueError("Archive needs date/title/stock or Date/Article_title/Stock_symbol")


def _batches(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        fields = _columns(pd.read_csv(path, nrows=0).columns)
        for batch in pd.read_csv(path, usecols=fields, dtype=str, chunksize=65536):
            yield batch.rename(columns=dict(zip(fields, COLUMN_SETS[0])))
    elif path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        parquet = pq.ParquetFile(path)
        fields = _columns(parquet.schema_arrow.names)
        for batch in parquet.iter_batches(batch_size=65536, columns=fields):
            yield batch.to_pandas().rename(columns=dict(zip(fields, COLUMN_SETS[0])))
    else:
        raise ValueError(f"Unsupported archive file: {path.name}")


def _date_bounds(start, end):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    for value in (start, end):
        if pd.isna(value) or value != value.normalize():
            raise ValueError("Archive bounds must be calendar days")
        if value.tzinfo is not None and str(value.tzinfo) != "UTC":
            raise ValueError("Use UTC or date-only archive bounds")
    lo, hi = start.date().isoformat(), end.date().isoformat()
    if not ARCHIVE_START <= lo < hi <= ARCHIVE_END:
        raise ValueError("Archive research must stay within 2020–2023")
    return lo, hi


def extract_articles(paths, symbols, start, end):
    """Read selected columns in bounded chunks; deduplicate ticker/day/headline."""
    lo, hi = _date_bounds(start, end)
    symbols = {s.strip().upper() for s in symbols}
    if not symbols or "" in symbols:
        raise ValueError("Expected a nonempty ticker universe")
    records = {}
    date_times = {}
    invalid = 0
    for path in paths:
        before = len(records)
        for batch in _batches(path):
            tickers = batch["stock"].astype("string").str.strip().str.upper()
            selected = batch.loc[tickers.isin(symbols), ["date", "title"]].copy()
            selected["stock"] = tickers.loc[selected.index]
            # Preserve the source calendar date; do NOT interpret uncertain times
            # as exact publication times or use the date's midnight as availability.
            days = selected["date"].astype("string").str.slice(0, 10)
            valid_dates = pd.to_datetime(days, format="%Y-%m-%d", errors="coerce")
            invalid += int(valid_dates.isna().sum())
            selected = selected.loc[valid_dates.notna() & (days >= lo) & (days < hi)].copy()
            selected["day"] = days.loc[selected.index]
            selected = selected.dropna(subset=["title"])
            selected["title"] = selected["title"].str.split().str.join(" ")
            selected = selected[selected["title"].str.len() > 0]
            for day, title, symbol in selected[["day", "title", "stock"]].itertuples(index=False, name=None):
                key = (symbol, day, title.casefold())
                if key in records:
                    continue
                # Midnight at the END of the source day (Eastern time).
                # Construct local midnight separately to handle DST correctly.
                if day not in date_times:
                    published_day = pd.Timestamp(day)
                    available = (published_day + pd.DateOffset(days=1)).tz_localize(MARKET_TZ).tz_convert("UTC")
                    created = published_day.tz_localize(MARKET_TZ).tz_convert("UTC")
                    date_times[day] = (created.isoformat(), available.isoformat())
                created, available = date_times[day]
                identifier = int.from_bytes(hashlib.sha256(json.dumps(key).encode()).digest()[:8], "big") >> 1
                records[key] = {
                    "id": identifier, "headline": title,
                    "created_at": created, "updated_at": available,
                    "symbols": [symbol]
                }
        print(f"Archive {Path(path).name}: {len(records)-before:,} new unique ticker-headlines", flush=True)
    if invalid:
        print(f"Skipped {invalid:,} rows with invalid source dates for requested tickers")
    return sorted(records.values(), key=lambda a: (a["updated_at"], a["id"]))


def _remote_paths(cache_dir):
    from huggingface_hub import hf_hub_download
    for filename in ARCHIVE_SHARDS:
        print(f"Checking/download {filename} (archive totals ~1.32 GB)", flush=True)
        yield hf_hub_download(repo_id=ARCHIVE_REPO, repo_type="dataset",
                              filename=filename, revision=ARCHIVE_REVISION,
                              cache_dir=str(cache_dir / "hub"), token=False)


def load_archive_news(symbols, start, end, cache_dir=DEFAULT_NEWS_CACHE,
                      local_path=None, refresh=False):
    """Download six pinned Parquet shards once, or consume a local CSV/Parquet.

    Cache the filtered remote extract only after the entire scan completes.
    Local files are rescanned because their contents may have changed.
    """
    lo, hi = _date_bounds(start, end)
    symbols = sorted(set(s.strip().upper() for s in symbols))
    if not symbols or not all(symbols):
        raise ValueError("Expected a nonempty ticker universe")
    cache_dir = Path(cache_dir) / "archive"
    if local_path is not None:
        path = Path(local_path)
        paths = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
        if not paths or not all(p.is_file() for p in paths):
            raise ValueError("Provide a local CSV, Parquet file or directory of Parquet shards")
        return extract_articles(paths, symbols, lo, hi)
    query = {"schema": ARCHIVE_SCHEMA, "repo": ARCHIVE_REPO, "revision": ARCHIVE_REVISION,
             "symbols": symbols, "start": lo, "end": hi}
    key = hashlib.sha256(json.dumps(query, sort_keys=True).encode()).hexdigest()[:24]
    path = cache_dir / "extracts" / f"{key}.json"
    if path.exists() and not refresh:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("query") != query or not isinstance(payload.get("articles"), list):
            raise ValueError("Invalid archive cache; rerun with --refresh")
        print(f"Using cached archive extract: {len(payload['articles']):,} ticker-headlines")
        return [normalize_article(a) for a in payload["articles"]]
    articles = extract_articles(_remote_paths(cache_dir), symbols, lo, hi)
    if not articles:
        raise ValueError("No matching archive headlines; inspect source and requested ticker coverage")
    _write_json_atomic(path, {"query": query, "articles": articles})
    return articles


def report_archive_coverage(articles, symbols, start, end, *, verbose=True):
    """Inspect actual publication-day coverage before spending time on FinBERT."""
    if not articles:
        raise ValueError("No matching archive headlines")
    lo, hi = _date_bounds(start, end)
    data = pd.DataFrame({"symbol": [a["symbols"][0] for a in articles],
                         "year": [pd.Timestamp(a["created_at"]).tz_convert(MARKET_TZ).year
                                  for a in articles]})
    years = list(range(int(lo[:4]), int(hi[:4]) + (hi[5:] != "01-01")))
    coverage = pd.crosstab(data["symbol"], data["year"]).reindex(
        index=sorted(symbols), columns=years, fill_value=0)
    if verbose:
        print("\nArchive coverage (unique ticker-headlines by publication year):")
        print(coverage.to_string())
        print("Total per year:", coverage.sum().to_dict())
        print("Tickers with news per year:", coverage.gt(0).sum().to_dict())
    empty_years = coverage.columns[coverage.sum() == 0].tolist()
    if empty_years:
        raise ValueError(f"Archive has no requested headlines for years {empty_years}")
    return coverage


def main():
    import argparse
    from universe import get_stock_universe, sample_universe
    parser = argparse.ArgumentParser(description="Download/filter and inspect historical headline archive")
    parser.add_argument("--symbols", nargs="+", default=None, help="Default: project sample of 50")
    parser.add_argument("--start", default=ARCHIVE_START)
    parser.add_argument("--end", default=ARCHIVE_END)
    parser.add_argument("--local-path", default=None)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    symbols = args.symbols or sample_universe(get_stock_universe(ARCHIVE_START), 50)
    articles = load_archive_news(symbols, args.start, args.end, local_path=args.local_path,
                                 refresh=args.refresh)
    report_archive_coverage(articles, symbols, args.start, args.end)
    print(f"Ready for FinBERT: {len(articles):,} ticker-headlines")


if __name__ == "__main__":
    main()
