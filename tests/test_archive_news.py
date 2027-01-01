import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from archive_news import (ARCHIVE_VALIDATION_YEARS, extract_articles,
                          load_archive_news, report_archive_coverage)
from main import run_walk_forward, run_experiments
from target_experiments import run_target_experiments
from continuous_experiments import run_continuous_experiments
from test_target_experiments import make_data
from news_features import NEWS_FEATURE_COLUMNS
from news_features import assign_news_sessions, build_news_features
from live_news import recent_articles
from test_news_pipeline import FakeSession, article, page, POS
from test_walk_forward import make_model_data


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.raw = pd.DataFrame({
            "date": ["2023-11-24 00:00:00 UTC", "2023-11-24 15:00:00 UTC",
                     "2023-11-25 11:00:00 UTC", "2023-11-24 00:00:00 UTC",
                     "2024-01-02 00:00:00 UTC", "garbage",
                     "2023-11-24 00:00:00 UTC"],
            "title": [" After-hours News ", "after-hours news", "Saturday",
                      "Unrelated", "Future", "Bad date", None],
            "stock": ["AAA", "AAA", "AAA", "BBB", "AAA", "AAA", "AAA"]
        })

    def test_parquet_and_csv_normalize(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "news.parquet"
            self.raw.to_parquet(path)
            records = extract_articles([path], ["AAA"], "2023-01-01", "2024-01-01")
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]["headline"], "After-hours News")
            self.assertEqual(records[0]["updated_at"], "2023-11-25T05:00:00+00:00")
            csv = Path(d) / "news.csv"
            self.raw.rename(columns={"date": "Date", "title": "Article_title",
                                     "stock": "Stock_symbol"}).to_csv(csv, index=False)
            self.assertEqual(records, extract_articles([csv], ["AAA"],
                                                       "2023-01-01", "2024-01-01"))

    def test_no_same_day_use(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "news.csv"
            self.raw.to_csv(path, index=False)
            records = load_archive_news(["AAA"], "2023-01-01", "2024-01-01", local_path=path)
            dates = pd.to_datetime(["2023-11-24T05:00:00Z", "2023-11-27T05:00:00Z"], utc=True)
            schedule = pd.DataFrame({"timestamp": dates, "cutoff": pd.to_datetime(
                ["2023-11-24T18:00:00Z", "2023-11-27T21:00:00Z"], utc=True)})
            events = assign_news_sessions(records, [POS]*2, schedule, ["AAA"])
            self.assertEqual(list(events.timestamp), [dates[1], dates[1]])
            stocks = pd.DataFrame({"symbol": "AAA", "timestamp": dates})
            result = build_news_features(stocks, schedule, events)
            self.assertEqual(result.news_count_1d.tolist(), [0, 2])

    def test_dst_end_of_day(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "news.csv"
            pd.DataFrame({"date": ["2023-03-12"], "title": ["Daylight savings"],
                          "stock": ["AAA"]}).to_csv(path, index=False)
            rows = extract_articles([path], ["AAA"], "2023-01-01", "2024-01-01")
            self.assertEqual(rows[0]["updated_at"], "2023-03-13T04:00:00+00:00")

    def test_cache_pinned_remote_and_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "news.parquet"
            self.raw.to_parquet(path)
            with patch("archive_news._remote_paths", return_value=[path]) as remote:
                a = load_archive_news(["AAA"], "2023-01-01", "2024-01-01", d)
                b = load_archive_news(["AAA"], "2023-01-01", "2024-01-01", d)
                self.assertEqual(a, b)
                self.assertEqual(remote.call_count, 1)
            coverage = report_archive_coverage(a, ["AAA", "BBB"], "2023-01-01", "2024-01-01")
            self.assertEqual(coverage.loc["BBB", 2023], 0)
            import io
            from contextlib import redirect_stdout
            with redirect_stdout(io.StringIO()) as out:
                compact = report_archive_coverage(a, ["AAA", "BBB"],
                                                  "2023-01-01", "2024-01-01", verbose=False)
            pd.testing.assert_frame_equal(coverage, compact)
            self.assertEqual(out.getvalue(), "")
            with self.assertRaisesRegex(ValueError, "years"):
                report_archive_coverage(a, ["AAA"], "2022-01-01", "2024-01-01", verbose=False)
            with self.assertRaisesRegex(ValueError, "years"):
                report_archive_coverage(a, ["AAA"], "2022-01-01", "2024-01-01")
            with self.assertRaisesRegex(ValueError, "2020–2023"):
                load_archive_news(["AAA"], "2023-01-01", "2025-01-01", d)

    def test_three_folds_only(self):
        data = make_model_data()
        result = run_walk_forward(data, ["V2", "V5"], ["Baseline"], ARCHIVE_VALIDATION_YEARS)
        self.assertEqual(set(result.validation_year), {2021, 2022, 2023})
        self.assertEqual(len(result), 6)

    def test_alternate_targets_and_regressors_three_folds(self):
        stocks, spy = make_data()
        for column in NEWS_FEATURE_COLUMNS:
            stocks[column] = 0.0
        stocks["return_20d"] = stocks["excess_return_20d"] + stocks["market_return_20d"]
        binary = run_target_experiments(stocks, spy, ["next_open_5d"],
                                       ["V2", "V5"], ["Baseline"], run_experiments,
                                       validation_years=ARCHIVE_VALIDATION_YEARS)
        continuous = run_continuous_experiments(
            stocks, spy, ["next_open_5d"], ["V2", "V5"], ["return"],
            ["Mean Baseline"], min_stocks=2, validation_years=ARCHIVE_VALIDATION_YEARS)
        for result in (binary, continuous):
            self.assertEqual(set(result.validation_year), {2021, 2022, 2023})
            self.assertEqual(len(result), 6)
            self.assertEqual(result.groupby("validation_year").validation_rows.nunique().max(), 1)

    def test_live_preview_pagination_and_bounds(self):
        a = article(1, "2026-12-30T12:00:00Z")
        b = article(2, "2026-12-31T11:59:00Z")
        session = FakeSession([page([a], "token"), page([b])])
        result = recent_articles(session, ["AAA"], "2026-12-31T12:00:00Z", 7)
        self.assertEqual([a["id"] for a in result], [1])


if __name__ == "__main__":
    unittest.main()
