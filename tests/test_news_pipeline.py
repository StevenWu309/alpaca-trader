import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from main import run_walk_forward
from modeling import FEATURE_SETS
from news_data import fetch_news_pages, load_historical_news
from news_features import (NEWS_FEATURE_COLUMNS, build_session_cutoffs,
                           assign_news_sessions, build_news_features)
from sentiment_analysis import score_headlines
from test_walk_forward import make_model_data


def article(i, updated, headline=None, symbols=None, created=None):
    return {"id": i, "headline": headline or f"Headline {i}",
            "created_at": created or updated, "updated_at": updated,
            "symbols": symbols or ["AAA"]}


class FakeSession:
    def __init__(self, pages):
        self.pages = iter(pages)
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append(dict(params))
        page = next(self.pages)
        if isinstance(page, Exception):
            raise page
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: page)


def page(records, token=None):
    return {"news": records, "next_page_token": token}


POS = {"positive": .8, "negative": .1, "neutral": .1}
NEG = {"positive": .1, "negative": .8, "neutral": .1}


class NewsTests(unittest.TestCase):
    def test_pagination(self):
        a = article(1, "2024-01-03T14:00:00Z")
        b = article(2, "2024-01-04T14:00:00Z")
        start, end = "2024-01-01T00:00:00Z", "2024-02-01T00:00:00Z"
        session = FakeSession([page([a], "abc"), page([b])])
        self.assertEqual(len(fetch_news_pages(session, ["AAA"], start, end)), 2)
        self.assertEqual(session.calls[1]["page_token"], "abc")
        with self.assertRaisesRegex(ValueError, "pagination"):
            fetch_news_pages(FakeSession([page([a], "x"), page([b], "x")]),
                             ["AAA"], start, end)

    def test_cache_latest_revision_and_exclusive_boundary(self):
        a = article(1, "2024-11-30T14:00:00Z")
        revised = article(1, "2024-12-02T14:00:00Z", "Revised", created=a["created_at"])
        boundary = article(2, "2025-01-01T00:00:00Z")
        start, end = "2024-11-01T00:00:00Z", "2025-01-01T00:00:00Z"
        with tempfile.TemporaryDirectory() as directory:
            first = load_historical_news(FakeSession([page([a]), page([revised, boundary])]),
                                         ["AAA"], start, end, directory)
            self.assertEqual(len(first), 1)
            self.assertEqual(first[0]["headline"], "Revised")
            cached = load_historical_news(FakeSession([]), ["AAA"], start, end, directory)
            self.assertEqual(cached, first)
            self.assertEqual(len(list(Path(directory).glob("raw/*.json"))), 2)

    def test_failed_page_not_cached(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                load_historical_news(FakeSession([page([], "x"), RuntimeError("failed")]),
                                     ["AAA"], "2024-01-01T00:00:00Z",
                                     "2024-02-01T00:00:00Z", directory)
            self.assertEqual(list(Path(directory).glob("raw/*.json")), [])

    def test_sentiment_cache_revision_and_order(self):
        calls = []
        def factory(revision):
            def classify(batch, **kwargs):
                calls.append((revision, batch))
                return [[{"label": key, "score": val} for key, val in
                         (POS if h == "Good" else NEG).items()] for h in batch]
            return classify
        def fail(revision):
            self.fail("Cached headlines should not load the model")
        with tempfile.TemporaryDirectory() as directory:
            result = score_headlines(["Good", "Bad", " Good "], directory,
                                     revision="a"*40, batch_size=1, classifier_factory=factory)
            self.assertEqual(result, [POS, NEG, POS])
            self.assertEqual(len(calls), 2)
            self.assertEqual(score_headlines(["Bad", "Good"], directory,
                             revision="a"*40, classifier_factory=fail), [NEG, POS])
            score_headlines(["Good"], directory, revision="b"*40, classifier_factory=factory)
            self.assertEqual(len(calls), 3)

    def test_session_cutoffs_and_causal_features(self):
        dates = pd.to_datetime(["2024-11-29T05:00:00Z", "2024-12-02T05:00:00Z",
                                "2024-12-03T05:00:00Z"], utc=True)
        spy = pd.DataFrame({"timestamp": dates})
        calendar = [SimpleNamespace(date=d, close=c) for d, c in
                    [("2024-11-29", "13:00"), ("2024-12-02", "16:00"),
                     ("2024-12-03", "16:00")]]
        schedule = build_session_cutoffs(spy, calendar)
        self.assertEqual(schedule.cutoff.iloc[0], pd.Timestamp("2024-11-29T18:00:00Z"))
        self.assertEqual(schedule.cutoff.iloc[1], pd.Timestamp("2024-12-02T21:00:00Z"))
        articles = [
            article(1, "2024-11-29T18:00:00Z", "Good"),
            article(2, "2024-11-29T18:01:00Z", "Late"),
            article(3, "2024-12-01T14:00:00Z", "Weekend"),
            article(4, "2024-12-01T14:01:00Z", "Weekend"),
            article(5, "2024-12-03T21:01:00Z"),
            article(6, "2024-12-02T14:00:00Z", "Revised", created="2024-11-29T14:00:00Z")
        ]
        scores = [POS, NEG, POS, POS, NEG, NEG]
        events = assign_news_sessions(articles, scores, schedule, ["AAA", "BBB"])
        self.assertEqual(events.id.tolist(), [1, 2, 3, 6])
        self.assertEqual(events.timestamp.tolist(), [dates[0]] + [dates[1]]*3)
        stocks = pd.DataFrame([(s, d) for s in ["AAA", "BBB"] for d in dates],
                              columns=["symbol", "timestamp"])
        features = build_news_features(stocks, schedule, events)
        aaa = features[features.symbol == "AAA"]
        self.assertEqual(aaa.news_count_1d.tolist(), [1, 3, 0])
        self.assertAlmostEqual(aaa.sentiment_mean_5d.iloc[1], 0)
        self.assertEqual(features[features.symbol == "BBB"].has_news.sum(), 0)
        self.assertFalse(features[NEWS_FEATURE_COLUMNS].isna().any().any())
        prefix = build_news_features(stocks, schedule, events[events.timestamp == dates[0]])
        pd.testing.assert_frame_equal(features[features.timestamp == dates[0]],
                                      prefix[prefix.timestamp == dates[0]])

    def test_daylight_saving(self):
        spy = pd.DataFrame({"timestamp": pd.to_datetime(
            ["2024-03-08T05:00:00Z", "2024-03-11T04:00:00Z"], utc=True)})
        calendar = [SimpleNamespace(date=d, close="16:00")
                    for d in ["2024-03-08", "2024-03-11"]]
        schedule = build_session_cutoffs(spy, calendar)
        self.assertEqual(schedule.cutoff.dt.hour.tolist(), [21, 20])

    def test_v5_comparison(self):
        self.assertEqual(FEATURE_SETS["V5"], FEATURE_SETS["V2"] + NEWS_FEATURE_COLUMNS)
        self.assertEqual(len(set(FEATURE_SETS["V5"])), 27)
        result = run_walk_forward(make_model_data(), ["V2", "V5"],
                                  ["Baseline", "Logistic Regression"])
        self.assertEqual(len(result), 16)
        self.assertEqual(set(result.version), {"V2", "V5"})
        self.assertEqual(result.groupby("validation_year").validation_rows.nunique().max(), 1)


if __name__ == "__main__":
    unittest.main()
