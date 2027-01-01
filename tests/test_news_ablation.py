import unittest
import io
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

from news_ablation import (ABLATION_SETS, ACTIVITY_COLUMNS, SENTIMENT_COLUMNS,
                           select_covered_symbols, run_news_ablation, summarize_ablation,
                           print_ablation_report)
from news_features import NEWS_FEATURE_COLUMNS
from modeling import FEATURE_SETS
from test_target_experiments import make_data


class NewsAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stocks, cls.spy = make_data()
        rng = np.random.default_rng(971)
        rows = []
        for i, symbol in enumerate(["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]):
            sample = stocks.loc[stocks.symbol == "AAA"].copy()
            sample["symbol"] = symbol
            sample["close"] = 100 * np.cumprod(1 + rng.normal(0, .02, len(sample)))
            sample["open"] = sample["close"] * (1 + rng.normal(0, .01, len(sample)))
            for col in NEWS_FEATURE_COLUMNS:
                sample[col] = rng.normal(size=len(sample))
            sample["has_news"] = (rng.random(len(sample)) < (.7 if i < 4 else .05)).astype(int)
            sample["return_20d"] = rng.normal(size=len(sample))
            rows.append(sample)
        cls.data = pd.concat(rows, ignore_index=True)
        with redirect_stdout(io.StringIO()):
            cls.results = run_news_ablation(cls.data, cls.spy, ["next_open_5d"],
                                            validation_years=(2021, 2022, 2023),
                                            min_stocks=3)

    def test_feature_groups_partition_news(self):
        self.assertEqual(len(ABLATION_SETS["V6A"]), 21)
        self.assertEqual(len(ABLATION_SETS["V6B"]), 22)
        self.assertEqual(set(ACTIVITY_COLUMNS).intersection(SENTIMENT_COLUMNS), set())
        self.assertEqual(set(ACTIVITY_COLUMNS + SENTIMENT_COLUMNS), set(NEWS_FEATURE_COLUMNS))
        self.assertEqual(ABLATION_SETS["V5"], FEATURE_SETS["V5"])

    def test_coverage_selection(self):
        train = pd.DataFrame({"symbol": ["A"] * 5 + ["B"] * 5 + ["C"] * 2,
                              "has_news": [1, 1, 0, 0, 0] + [0] * 5 + [1, 1]})
        self.assertEqual(select_covered_symbols(train, .2, 3), ("A",))
        self.assertEqual(select_covered_symbols(train, .4, 3), ("A",))
        self.assertEqual(select_covered_symbols(train, .5, 3), ())
        with self.assertRaises(ValueError):
            select_covered_symbols(train, -1, 3)

    def test_matched_rows_and_cohorts(self):
        keys = ["target_name", "cohort", "validation_year"]
        self.assertEqual(len(self.results), 3 * 2 * 4 * 3)
        for field in ("train_rows", "val_rows", "train_stocks", "val_stocks"):
            self.assertTrue((self.results.groupby(keys)[field].nunique() == 1).all())
        self.assertTrue((self.results.query("cohort == 'all'").train_stocks == 6).all())
        self.assertTrue((self.results.query("cohort == 'covered'").train_stocks == 4).all())
        self.assertEqual(set(self.results.validation_year), {2021, 2022, 2023})

    def test_future_coverage_does_not_change_past_cohort(self):
        changed = self.data.copy()
        changed.loc[changed.timestamp.dt.year >= 2021, "has_news"] = 1
        with redirect_stdout(io.StringIO()):
            result = run_news_ablation(changed, self.spy, ["next_open_5d"],
                                       validation_years=(2021,), min_stocks=3)
        past = self.results.query("validation_year == 2021 and cohort == 'covered'")
        new = result.query("cohort == 'covered'")
        self.assertEqual(past.train_stocks.tolist(), new.train_stocks.tolist())
        self.assertEqual(past.val_rows.tolist(), new.val_rows.tolist())
        self.assertEqual(past.train_coverage.tolist(), new.train_coverage.tolist())

    def test_paired_deltas(self):
        annual, summary = summarize_ablation(self.results)
        for _, row in annual.query("version == 'V2'").iterrows():
            for metric in ("auc", "log_loss", "ic", "oos_r2"):
                if pd.notna(row[metric]):
                    self.assertAlmostEqual(row[f"{metric}_gain_vs_v2"], 0)
        self.assertTrue((summary.folds == 3).all())
        with redirect_stdout(io.StringIO()) as out:
            print_ablation_report(self.results, verbose=True)
        self.assertIn("Classification ablation", out.getvalue())
        self.assertIn("Annual continuous rank IC", out.getvalue())

    def test_compact_report(self):
        with redirect_stdout(io.StringIO()) as out:
            print_ablation_report(self.results)
        compact = out.getvalue()
        for s in ("Cohort summary", "ALL cohort", "COVERED cohort", "AUC",
                  "Rank IC", "Return R2", "V6A", "V6B", "momentum_ic"):
            self.assertIn(s, compact)
        self.assertNotIn("Annual classification AUC", compact)
        self.assertNotIn("train_rows", compact)
        with redirect_stdout(io.StringIO()) as out:
            print_ablation_report(self.results, verbose=True)
        self.assertLess(len(compact.splitlines()), len(out.getvalue().splitlines()))

    def test_holdout_excluded(self):
        changed = self.data.copy()
        changed.loc[changed.timestamp.dt.year >= 2025, ["has_news", "close", "open"]] = 999
        with redirect_stdout(io.StringIO()):
            after = run_news_ablation(changed, self.spy, ["next_open_5d"],
                                      validation_years=(2021,), min_stocks=3)
        expected = self.results.query("validation_year == 2021").reset_index(drop=True)
        pd.testing.assert_frame_equal(after, expected)


if __name__ == "__main__":
    unittest.main()
