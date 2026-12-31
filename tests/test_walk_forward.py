import unittest

import numpy as np
import pandas as pd

from main import run_walk_forward
from modeling import FEATURE_SETS
from validation import expanding_window_splits, summarize_walk_forward


def make_model_data():
    # Realistic chronological boundaries, synthetic prices/labels.
    dates = pd.bdate_range("2020-01-01", "2025-12-31", tz="UTC")
    rng = np.random.default_rng(42)
    cols = list(dict.fromkeys(c for features in FEATURE_SETS.values() for c in features))
    frames = []
    for symbol in ("AAA", "BBB"):
        frame = pd.DataFrame(rng.normal(size=(len(dates) - 1, len(cols))), columns=cols)
        frame["symbol"] = symbol
        frame["timestamp"] = dates[:-1]
        frame["target_timestamp"] = dates[1:]
        frame["target"] = (np.arange(len(frame)) % 2).astype(int)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).sort_values(
        ["timestamp", "symbol"]
    ).reset_index(drop=True)


class WalkForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_model_data()

    def test_expanding_windows_and_purging(self):
        folds = list(expanding_window_splits(self.data))
        self.assertEqual([year for year, _, _ in folds], [2021, 2022, 2023, 2024])
        last_train = set()
        seen_val = set()
        for year, train, val in folds:
            start = pd.Timestamp(f"{year}-01-01", tz="UTC")
            end = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
            self.assertLess(train["timestamp"].max(), start)
            self.assertLess(train["target_timestamp"].max(), start)
            self.assertGreaterEqual(val["timestamp"].min(), start)
            self.assertLess(val["target_timestamp"].max(), end)
            self.assertTrue(last_train < set(train.index))
            self.assertFalse(seen_val & set(val.index))
            self.assertFalse(set(train.index) & set(val.index))
            last_train = set(train.index)
            seen_val.update(val.index)

    def test_holdout_values_do_not_change_folds(self):
        modified = self.data.copy()
        holdout = pd.Timestamp("2025-01-01", tz="UTC")
        modified.loc[modified["timestamp"] >= holdout, "target"] = 999
        modified.loc[modified["target_timestamp"] >= holdout, "target"] = 999
        for old, new in zip(
            expanding_window_splits(self.data), expanding_window_splits(modified)
        ):
            self.assertEqual(old[0], new[0])
            pd.testing.assert_frame_equal(old[1], new[1])
            pd.testing.assert_frame_equal(old[2], new[2])

    def test_bad_years_rejected(self):
        for years in ((), (2022, 2021), (2021, 2021), (2025,)):
            with self.assertRaises(ValueError):
                list(expanding_window_splits(self.data, years))

    def test_empty_or_single_class_fold_rejected(self):
        with self.assertRaisesRegex(ValueError, "Empty"):
            list(expanding_window_splits(
                self.data[self.data["timestamp"].dt.year >= 2021]
            ))
        single = self.data.copy()
        single["target"] = 1
        with self.assertRaisesRegex(ValueError, "both target classes"):
            list(expanding_window_splits(single))

    def test_fit_and_summary(self):
        results = run_walk_forward(
            self.data, ["V1", "V2"], ["Baseline", "Logistic Regression"]
        )
        self.assertEqual(len(results), 16)
        self.assertEqual(results["validation_year"].nunique(), 4)
        summary = summarize_walk_forward(results)
        self.assertEqual(len(summary), 4)
        self.assertTrue((summary["folds"] == 4).all())
        baseline = summary[summary["model"] == "Baseline"]
        np.testing.assert_allclose(baseline["mean_auc"], 0.5)
        np.testing.assert_allclose(baseline["mean_auc_gain_vs_v1"], 0)
        v1 = summary[summary["version"] == "V1"]
        np.testing.assert_allclose(v1["mean_auc_gain_vs_v1"], 0)
        v2 = summary[(summary["model"] == "Logistic Regression") &
                     (summary["version"] == "V2")].iloc[0]
        raw = results[results["model"] == "Logistic Regression"].pivot(
            index="validation_year", columns="version", values="val_auc"
        )
        self.assertAlmostEqual(v2["mean_auc_gain_vs_v1"], (raw["V2"] - raw["V1"]).mean())


if __name__ == "__main__":
    unittest.main()
