import unittest

import numpy as np
import pandas as pd

from feature_engineering import add_targets
from main import run_experiments
from modeling import FEATURE_SETS
from target_engineering import TARGET_SPECS, build_target_frames
from target_experiments import run_target_experiments, summarize_targets
from validation import expanding_window_splits


def make_data():
    dates = pd.bdate_range("2020-01-01", "2025-12-31", tz="UTC")
    rng = np.random.default_rng(123)
    frames = []
    for symbol in ("AAA", "BBB", "SPY"):
        close = 100 * np.cumprod(1 + rng.normal(0, .02, len(dates)))
        frame = pd.DataFrame({
            "symbol": symbol, "timestamp": dates, "close": close,
            "open": close * (1 + rng.normal(0, .01, len(dates)))
        })
        for column in FEATURE_SETS["V2"]:
            frame[column] = rng.normal(size=len(dates))
        if symbol == "BBB":
            frame = frame.iloc[:900]
        frames.append(frame)
    return pd.concat(frames[:2], ignore_index=True), frames[2]


class TargetExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stocks, cls.spy = make_data()
        cls.columns = FEATURE_SETS["V2"]

    def build(self, names=None, stocks=None, spy=None):
        return build_target_frames(
            self.stocks if stocks is None else stocks,
            self.spy if spy is None else spy,
            list(TARGET_SPECS) if names is None else names, self.columns
        )

    def test_exact_label_math(self):
        data = self.build()
        stock = self.stocks[self.stocks["symbol"] == "AAA"].reset_index(drop=True)
        for name, spec in TARGET_SPECS.items():
            row = data[name].query("symbol == 'AAA'").iloc[0]
            i = stock.index[stock["timestamp"] == row["timestamp"]][0]
            j = i + spec.horizon
            entry = stock.loc[i + 1, "open"] if spec.kind == "next_open" else stock.loc[i, "close"]
            expected = stock.loc[j, "close"] / entry - 1
            if spec.kind == "excess":
                expected -= self.spy.iloc[j]["close"] / self.spy.iloc[i]["close"] - 1
            self.assertAlmostEqual(row["future_return"], expected)
            self.assertEqual(row["target_timestamp"], stock.loc[j, "timestamp"])
            self.assertEqual(row["target"], int(expected > 0))

    def test_matches_original_direction_target(self):
        old = add_targets(self.stocks)
        new = self.build(["direction_1d"])["direction_1d"]
        merged = new.merge(old[["symbol", "timestamp", "future_return_1d", "target"]],
                           on=["symbol", "timestamp"], suffixes=("", "_old"))
        np.testing.assert_allclose(merged["future_return"], merged["future_return_1d"])
        np.testing.assert_array_equal(merged["target"], merged["target_old"])

    def test_common_sample_and_no_boundary_crossing(self):
        frames = self.build()
        first = next(iter(frames.values()))
        for frame in frames.values():
            pd.testing.assert_frame_equal(
                first[["symbol", "timestamp"]], frame[["symbol", "timestamp"]])
            self.assertTrue((frame["target_timestamp"] > frame["timestamp"]).all())
            self.assertTrue((frame["target_timestamp"].dt.year == frame["timestamp"].dt.year).all())
            self.assertLess(frame["target_timestamp"].max().year, 2025)
            for year, train, val in expanding_window_splits(frame):
                self.assertLess(train["target_timestamp"].max().year, year)
                self.assertEqual(val["target_timestamp"].max().year, year)
        bbb = frames["direction_20d"].query("symbol == 'BBB'")
        end = self.stocks.query("symbol == 'BBB'")["timestamp"].max()
        self.assertLessEqual(bbb["target_timestamp"].max(), end)

    def test_holdout_price_changes_do_not_affect_labels(self):
        stocks, spy = self.stocks.copy(), self.spy.copy()
        for frame in (stocks, spy):
            frame.loc[frame["timestamp"].dt.year >= 2025, ["open", "close"]] *= 100
        before, after = self.build(), self.build(stocks=stocks, spy=spy)
        for name in before:
            pd.testing.assert_frame_equal(before[name], after[name])

    def test_nonfinite_feature_removes_row_from_all_targets(self):
        stocks = self.stocks.copy()
        stocks.loc[0, self.columns[0]] = np.inf
        for data in self.build(stocks=stocks).values():
            self.assertFalse(((data["symbol"] == stocks.loc[0, "symbol"]) &
                              (data["timestamp"] == stocks.loc[0, "timestamp"])).any())

    def test_gap_rejected(self):
        with self.assertRaisesRegex(ValueError, "Nonconsecutive"):
            self.build(stocks=self.stocks.drop(index=5))

    def test_fit_and_summary(self):
        results = run_target_experiments(
            self.stocks, self.spy, list(TARGET_SPECS),
            ["V2"], ["Baseline", "Logistic Regression"], run_experiments
        )
        self.assertEqual(len(results), len(TARGET_SPECS) * 4 * 2)
        self.assertTrue((results.groupby("validation_year")["validation_rows"].nunique() == 1).all())
        summary = summarize_targets(results)
        self.assertEqual(len(summary), len(TARGET_SPECS) * 2)
        self.assertTrue((summary["folds"] == 4).all())
        baseline = summary.query("model == 'Baseline'")
        np.testing.assert_allclose(baseline["mean_auc"], .5)
        np.testing.assert_allclose(baseline["mean_accuracy_gain"], 0)
        np.testing.assert_allclose(baseline["mean_log_loss_gain"], 0)


if __name__ == "__main__":
    unittest.main()
