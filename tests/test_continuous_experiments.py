import unittest
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from continuous_modeling import (
    add_rank_labels, daily_rank_diagnostics, evaluate_continuous, train_regressor
)
from continuous_experiments import run_continuous_experiments, summarize_continuous
from modeling import FEATURE_SETS
from target_engineering import DEFAULT_CONTINUOUS_TARGETS, build_target_frames
from validation import expanding_window_splits
from test_target_experiments import make_data


class ContinuousTests(unittest.TestCase):
    def test_rank_labels_per_date_with_ties(self):
        dates = pd.to_datetime(["2024-01-02"] * 5 + ["2024-01-03"] * 4, utc=True)
        frame = pd.DataFrame({
            "timestamp": dates, "future_return": [0.02, -0.01, 0.02, 0.05, 0.01, 3, 2, 1, 0]
        })
        ranked = add_rank_labels(frame)
        self.assertEqual(len(ranked), 5)
        np.testing.assert_allclose(ranked["future_rank"], [.625, 0, .625, 1, .25])

    def test_daily_ic_and_spread_known_values(self):
        frame = pd.DataFrame({
            "timestamp": pd.to_datetime(["2024-01-02"] * 5 + ["2024-01-03"] * 5, utc=True),
            "future_return": [-.04, -.02, 0, .02, .04] * 2
        })
        scores = np.array([1, 2, 3, 4, 5, 5, 4, 3, 2, 1])
        daily = daily_rank_diagnostics(frame, scores)
        np.testing.assert_allclose(daily["ic"], [1, -1])
        np.testing.assert_allclose(daily["spread"], [.08, -.08])
        # Shifting all returns on a date does not alter the ranking.
        frame.loc[:4, "future_return"] += 10
        np.testing.assert_allclose(daily_rank_diagnostics(frame, scores)["ic"], [1, -1])

    def test_constant_predictions_and_actual_returns(self):
        frame = pd.DataFrame({
            "timestamp": pd.to_datetime(["2024-01-02"] * 5, utc=True),
            "future_return": np.arange(5, dtype=float)
        })
        constant = daily_rank_diagnostics(frame, np.zeros(5))
        self.assertTrue(constant["ic"].isna().all())
        self.assertTrue(constant["spread"].isna().all())
        frame["future_return"] = 0.0
        self.assertTrue(daily_rank_diagnostics(frame, np.arange(5))["ic"].isna().all())

    def test_ties_and_prediction_validation(self):
        frame = pd.DataFrame({
            "timestamp": pd.to_datetime(["2024-01-02"] * 5, utc=True),
            "future_return": [0, 1, 2, 3, 3]
        })
        self.assertAlmostEqual(daily_rank_diagnostics(frame, [0, 1, 2, 3, 3])["ic"].iloc[0], 1)
        with self.assertRaises(ValueError):
            daily_rank_diagnostics(frame, [0, 1, 2, 3, np.nan])

    def test_oos_r2_uses_training_mean_not_validation_mean(self):
        frame = pd.DataFrame({
            "timestamp": pd.to_datetime(["2024-01-02"] * 5, utc=True),
            "future_return": [.05, .06, .07, .08, .09]
        })
        train_mean = .01
        dummy = evaluate_continuous(frame, np.full(5, train_mean), "return", train_mean)
        self.assertAlmostEqual(dummy["oos_r2"], 0)
        self.assertAlmostEqual(dummy["mae_gain"], 0)
        self.assertEqual(dummy["ic_days"], 0)
        perfect = evaluate_continuous(frame, frame["future_return"], "return", train_mean)
        self.assertAlmostEqual(perfect["oos_r2"], 1)
        self.assertAlmostEqual(perfect["rmse"], 0)
        self.assertAlmostEqual(perfect["mean_ic"], 1)

    def test_long_next_open_and_holdout_invariance(self):
        stocks, spy = make_data()
        frames = build_target_frames(stocks, spy, DEFAULT_CONTINUOUS_TARGETS, FEATURE_SETS["V2"])
        for h in (10, 20):
            name = f"next_open_{h}d"
            row = frames[name].query("symbol == 'AAA'").iloc[0]
            source = stocks.query("symbol == 'AAA'").reset_index(drop=True)
            i = source.index[source["timestamp"] == row["timestamp"]][0]
            self.assertAlmostEqual(row["future_return"],
                                   source.loc[i+h, "close"] / source.loc[i+1, "open"] - 1)
        modified = stocks.copy()
        modified.loc[modified["timestamp"].dt.year >= 2025, "close"] *= 100
        after = build_target_frames(modified, spy, DEFAULT_CONTINUOUS_TARGETS, FEATURE_SETS["V2"])
        for name in frames:
            pd.testing.assert_frame_equal(frames[name], after[name])

    def test_regression_does_not_require_binary_classes(self):
        stocks, spy = make_data()
        frame = build_target_frames(stocks, spy, ["next_open_5d"], FEATURE_SETS["V2"])["next_open_5d"]
        frame["target"] = 1
        self.assertEqual(len(list(expanding_window_splits(frame, require_binary=False))), 4)
        with self.assertRaises(ValueError):
            list(expanding_window_splits(frame))

    def test_ridge_and_nn_fit_both_objectives(self):
        rng = np.random.default_rng(42)
        n = 256
        train = pd.DataFrame({"x": rng.normal(size=n)})
        train["future_return"] = .01 * train["x"]
        train["future_rank"] = train["x"].rank(pct=True)
        for name in ("Mean Baseline", "Ridge", "Neural Network"):
            for objective in ("return", "rank"):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    model = train_regressor(name, train, ["x"], objective)
                pred = model.predict(train[["x"]])
                self.assertTrue(np.isfinite(pred).all())
                if name == "Ridge":
                    self.assertGreater(np.corrcoef(pred, train["x"])[0, 1], .99)

    def test_full_walk_forward_and_summary(self):
        stocks, spy = make_data()
        # Extend the fixture to five full-history stocks and one shorter one.
        rng = np.random.default_rng(7)
        copies = [stocks]
        for symbol in ("CCC", "DDD", "EEE", "FFF"):
            frame = stocks.query("symbol == 'AAA'").copy()
            frame["symbol"] = symbol
            frame["close"] = 100 * np.cumprod(1 + rng.normal(0, .02, len(frame)))
            frame["open"] = frame["close"] * (1 + rng.normal(0, .01, len(frame)))
            for column in FEATURE_SETS["V2"]:
                frame[column] = rng.normal(size=len(frame))
            copies.append(frame)
        stocks = pd.concat(copies, ignore_index=True)
        stocks["return_20d"] = stocks["excess_return_20d"] + stocks["market_return_20d"]
        results = run_continuous_experiments(
            stocks, spy, DEFAULT_CONTINUOUS_TARGETS, ["V2"],
            ["return", "rank"], ["Mean Baseline", "Ridge"]
        )
        self.assertEqual(len(results), 64)
        self.assertTrue((results.groupby("validation_year")["validation_rows"].nunique() == 1).all())
        summary = summarize_continuous(results)
        self.assertEqual(len(summary), 16)
        self.assertTrue((summary["folds"] == 4).all())
        baseline = summary.query("model == 'Mean Baseline'")
        np.testing.assert_allclose(baseline["mean_oos_r2"], 0)
        self.assertTrue(baseline["mean_ic"].isna().all())
        self.assertTrue((baseline["ic_coverage"] == 0).all())
        ridge = summary.query("model == 'Ridge'")
        self.assertTrue((ridge["ic_folds"] == 4).all())
        self.assertTrue((ridge["ic_coverage"] > 0).all())


if __name__ == "__main__":
    unittest.main()
