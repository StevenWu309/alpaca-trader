import unittest

import numpy as np
import pandas as pd

from feature_engineering import (
    add_features, add_market_features, add_market_sensitivity_features,
    add_cross_sectional_features, add_targets, validate_session_coverage
)
from modeling import PRICE_FEATURE_SETS, prepare_model_data, chronological_split
from main import run_experiments


def make_bars():
    dates = pd.bdate_range("2023-08-01", periods=180, tz="UTC")
    market_returns = 0.005 * np.sin(np.arange(len(dates)) * 0.7)

    def stock(symbol, returns, count):
        prices = 100 * np.cumprod(1 + returns[:count])
        return pd.DataFrame({
            "symbol": symbol, "timestamp": dates[:count],
            "close": prices, "volume": 1000 + np.arange(count)
        })

    spy = stock("SPY", market_returns, 180)
    stocks = pd.concat([
        stock("AAA", 2 * market_returns, 180),
        stock("BBB", -0.5 * market_returns, 150)
    ], ignore_index=True)
    return stocks, spy


def build_features(stocks, spy):
    validate_session_coverage(stocks, spy)
    df = add_market_features(add_features(stocks), spy)
    df = add_market_sensitivity_features(df)
    return add_cross_sectional_features(df)


class FeatureExperimentTests(unittest.TestCase):
    def setUp(self):
        self.stocks, self.spy = make_bars()
        self.featured = build_features(self.stocks, self.spy)

    def test_beta_and_correlation(self):
        for symbol, beta, correlation in [
            ("AAA", 2.0, 1.0), ("BBB", -0.5, -1.0)
        ]:
            group = self.featured[self.featured["symbol"] == symbol]
            for window in (20, 60):
                for col, expected in [
                    (f"beta_{window}d", beta),
                    (f"market_correlation_{window}d", correlation)
                ]:
                    self.assertEqual(group[col].isna().sum(), window)
                    np.testing.assert_allclose(
                        group[col].dropna(), expected, atol=1e-10
                    )

    def test_zero_variance_is_missing(self):
        # Constant benchmark returns cannot identify beta or correlation.
        subset = self.featured[self.featured["symbol"] == "AAA"].copy()
        subset["market_return_1d"] = 0.0
        result = add_market_sensitivity_features(subset)
        self.assertTrue(result["beta_20d"].isna().all())
        self.assertTrue(result["market_correlation_20d"].isna().all())

    def test_cross_sectional_rank_and_breadth(self):
        for _, group in self.featured.groupby("timestamp"):
            pd.testing.assert_series_equal(
                group["momentum_rank_5d"],
                group["return_5d"].rank(pct=True),
                check_names=False
            )
            returns = group["return_1d"].dropna()
            expected = (returns > 0).mean() if len(returns) else np.nan
            np.testing.assert_allclose(
                group["market_breadth"], expected, equal_nan=True
            )

    def test_row_counts_and_feature_sets(self):
        self.assertEqual(len(self.featured), len(self.stocks))
        self.assertEqual(
            [len(columns) for columns in PRICE_FEATURE_SETS.values()],
            [10, 16, 20, 26]
        )
        for columns in PRICE_FEATURE_SETS.values():
            self.assertEqual(len(columns), len(set(columns)))
            self.assertTrue(set(columns).issubset(self.featured.columns))
            self.assertTrue(set(columns).isdisjoint(
                {"target", "target_timestamp", "future_return_1d"}
            ))

    def test_no_future_feature_leakage(self):
        cutoff = self.spy["timestamp"].iloc[120]
        prefix = build_features(
            self.stocks[self.stocks["timestamp"] <= cutoff],
            self.spy[self.spy["timestamp"] <= cutoff]
        )
        full_prefix = self.featured[self.featured["timestamp"] <= cutoff]
        pd.testing.assert_frame_equal(
            prefix.reset_index(drop=True),
            full_prefix.reset_index(drop=True)
        )

    def test_missing_middle_session_rejected(self):
        with self.assertRaisesRegex(ValueError, "Nonconsecutive"):
            validate_session_coverage(self.stocks.drop(index=80), self.spy)

    def test_duplicate_benchmark_rejected(self):
        duplicate = pd.concat([self.spy, self.spy.iloc[[1]]])
        with self.assertRaisesRegex(ValueError, "one SPY"):
            validate_session_coverage(self.stocks, duplicate)

    def test_common_sample_and_purged_splits(self):
        labeled = add_targets(self.featured)
        columns = list(dict.fromkeys(
            col for feature_set in PRICE_FEATURE_SETS.values() for col in feature_set
        ))
        data = prepare_model_data(labeled, columns)
        self.assertTrue(np.isfinite(data[columns].to_numpy()).all())
        self.assertTrue(data["timestamp"].is_monotonic_increasing)
        train, val, test = chronological_split(
            data, "2024-01-01", "2024-03-01"
        )
        self.assertTrue(train["target_timestamp"].max() <
                        pd.Timestamp("2024-01-01", tz="UTC"))
        self.assertTrue(val["target_timestamp"].max() <
                        pd.Timestamp("2024-03-01", tz="UTC"))
        self.assertTrue(test["timestamp"].min() >=
                        pd.Timestamp("2024-03-01", tz="UTC"))
        results = run_experiments(
            train, val, list(PRICE_FEATURE_SETS), ["Baseline", "Logistic Regression"]
        )
        self.assertEqual(len(results), 8)
        self.assertTrue(np.isfinite(results["val_auc"]).all())
        baseline = results[results["model"] == "Baseline"]
        np.testing.assert_allclose(baseline["val_auc"], 0.5)
        self.assertTrue((baseline["val_log_loss"] < 2).all())


if __name__ == "__main__":
    unittest.main()
