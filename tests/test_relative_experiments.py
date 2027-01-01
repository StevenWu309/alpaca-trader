import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from relative_experiments import (
    COMMON_RAW, R1_COLUMNS, add_r1_features, prepare_relative_data,
    run_relative_experiment, sample_relative_universe, append_experiment_log,
    meets_criterion,
)
from universe import sample_universe


def fixture():
    rng = np.random.default_rng(22)
    dates = pd.bdate_range("2020-01-01", "2025-02-01", tz="UTC")
    stocks = []
    for i in range(6):
        close = 100 * np.cumprod(1 + rng.normal(0, .015, len(dates)))
        data = pd.DataFrame({
            "symbol": f"S{i}", "timestamp": dates,
            "open": close * (1 + rng.normal(0, .002, len(dates))), "close": close,
        })
        for col in COMMON_RAW:
            data[col] = rng.normal(size=len(dates))
        stocks.append(data)
    spy = pd.DataFrame({"symbol": "SPY", "timestamp": dates, "close": 100.0})
    return pd.concat(stocks, ignore_index=True), spy


class RelativeExperimentTests(unittest.TestCase):
    def test_ranks_ties_and_current_eligibility(self):
        df, _ = fixture()
        day = df.timestamp.min()
        rows = df.timestamp.eq(day)
        df.loc[rows, "return_1d"] = [1, 2, 2, 4, 5, 6]
        df.loc[rows & df.symbol.eq("S5"), "market_return_1d"] = np.inf
        out = add_r1_features(df)
        np.testing.assert_allclose(out.loc[rows, "r1_return_1d"],
                                   [0, .375, .375, .75, 1, np.nan], equal_nan=True)
        self.assertEqual(len(out), len(df))
        self.assertFalse(set(R1_COLUMNS).intersection(df.columns))

    def test_future_availability_does_not_change_ranks(self):
        df, spy = fixture()
        day = pd.Timestamp("2022-04-04", tz="UTC")
        df.loc[df.timestamp.eq(day), "return_1d"] = list(range(6))
        truncated = df.loc[~(df.symbol.eq("S5") & df.timestamp.gt(day))]
        full = prepare_relative_data(df, spy)
        partial = prepare_relative_data(truncated, spy)
        a = full.loc[full.timestamp.eq(day) & full.symbol.eq("S4"), "r1_return_1d"].iloc[0]
        b = partial.loc[partial.timestamp.eq(day) & partial.symbol.eq("S4"), "r1_return_1d"].iloc[0]
        self.assertAlmostEqual(a, .8)
        self.assertEqual(a, b)
        self.assertFalse(((partial.timestamp == day) & (partial.symbol == "S5")).any())
        self.assertTrue((partial.target_timestamp.dt.year == partial.timestamp.dt.year).all())
        self.assertTrue((partial.target_timestamp < pd.Timestamp("2025-01-01", tz="UTC")).all())

    def test_folds_controls_and_holdout_invariance(self):
        df, spy = fixture()
        years = (2021, 2022)
        out = run_relative_experiment(df, spy, years)
        self.assertEqual(out.year.tolist(), list(years))
        self.assertTrue((out.oracle > .5).all())
        self.assertTrue((out.days <= out.eligible_days).all())
        np.testing.assert_allclose(out["R1-V2"], out.R1 - out.V2)
        np.testing.assert_allclose(out["R1-mom"], out.R1 - out.momentum)
        self.assertTrue(np.isfinite(out.shuffled).all())
        df.loc[df.timestamp.dt.year == 2025, "close"] *= 1000
        df.loc[df.timestamp.dt.year == 2025, COMMON_RAW] = 9999
        pd.testing.assert_frame_equal(out, run_relative_experiment(df, spy, years))

    def test_rank_label_and_target_alignment(self):
        df, spy = fixture()
        result = prepare_relative_data(df, spy)
        row = result.iloc[0]
        bars = df[df.symbol == row.symbol].reset_index(drop=True)
        i = bars.index[bars.timestamp == row.timestamp][0]
        self.assertAlmostEqual(row.future_return, bars.close[i+5] / bars.open[i+1] - 1)
        self.assertEqual(row.target_timestamp, bars.timestamp[i+5])
        day = result[result.timestamp == row.timestamp].sort_values("future_return")
        np.testing.assert_allclose(day.future_rank, np.linspace(0, 1, len(day)))

    def test_nested_sample_and_log(self):
        symbols = [f"S{i}" for i in range(500)]
        first = sample_relative_universe(symbols, 50)
        second = sample_relative_universe(symbols, 200)
        self.assertEqual(first, sample_universe(symbols, 50))
        self.assertEqual(first, second[:50])
        self.assertEqual(len(set(second)), 200)
        self.assertNotEqual(second, sample_relative_universe(symbols, 200, 43))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "log.jsonl"
            append_experiment_log({"status": "completed", "gate_passed": False}, path)
            append_experiment_log({"status": "failed"}, path)
            self.assertEqual([json.loads(line)["status"] for line in path.read_text().splitlines()],
                             ["completed", "failed"])

    def test_gate_requires_consistent_momentum_gain(self):
        data = pd.DataFrame({"R1": [.02, .03, .01], "R1-mom": [.01, .01, .01],
                             "R1-V2": [.01, .01, -.01], "oracle": [.8, .8, .8]})
        self.assertTrue(meets_criterion(data))
        data.loc[0, "R1-mom"] = -.01
        self.assertFalse(meets_criterion(data))


if __name__ == "__main__":
    unittest.main()
