"""Focused, pre-holdout cross-sectional stock-ranking experiment (R1)."""
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from continuous_modeling import add_rank_labels, daily_rank_diagnostics, train_regressor
from modeling import V1_FEATURE_COLUMNS, V2_FEATURE_COLUMNS
from target_engineering import build_target_frames
from universe import get_stock_universe, sample_universe
from validation import DEFAULT_VALIDATION_YEARS, HOLDOUT_START, expanding_window_splits

R1_COLUMNS = [f"r1_{name}" for name in V1_FEATURE_COLUMNS]
COMMON_RAW = list(dict.fromkeys(V1_FEATURE_COLUMNS + V2_FEATURE_COLUMNS))
TARGET = "next_open_5d"
LOG_PATH = Path(__file__).resolve().parent / "data" / "relative_experiments.jsonl"
CONTROL_SEEDS = (101, 102, 103)


def sample_relative_universe(symbols, n, seed=42):
    """Keep the original 50-name sample nested in larger same-seed samples."""
    if not 5 <= n <= len(symbols):
        raise ValueError(f"Sample size must be between 5 and {len(symbols)}")
    first = sample_universe(symbols, min(50, len(symbols)), seed)
    selected = set(first)
    rest = [symbol for symbol in symbols if symbol not in selected]
    return (first + sample_universe(rest, len(rest), seed))[:n]


def add_r1_features(df):
    """Percentiles among contemporaneously eligible peers, BEFORE labels.

    Keep unavailable rows for subsequent session/target alignment. Use only
    finite current predictors to define peers; future availability is unknown.
    """
    out = df.copy().reset_index(drop=True)
    if out.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("Duplicate stock sessions")
    eligible = out[COMMON_RAW].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
    peers = out.loc[eligible, ["timestamp", *V1_FEATURE_COLUMNS]]
    grouped = peers.groupby("timestamp")
    count = grouped["return_1d"].transform("size")
    ranks = (grouped[V1_FEATURE_COLUMNS].rank(method="average") - 1).div(
        (count - 1).where(count >= 2), axis=0
    )
    ranks.columns = R1_COLUMNS
    return out.join(ranks)


def prepare_relative_data(featured_df, spy_df, min_stocks=5):
    """Use identical labeled stock-days for the V2 and R1 regressors."""
    featured = add_r1_features(featured_df)
    frame = build_target_frames(
        featured, spy_df, [TARGET], list(dict.fromkeys(COMMON_RAW + R1_COLUMNS))
    )[TARGET]
    return add_rank_labels(frame, min_stocks=min_stocks)


def _ic(df, scores, min_stocks):
    return daily_rank_diagnostics(df, scores, min_stocks)["ic"]


def _ridge_ic(train, val, columns, min_stocks):
    model = train_regressor("Ridge", train, columns, "rank")
    return _ic(val, model.predict(val[columns]), min_stocks)


def _controls(train, val, min_stocks):
    """Diagnostic-only oracle and shuffled training labels, never real features."""
    rng = np.random.default_rng(999)
    oracle = "__diagnostic_future_rank"
    tr = train.copy()
    va = val.copy()
    for frame in (tr, va):
        frame[oracle] = frame["future_rank"] + rng.normal(0, .25, len(frame))
    positive = _ridge_ic(tr, va, [oracle], min_stocks).mean()

    negative = []
    for seed in CONTROL_SEEDS:
        rng = np.random.default_rng(seed)
        shuffled = train.copy()
        shuffled["future_rank"] = shuffled.groupby("timestamp")["future_rank"].transform(
            lambda x: rng.permutation(x.to_numpy())
        )
        negative.append(_ridge_ic(shuffled, val, R1_COLUMNS, min_stocks).mean())
    return positive, float(np.mean(negative))


def run_relative_experiment(featured_df, spy_df, validation_years=DEFAULT_VALIDATION_YEARS,
                            min_stocks=5, verbose=False):
    frame = prepare_relative_data(featured_df, spy_df, min_stocks)
    results = []
    for year, train, val in expanding_window_splits(
        frame, validation_years, require_binary=False
    ):
        daily = pd.DataFrame({
            "V2": _ridge_ic(train, val, V2_FEATURE_COLUMNS, min_stocks),
            "R1": _ridge_ic(train, val, R1_COLUMNS, min_stocks),
            "momentum": _ic(val, val["return_20d"], min_stocks),
        })
        paired = daily.dropna()
        if paired.empty:
            raise ValueError(f"Fold {year}: no common finite daily IC")
        oracle, shuffled = _controls(train, val, min_stocks)
        results.append({
            "year": year, "train_rows": len(train), "val_rows": len(val),
            "days": len(paired), "eligible_days": len(daily),
            "mean_stocks": val.groupby("timestamp").size().mean(),
            "V2": paired["V2"].mean(), "R1": paired["R1"].mean(),
            "momentum": paired["momentum"].mean(),
            "R1-V2": (paired["R1"] - paired["V2"]).mean(),
            "R1-mom": (paired["R1"] - paired["momentum"]).mean(),
            "oracle": oracle, "shuffled": shuffled,
        })
        if verbose:
            print(f"Finished {year}: {len(train):,} train, {len(val):,} validation",
                  flush=True)
    return pd.DataFrame(results)


def meets_criterion(results):
    """Predeclared descriptive gate, not a significance or profitability test."""
    return bool(not results.empty and (results["R1"] > 0).all()
                and (results["R1-mom"] > 0).all()
                and (results["R1-V2"] > 0).sum() > len(results) / 2
                and (results["oracle"] > .5).all())


def print_relative_report(results):
    cols = ["year", "days", "eligible_days", "V2", "R1", "momentum",
            "R1-V2", "R1-mom"]
    print("\nDaily rank IC — matched dates, Ridge, next-open 5d:")
    print(results[cols].round(4).to_string(index=False))
    print("\nEqual-year mean:")
    print(results[cols[3:]].mean().round(4).to_frame().T.to_string(index=False))
    print("\nPipeline controls (not candidate models):")
    print(results[["year", "oracle", "shuffled"]].round(4).to_string(index=False))
    print("Oracle uses future ranks + noise on purpose; shuffled uses permuted training labels.")
    print("Gate: positive R1 IC and beats momentum every year; beats V2 in a majority;"
          " oracle IC > .5 each year.")
    print("Descriptive gate:", "PASS" if meets_criterion(results) else "NOT MET",
          "(repeat on another seed before any holdout evaluation)")


def append_experiment_log(record, path=LOG_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")


def run_relative_research(sample_size=50, seed=42, start_year=2020, verbose=False):
    """Read only pre-2025 market data. No orders, news or neural networks."""
    record = {
        "experiment": "R1", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sample_size": sample_size, "seed": seed, "start_year": start_year,
        "holdout_start": HOLDOUT_START, "target": TARGET,
        "validation_years": list(DEFAULT_VALIDATION_YEARS),
        "ridge_alpha": 10.0, "r1_columns": R1_COLUMNS,
        "v2_columns": V2_FEATURE_COLUMNS,
    }
    phase = "setup"
    try:
        from alpaca.data.timeframe import TimeFrame
        from alpaca.data.enums import DataFeed
        from market_data import get_stock_data
        from data_processing import transform_data, validate_data
        from feature_engineering import add_features, add_market_features, validate_session_coverage

        start = datetime(start_year, 1, 1, tzinfo=timezone.utc)
        end = datetime(2025, 1, 1, tzinfo=timezone.utc)
        symbols = get_stock_universe(start.date())
        sample = sample_relative_universe(symbols, sample_size, seed)
        record["symbols"] = sample
        print(f"R1: {len(sample)} of {len(symbols)} stocks, seed {seed}; "
              f"{start.date()} to {end.date()} (exclusive)", flush=True)
        phase = "market_data"
        batches = []
        for i in range(0, len(sample), 50):
            bars = get_stock_data(sample[i:i+50], start, end, TimeFrame.Day, DataFeed.SIP)
            if not bars.empty:
                batches.append(transform_data(bars))
            if verbose:
                print(f"Requested {min(i+50, len(sample))}/{len(sample)} stocks")
        if not batches:
            raise ValueError("No stock bars returned")
        stocks = transform_data(pd.concat(batches, ignore_index=True))
        spy = transform_data(get_stock_data(["SPY"], start, end, TimeFrame.Day, DataFeed.SIP))
        stocks = stocks.loc[(stocks["timestamp"] >= start) & (stocks["timestamp"] < end)]
        spy = spy.loc[(spy["timestamp"] >= start) & (spy["timestamp"] < end)]
        phase = "validation"
        for name, data in (("Stocks", stocks), ("SPY", spy)):
            report = validate_data(data)
            if any(report.values()):
                raise ValueError(f"{name} data failed validation: {report}")
        missing = set(sample) - set(stocks["symbol"])
        if missing or set(stocks["symbol"]) - set(sample):
            raise ValueError(f"Stock coverage mismatch; missing {sorted(missing)}")
        if set(spy["symbol"]) != {"SPY"}:
            raise ValueError("Expected only SPY benchmark bars")
        if spy["timestamp"].min() > start + pd.Timedelta(days=10):
            raise ValueError("SPY data starts late; requested history may be unavailable")
        validate_session_coverage(stocks, spy)
        print(f"Validated {len(sample)} stocks, {len(stocks):,} stock sessions", flush=True)
        phase = "features_and_models"
        features = add_market_features(add_features(stocks), spy)
        results = run_relative_experiment(features, spy, verbose=verbose)
        print_relative_report(results)
        record.update(status="completed", gate_passed=meets_criterion(results),
                      annual=json.loads(results.to_json(orient="records")))
    except Exception as exc:
        # Keep failed attempts without persisting potentially sensitive API messages.
        record.update(status="failed", phase=phase, error_type=type(exc).__name__)
        append_experiment_log(record)
        raise
    append_experiment_log(record)
    print(f"Experiment logged: {LOG_PATH.name}")
    return results
