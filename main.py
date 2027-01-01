import argparse
from datetime import datetime, timezone

import pandas as pd

from data_processing import validate_data, transform_data
from feature_engineering import (
    add_features,
    add_market_features,
    add_market_sensitivity_features,
    add_cross_sectional_features,
    add_targets,
    validate_session_coverage
)
from universe import get_stock_universe, sample_universe
from validation import expanding_window_splits, summarize_walk_forward, DEFAULT_VALIDATION_YEARS
from target_engineering import TARGET_SPECS, DEFAULT_CONTINUOUS_TARGETS
from continuous_modeling import REGRESSOR_NAMES
from continuous_experiments import run_continuous_experiments, summarize_continuous
from target_experiments import run_target_experiments, summarize_targets
from modeling import (
    train_baseline,
    train_logistic_regression,
    train_xgboost,
    train_neural_network,
    evaluate_model,
    prepare_model_data,
    chronological_split,
    FEATURE_SETS, PRICE_FEATURE_SETS
)


MODEL_TRAINERS = {
    "Baseline": train_baseline,
    "Logistic Regression": train_logistic_regression,
    "XGBoost": train_xgboost,
    "Neural Network": train_neural_network
}


def run_experiments(train_df, val_df, versions, model_names):
    """
    Compare feature sets on the same chronological training/validation rows.
    The held-out test dataset is deliberately not accepted by this function.
    """
    results = []

    for version in versions:
        columns = FEATURE_SETS[version]

        for name in model_names:
            print(f"Training {name} with {version} ({len(columns)} features)",
                  flush=True)
            model = MODEL_TRAINERS[name](train_df, columns)
            train = evaluate_model(model, train_df, columns)
            val = evaluate_model(model, val_df, columns)

            results.append({
                "version": version,
                "model": name,
                "features": len(columns),
                "train_accuracy": train["accuracy"],
                "val_accuracy": val["accuracy"],
                "train_auc": train["roc_auc"],
                "val_auc": val["roc_auc"],
                "auc_gap": train["roc_auc"] - val["roc_auc"],
                "val_balanced_accuracy": val["balanced_accuracy"],
                "train_log_loss": train["log_loss"],
                "val_log_loss": val["log_loss"]
            })

            print(f"  Validation AUC: {val['roc_auc']:.4f}")

    return pd.DataFrame(results)


def run_walk_forward(model_data, versions, model_names, validation_years=DEFAULT_VALIDATION_YEARS):
    """Fit fresh models for each annual fold; never evaluate the holdout."""
    results = []

    for year, train_df, val_df in expanding_window_splits(model_data, validation_years):
        print(f"\nValidation year {year}: "
              f"{len(train_df):,} train, {len(val_df):,} validation", flush=True)
        fold_results = run_experiments(train_df, val_df, versions, model_names)
        fold_results.insert(0, "validation_year", year)
        fold_results.insert(1, "train_rows", len(train_df))
        fold_results.insert(2, "validation_rows", len(val_df))
        results.append(fold_results)

    return pd.concat(results, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(
        description="Paper-only Alpaca financial ML experiments"
    )
    parser.add_argument(
        "--feature-set", choices=["all", *FEATURE_SETS], default=None,
        help="Feature sets (default: all for feature experiments, V2 for target experiments)"
    )
    parser.add_argument(
        "--models", nargs="+", choices=list(MODEL_TRAINERS),
        default=None,
        help="Models to train (default: all for feature experiments, baseline and logistic for targets)"
    )
    parser.add_argument(
        "--validation", choices=["single", "walk-forward"], default=None,
        help="2024-only (feature default) or annual folds (required for target experiments)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--target-experiments", action="store_true",
        help="Compare future return labels using annual walk-forward validation"
    )
    mode.add_argument(
        "--continuous-experiments", action="store_true",
        help="Compare return regression and cross-sectional rank regression"
    )
    mode.add_argument("--news-ablation", action="store_true",
                      help="Compare news activity and sentiment on matched annual cohorts")
    mode.add_argument("--relative-experiment", action="store_true",
                      help="Focused R1 vs V2 five-session stock-ranking experiment")
    parser.add_argument("--sample-size", type=int, default=None,
                        help="R1 sample size (default 50)")
    parser.add_argument("--sample-seed", type=int, default=None,
                        help="R1 reproducible sample seed (default 42)")
    parser.add_argument("--start-year", type=int, default=None,
                        help="R1 start year, 2016–2020 if historical data is available")
    parser.add_argument("--verbose", action="store_true",
                        help="Show additional diagnostics for news ablation or R1")
    parser.add_argument("--coverage-min", type=float, default=None,
                        help="Minimum past-session news fraction for ablation cohort (default .20)")
    parser.add_argument(
        "--targets", nargs="+", choices=list(TARGET_SPECS), default=None,
        help="Target names (classification: all ten; continuous: four next-open horizons)"
    )
    parser.add_argument(
        "--objective", choices=["return", "rank", "both"], default=None,
        help="Continuous learning objective (default: both)"
    )
    parser.add_argument(
        "--regressors", nargs="+", choices=REGRESSOR_NAMES, default=None,
        help="Continuous models (default: Mean Baseline and Ridge)"
    )
    parser.add_argument("--news", action="store_true",
                        help="Compare V2 vs V5 with historical headline sentiment")
    parser.add_argument("--news-source", choices=["fnspid", "alpaca"], default=None,
                        help="Historical headline source (default: fnspid archive)")
    parser.add_argument("--news-archive-path", default=None,
                        help="Use a local CSV/Parquet file or directory instead of downloading FNSPID")
    parser.add_argument("--refresh-news", action="store_true",
                        help="Refresh raw historical news cache")
    parser.add_argument("--news-model-revision", default=None,
                        help="Pin the full FinBERT checkpoint commit SHA")
    parser.add_argument("--news-batch-size", type=int, default=16,
                        help="Number of headlines per inference batch")
    args = parser.parse_args()
    if args.relative_experiment:
        if (args.feature_set or args.models or args.targets or args.objective
                or args.regressors or args.news or args.news_source or args.news_archive_path
                or args.refresh_news or args.news_model_revision or args.news_batch_size != 16
                or args.coverage_min is not None or args.validation == "single"):
            parser.error("R1 fixes feature sets, target, estimators and walk-forward validation; no news")
        size = args.sample_size if args.sample_size is not None else 50
        seed = args.sample_seed if args.sample_seed is not None else 42
        start_year = args.start_year if args.start_year is not None else 2020
        if size < 5 or not 2016 <= start_year <= 2020:
            parser.error("R1 requires at least 5 stocks and start year 2016–2020")
        from relative_experiments import run_relative_research
        run_relative_research(size, seed, start_year, args.verbose)
        return
    if any(value is not None for value in (args.sample_size, args.sample_seed, args.start_year)):
        parser.error("Sample size, seed and start year require --relative-experiment")
    verbose = not args.news_ablation or args.verbose
    target_mode = args.target_experiments or args.continuous_experiments or args.news_ablation
    if target_mode and args.validation == "single":
        parser.error("Target experiments require walk-forward validation")
    if args.targets is not None and not target_mode:
        parser.error("--targets requires a target or continuous experiment")
    if args.targets is not None and len(set(args.targets)) != len(args.targets):
        parser.error("Select each target at most once")
    if not args.continuous_experiments and (args.objective or args.regressors):
        parser.error("--objective and --regressors require --continuous-experiments")
    if args.continuous_experiments and args.models is not None:
        parser.error("Use --regressors, not --models, for continuous experiments")
    if args.regressors is not None and len(set(args.regressors)) != len(args.regressors):
        parser.error("Select each regressor at most once")
    if args.coverage_min is not None and (not args.news_ablation or not 0 < args.coverage_min <= 1):
        parser.error("--coverage-min requires --news-ablation and a fraction in (0, 1]")
    if args.news_ablation and (args.feature_set is not None or args.models is not None):
        parser.error("News ablation fixes feature sets and estimator types for matched comparisons")
    use_news = args.news or args.feature_set == "V5" or args.news_ablation
    if args.news and args.feature_set not in (None, "all", "V5"):
        parser.error("--news requires V5 or all feature sets")
    if not use_news and (args.refresh_news or args.news_model_revision or args.news_batch_size != 16
                         or args.news_source or args.news_archive_path):
        parser.error("News options require --news or --feature-set V5")
    news_source = args.news_source or "fnspid"
    if args.news_archive_path and news_source != "fnspid":
        parser.error("--news-archive-path requires FNSPID archive mode")
    archive_mode = use_news and news_source == "fnspid"
    validation_years = DEFAULT_VALIDATION_YEARS
    if archive_mode:
        from archive_news import ARCHIVE_VALIDATION_YEARS
        validation_years = ARCHIVE_VALIDATION_YEARS
    if args.news_batch_size < 1:
        parser.error("--news-batch-size must be positive")
    if use_news:
        if args.validation == "single":
            parser.error("News experiments require walk-forward validation")
        args.validation = "walk-forward"
    if use_news and args.feature_set is None:
        versions = ["V2", "V5"]
    else:
        feature_set = args.feature_set or ("V2" if target_mode else "all")
        available = FEATURE_SETS if use_news else PRICE_FEATURE_SETS
        versions = list(available) if feature_set == "all" else [feature_set]
    if args.models is None:
        args.models = (["Baseline", "Logistic Regression"] if args.target_experiments or use_news
                       else list(MODEL_TRAINERS))
    if len(set(args.models)) != len(args.models):
        parser.error("Select each model at most once")

    # Import live API dependencies only when running the pipeline.
    from alpaca.trading.client import TradingClient
    from alpaca.data.timeframe import TimeFrame
    from alpaca.data.enums import DataFeed
    from config import API_KEY, SECRET_KEY
    from market_data import get_stock_data

    # Read-only paper account check; this pipeline never submits orders.
    client = TradingClient(API_KEY, SECRET_KEY, paper=True)
    client.get_account()

    # 1. Construct reproducible historical stock universe
    symbols = get_stock_universe("2020-01-01")
    sample_symbols = sample_universe(symbols, 50)
    if verbose:
        print("Universe size:", len(symbols))
        print("Sample size:", len(sample_symbols))
    else:
        print(f"Universe: {len(sample_symbols)} sampled stocks of {len(symbols)}")

    # 2. Request and validate stocks and SPY exactly once each
    start = datetime(2020, 1, 1, tzinfo=timezone.utc)
    # Target research does not even request held-out 2025 daily bars.
    end = datetime(2024 if archive_mode else (2025 if target_mode or use_news else 2026), 1, 1,
                   tzinfo=timezone.utc)

    print(f"Research interval: {start.date()} to {end.date()} (exclusive)")
    if use_news:
        print(f"Headline source: {news_source}; validation years: {validation_years}")

    market_data = transform_data(get_stock_data(
        sample_symbols, start, end, TimeFrame.Day, DataFeed.SIP
    ))
    spy_data = transform_data(get_stock_data(
        ["SPY"], start, end, TimeFrame.Day, DataFeed.SIP
    ))

    market_data = market_data[market_data["timestamp"] < end].copy()
    spy_data = spy_data[spy_data["timestamp"] < end].copy()

    for name, data in [("Stocks", market_data), ("SPY", spy_data)]:
        report = validate_data(data)
        if verbose:
            print(f"{name} validation: {report}")
        if any(report.values()):
            raise ValueError(f"{name} data failed validation: {report}")

    returned_symbols = set(market_data["symbol"])
    missing_symbols = set(sample_symbols) - returned_symbols
    if verbose:
        print("Requested symbols:", len(sample_symbols))
        print("Returned symbols:", len(returned_symbols))
        print("Missing symbols:", missing_symbols)
    if missing_symbols:
        raise ValueError("Cannot compare feature sets with missing requested stocks")
    if set(spy_data["symbol"]) != {"SPY"}:
        raise ValueError("Expected only SPY in market benchmark data")

    if verbose:
        print(market_data.groupby("symbol")["timestamp"].agg(["count", "min", "max"]))
    validate_session_coverage(market_data, spy_data)
    if not verbose:
        print(f"Validated: {len(returned_symbols)}/{len(sample_symbols)} stocks; {len(market_data):,} stock sessions")

    # 3. Build V1–V4 features, always before constructing future targets
    featured_data = add_features(market_data)
    featured_data = add_market_features(featured_data, spy_data)
    featured_data = add_market_sensitivity_features(featured_data)
    featured_data = add_cross_sectional_features(featured_data)
    if use_news:
        from news_data import DEFAULT_NEWS_CACHE
        from news_pipeline import add_historical_news
        featured_data = add_historical_news(
            featured_data, spy_data, client, API_KEY, SECRET_KEY, start, end,
            DEFAULT_NEWS_CACHE, refresh=args.refresh_news,
            revision=args.news_model_revision, batch_size=args.news_batch_size,
            source=news_source, archive_path=args.news_archive_path, verbose=verbose
        )
    if args.news_ablation:
        from news_ablation import run_news_ablation, print_ablation_report, DEFAULT_TARGETS, DEFAULT_COVERAGE
        results = run_news_ablation(
            featured_data, spy_data, args.targets or DEFAULT_TARGETS,
            validation_years=validation_years,
            min_coverage=args.coverage_min if args.coverage_min is not None else DEFAULT_COVERAGE,
            verbose=verbose
        )
        print_ablation_report(results, verbose=verbose)
        return
    if args.continuous_experiments:
        objectives = ["return", "rank"] if args.objective in (None, "both") else [args.objective]
        results = run_continuous_experiments(
            featured_data, spy_data, args.targets or DEFAULT_CONTINUOUS_TARGETS,
            versions, objectives, args.regressors or ["Mean Baseline", "Ridge"],
            validation_years=validation_years
        )
        print("\nAnnual validation rank IC (NaN = undefined):")
        print(results.pivot(
            index=["target_name", "version", "objective", "model"],
            columns="validation_year", values="mean_ic"
        ).round(4).to_string())
        summary = summarize_continuous(results)
        id_columns = ["target_name", "version", "objective", "model"]
        print("\nContinuous ranking summary (equal weight per valid year):")
        ranking = summary[id_columns + [
            "mean_ic", "worst_ic", "ic_folds", "ic_coverage",
            "mean_momentum_ic", "mean_ic_gain_vs_momentum", "mean_spread"
        ]].rename(columns={
            "mean_momentum_ic": "mom_ic", "mean_ic_gain_vs_momentum": "ic_gain",
            "mean_spread": "spread"
        })
        print(ranking.round(4).to_string(index=False))
        print("\nContinuous error summary (returns and ranks have different units):")
        print(summary[id_columns + [
            "mean_mae", "mean_rmse", "mean_oos_r2", "mean_mae_gain", "mean_train_ic"
        ]].round(4).to_string(index=False))
        return
    if args.target_experiments:
        results = run_target_experiments(
            featured_data, spy_data, args.targets or list(TARGET_SPECS),
            versions, args.models, run_experiments, validation_years=validation_years
        )
        print("\nAnnual target validation ROC-AUC:")
        print(results.pivot(
            index=["target_name", "version", "model"],
            columns="validation_year", values="val_auc"
        ).round(4).to_string())
        print("\nTarget experiment summary (equal weight per year):")
        print(summarize_targets(results).round(4).to_string(index=False))
        return

    labeled_data = add_targets(featured_data)

    print("Featured dataset:", featured_data.shape)
    print("Labeled dataset:", labeled_data.shape)

    # 4. Use the union of all predictors for a common eligible sample.
    # This makes V1–V4 comparisons meaningful, even if V3/V4 add NaNs.
    common_columns = list(dict.fromkeys(
        col for columns in (FEATURE_SETS if use_news else PRICE_FEATURE_SETS).values()
        for col in columns
    ))
    model_data = prepare_model_data(labeled_data, common_columns)
    if args.validation == "walk-forward":
        print("Common modeling dataset:", model_data.shape)
        diagnostics = run_walk_forward(model_data, versions, args.models, validation_years)
        print("\nAnnual validation ROC-AUC:")
        print(diagnostics.pivot(
            index=["version", "model"],
            columns="validation_year", values="val_auc"
        ).round(4).to_string())
        print("\nWalk-forward summary (equal weight per year):")
        print(summarize_walk_forward(diagnostics).round(4).to_string(index=False))
        return

    train_df, val_df, test_df = chronological_split(
        model_data, validation_start="2024-01-01", test_start="2025-01-01"
    )
    if train_df.empty or val_df.empty:
        raise ValueError("Training and validation datasets must not be empty")

    print("Common modeling dataset:", model_data.shape)
    print("Training:", train_df.shape)
    print("Validation:", val_df.shape)
    print("Held-out test (not evaluated):", test_df.shape)
    print("Purged:", len(model_data) - len(train_df) - len(val_df) - len(test_df))

    # 5. Compare models; keep 2025 untouched for final evaluation
    diagnostics = run_experiments(train_df, val_df, versions, args.models)
    print("\nModel Diagnostics:")
    print(diagnostics.round(4).to_string(index=False))
    print("\nValidation AUC by feature version:")
    print(diagnostics.pivot(
        index="model", columns="version", values="val_auc"
    ).round(4).to_string())


if __name__ == "__main__":
    main()
