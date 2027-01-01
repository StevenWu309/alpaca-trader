"""Walk-forward comparisons of return prediction and rank prediction."""
import pandas as pd

from continuous_modeling import (
    MIN_STOCKS, OBJECTIVES, add_rank_labels, daily_rank_diagnostics,
    evaluate_continuous, train_regressor
)
from modeling import FEATURE_SETS
from target_engineering import build_target_frames
from validation import expanding_window_splits, DEFAULT_VALIDATION_YEARS


def run_continuous_experiments(featured_df, spy_df, names, versions,
                               objectives, model_names, min_stocks=MIN_STOCKS,
                               validation_years=DEFAULT_VALIDATION_YEARS):
    columns = list(dict.fromkeys([
        "return_20d", *(c for v in versions for c in FEATURE_SETS[v])
    ]))
    frames = build_target_frames(featured_df, spy_df, names, columns)
    results = []
    for name, frame in frames.items():
        data = add_rank_labels(frame, min_stocks)
        print(f"\nContinuous target: {name} ({len(data):,} common rows)", flush=True)
        for year, train, val in expanding_window_splits(data, validation_years, require_binary=False):
            print(f"  {year}: {len(train):,} train, {len(val):,} validation", flush=True)
            # Past 20-session return is a simple non-fitted rank benchmark.
            momentum = daily_rank_diagnostics(val, val["return_20d"], min_stocks)["ic"]
            for version in versions:
                features = FEATURE_SETS[version]
                for objective in objectives:
                    actual = OBJECTIVES[objective]
                    train_mean = train[actual].mean()
                    for model_name in model_names:
                        model = train_regressor(model_name, train, features, objective)
                        scores = model.predict(val[features])
                        train_scores = model.predict(train[features])
                        metrics = evaluate_continuous(val, scores, objective, train_mean, min_stocks)
                        train_ic = daily_rank_diagnostics(train, train_scores, min_stocks)["ic"].mean()
                        daily_ic = daily_rank_diagnostics(val, scores, min_stocks)["ic"]
                        # Pair the same dates before comparing against momentum.
                        ic_gain = (daily_ic - momentum).mean()
                        results.append({
                            "target_name": name, "version": version,
                            "objective": objective, "model": model_name,
                            "validation_year": year, "train_rows": len(train),
                            "validation_rows": len(val),
                            "train_ic": train_ic,
                            "ic_gain_vs_momentum": ic_gain,
                            "momentum_ic": momentum.mean(),
                            **metrics
                        })
                        print(f"    {version} {objective} {model_name}: "
                              f"R2={metrics['oos_r2']:.4f}, IC={metrics['mean_ic']:.4f}",
                              flush=True)
    return pd.DataFrame(results)


def summarize_continuous(results):
    """Weight each validation year equally. No independent-row inference."""
    keys = ["target_name", "version", "objective", "model"]
    summary = results.groupby(keys, sort=False).agg(
        folds=("validation_year", "nunique"),
        mean_mae=("mae", "mean"),
        mean_rmse=("rmse", "mean"),
        mean_oos_r2=("oos_r2", "mean"),
        mean_mae_gain=("mae_gain", "mean"),
        mean_ic=("mean_ic", "mean"),
        ic_std=("mean_ic", "std"),
        worst_ic=("mean_ic", "min"),
        ic_folds=("mean_ic", "count"),
        mean_train_ic=("train_ic", "mean"),
        mean_momentum_ic=("momentum_ic", "mean"),
        mean_ic_gain_vs_momentum=("ic_gain_vs_momentum", "mean"),
        ic_days=("ic_days", "sum"),
        eligible_days=("eligible_days", "sum"),
        mean_spread=("mean_spread", "mean"),
        spread_days=("spread_days", "sum")
    ).reset_index()
    summary["ic_coverage"] = summary["ic_days"] / summary["eligible_days"]
    return summary.sort_values(["objective", "mean_ic"], ascending=[True, False],
                               na_position="last").reset_index(drop=True)
