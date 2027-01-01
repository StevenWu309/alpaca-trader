"""Compare binary target definitions on common annual validation samples."""
import pandas as pd

from modeling import FEATURE_SETS
from target_engineering import build_target_frames
from validation import expanding_window_splits, DEFAULT_VALIDATION_YEARS


def run_target_experiments(featured_df, spy_df, names, versions, model_names,
                           run_experiments, validation_years=DEFAULT_VALIDATION_YEARS):
    columns = list(dict.fromkeys(c for v in versions for c in FEATURE_SETS[v]))
    frames = build_target_frames(featured_df, spy_df, names, columns)
    results = []
    for name, data in frames.items():
        print(f"\nTarget: {name} ({len(data):,} common rows)", flush=True)
        for year, train, val in expanding_window_splits(data, validation_years):
            print(f"  {year}: {len(train):,} train, {len(val):,} validation; "
                  f"positive fraction={val['target'].mean():.3f}", flush=True)
            fold = run_experiments(train, val, versions, model_names)
            fold.insert(0, "target_name", name)
            fold.insert(1, "validation_year", year)
            fold["train_rows"] = len(train)
            fold["validation_rows"] = len(val)
            fold["positive_fraction"] = val["target"].mean()
            results.append(fold)
    return pd.concat(results, ignore_index=True)


def summarize_targets(results):
    keys = ["target_name", "version", "model"]
    results = results.copy()
    baseline = results.loc[results["model"] == "Baseline", [
        "target_name", "version", "validation_year", "val_accuracy", "val_log_loss"
    ]].rename(columns={"val_accuracy": "baseline_accuracy",
                       "val_log_loss": "baseline_log_loss"})
    if not baseline.empty:
        results = results.merge(baseline, on=["target_name", "version", "validation_year"],
                                how="left", validate="many_to_one")
        results["accuracy_gain"] = results["val_accuracy"] - results["baseline_accuracy"]
        results["log_loss_gain"] = results["baseline_log_loss"] - results["val_log_loss"]
    else:
        results["accuracy_gain"] = float("nan")
        results["log_loss_gain"] = float("nan")
    return results.groupby(keys, sort=False).agg(
        folds=("validation_year", "nunique"),
        mean_auc=("val_auc", "mean"),
        auc_std=("val_auc", "std"),
        worst_auc=("val_auc", "min"),
        mean_accuracy=("val_accuracy", "mean"),
        mean_accuracy_gain=("accuracy_gain", "mean"),
        mean_balanced_accuracy=("val_balanced_accuracy", "mean"),
        mean_log_loss_gain=("log_loss_gain", "mean"),
        mean_auc_gap=("auc_gap", "mean"),
        mean_positive_fraction=("positive_fraction", "mean")
    ).reset_index().sort_values("mean_auc", ascending=False).reset_index(drop=True)
