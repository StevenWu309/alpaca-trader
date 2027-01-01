"""Expanding-window validation for daily financial ML."""

import pandas as pd


DEFAULT_VALIDATION_YEARS = (2021, 2022, 2023, 2024)
HOLDOUT_START = "2025-01-01"


def expanding_window_splits(
    df, validation_years=DEFAULT_VALIDATION_YEARS, holdout_start=HOLDOUT_START,
    *, require_binary=True
):
    """
    Yield (year, train_df, val_df) with an expanding training window
    and one calendar year of validation per fold.

    Purge observations whose target date crosses either split boundary.
    The held-out period cannot appear in a validation or training fold.
    Set require_binary=False for continuous targets.
    """
    years = tuple(validation_years)
    if not years or years != tuple(sorted(set(years))):
        raise ValueError("Validation years must be nonempty, unique and increasing")

    holdout = pd.to_datetime(holdout_start, utc=True)
    if pd.isna(holdout):
        raise ValueError("holdout_start must be a valid timestamp")
    if pd.Timestamp(f"{years[-1] + 1}-01-01", tz="UTC") > holdout:
        raise ValueError("Validation folds must end before or at the holdout boundary")

    development = df.loc[
        (df["timestamp"] < holdout) & (df["target_timestamp"] < holdout)
    ].copy()

    for year in years:
        val_start = pd.Timestamp(f"{year}-01-01", tz="UTC")
        val_end = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")

        train = development.loc[
            (development["timestamp"] < val_start)
            & (development["target_timestamp"] < val_start)
        ].copy()
        val = development.loc[
            (development["timestamp"] >= val_start)
            & (development["timestamp"] < val_end)
            & (development["target_timestamp"] < val_end)
        ].copy()

        if train.empty or val.empty:
            raise ValueError(f"Empty training or validation set for {year}")

        for name, frame in [("training", train), ("validation", val)]:
            if require_binary and frame["target"].nunique() != 2:
                raise ValueError(f"Fold {year}: {name} needs both target classes")

        yield year, train, val


def summarize_walk_forward(results):
    """
    Summarize equally weighted yearly metrics, rather than treating
    dependent stock-day rows as independent observations.

    Year-to-year standard deviation is descriptive, not a confidence interval.
    """
    summary = results.groupby(["version", "model"], sort=False).agg(
        folds=("validation_year", "nunique"),
        mean_auc=("val_auc", "mean"),
        auc_std=("val_auc", "std"),
        worst_auc=("val_auc", "min"),
        best_auc=("val_auc", "max"),
        mean_accuracy=("val_accuracy", "mean"),
        mean_balanced_accuracy=("val_balanced_accuracy", "mean"),
        mean_log_loss=("val_log_loss", "mean"),
        mean_auc_gap=("auc_gap", "mean")
    ).reset_index()

    # Compare feature sets with V1 within the same model and year.
    v1 = results.loc[results["version"] == "V1", [
        "model", "validation_year", "val_auc"
    ]].rename(columns={"val_auc": "v1_auc"})
    if not v1.empty:
        paired = results.merge(
            v1, on=["model", "validation_year"], how="left", validate="many_to_one"
        )
        paired["auc_gain_vs_v1"] = paired["val_auc"] - paired["v1_auc"]
        gains = paired.groupby(["version", "model"])["auc_gain_vs_v1"].mean()
        summary = summary.merge(
            gains.rename("mean_auc_gain_vs_v1").reset_index(),
            on=["version", "model"], validate="one_to_one"
        )

    return summary.sort_values(
        ["mean_auc", "mean_log_loss"], ascending=[False, True]
    ).reset_index(drop=True)
