"""Matched feature ablations and train-only news-coverage cohorts.

Research diagnostics only; no trade signals, orders, or holdout evaluation.
"""
import pandas as pd

from modeling import (FEATURE_SETS, train_logistic_regression, evaluate_model,
                      train_baseline)
from continuous_modeling import (add_rank_labels, train_regressor, evaluate_continuous,
                                 daily_rank_diagnostics, OBJECTIVES)
from target_engineering import build_target_frames
from validation import expanding_window_splits, DEFAULT_VALIDATION_YEARS
from news_features import NEWS_FEATURE_COLUMNS

ACTIVITY_COLUMNS = [
    "news_count_1d", "news_count_5d", "news_count_20d",
    "relative_news_volume", "has_news"
]
SENTIMENT_COLUMNS = [
    "sentiment_mean_1d", "sentiment_mean_5d", "sentiment_change_5d",
    "positive_news_ratio_5d", "negative_news_ratio_5d", "sentiment_dispersion_5d"
]
ABLATION_SETS = {
    "V2": FEATURE_SETS["V2"],
    "V6A": FEATURE_SETS["V2"] + ACTIVITY_COLUMNS,
    "V6B": FEATURE_SETS["V2"] + SENTIMENT_COLUMNS,
    "V5": FEATURE_SETS["V5"]
}
assert set(ACTIVITY_COLUMNS).isdisjoint(SENTIMENT_COLUMNS)
assert set(ACTIVITY_COLUMNS + SENTIMENT_COLUMNS) == set(NEWS_FEATURE_COLUMNS)
DEFAULT_COVERAGE = .20
DEFAULT_TARGETS = ("next_open_5d", "next_open_20d")


def select_covered_symbols(training, min_coverage=DEFAULT_COVERAGE, min_sessions=60):
    """Select a cohort using only earlier observed sessions, never validation data."""
    if not 0 < min_coverage <= 1 or min_sessions < 1:
        raise ValueError("Coverage must be in (0, 1] and min_sessions positive")
    if not training["has_news"].isin([0, 1]).all():
        raise ValueError("Expected binary has_news")
    coverage = training.groupby("symbol")["has_news"].agg(["size", "mean"])
    return tuple(sorted(coverage.index[(coverage["size"] >= min_sessions)
                                      & (coverage["mean"] >= min_coverage)]))


def _cohort_frames(train, val, symbols, min_stocks):
    """Recompute rank labels within each cohort and keep identical dates for all fits."""
    if symbols is not None:
        train = train.loc[train["symbol"].isin(symbols)]
        val = val.loc[val["symbol"].isin(symbols)]
    if train["symbol"].nunique() < min_stocks or val["symbol"].nunique() < min_stocks:
        return None
    frames = []
    for frame in (train, val):
        eligible = frame.groupby("timestamp")["symbol"].transform("size") >= min_stocks
        if not eligible.any():
            return None
        frame = add_rank_labels(frame.loc[eligible], min_stocks)
        if frame["target"].nunique() != 2:
            return None
        frames.append(frame)
    return tuple(frames)


def run_news_ablation(featured, spy, targets=DEFAULT_TARGETS,
                      validation_years=DEFAULT_VALIDATION_YEARS,
                      min_coverage=DEFAULT_COVERAGE, min_sessions=60, min_stocks=5,
                      *, verbose=False):
    """Compare all features on matched rows; stratify by training-only coverage.

    Rank labels are relative to the current cohort, not the entire market.
    The coverage cohort is not a causal estimate of the effect of news.
    """
    if min_stocks < 2:
        raise ValueError("min_stocks must be at least two")
    # Validate the threshold and flags even when a particular fold has no data.
    if not 0 < min_coverage <= 1 or min_sessions < 1:
        raise ValueError("Coverage must be in (0, 1] and min_sessions positive")
    columns = list(dict.fromkeys([*FEATURE_SETS["V5"], "return_20d"]))
    frames = build_target_frames(featured, spy, targets, columns)
    records = []
    for name, data in frames.items():
        if not verbose:
            print(f"Evaluating {name} ({len(data):,} common rows)...", flush=True)
        for year, train, val in expanding_window_splits(data, validation_years):
            # Eligibility uses observed feature sessions before the validation start,
            # independent of future labels and the validation coverage.
            cutoff = pd.Timestamp(f"{year}-01-01", tz="UTC")
            known = featured.loc[featured["timestamp"] < cutoff]
            selected = select_covered_symbols(known, min_coverage, min_sessions)
            for cohort, symbols in (("all", None), ("covered", selected)):
                pair = _cohort_frames(train, val, symbols, min_stocks)
                if pair is None:
                    if cohort == "all":
                        raise ValueError(f"No comparable all-stock sample for {year}")
                    print(f"{name} {year} covered: insufficient eligible rows/stocks; skipped", flush=True)
                    continue
                tr, va = pair
                meta = dict(target_name=name, validation_year=year, cohort=cohort,
                            train_rows=len(tr), val_rows=len(va),
                            train_stocks=tr["symbol"].nunique(),
                            val_stocks=va["symbol"].nunique(),
                            train_coverage=tr["has_news"].mean(),
                            val_coverage=va["has_news"].mean())
                if verbose:
                    print(f"{name} {year} {cohort}: {meta['train_stocks']} train stocks, "
                          f"{meta['val_stocks']} val stocks, {len(tr):,}/{len(va):,} rows; "
                          f"news coverage {meta['train_coverage']:.1%}/{meta['val_coverage']:.1%}", flush=True)
                momentum = daily_rank_diagnostics(va, va["return_20d"], min_stocks)["ic"]
                baseline = evaluate_model(train_baseline(tr, ABLATION_SETS["V2"]), va,
                                          ABLATION_SETS["V2"])
                v2_daily = {}
                for version, features in ABLATION_SETS.items():
                    model = train_logistic_regression(tr, features)
                    cls = evaluate_model(model, va, features)
                    records.append(dict(**meta, version=version, objective="direction",
                                        auc=cls["roc_auc"], log_loss=cls["log_loss"],
                                        accuracy=cls["accuracy"],
                                        log_loss_gain=baseline["log_loss"] - cls["log_loss"],
                                        auc_gap=evaluate_model(model, tr, features)["roc_auc"] - cls["roc_auc"]))
                    for objective in ("return", "rank"):
                        reg = train_regressor("Ridge", tr, features, objective)
                        scores = reg.predict(va[features])
                        metrics = evaluate_continuous(va, scores, objective,
                                                      tr[OBJECTIVES[objective]].mean(), min_stocks)
                        daily_ic = daily_rank_diagnostics(va, scores, min_stocks)["ic"]
                        if version == "V2":
                            v2_daily[objective] = daily_ic
                        paired = (daily_ic - v2_daily[objective]).dropna()
                        records.append(dict(**meta, version=version, objective=objective,
                                            ic_gain_vs_v2=paired.mean(), paired_ic_days=len(paired),
                                            ic=metrics["mean_ic"], oos_r2=metrics["oos_r2"],
                                            mae_gain=metrics["mae_gain"],
                                            spread=metrics["mean_spread"],
                                            ic_days=metrics["ic_days"],
                                            eligible_days=metrics["eligible_days"],
                                            momentum_ic=momentum.mean(),
                                            ic_gain_vs_momentum=(daily_ic - momentum).mean()))
    return pd.DataFrame(records)


def summarize_ablation(results):
    """Paired annual gains vs V2, never cross-cohort or cross-horizon comparisons."""
    keys = ["target_name", "cohort", "objective", "validation_year"]
    out = results.copy()
    metrics = ["auc", "log_loss", "ic", "oos_r2"]
    reference = out.loc[out["version"] == "V2", keys + metrics]
    out = out.merge(reference.rename(columns={c: f"v2_{c}" for c in metrics}),
                    on=keys, how="left", validate="many_to_one")
    for col in metrics:
        if col == "ic":
            continue  # Already paired on dates with defined IC in both models.
        sign = -1 if col == "log_loss" else 1
        out[f"{col}_gain_vs_v2"] = sign * (out[col] - out[f"v2_{col}"])
    summary = out.groupby(["target_name", "cohort", "objective", "version"],
                          sort=False).agg(
        folds=("validation_year", "nunique"),
        mean_auc=("auc", "mean"),
        worst_auc=("auc", "min"),
        auc_gain=("auc_gain_vs_v2", "mean"),
        mean_log_loss=("log_loss", "mean"),
        log_loss_gain=("log_loss_gain_vs_v2", "mean"),
        log_loss_gain_vs_prior=("log_loss_gain", "mean"),
        mean_ic=("ic", "mean"),
        worst_ic=("ic", "min"),
        ic_gain=("ic_gain_vs_v2", "mean"),
        ic_folds=("ic", "count"),
        ic_gain_folds=("ic_gain_vs_v2", "count"),
        mean_ic_gain_vs_momentum=("ic_gain_vs_momentum", "mean"),
        mean_oos_r2=("oos_r2", "mean"),
        mean_mae_gain=("mae_gain", "mean"),
        mean_spread=("spread", "mean"),
        mean_val_coverage=("val_coverage", "mean"),
    ).reset_index()
    return out, summary


def print_ablation_report(results, *, verbose=False):
    annual, summary = summarize_ablation(results)
    if not verbose:
        _print_compact(annual, summary)
        return
    ids = ["target_name", "cohort", "version"]
    coverage = annual[["target_name", "cohort", "validation_year", "train_rows", "val_rows",
                       "train_stocks", "val_stocks", "train_coverage", "val_coverage"]].drop_duplicates()
    print("\nCoverage cohorts (eligibility from past sessions only):")
    print(coverage.round(4).to_string(index=False))
    print("\nAnnual classification AUC:")
    print(annual.loc[annual["objective"] == "direction"].pivot(
        index=ids, columns="validation_year", values="auc").round(4).to_string())
    print("\nClassification ablation (positive gains beat matched V2):")
    print(summary.loc[summary["objective"] == "direction", ids + [
        "folds", "mean_auc", "worst_auc", "auc_gain", "mean_log_loss",
        "log_loss_gain", "log_loss_gain_vs_prior"
    ]].round(4).to_string(index=False))
    print("\nAnnual continuous rank IC:")
    print(annual.loc[annual["objective"] != "direction"].pivot(
        index=ids + ["objective"], columns="validation_year", values="ic").round(4).to_string())
    print("\nContinuous ablation (positive gains beat matched V2):")
    print(summary.loc[summary["objective"] != "direction", ids + ["objective",
        "folds", "ic_folds", "ic_gain_folds", "mean_ic", "worst_ic", "ic_gain", "mean_ic_gain_vs_momentum",
        "mean_oos_r2", "mean_mae_gain", "mean_spread"
    ]].round(4).to_string(index=False))
    print("\nAll vs covered cohorts are different samples. Gains are descriptive, not significance tests.")


def _print_compact(annual, summary):
    """Pivot versions horizontally: one row per metric/horizon/cohort."""
    cols = ["V2", "V6A", "V6B", "V5"]
    coverage = annual.groupby(["target_name", "cohort"]).agg(
        folds=("validation_year", "nunique"),
        min_stocks=("val_stocks", "min"),
        max_stocks=("val_stocks", "max"),
        coverage=("val_coverage", "mean"),
    ).reset_index()
    coverage["stocks"] = coverage.apply(
        lambda r: str(r.min_stocks) if r.min_stocks == r.max_stocks
        else f"{r.min_stocks}-{r.max_stocks}", axis=1
    )
    coverage["coverage"] = coverage["coverage"].map(lambda x: f"{x:.1%}")
    momentum = (annual.loc[(annual["objective"] == "rank") & (annual["version"] == "V2")]
                .groupby(["target_name", "cohort"])["momentum_ic"].mean()
                .rename("momentum_ic").reset_index())
    coverage = coverage.merge(momentum, on=["target_name", "cohort"], validate="one_to_one")
    coverage["target_name"] = coverage["target_name"].str.replace("next_open_", "", regex=False)
    print("\nCohort summary (validation years equally weighted):")
    print(coverage[["target_name", "cohort", "folds", "stocks", "coverage", "momentum_ic"]]
          .rename(columns={"target_name": "target"}).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    metrics = [
        ("direction", "mean_auc", "AUC"),
        ("direction", "log_loss_gain_vs_prior", "LogLoss gain"),
        ("rank", "mean_ic", "Rank IC"),
        ("return", "mean_ic", "Return IC"),
        ("return", "mean_oos_r2", "Return R2"),
        ("rank", "mean_oos_r2", "Rank R2"),
    ]
    for cohort in ("all", "covered"):
        rows = []
        for target in summary["target_name"].unique():
            for obj, metric, label in metrics:
                data = summary.loc[(summary["target_name"] == target)
                                   & (summary["cohort"] == cohort)
                                   & (summary["objective"] == obj)].set_index("version")
                if data.empty:
                    continue
                values = data[metric].reindex(cols).to_dict()
                rows.append({"target": target.replace("next_open_", ""), "metric": label, **values})
        if not rows:
            print(f"\n{cohort}: insufficient eligible folds.")
            continue
        print(f"\n{cohort.upper()} cohort — mean validation metrics:")
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.4f}", na_rep="NA"))
    missing_ic = summary.loc[(summary["objective"] != "direction")
                             & (summary["ic_folds"] < summary["folds"])]
    if not missing_ic.empty:
        print(f"Warning: {len(missing_ic)} continuous summaries have undefined IC in some folds; use --verbose.")
    print("\nAUC: 0.5 = no ranking skill. LogLoss gain/R2: positive beats baseline; IC: positive ranks better.")
    print("V2=technical | V6A=activity | V6B=sentiment | V5=both.")
    print("Compare versions within a cohort. Use --verbose for annual results and paired gains.")
