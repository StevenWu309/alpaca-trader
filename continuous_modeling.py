"""Return and percentile-rank regression; train-only preprocessing."""
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REGRESSOR_NAMES = ("Mean Baseline", "Ridge", "XGBoost", "Neural Network")
OBJECTIVES = {"return": "future_return", "rank": "future_rank"}
MIN_STOCKS = 5


def add_rank_labels(df, min_stocks=MIN_STOCKS):
    """Rank realized returns among eligible stocks on each signal date.

    Ties receive the average rank; percentiles span 0 to 1. Retain only dates
    with enough eligible stocks, identically for both objectives. These ranks
    are supervised labels, never known at signal time.
    """
    if min_stocks < 2:
        raise ValueError("min_stocks must be at least 2")
    out = df.copy()
    group = out.groupby("timestamp")["future_return"]
    count = group.transform("size")
    out = out.loc[count >= min_stocks].copy()
    if out.empty:
        raise ValueError("No dates with enough eligible stocks")
    group = out.groupby("timestamp")["future_return"]
    count = group.transform("size")
    out["future_rank"] = (group.rank(method="average") - 1) / (count - 1)
    return out


def train_regressor(name, train_df, columns, objective):
    """Fit a fresh estimator against returns or future normalized ranks."""
    target = OBJECTIVES[objective]
    X = train_df[list(columns)]
    y = train_df[target].to_numpy(dtype=float)
    if name == "Mean Baseline":
        model = DummyRegressor(strategy="mean")
    elif name == "Ridge":
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=10.0))
        ])
    elif name == "XGBoost":
        from xgboost import XGBRegressor
        model = XGBRegressor(
            n_estimators=100, max_depth=2, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
            objective="reg:squarederror", random_state=42, n_jobs=2
        )
    elif name == "Neural Network":
        model = TransformedTargetRegressor(
            regressor=Pipeline([
                ("scaler", StandardScaler()),
                ("regressor", MLPRegressor(
                    hidden_layer_sizes=(16, 8), alpha=0.01,
                    learning_rate_init=0.001, batch_size=256,
                    max_iter=100, early_stopping=False, random_state=42
                ))
            ]),
            transformer=StandardScaler()
        )
    else:
        raise ValueError(f"Unknown regressor: {name}")
    model.fit(X, y)
    return model


def daily_rank_diagnostics(df, scores, min_stocks=MIN_STOCKS):
    """One row per eligible signal date, with descriptive rank diagnostics.

    Spearman IC measures within-date association with realized returns.
    Top and bottom buckets use tied average score ranks, not ticker order.
    A constant score has undefined IC and no valid top-bottom spread.
    """
    predictions = np.asarray(scores, dtype=float)
    if predictions.shape != (len(df),) or not np.isfinite(predictions).all():
        raise ValueError("Expected one finite prediction per row")
    data = df[["timestamp", "future_return"]].copy()
    data["score"] = predictions
    groups = data.groupby("timestamp")
    count = groups["score"].transform("size")
    data = data.loc[count >= min_stocks].copy()

    if data.empty:
        return pd.DataFrame(columns=["ic", "top_return", "bottom_return", "spread"])

    # Pearson correlation of within-date ranks = Spearman correlation.
    groups = data.groupby("timestamp")
    n = groups["score"].transform("size")
    x = groups["score"].rank(method="average")
    y = groups["future_return"].rank(method="average")
    x_center = x - (n + 1) / 2
    y_center = y - (n + 1) / 2
    dates = data["timestamp"]
    covariance = (x_center * y_center).groupby(dates).sum()
    norm = np.sqrt((x_center ** 2).groupby(dates).sum()
                   * (y_center ** 2).groupby(dates).sum())
    result = pd.DataFrame({"ic": covariance / norm.where(norm > 0)})

    # Select tails of the score ranking. Ties can lead to unequal buckets
    # or empty buckets; those dates cannot produce a spread.
    percentile = (x - 1) / (n - 1)
    result["top_return"] = data["future_return"].where(percentile >= .8).groupby(dates).mean()
    result["bottom_return"] = data["future_return"].where(percentile <= .2).groupby(dates).mean()
    result["spread"] = result["top_return"] - result["bottom_return"]
    return result


def evaluate_continuous(df, scores, objective, train_mean, min_stocks=MIN_STOCKS):
    """Prediction error vs training-mean benchmark, plus realized-return IC."""
    y = df[OBJECTIVES[objective]].to_numpy(dtype=float)
    predictions = np.asarray(scores, dtype=float)
    daily = daily_rank_diagnostics(df, predictions, min_stocks)
    errors = predictions - y
    mse = np.mean(errors ** 2)
    baseline_mse = np.mean((train_mean - y) ** 2)
    baseline_mae = np.mean(np.abs(train_mean - y))
    mae = np.mean(np.abs(errors))
    return {
        "mae": mae,
        "rmse": np.sqrt(mse),
        "oos_r2": 1 - mse / baseline_mse if baseline_mse > 0 else np.nan,
        "mae_gain": baseline_mae - mae,
        "mean_ic": daily["ic"].mean(),
        "ic_days": int(daily["ic"].count()),
        "eligible_days": len(daily),
        "mean_top_return": daily["top_return"].where(daily["spread"].notna()).mean(),
        "mean_bottom_return": daily["bottom_return"].where(daily["spread"].notna()).mean(),
        "mean_spread": daily["spread"].mean(),
        "spread_days": int(daily["spread"].count()),
        "prediction_std": predictions.std(),
    }
