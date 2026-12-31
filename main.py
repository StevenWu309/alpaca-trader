import pandas as pd

from datetime import datetime, timezone

# Alpaca
from alpaca.trading.client import TradingClient
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

# Project modules
from config import API_KEY, SECRET_KEY
from market_data import get_stock_data
from data_processing import validate_data, transform_data
from universe import get_stock_universe, sample_universe
from modeling import (
    train_baseline,
    train_logistic_regression,
    train_xgboost,
    train_neural_network,
    evaluate_model,
    prepare_model_data,
    chronological_split,
    FEATURE_COLUMNS,
    TARGET_COLUMN
)

from feature_engineering import (
    add_features,
    add_targets,
    add_market_features
    )


# 1. Initialize paper trading client
client = TradingClient(
    API_KEY,
    SECRET_KEY,
    paper=True
)

account = client.get_account()

# 2. Construct stock universe
symbols = get_stock_universe("2020-01-01")
sample_symbols = sample_universe(symbols, 50)

print("Universe size:", len(symbols))
print("Sample size:", len(sample_symbols))


# 3. Extract historical market data
market_data = get_stock_data(
    sample_symbols,
    datetime(2020, 1, 1, tzinfo=timezone.utc),
    datetime(2026, 1, 1, tzinfo=timezone.utc),
    TimeFrame.Day,
    DataFeed.SIP
)


# 4. Transform data
market_data = transform_data(market_data)

# 5. Check stock coverage
returned_symbols = set(market_data["symbol"])
missing_symbols = set(sample_symbols) - returned_symbols

print("Requested symbols:", len(sample_symbols))
print("Returned symbols:", len(returned_symbols))
print("Missing symbols:", missing_symbols)

print(market_data.groupby("symbol")["timestamp"].agg(
    ["count", "min", "max"]
))

# 6. Validate data
report = validate_data(market_data)

print("\nValidation Report:")

for check, result in report.items():
    print(f"{check}: {result}")

if any(report.values()):
    raise ValueError(f"Market data failed validation: {report}")

#7 feature engineering

# Retrieve market benchmark data
spy_data = get_stock_data(
    ["SPY"],
    datetime(2020, 1, 1, tzinfo=timezone.utc),
    datetime(2026, 1, 1, tzinfo=timezone.utc),
    TimeFrame.Day,
    DataFeed.SIP
)

spy_data = transform_data(spy_data)

spy_report = validate_data(spy_data)

if any(spy_report.values()):
    raise ValueError(f"SPY data failed validation: {spy_report}")

featured_data = add_features(market_data)

featured_data = add_market_features(
    featured_data,
    spy_data
)

print("\nFeatured dataset shape:", featured_data.shape)

print(featured_data.tail(3).T)

print("\nMissing values:")
print(featured_data.isna().sum())


#8 target engineering
labeled_data = add_targets(featured_data)

print("\nTarget distribution:")
print(labeled_data["target"].value_counts(dropna=False))

print("\nLabeled dataset shape:")
print(labeled_data.shape)

print("\nExample targets:")
print(labeled_data[
    ["symbol", "timestamp", "close",
     "future_return_1d", "target_timestamp", "target"]
].tail(10).to_string(index=False))


model_data = prepare_model_data(labeled_data)

print(model_data.shape)
print(model_data[FEATURE_COLUMNS].isna().sum())
print(model_data[TARGET_COLUMN].value_counts())

train_df, val_df, test_df = chronological_split(
    model_data,
    validation_start="2024-01-01",
    test_start="2025-01-01"
)

print("Training:", train_df.shape)
print("Validation:", val_df.shape)
print("Testing:", test_df.shape)

# 11. Train classification models
models = {
    "Baseline": train_baseline(train_df),
    "Logistic Regression": train_logistic_regression(train_df),
    "XGBoost": train_xgboost(train_df),
    "Neural Network": train_neural_network(train_df)
}


# 12. Evaluate all models on validation data
all_results = {}

for name, model in models.items():

    results = evaluate_model(model, val_df)
    all_results[name] = results

    print(f"\n{name} Validation Results:")

    for metric, value in results.items():
        print(f"{metric}: {value}")


# 13. Diagnose model generalization

diagnostic_results = []

for name, model in models.items():

    train_results = evaluate_model(model, train_df)
    val_results = evaluate_model(model, val_df)

    diagnostic_results.append({
        "model": name,

        "train_accuracy": train_results["accuracy"],
        "val_accuracy": val_results["accuracy"],

        "train_auc": train_results["roc_auc"],
        "val_auc": val_results["roc_auc"],

        "auc_gap": (
            train_results["roc_auc"]
            - val_results["roc_auc"]
        ),

        "train_log_loss": train_results["log_loss"],
        "val_log_loss": val_results["log_loss"]
    })

diagnostics = pd.DataFrame(diagnostic_results)

print("\nModel Diagnostics:")
print(diagnostics.round(4).to_string(index=False))

# Retrieve market benchmark data
spy_data = get_stock_data(
    ["SPY"],
    datetime(2020, 1, 1, tzinfo=timezone.utc),
    datetime(2026, 1, 1, tzinfo=timezone.utc),
    TimeFrame.Day,
    DataFeed.SIP
)

spy_data = transform_data(spy_data)

spy_report = validate_data(spy_data)

if any(spy_report.values()):
    raise ValueError(f"SPY data failed validation: {spy_report}")