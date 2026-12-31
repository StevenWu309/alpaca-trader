import pandas as pd
import numpy as np

from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    balanced_accuracy_score,
    log_loss
)

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier

from xgboost import XGBClassifier

V1_FEATURE_COLUMNS = [
    "return_1d",
    "return_5d",
    "return_20d",
    "return_60d",
    "sma_distance_20",
    "sma_ratio_5_20",
    "volatility_5d",
    "volatility_20d",
    "volatility_ratio",
    "relative_volume_20d"
]

MARKET_FEATURE_COLUMNS = [
    "market_return_1d",
    "market_return_5d",
    "market_return_20d",
    "market_return_60d",
    "market_volatility_20d",
    "market_sma_distance_20"
]

EXCESS_RETURN_COLUMNS = [
    "excess_return_1d",
    "excess_return_5d",
    "excess_return_20d",
    "excess_return_60d"
]

FEATURE_COLUMNS = (
    [
        col for col in V1_FEATURE_COLUMNS
        if col not in [
            "return_1d",
            "return_5d",
            "return_20d",
            "return_60d"
        ]
    ]
    + MARKET_FEATURE_COLUMNS
    + EXCESS_RETURN_COLUMNS
)

TARGET_COLUMN = "target"

def prepare_model_data(df):
    """
    Prepares financial features and targets
    for supervised machine learning.
    """

    model_df = df.copy()

    model_df[FEATURE_COLUMNS] = model_df[FEATURE_COLUMNS].replace(
    [np.inf, -np.inf], np.nan
)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    model_df = model_df.dropna(subset=required_columns)

    model_df = model_df.sort_values(["timestamp", "symbol"])

    model_df = model_df.reset_index(drop=True)

    return model_df

def chronological_split(df, validation_start, test_start):
    """
    Splits financial market data chronologically into
    training, validation, and testing datasets.

    Prevents target leakage across dataset boundaries.
    """

    validation_start = pd.to_datetime(validation_start, utc=True)
    test_start = pd.to_datetime(test_start, utc=True)

    # 1. Construct training dataset
    train_df = df[
        (df["timestamp"] < validation_start)
        & (df["target_timestamp"] < validation_start)
    ]

    # 2. Construct validation dataset
    val_df = df[
        (df["timestamp"] >= validation_start)
        & (df["timestamp"] < test_start)
        & (df["target_timestamp"] < test_start)
    ]

    # 3. Construct testing dataset
    test_df = df[
        df["timestamp"] >= test_start
    ]

    return train_df, val_df, test_df

def train_baseline(train_df):
    """
    Trains a majority-class baseline classifier
    using the training dataset.
    """

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]

    model = DummyClassifier(strategy="most_frequent")

    model.fit(X_train, y_train)

    return model

def evaluate_model(model, df):
    """
    Evaluates classification predictions and probabilities.
    """

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(int)

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    results = {}

    results["accuracy"] = accuracy_score(y, predictions)
    results["balanced_accuracy"] = balanced_accuracy_score(y, predictions)
    results["precision"] = precision_score(y, predictions, zero_division=0)
    results["recall"] = recall_score(y, predictions, zero_division=0)
    results["f1"] = f1_score(y, predictions, zero_division=0)
    results["roc_auc"] = roc_auc_score(y, probabilities)
    results["log_loss"] = log_loss(y, probabilities, labels=[0, 1])
    results["confusion_matrix"] = confusion_matrix(
        y, predictions, labels=[0, 1]
    )

    return results

# Increasing model complexity from logistic regression to XGBoost and a neural network
# DID NOT materially improve next-day stock direction prediction using our initial set of technical indicators.

def train_logistic_regression(train_df):
    """
    Trains a standardized logistic regression classifier.
    """

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN].astype(int)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    return model

def train_xgboost(train_df):
    """
    Trains an XGBoost binary classification model.
    """

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN].astype(int)

    model = XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42
    )

    model.fit(X_train, y_train)

    return model

def train_neural_network(train_df):
    """
    Trains a feedforward neural network for
    next-day stock direction classification.
    """

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN].astype(int)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            alpha=0.001,
            learning_rate_init=0.001,
            batch_size=256,
            max_iter=100,
            early_stopping=False,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    return model
