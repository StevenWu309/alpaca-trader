import pandas as pd
import numpy as np

FEATURE_COLUMNS = [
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