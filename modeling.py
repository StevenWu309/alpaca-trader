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

    # 1. Handle infinite feature values

    # 2. Remove observations with missing required features
    #    or missing targets

    # 3. Sort chronologically

    # 4. Reset the index

    return model_df