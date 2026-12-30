import pandas as pd

def validate_data(df):
    """
    Validates a market data DataFrame for:
        1. Missing values
        2. Duplicate symbol-timestamp combinations
        3. Non-positive OHLC prices
        4. Invalid high-low relationships
        5. Opening and closing prices outside the high-low range
        6. Negative volume and trade count
        7. Empty datasets.

    Returns:
        dict: Summary of data validation results.
    """

    summary_dict = {}

    # Dataset validation
    is_empty = df.empty
    summary_dict["is_empty"] = is_empty

    missing_values = df.isna().sum().sum()
    summary_dict["missing_values"] = missing_values

    duplicates = df.duplicated(subset=["symbol", "timestamp"])
    summary_dict["duplicates"] = duplicates.sum()


    # Price validation
    invalid_prices = (
        (df["open"] <= 0)| (df["close"] <= 0)| (df["high"] <= 0)| (df["low"] <= 0)
    )
    summary_dict["invalid_prices"] = invalid_prices.sum()

    invalid_high_low = df["low"] > df["high"]
    summary_dict["invalid_high_low"] = invalid_high_low.sum()


    invalid_open = (
        (df["open"] > df["high"])
        | (df["open"] < df["low"])
    )
    summary_dict["invalid_open"] = invalid_open.sum()


    invalid_close = (
        (df["close"] > df["high"])
        | (df["close"] < df["low"])
    )
    summary_dict["invalid_close"] = invalid_close.sum()

    # Volume and trade count validation
    negative_volume = df["volume"] < 0
    summary_dict["negative_volume"] = negative_volume.sum()

    negative_trade_count = df["trade_count"] < 0
    summary_dict["negative_trade_count"] = negative_trade_count.sum()

    return summary_dict


def transform_data(df):
    """
    Transforms raw market data into a standardized DataFrame.

    Returns:
        pd.DataFrame: Cleaned and standardized market data.
    """

    # Preserve original dataset
    clean_df = df.copy()

    # Flatten MultiIndex if necessary
    if not {"symbol", "timestamp"}.issubset(clean_df.columns):
        clean_df = clean_df.reset_index()

    # Standardize timestamps to UTC
    clean_df["timestamp"] = pd.to_datetime(
        clean_df["timestamp"], utc=True
    )

    # Standardize data types where safe
    for col in ["volume", "trade_count"]:
        if clean_df[col].notna().all() and (clean_df[col] % 1 == 0).all():
            clean_df[col] = clean_df[col].astype("int64")

    # Sort observations chronologically within each company
    clean_df = clean_df.sort_values(
        by=["symbol", "timestamp"]
    )

    # Reset row index
    clean_df = clean_df.reset_index(drop=True)

    return clean_df