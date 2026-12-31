# will take a clean dataframe and generate financial predictors

import pandas as pd

def add_features(df):
    """
    Generates historical financial features from validated market data
    """

    featured_df = df.copy()

    # feature 1: historical returns: r_t = (P_t / P_t-1) - 1
    # by default, pct_change compares the prev observation

    # prices over different periods
    periods = [1, 5, 20, 60]
    for period in periods:
        featured_df[f"return_{period}d"] = featured_df.groupby("symbol")["close"].pct_change(periods=period)


    sma_periods = [5, 20, 60]

    # feature 2: moving avg
    for period in sma_periods:
        featured_df[f"sma_{period}"] = (
            featured_df.groupby("symbol")["close"]
            .transform(lambda x: x.rolling(window=period).mean())
        )

    # normalized moving average features to compare across companies
    featured_df["sma_distance_20"] = (
        featured_df["close"] / featured_df["sma_20"] - 1
    )

    featured_df["sma_ratio_5_20"] = (
        featured_df["sma_5"] / featured_df["sma_20"] - 1
    )

    # feature 3: rolling volatility
    volatility_periods = [5, 20]

    for period in volatility_periods:
        featured_df[f"volatility_{period}d"] = (
            featured_df.groupby("symbol")["return_1d"]
            .transform(lambda x: x.rolling(window=period).std())
        )

    # short term volatility relative to long term volatility
    featured_df["volatility_ratio"] = (
        featured_df["volatility_5d"] / featured_df["volatility_20d"]
    )

    #relative trading volume
    featured_df["volume_sma_20"] = (
        featured_df.groupby("symbol")["volume"]
        .transform(lambda x: x.rolling(window=20).mean())
    )

    featured_df["relative_volume_20d"] = (
        featured_df["volume"] / featured_df["volume_sma_20"]
    )


    return featured_df

def add_targets(df):
    """
    Generates next-trading-day returns and binary
    classification targets for each stock.
    """

    target_df = df.copy()

    # group observations by company
    grouped = target_df.groupby("symbol")

    # retrieve the next observation's closing price
    future_close = grouped["close"].shift(-1)

    # calculate future percentage return
    target_df["future_return_1d"] = (
        future_close / target_df["close"] - 1
    )

    # store the timestamp associated with the target
    target_df["target_timestamp"] = grouped["timestamp"].shift(-1)

    # generate binary classification target
    target_df["target"] = (
        target_df["future_return_1d"] > 0
    ).astype("Int64")

    # preserve missing targets
    target_df["target"] = target_df["target"].where(
        target_df["future_return_1d"].notna()
    )

    return target_df