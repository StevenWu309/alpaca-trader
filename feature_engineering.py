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

def add_market_features(df, market_df):
    """
    Adds broad market context and relative performance
    features using historical SPY data.
    """

    featured_df = df.copy()

    # Reuse our existing feature engineering function
    market_df = add_features(market_df)

    # Select relevant market features
    market_columns = [
        "timestamp",
        "return_1d",
        "return_5d",
        "return_20d",
        "return_60d",
        "volatility_20d",
        "sma_distance_20"
    ]

    market_df = market_df[market_columns].copy()

    # Rename market features to avoid column conflicts
    market_df = market_df.rename(columns={
        col: f"market_{col}"
        for col in market_columns
        if col != "timestamp"
    })

    # Merge market data with individual stock data
    featured_df = featured_df.merge(
        market_df,
        on="timestamp",
        how="left",
        validate="many_to_one",
        indicator=True
    )

    # Make sure every stock observation has a matching market bar
    if (featured_df["_merge"] != "both").any():
        raise ValueError("Missing matching SPY observations")

    featured_df = featured_df.drop(columns="_merge")

    # Calculate excess returns
    periods = [1, 5, 20, 60]

    for period in periods:
        featured_df[f"excess_return_{period}d"] = (
            featured_df[f"return_{period}d"]
            - featured_df[f"market_return_{period}d"]
        )

    featured_df = featured_df.sort_values(
        ["symbol", "timestamp"]
    ).reset_index(drop=True)

    return featured_df

def validate_session_coverage(df, market_df):
    """
    Reject internal gaps in stock histories relative to the benchmark sessions.
    Shorter listing histories are allowed; missing middle sessions are not.
    This checks against supplied SPY dates, not an independent exchange calendar.
    """
    market_dates = pd.Index(market_df["timestamp"].sort_values())
    if market_dates.empty or not market_dates.is_unique:
        raise ValueError("Expected one SPY observation per market session")

    ordered = df.sort_values(["symbol", "timestamp"])
    positions = pd.Series(
        market_dates.get_indexer(ordered["timestamp"]),
        index=ordered.index
    )
    if (positions < 0).any():
        raise ValueError("Stock sessions without matching SPY observations")

    steps = positions.groupby(ordered["symbol"]).diff()
    gaps = ordered.loc[steps.notna() & steps.ne(1), "symbol"].unique()
    if len(gaps):
        raise ValueError(f"Nonconsecutive market sessions for: {list(gaps)}")


def add_market_sensitivity_features(df):
    """
    V3: Estimate rolling beta and correlation with SPY using completed
    daily returns from each stock and the same dates of market returns.
    """
    featured_df = df.sort_values(["symbol", "timestamp"]).reset_index(drop=True).copy()

    for period in (20, 60):
        beta_col = f"beta_{period}d"
        corr_col = f"market_correlation_{period}d"
        featured_df[beta_col] = float("nan")
        featured_df[corr_col] = float("nan")

        for _, group in featured_df.groupby("symbol", sort=False):
            stock_returns = group["return_1d"]
            market_returns = group["market_return_1d"]

            # Both series must have an observation for the same session.
            market_returns = market_returns.where(stock_returns.notna())
            stock_returns = stock_returns.where(market_returns.notna())

            stock_window = stock_returns.rolling(period, min_periods=period)
            market_window = market_returns.rolling(period, min_periods=period)
            covariance = stock_window.cov(market_returns)
            variance = market_window.var()
            beta = covariance / variance.where(variance > 0)
            correlation = stock_window.corr(market_returns)
            correlation = correlation.where(
                (variance > 0) & (stock_window.var() > 0)
            ).clip(-1, 1)

            featured_df.loc[group.index, beta_col] = beta
            featured_df.loc[group.index, corr_col] = correlation

    return featured_df


def add_cross_sectional_features(df):
    """
    V4: Compare stocks with other available stocks on the same completed
    session. Percentile ranks and breadth describe our sampled universe,
    not the entire S&P 500.
    """
    featured_df = df.copy()
    rank_columns = {
        "return_5d": "momentum_rank_5d",
        "return_20d": "momentum_rank_20d",
        "return_60d": "momentum_rank_60d",
        "volatility_20d": "volatility_rank_20d",
        "relative_volume_20d": "relative_volume_rank"
    }

    for source, destination in rank_columns.items():
        featured_df[destination] = (
            featured_df.groupby("timestamp")[source].rank(pct=True)
        )

    # Exclude missing returns from the numerator and denominator.
    # An unchanged close counts as non-positive.
    positive = featured_df["return_1d"].gt(0).astype(float)
    positive = positive.where(featured_df["return_1d"].notna())
    featured_df["market_breadth"] = positive.groupby(
        featured_df["timestamp"]
    ).transform("mean")

    return featured_df
