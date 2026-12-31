import pandas as pd
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent / "data" / "sp500_components_history.csv"


def get_stock_universe(as_of_date):
    """
    Returns a list of historical S&P 500 constituent
    tickers as of a specified date.
    """
    df = pd.read_csv(DATA_PATH)

    # standardize dates
    df["date"] = pd.to_datetime(df["date"])
    as_of_date = pd.to_datetime(as_of_date)

    # filter for eligible historical observations
    eligible = df[df["date"] <= as_of_date]

    if eligible.empty:
        raise ValueError("No historical constituents found for this date")

    # get the most recent eligible observation
    eligible = eligible.sort_values("date")
    latest = eligible.iloc[-1]

    # convert ticker string into a list
    symbols = latest["tickers"].split(",")

    # remove whitespace
    symbols = [symbol.strip() for symbol in symbols if symbol.strip()]

    # remove duplicate tickers
    symbols = list(dict.fromkeys(symbols))

    return symbols

import random

def sample_universe(symbols, n, seed=42):
    """
    Returns a reproducible random sample of stock symbols
    without replacement.
    """

    rng = random.Random(seed)

    return rng.sample(symbols, n)