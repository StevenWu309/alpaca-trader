from config import API_KEY, SECRET_KEY

from datetime import datetime, timezone

from alpaca.data.historical import StockHistoricalDataClient #communicates with market data API
from alpaca.data.requests import StockBarsRequest #defines what market data we want
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed, Adjustment
# initialize client, retains API info
data_client = StockHistoricalDataClient(
    API_KEY,
    SECRET_KEY
)

def get_stock_data(symbols, start_date, end_date, timeframe, feed):
    """
        symbols: stock ticker, like AAPL, NVDA, etc.
        start_date: takes in datetime object as the start ex. datetime(2026, 1, 1, tzinfo=timezone.utc)
        end_date: takes in datetime object as the end ex. datetime(2026, 6, 1, tzinfo=timezone.utc)
        timeframe: represents the granularity of my data, 1-minute is the finest granularity
        feed: SIP(Securities Information Processor) or IEX (Investors Exchange)
    
    """

    request = StockBarsRequest(
        symbol_or_symbols=symbols,
        start=start_date,
        end=end_date,
        timeframe=timeframe,
        feed=feed,
        adjustment=Adjustment.SPLIT
    )

    bars = data_client.get_stock_bars(request)
    df = bars.df

    return df