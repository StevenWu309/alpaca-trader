from config import API_KEY, SECRET_KEY

from datetime import datetime, timezone

from alpaca.data.historical import StockHistoricalDataClient #communicates with market data API
from alpaca.data.requests import StockBarsRequest #defines what market data we want
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

data_client = StockHistoricalDataClient(
    API_KEY,
    SECRET_KEY
)

def get_stock_data(symbols, start_date, end_date, timeframe, feed):
    request = StockBarsRequest(
        symbol_or_symbols=symbols,
        start=start_date,
        end=end_date,
        timeframe=timeframe,
        feed=feed

    )
    bars = data_client.get_stock_bars(request)
    df = bars.df

    return df