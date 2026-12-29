import os
from datetime import datetime, timezone
from dotenv import load_dotenv

from alpaca.data.historical import StockHistoricalDataClient #communicates with market data API
from alpaca.data.requests import StockBarsRequest #defines what market data we want
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

load_dotenv()

api_key = os.getenv("ALPACA_API_KEY")
secret_key = os.getenv("ALPACA_SECRET_KEY")

data_client = StockHistoricalDataClient(
    api_key,
    secret_key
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

"""
# example: stock request for Apple stock from Jan 1, 2026 to June 1, 2026
request = StockBarsRequest(
    symbol_or_symbols=["AAPL"],
    timeframe=TimeFrame.Day,
    start=datetime(2026, 1, 1, tzinfo=timezone.utc),
    end=datetime(2026, 6, 1, tzinfo=timezone.utc),
    feed=DataFeed.IEX
)

#retrieve the stock bars data
bars = data_client.get_stock_bars(request)

df = bars.df

print(df.head())
print(df.shape)
df.info()

#turns latest AAPL stock data into a CSV file for convenience
df.to_csv("aapl_historical.csv")


Example output:
                                   open    high      low    close     volume  trade_count        vwap
symbol timestamp                                                                                       
AAPL   2026-01-02 05:00:00+00:00  272.255  277.79  269.100  271.010  1057525.0      14717.0  272.032714
       2026-01-05 05:00:00+00:00  270.715  271.49  266.175  267.175  1447808.0      17229.0  268.126552
       2026-01-06 05:00:00+00:00  266.970  267.52  262.140  262.220  1802408.0      21650.0  263.277659
       2026-01-07 05:00:00+00:00  263.240  263.62  259.815  260.350  1663252.0      20658.0  261.551870
       2026-01-08 05:00:00+00:00  257.020  259.28  255.700  259.080  1748334.0      23294.0  257.015045
(102, 7)
<class 'pandas.DataFrame'>
MultiIndex: 102 entries, ('AAPL', Timestamp('2026-01-02 05:00:00+0000', tz='UTC')) to ('AAPL', Timestamp('2026-05-29 04:00:00+0000', tz='UTC'))
Data columns (total 7 columns):
 #   Column       Non-Null Count  Dtype  
---  ------       --------------  -----  
 0   open         102 non-null    float64
 1   high         102 non-null    float64
 2   low          102 non-null    float64
 3   close        102 non-null    float64
 4   volume       102 non-null    float64
 5   trade_count  102 non-null    float64
 6   vwap         102 non-null    float64
dtypes: float64(7)
memory usage: 6.7+ KB
None"""