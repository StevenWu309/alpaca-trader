from config import API_KEY, SECRET_KEY

from datetime import datetime, timezone

#alpaca
from alpaca.trading.client import TradingClient
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

#across files
from market_data import get_stock_data
from data_processing import validate_data

client = TradingClient(
    API_KEY,
    SECRET_KEY,
    paper=True
)

account = client.get_account()

print(account)

#testing my function
#df = get_stock_data(["NVDA"], datetime(2026, 1, 1, tzinfo=timezone.utc), datetime(2026, 12, 1, tzinfo=timezone.utc), TimeFrame.Week, DataFeed.SIP)
#print(df.reset_index().to_string(index=False))

#first pull for ETL pipeline
big_tech = get_stock_data(
    ["NVDA", "AAPL", "GOOGL"],
    datetime(2025, 1, 1, tzinfo=timezone.utc),
    datetime(2026, 1, 1, tzinfo=timezone.utc),
    TimeFrame.Day,
    DataFeed.SIP
)

big_tech = big_tech.reset_index()

print(big_tech.head().to_string(index=False))
print(big_tech.dtypes)

print(big_tech.shape)

big_tech.info()

#data cleaning

#checking if there are null values
print(big_tech.isna().sum())

#duplicates, checks if the same company and timestamp appear more than once
print(big_tech.duplicated(subset=["symbol", "timestamp"]).sum())

#check for equal entries for each company
print(big_tech.groupby("symbol").size())

#check for earliest and latest entries, dates should be the same
print(big_tech.groupby("symbol")["timestamp"].agg(["min", "max"]))

#logic and validation

#check for negatives
mask = (big_tech['open'] <= 0) | (big_tech['close'] <= 0) | (big_tech['high'] <= 0) | (big_tech['low'] <= 0)
print(big_tech[mask])

mask = (big_tech['low'] > big_tech['high'])
print(big_tech[mask])

#opens higher than the high, lower than the low
mask = (big_tech['open'] > big_tech['high']) | (big_tech['open'] < big_tech['low'])
print(big_tech[mask])

#close higher than the high, lower than the low
mask = (big_tech['close'] > big_tech['high']) | (big_tech['close'] < big_tech['low'])
print(big_tech[mask])

mask = (big_tech['volume'] < 0)
print(big_tech[mask])

mask = (big_tech['trade_count'] <= 0)
print(big_tech[mask])

report = validate_data(big_tech)
print('Summary Table: \n')
for check, result in report.items():
    print(f"{check}: {result}")