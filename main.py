from config import API_KEY, SECRET_KEY

from datetime import datetime, timezone

#alpaca
from alpaca.trading.client import TradingClient
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

#across files
from market_data import get_stock_data
from data_processing import validate_data, transform_data
from feature_engineering import add_features
from universe import get_stock_universe, sample_universe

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
    datetime(2020, 1, 1, tzinfo=timezone.utc),
    datetime(2026, 1, 1, tzinfo=timezone.utc),
    TimeFrame.Day,
    DataFeed.SIP
)

big_tech = transform_data(big_tech)

report = validate_data(big_tech)

if any(report.values()):
    raise ValueError(f"Market data failed validation: {report}")

for check, result in report.items():
    print(f"{check}: {result}")

print(big_tech)

featured_data = add_features(big_tech)
print(featured_data.tail(10).to_string(index=False))

print(featured_data.isna().sum())

symbols = get_stock_universe("2020-01-01")

print("Number of symbols:", len(symbols))
print("First 10 symbols:", symbols[:10])
print("Unique symbols:", len(set(symbols)))

symbols = get_stock_universe("2020-01-01")
sample_symbols = sample_universe(symbols, 50)

print(sample_symbols)