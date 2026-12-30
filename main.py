from config import API_KEY, SECRET_KEY

from datetime import datetime, timezone

#alpaca
from alpaca.trading.client import TradingClient
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

#across files
from market_data import get_stock_data

client = TradingClient(
    API_KEY,
    SECRET_KEY,
    paper=True
)

account = client.get_account()

print(account)

#testing my function
df = get_stock_data(["NVDA"], datetime(2026, 1, 1, tzinfo=timezone.utc), datetime(2026, 12, 1, tzinfo=timezone.utc), TimeFrame.Week, DataFeed.SIP)
print(df.reset_index().to_string(index=False))