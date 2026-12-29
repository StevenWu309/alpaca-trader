import os
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient
from market_data.py import get_stock_data

load_dotenv()

api_key = os.getenv("ALPACA_API_KEY")
secret_key = os.getenv("ALPACA_SECRET_KEY")

if not api_key or not secret_key:
    raise ValueError("Missing Alpaca API credentials")

client = TradingClient(
    api_key,
    secret_key,
    paper=True
)

account = client.get_account()

print(account)