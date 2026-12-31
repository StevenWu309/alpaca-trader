import os
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")

# check if credentials exist
# e.g. someone clones this repo, accidentally delete .env file, misspell something in .env, left API key blank
if not API_KEY or not SECRET_KEY:
    raise ValueError("Missing Alpaca API credentials")


