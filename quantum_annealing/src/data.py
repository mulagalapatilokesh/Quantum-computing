import numpy as np, pandas as pd, yfinance as yf
from pathlib import Path

TICKERS = ["AAPL","MSFT","GOOGL","AMZN","JPM","JNJ","XOM","PG",
           "NVDA","KO","WMT","PFE","TSLA","V","HD"]

def load_data(tickers=TICKERS, start="2022-01-01", end="2024-12-31",
              cache="data/prices.csv"):
    path = Path(cache)
    if path.exists():
        prices = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        prices = yf.download(tickers, start=start, end=end)["Close"]
        prices.to_csv(path)  # cached so results are reproducible
    rets = prices.pct_change().dropna()
    mu = rets.mean().values * 252
    Sigma = rets.cov().values * 252
    return list(prices.columns), mu, Sigma
