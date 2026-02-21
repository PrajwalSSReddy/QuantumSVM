"""
Data Fetching Module
====================
Generates reproducible synthetic financial datasets matching the spec:
- 50 S&P 500 stocks (2019-2023)
- 10 cryptocurrencies (2020-2023)
- 8 forex pairs (2020-2023)
- 16 FRED economic indicators (2010-2023)
"""

import numpy as np
import pandas as pd
from config import (
    RANDOM_SEED, N_STOCKS, STOCK_START, STOCK_END,
    N_CRYPTO, CRYPTO_START, CRYPTO_END,
    N_FOREX_PAIRS, FOREX_START, FOREX_END,
    N_FRED_INDICATORS, FRED_START, FRED_END,
)


def _make_dates(start: str, end: str, freq: str = "B") -> pd.DatetimeIndex:
    """Generate business-day or monthly date index."""
    return pd.date_range(start=start, end=end, freq=freq)


# ──────────────────────────────────────────────
# Stock Data
# ──────────────────────────────────────────────
STOCK_TICKERS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "NVDA", "JPM", "V", "JNJ",
    "WMT", "PG", "UNH", "MA", "HD", "DIS", "BAC", "ADBE", "CRM", "NFLX",
    "CMCSA", "XOM", "INTC", "VZ", "KO", "PEP", "ABT", "MRK", "TMO", "CSCO",
    "AVGO", "ACN", "COST", "NKE", "MDT", "NEE", "DHR", "TXN", "HON", "UNP",
    "LIN", "BMY", "LOW", "AMGN", "QCOM", "PM", "RTX", "SBUX", "CVX", "GS",
]

def fetch_stock_data(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate synthetic OHLCV stock data for 50 S&P 500 tickers."""
    rng = np.random.RandomState(seed)
    dates = _make_dates(STOCK_START, STOCK_END)
    n_days = len(dates)

    frames = []
    for ticker in STOCK_TICKERS[:N_STOCKS]:
        base_price = rng.uniform(50, 500)
        returns = rng.normal(0.0003, 0.015, n_days)
        close = base_price * np.cumprod(1 + returns)
        high = close * (1 + rng.uniform(0, 0.02, n_days))
        low = close * (1 - rng.uniform(0, 0.02, n_days))
        open_ = close * (1 + rng.normal(0, 0.005, n_days))
        volume = rng.randint(1_000_000, 50_000_000, n_days).astype(float)

        df = pd.DataFrame({
            "date": dates,
            "ticker": ticker,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "daily_return": returns,
        })
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


# ──────────────────────────────────────────────
# Crypto Data
# ──────────────────────────────────────────────
CRYPTO_TICKERS = [
    "BTC", "ETH", "BNB", "XRP", "ADA", "SOL", "DOT", "DOGE", "AVAX", "MATIC",
]

def fetch_crypto_data(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate synthetic crypto price data for 10 major coins."""
    rng = np.random.RandomState(seed + 1)
    dates = _make_dates(CRYPTO_START, CRYPTO_END, freq="D")
    n_days = len(dates)

    frames = []
    base_prices = {"BTC": 30000, "ETH": 2000, "BNB": 300, "XRP": 0.5,
                   "ADA": 0.3, "SOL": 20, "DOT": 5, "DOGE": 0.07,
                   "AVAX": 15, "MATIC": 0.8}

    for ticker in CRYPTO_TICKERS[:N_CRYPTO]:
        bp = base_prices.get(ticker, 10)
        returns = rng.normal(0.0005, 0.035, n_days)  # higher vol
        close = bp * np.cumprod(1 + returns)
        volume = rng.uniform(1e8, 5e9, n_days)
        volatility = pd.Series(returns).rolling(20).std().fillna(0.03).values

        df = pd.DataFrame({
            "date": dates,
            "ticker": ticker,
            "close": close,
            "volume": volume,
            "daily_return": returns,
            "volatility_20d": volatility,
        })
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


# ──────────────────────────────────────────────
# Forex Data
# ──────────────────────────────────────────────
FOREX_PAIRS = [
    "EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF",
    "AUD/USD", "USD/CAD", "NZD/USD", "EUR/GBP",
]

def fetch_forex_data(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate synthetic forex rate data for 8 major pairs."""
    rng = np.random.RandomState(seed + 2)
    dates = _make_dates(FOREX_START, FOREX_END)
    n_days = len(dates)

    base_rates = {
        "EUR/USD": 1.10, "GBP/USD": 1.30, "USD/JPY": 110.0, "USD/CHF": 0.92,
        "AUD/USD": 0.72, "USD/CAD": 1.27, "NZD/USD": 0.68, "EUR/GBP": 0.85,
    }

    frames = []
    for pair in FOREX_PAIRS[:N_FOREX_PAIRS]:
        bp = base_rates[pair]
        returns = rng.normal(0.0001, 0.005, n_days)
        rate = bp * np.cumprod(1 + returns)

        # Technical indicators
        rate_series = pd.Series(rate)
        ma_10 = rate_series.rolling(10).mean().bfill().values
        ma_50 = rate_series.rolling(50).mean().bfill().values

        # RSI (simplified)
        delta = rate_series.diff().fillna(0)
        gain = delta.where(delta > 0, 0).rolling(14).mean().fillna(0)
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean().fillna(1e-10)
        rs = gain / loss
        rsi = (100 - 100 / (1 + rs)).fillna(50).values

        df = pd.DataFrame({
            "date": dates,
            "pair": pair,
            "rate": rate,
            "daily_return": returns,
            "ma_10": ma_10,
            "ma_50": ma_50,
            "rsi_14": rsi,
        })
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


# ──────────────────────────────────────────────
# FRED Economic Indicators
# ──────────────────────────────────────────────
FRED_INDICATORS = [
    "GDP", "CPI", "UNRATE", "FEDFUNDS", "T10Y2Y", "DGS10",
    "DGS2", "UMCSENT", "INDPRO", "HOUST", "PERMIT",
    "M2SL", "WALCL", "DCOILWTICO", "GOLDPMGBD228NLBM", "VIXCLS",
]

def fetch_fred_data(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate synthetic monthly FRED economic indicator data."""
    rng = np.random.RandomState(seed + 3)
    dates = _make_dates(FRED_START, FRED_END, freq="MS")  # month start
    n_months = len(dates)

    frames = []
    for indicator in FRED_INDICATORS[:N_FRED_INDICATORS]:
        base = rng.uniform(0.5, 100)
        drift = rng.normal(0.001, 0.02, n_months)
        values = base * np.cumprod(1 + drift)

        df = pd.DataFrame({
            "date": dates,
            "indicator": indicator,
            "value": values,
        })
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


# ──────────────────────────────────────────────
# Convenience: fetch all
# ──────────────────────────────────────────────
def fetch_all_data(seed: int = RANDOM_SEED):
    """Return dict of all four DataFrames."""
    return {
        "stocks": fetch_stock_data(seed),
        "crypto": fetch_crypto_data(seed),
        "forex": fetch_forex_data(seed),
        "fred": fetch_fred_data(seed),
    }


if __name__ == "__main__":
    data = fetch_all_data()
    for name, df in data.items():
        print(f"{name}: {df.shape}  columns={list(df.columns)}")
