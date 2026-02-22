import yfinance as yf
import pandas as pd

# All supported currency pairs
# Format: 'DISPLAY NAME': 'yfinance ticker symbol'
CURRENCY_PAIRS = {
    "USD/LKR": "LKR=X",
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "JPY=X",
    "USD/INR": "INR=X",
    "AUD/USD": "AUDUSD=X",
    "USD/CAD": "CAD=X",
    "USD/SGD": "SGD=X",
}

def get_historical_data(pair: str, period: str = '2y') -> pd.DataFrame:
    """Download historical exchange rate data from Yahoo Finance."""
    if pair not in CURRENCY_PAIRS:
        raise ValueError(f'Unknown pair: {pair}')
    ticker = yf.Ticker(CURRENCY_PAIRS[pair])
    df = ticker.history(period=period)
    if df.empty:
        raise RuntimeError(f'No data returned for {pair}')
    df = df[["Close"]].rename(columns={"Close": "rate"})
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df.dropna()

def get_current_rate(pair: str) -> float:
    """Get the current live exchange rate."""
    ticker = yf.Ticker(CURRENCY_PAIRS[pair])
    return round(float(ticker.fast_info['last_price']), 4)
