import pandas as pd
import numpy as np
from datetime import datetime


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add ML input features to historical dataframe."""
    df = df.copy()
    # Past N days rates (the model learns from recent history)
    for lag in [1, 2, 3, 7, 14, 30]:
        df[f'lag_{lag}'] = df['rate'].shift(lag)
    # Moving averages (trend direction)
    df['rolling_mean_7']  = df['rate'].rolling(7).mean()
    df['rolling_mean_30'] = df['rate'].rolling(30).mean()
    df['rolling_std_7']   = df['rate'].rolling(7).std()
    # Calendar features (day of week, month, etc.)
    df['day_of_week'] = df.index.dayofweek
    df['month']       = df.index.month
    df['quarter']     = df.index.quarter
    # How far from today (important for future predictions)
    today = pd.Timestamp(datetime.today().date())
    df['days_from_today'] = (df.index - today).days
    return df.dropna()

def build_prediction_features(df_history: pd.DataFrame, target_date: datetime) -> pd.DataFrame:
    """Build one feature row for the future date the user selected."""
    rates = df_history['rate']
    row = {}
    for lag in [1, 2, 3, 7, 14, 30]:
        row[f'lag_{lag}'] = rates.iloc[-lag] if len(rates) >= lag else rates.mean()
    row['rolling_mean_7']  = rates.iloc[-7:].mean()
    row['rolling_mean_30'] = rates.iloc[-30:].mean() if len(rates) >= 30 else rates.mean()
    row['rolling_std_7']   = rates.iloc[-7:].std()
    td = pd.Timestamp(target_date)
    row['day_of_week'] = td.dayofweek
    row['month']       = td.month
    row['quarter']     = td.quarter
    today = pd.Timestamp(datetime.today().date())
    row['days_from_today'] = (td - today).days
    return pd.DataFrame([row])
