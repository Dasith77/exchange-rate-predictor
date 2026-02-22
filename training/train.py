import os, sys
# This line lets Python find the app/ folder
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from app.data_loader import get_historical_data, CURRENCY_PAIRS
from app.feature_engine import create_features

def train_pair(pair: str):
    print(f'Training model for {pair}...')
    # Download 3 years of historical data
    df = get_historical_data(pair, period='3y')
    df = create_features(df)
    # X = input features, y = actual rate (what we want to predict)
    feature_cols = [c for c in df.columns if c != 'rate']
    X, y = df[feature_cols], df['rate']
    # Time-series cross-validation (5 rounds)
    tscv   = TimeSeriesSplit(n_splits=5)
    scores = []
    for tr_idx, val_idx in tscv.split(X):
        m = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                      max_depth=4, subsample=0.8, random_state=42)
        m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        scores.append(mean_absolute_error(y.iloc[val_idx], m.predict(X.iloc[val_idx])))
    avg_mae = np.mean(scores)
    print(f'  Cross-validation MAE: {avg_mae:.4f}')
    # Train final model on ALL data
    final_model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                            max_depth=4, subsample=0.8, random_state=42)
    final_model.fit(X, y)
    # Save model to disk
    os.makedirs('models', exist_ok=True)
    save_path = f'models/{pair.replace("/", "_")}_gbm_model.pkl'
    joblib.dump({'model': final_model, 'features': feature_cols,
                 'pair': pair, 'mae': avg_mae}, save_path)
    print(f'  Saved: {save_path}')

if __name__ == '__main__':
    print('Starting training for all currency pairs...')
    for pair in CURRENCY_PAIRS:
        train_pair(pair)
    print('All models trained and saved!')
