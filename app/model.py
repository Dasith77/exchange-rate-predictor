import joblib
import os
from datetime import datetime
from app.data_loader import get_historical_data
from app.feature_engine import build_prediction_features

# Cache loaded models in memory so we don't reload .pkl on every request
_cache = {}

def load_model(pair: str, model_type: str = 'gbm') -> dict:
    key  = f'{pair}_{model_type}'
    if key not in _cache:
        path = f'models/{pair.replace("/", "_")}_{model_type}_model.pkl'
        if not os.path.exists(path):
            raise FileNotFoundError(f'Model not found: {path}. Run training/train.py first.')
        _cache[key] = joblib.load(path)
    return _cache[key]

def predict_rate(pair: str, target_date: datetime, model_type: str = 'gbm') -> dict:
    """Predict exchange rate for a specific future date."""
    artifact = load_model(pair, model_type)
    model    = artifact['model']
    features = artifact['features']
    df_history = get_historical_data(pair, period='3mo')
    X_pred   = build_prediction_features(df_history, target_date)[features]
    predicted  = float(model.predict(X_pred)[0])
    mae        = artifact.get('mae', predicted * 0.02)
    days_ahead = (target_date.date() - datetime.today().date()).days
    return {
        'pair':           pair,
        'target_date':    target_date.strftime('%Y-%m-%d'),
        'predicted_rate': round(predicted, 4),
        'confidence_low':  round(predicted - mae * 1.5, 4),
        'confidence_high': round(predicted + mae * 1.5, 4),
        'days_ahead':      days_ahead,
        'model_used':      model_type,
        'mae':             round(mae, 4),
    }
