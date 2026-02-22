from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
from app.schemas import PredictRequest, PredictResponse, HistoricalResponse
from app.data_loader import get_historical_data, get_current_rate, CURRENCY_PAIRS

from app.model import predict_rate

app = FastAPI(
    title="Currency Rate Prediction API",
    description="Predict exchange rates for any future date",
    version="1.0.0"
)

# This allows the HTML frontend to call the API from a browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'], allow_methods=['*'], allow_headers=['*']
)

@app.get('/currencies')
def list_currencies():
    return {'pairs': list(CURRENCY_PAIRS.keys())}

@app.get('/current-rate')
def current_rate(pair: str = 'USD/LKR'):
    try:
        rate = get_current_rate(pair)
        return {'pair': pair, 'rate': rate, 'timestamp': datetime.utcnow().isoformat()}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post('/predict', response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        target_dt = datetime.combine(req.target_date, datetime.min.time())
        result    = predict_rate(req.pair, target_dt, req.model_type)
        current   = get_current_rate(req.pair)
        return PredictResponse(**result, current_rate=current)
    except FileNotFoundError:
        raise HTTPException(status_code=503,
            detail='Model not trained yet. Run: python training/train.py')
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get('/historical', response_model=HistoricalResponse)
def historical(pair: str = 'USD/LKR', period: str = '3mo'):
    valid = ['1mo','3mo','6mo','1y','2y']
    if period not in valid:
        raise HTTPException(400, detail=f'period must be one of {valid}')
    df = get_historical_data(pair, period)
    return HistoricalResponse(pair=pair, period=period,
        data=[{'date': str(i.date()), 'rate': round(r['rate'],4)} for i, r in df.iterrows()])
