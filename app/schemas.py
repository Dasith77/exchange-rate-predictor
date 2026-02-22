from pydantic import BaseModel, validator
from datetime import date
from typing import List

class PredictRequest(BaseModel):
    pair:        str
    target_date: date
    model_type:  str = 'gbm'

    @validator('target_date')
    def must_be_future(cls, v):
        from datetime import date as d
        if v <= d.today():
            raise ValueError('target_date must be in the future')
        return v

class PredictResponse(BaseModel):
    pair:             str
    target_date:      str
    predicted_rate:   float
    confidence_low:   float
    confidence_high:  float
    current_rate:     float
    days_ahead:       int
    model_used:       str
    mae:              float

class HistoricalPoint(BaseModel):
    date: str
    rate: float

class HistoricalResponse(BaseModel):
    pair:   str
    period: str
    data:   List[HistoricalPoint]
