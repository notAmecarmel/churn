# api.py
import os
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "models", "churn_pipeline.joblib")

# Load pipeline
pipeline = joblib.load(MODEL_PATH)
model = pipeline["model"]
encoder = pipeline["encoder"]
cat_cols = pipeline["cat_cols"]

class CustomerData(BaseModel):
    CustomerID: Optional[int] = None
    Tenure: int
    PreferredLoginDevice: str
    CityTier: int
    WarehouseToHome: float
    PreferredPaymentMode: str
    Gender: str
    HourSpendOnApp: float
    NumberOfDeviceRegistered: int
    PreferedOrderCat: str
    SatisfactionScore: int
    MaritalStatus: str
    NumberOfAddress: int
    Complain: int
    OrderAmountHikeFromlastYear: float
    CouponUsed: int
    OrderCount: int
    DaySinceLastOrder: int
    CashbackAmount: float

app = FastAPI()

@app.post("/predict")
def predict(data: CustomerData):
    df = pd.DataFrame([data.dict()])

    if "CustomerID" in df.columns:
        df = df.drop(columns=["CustomerID"])

    # Encode categoricals safely
    df[cat_cols] = encoder.transform(df[cat_cols])

    prediction = model.predict(df)
    return {
        "CustomerID": data.CustomerID,
        "churn_prediction": int(prediction[0])
    }
