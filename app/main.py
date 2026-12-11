
import os
import joblib
import numpy as np

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from app.schemas import HouseFeatures

app = FastAPI(
    title="House Price Prediction API",
    description="Predict California house prices using machine learning.",
    version="1.0"
)

MODEL_PATH = "app/model.joblib"


@app.get("/")
def home():
    return FileResponse("app/static/index.html")


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict_price(features: HouseFeatures):
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(
            status_code=503,
            detail="Model not found. Please train the model first."
        )

    model = joblib.load(MODEL_PATH)

    input_data = np.array([[
        features.MedInc,
        features.HouseAge,
        features.AveRooms,
        features.AveBedrms,
        features.Population,
        features.AveOccup,
        features.Latitude,
        features.Longitude
    ]])

    prediction = model.predict(input_data)[0]

    # Dataset target is expressed in hundreds of thousands of dollars.
    predicted_price = float(prediction * 100000)

    return {
        "predicted_price": round(predicted_price, 2),
        "currency": "USD"
    }
