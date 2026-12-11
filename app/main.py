
import os
import joblib
import numpy as np

from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from app.schemas import HouseFeatures

# Resolve paths relative to this Python file
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
HTML_PATH = BASE_DIR / "static" / "index.html"

app = FastAPI(
    title="House Price Prediction API",
    description="Predict California house prices using machine learning.",
    version="1.0"
)

# Load the trained model once when the application starts
model = None

if MODEL_PATH.exists():
    model = joblib.load(MODEL_PATH)


@app.get("/", include_in_schema=False)
def home():
    if not HTML_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail="Homepage file not found."
        )

    return FileResponse(HTML_PATH)


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict_price(features: HouseFeatures):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not found. Please train the model first."
        )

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

    try:
        prediction = model.predict(input_data)[0]
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

    # Dataset target is expressed in hundreds of thousands of dollars.
    predicted_price = float(prediction * 100000)

    return {
        "predicted_price": round(predicted_price, 2),
        "currency": "USD"
    }
