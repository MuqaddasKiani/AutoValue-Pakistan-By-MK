
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import json
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent

# Load saved ML model
model = joblib.load(BASE_DIR / "model.pkl")

# Load feature columns
with open(BASE_DIR / "feature_columns.json", "r") as f:
    feature_columns = json.load(f)

# Create FastAPI app
app = FastAPI(title="Car Price Prediction API")

# Allow frontend connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Input data
class CarDetails(BaseModel):
    model_name: str
    year: int = Field(ge=2005, le=2018)
    km_driven: float = Field(ge=1, le=300000)
    fuel: str

# Home route
@app.get("/")
def home():
    return {"message": "Car Price Prediction API is running!"}

# Prediction route
@app.post("/predict")
def predict_price(car: CarDetails):

    allowed_models = [
        "Alto",
        "Mehran VXR",
        "Cultus VXR",
        "City IVTEC",
        "Civic",
        "Corolla GLI"
    ]

    if car.model_name not in allowed_models:
        return {"error": "Invalid car model"}

    if car.fuel not in ["Petrol", "CNG"]:
        return {"error": "Fuel must be Petrol or CNG"}

    # Prepare input features
    input_data = {
        "Age": 2020 - car.year,
        "KM_k": car.km_driven / 1000,
        "CNG": 1 if car.fuel == "CNG" else 0
    }

    # One-hot encoding
    for column in feature_columns:
        if column.startswith("Model_"):
            input_data[column] = 0

    model_column = "Model_" + car.model_name

    if model_column in input_data:
        input_data[model_column] = 1

    # Create DataFrame in exact training order
    input_df = pd.DataFrame(
        [input_data],
        columns=feature_columns
    )

    # Predict price
    prediction = model.predict(input_df)[0]

    return {
        "car_model": car.model_name,
        "estimated_price_lakh": round(float(prediction), 2),
        "currency": "PKR"
    }
