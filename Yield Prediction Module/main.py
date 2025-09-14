from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

import joblib
import sys

# Fix for loading custom class
class FullPipeline:
    pass

sys.modules['__main__'].FullPipeline = FullPipeline

# Now load
full_pipeline = joblib.load("C:\\Users\\karan\\Desktop\\mini_porject\\Yield Prediction Module\\full_pipeline.pkl")


# FastAPI app
app = FastAPI(title="Crop Yield Prediction API 🌾", version="0.1.0")

# Input schema (must include raw features your pipeline expects)
class CropInput(BaseModel):
    State: str
    Crop: str
    Season: str
    Area: float
    Production: float
    Rainfall: float
    Fertilizer: float
    Pesticide: float
    year: int

@app.get("/")
def home():
    return {
        "message": "🌾 Crop Yield Prediction API (Full Pipeline Model) is running 🚀",
        "info": "Go to /docs to test the API interactively."
    }

@app.post("/predict")
def predict_yield(data: CropInput):
    # Convert input into dataframe
    df = pd.DataFrame([data.dict()])

    # Pass through the pipeline (preprocessing + model prediction)
    pred = full_pipeline.predict(df)[0]

    return {"predicted_yield": float(pred)}
