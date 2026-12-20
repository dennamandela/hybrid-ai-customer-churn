import json
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
import sklearn

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, ConfigDict

# 1. Project configuration
ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT_DIR / "models" / "churn_model.joblib"
METADATA_PATH = ROOT_DIR / "models" / "metadata.json"

# 2. Application lifecycle
@asynccontextmanager
async def lifespan(app: FastAPI):

    with METADATA_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        metadata = json.load(file)
    
    trained_version = metadata[
        "library_versions"
    ]["scikit_learn"]

    if sklearn.__version__ != trained_version:
        raise RuntimeError(
            "Scikit-learn version mismatch"
        )
    
    model = joblib.load(MODEL_PATH)

    if list(model.feature_names_in_) != metadata["features"]:
        raise RuntimeError("Model feature mismatch")
    
    app.state.model = model
    app.state.metadata = metadata

    app.state.positive_index = list(
        model.classes_
    ).index(metadata["positive_class"])

    print("Model loaded successfully!")
    print(f"Model version: {metadata['model_version']}")

    try:
        yield
    finally:
        del app.state.model
        del app.state.metadata

        print("Application shutdown completed.")

# 3. Initialize FastAPI
app = FastAPI(
    title="Customer churn Prediction API",
    description="REST API for customer churn inference",
    version="1.0.0",
    lifespan=lifespan,
)

# 4. Request schema
class CustomerRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    age: int = Field(ge=18, le=65)

    monthly_bill: int = Field(
        ge=50000,
        le=500000,
    )

    tenure_months: int = Field(
        ge=1,
        le=60,
    )

# 5. Response schema
class PredictionResponse(BaseModel):

    model_version: str
    churn_probability: float = Field(ge=0, le=1)
    decision_threshold: float = Field(ge=0, le=1)
    predict_churn: Literal[0, 1]
    prediction_label: Literal["Churn", "Not Churn"]

# 6. Health endpoint
@app.get("/health")
def health(request: Request):

    metadata = request.app.state.metadata

    return {
        "status": "healthy",
        "model_loaded": True,
        "model_version": metadata["model_version"],
    }

# 7. Prediction endpoint
@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    customer: CustomerRequest,
    request: Request,
):

    model = request.app.state.model
    metadata = request.app.state.metadata

    features = metadata["features"]
    threshold = metadata["decision_threshold"]

    positive_index = request.app.state.positive_index

    customer_data = pd.DataFrame([
        customer.model_dump()
    ])

    X = customer_data[features]

    probability = float(
        model.predict_proba(X)[0, positive_index]
    )

    prediction = int(probability >= threshold)

    return PredictionResponse(
        model_version=metadata["model_version"],
        churn_probability=round(probability, 6),
        decision_threshold=threshold,
        predict_churn=prediction,
        prediction_label=(
            "Churn" if prediction == 1
            else "Not Churn"
        ),
    )