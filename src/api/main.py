import os
import sys
import pickle
import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

sys.path.insert(0, os.getcwd())
from src.features.build_features import prepare_features

import pandas as pd

# ---------------------------------------------------------------------------
# Load model and encoding map once at startup — not on every request
# ---------------------------------------------------------------------------

MODEL_PATH       = "models/best_model.pkl"
ENCODING_MAP_PATH = "models/encoding_map.pkl"
MODEL_INFO_PATH  = "models/best_model_info.json"

def load_artifacts():
    """
    Load model and encoding map from disk.
    Raises a clear error if files are missing — common mistake after
    cloning a repo without running training first.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Run training first: uv run python src/models/train.py"
        )
    if not os.path.exists(ENCODING_MAP_PATH):
        raise FileNotFoundError(
            f"Encoding map not found at {ENCODING_MAP_PATH}. "
            "Run training first: uv run python src/models/train.py"
        )

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(ENCODING_MAP_PATH, "rb") as f:
        encoding_map = pickle.load(f)

    with open(MODEL_INFO_PATH, "r") as f:
        model_info = json.load(f)

    return model, encoding_map, model_info

model, encoding_map, model_info = load_artifacts()

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Mortgage Approval API",
    description="Predicts whether a mortgage application will be approved.",
    version="1.0.0"
)

# ---------------------------------------------------------------------------
# Request schema
# Pydantic validates every incoming request automatically.
# If a field is missing or wrong type, FastAPI returns a 422 error
# with a clear message — no manual validation needed.
# ---------------------------------------------------------------------------

class MortgageApplication(BaseModel):
    applicant_income:    int   = Field(..., gt=0, description="Annual income in USD")
    co_applicant_income: int   = Field(..., ge=0, description="Co-applicant annual income")
    loan_amount:         int   = Field(..., gt=0, description="Requested loan amount in USD")
    loan_term_months:    int   = Field(..., gt=0, description="Loan term in months")
    credit_score:        int   = Field(..., ge=300, le=850, description="Credit score 300-850")
    employment_years:    int   = Field(..., ge=0, description="Years at current employer")
    num_dependents:      int   = Field(..., ge=0, description="Number of dependents")
    education:           str   = Field(..., description="Graduate or Not Graduate")
    self_employed:       str   = Field(..., description="Yes or No")
    property_area:       str   = Field(..., description="Urban, Suburban, or Rural")

    # Validate categorical fields — catch invalid values before they hit the model
    @field_validator("education")
    def validate_education(cls, v):
        allowed = ["Graduate", "Not Graduate"]
        if v not in allowed:
            raise ValueError(f"education must be one of {allowed}")
        return v

    @field_validator("self_employed")
    def validate_self_employed(cls, v):
        allowed = ["Yes", "No"]
        if v not in allowed:
            raise ValueError(f"self_employed must be one of {allowed}")
        return v

    @field_validator("property_area")
    def validate_property_area(cls, v):
        allowed = ["Urban", "Suburban", "Rural"]
        if v not in allowed:
            raise ValueError(f"property_area must be one of {allowed}")
        return v


# ---------------------------------------------------------------------------
# Response schema
# Explicit response model = self-documenting API
# ---------------------------------------------------------------------------

class PredictionResponse(BaseModel):
    approved:            bool
    approval_probability: float
    confidence:          str     # High / Medium / Low
    model_used:          str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def root():
    return {
        "message": "Mortgage Approval API is running",
        "model":   model_info["model_name"],
        "metrics": model_info["metrics"]
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(application: MortgageApplication):
    """
    Predict mortgage approval for a single applicant.
    Returns approval decision + probability + confidence level.
    """
    try:
        # Convert request to dataframe — model expects a dataframe
        df = pd.DataFrame([application.model_dump()])

        # Prepare features using the same encoding map from training
        # is_training=False → uses saved encoding map, handles unseen categories
        X, _, _ = prepare_features(df, encoding_map=encoding_map, is_training=False)

        # Get prediction and probability
        prediction   = model.predict(X)[0]
        probability  = model.predict_proba(X)[0][1]

        # Confidence based on how far probability is from the decision boundary (0.5)
        distance = abs(probability - 0.5)
        if distance >= 0.3:
            confidence = "High"
        elif distance >= 0.15:
            confidence = "Medium"
        else:
            confidence = "Low"

        return PredictionResponse(
            approved=bool(prediction),
            approval_probability=round(float(probability), 4),
            confidence=confidence,
            model_used=model_info["model_name"]
        )

    except Exception as e:
        # Return 500 with the error message for debugging
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model-info")
def get_model_info():
    """Return metadata about the currently loaded model."""
    return model_info