import sys
import os
sys.path.insert(0, os.getcwd())

import pytest
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "model" in response.json()


def test_predict_approved():
    response = client.post("/predict", json={
        "applicant_income":    85000,
        "co_applicant_income": 30000,
        "loan_amount":         250000,
        "loan_term_months":    360,
        "credit_score":        750,
        "employment_years":    5,
        "num_dependents":      1,
        "education":           "Graduate",
        "self_employed":       "No",
        "property_area":       "Urban"
    })
    assert response.status_code == 200
    data = response.json()
    assert "approved" in data
    assert "approval_probability" in data
    assert "confidence" in data
    assert 0 <= data["approval_probability"] <= 1


def test_predict_denied():
    response = client.post("/predict", json={
        "applicant_income":    25000,
        "co_applicant_income": 0,
        "loan_amount":         400000,
        "loan_term_months":    360,
        "credit_score":        580,
        "employment_years":    0,
        "num_dependents":      4,
        "education":           "Not Graduate",
        "self_employed":       "Yes",
        "property_area":       "Rural"
    })
    assert response.status_code == 200
    assert response.json()["approved"] == False


def test_predict_invalid_education():
    response = client.post("/predict", json={
        "applicant_income":    85000,
        "co_applicant_income": 30000,
        "loan_amount":         250000,
        "loan_term_months":    360,
        "credit_score":        750,
        "employment_years":    5,
        "num_dependents":      1,
        "education":           "PhD",
        "self_employed":       "No",
        "property_area":       "Urban"
    })
    # Should return 422 validation error
    assert response.status_code == 422


def test_predict_invalid_credit_score():
    response = client.post("/predict", json={
        "applicant_income":    85000,
        "co_applicant_income": 30000,
        "loan_amount":         250000,
        "loan_term_months":    360,
        "credit_score":        999,
        "employment_years":    5,
        "num_dependents":      1,
        "education":           "Graduate",
        "self_employed":       "No",
        "property_area":       "Urban"
    })
    assert response.status_code == 422
