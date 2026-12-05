import pytest
from fastapi.testclient import TestClient

from api.main import app

APPLICANT = {
    "Gender": "Female", "Married": "Yes", "Dependents": "0",
    "Education": "Graduate", "Self_Employed": "No",
    "ApplicantIncome": 8000, "CoapplicantIncome": 3000,
    "LoanAmount": 150, "Loan_Amount_Term": 360,
    "Credit_History": 1, "Property_Area": "Semiurban",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["model_loaded"] is True


def test_predict_matches_threshold(client):
    body = client.post("/predict", json=APPLICANT).json()
    approved = body["approval_probability"] >= body["threshold_used"]
    assert body["decision"] == ("Approved" if approved else "Rejected")
    assert body["top_factors"], "SHAP explanation missing"


@pytest.mark.parametrize("field,value", [
    ("Gender", "Unknown"), ("ApplicantIncome", -1), ("Credit_History", 0.5),
])
def test_invalid_input_is_rejected(client, field, value):
    assert client.post("/predict", json={**APPLICANT, field: value}).status_code == 422
