import joblib
import numpy as np
import pandas as pd

from config import MODELS_DIR, NON_INCREASING
from data_loader import (clean_dependents, engineer_features, handle_credit_history,
                         load_raw_data)

MODEL = joblib.load(MODELS_DIR / "final_model.joblib")


def raw_rows():
    df, _ = load_raw_data()
    return handle_credit_history(clean_dependents(df.drop(columns=["Loan_Status"])))


def score(rows):
    return MODEL.predict_proba(engineer_features(rows))[:, 1]


def test_larger_loan_never_raises_the_score():
    rows = raw_rows().dropna(subset=["LoanAmount"])
    scores = np.array([score(rows.assign(LoanAmount=a)) for a in range(10, 701, 10)])
    assert np.diff(scores, axis=0).max() <= 1e-9


def test_gender_and_marriage_do_not_change_the_score():
    rows = raw_rows()
    np.testing.assert_allclose(score(rows.assign(Gender="Female", Married="No")),
                                  score(rows.assign(Gender="Male", Married="Yes")),
                               rtol=0, atol=1e-9)
