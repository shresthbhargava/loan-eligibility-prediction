import pandas as pd
import pytest

import config
from data_loader import (clean_dependents, engineer_features, get_train_val_split,
                         get_X_y, handle_credit_history, load_raw_data, encode_target)


@pytest.fixture(scope="module")
def cleaned():
    df, _ = load_raw_data()
    return handle_credit_history(clean_dependents(encode_target(df)))


def test_one_row_gets_same_features_as_in_a_batch(cleaned):
    batch = engineer_features(cleaned)
    single = pd.concat([engineer_features(cleaned.iloc[[i]]) for i in range(len(cleaned))])
    pd.testing.assert_frame_equal(single, batch, check_dtype=False)


def test_cutoffs_come_from_training_split(cleaned):
    X_train, _, _, _ = get_train_val_split(*get_X_y(cleaned))
    income = X_train.ApplicantIncome + X_train.CoapplicantIncome
    assert income.quantile(0.75) == config.INCOME_P75
    assert X_train.LoanAmount.fillna(0).median() == config.LOAN_AMOUNT_MEDIAN
