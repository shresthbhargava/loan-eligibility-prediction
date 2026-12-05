"""Approval rates by group on the validation split, written to models/fairness.json.

Run after select_threshold.py:  python src/fairness_report.py
"""
import json

import joblib

from config import MODELS_DIR
from data_loader import (clean_dependents, encode_target, engineer_features,
                         get_train_val_split, get_X_y, handle_credit_history,
                         load_raw_data)

GROUPS = ["Gender", "Married", "Property_Area"]


def build_report():
    df, _ = load_raw_data()
    df = engineer_features(handle_credit_history(clean_dependents(encode_target(df))))
    _, X_val, _, y_val = get_train_val_split(*get_X_y(df))
    threshold = json.loads((MODELS_DIR / "metadata.json").read_text())["threshold"]
    model = joblib.load(MODELS_DIR / "final_model.joblib")
    approved = model.predict_proba(X_val)[:, 1] >= threshold

    rows = []
    for column in GROUPS:
        for value in sorted(X_val[column].dropna().unique()):
            mask = (X_val[column] == value).to_numpy()
            good = mask & (y_val == 1).to_numpy()
            rows.append({
                "attribute": column,
                "group": value,
                "applicants": int(mask.sum()),
                "approval_rate": round(float(approved[mask].mean()), 3),
                "good_applicants_approved": round(float(approved[good].mean()), 3),
            })
    return {"threshold": threshold, "rows": rows}


if __name__ == "__main__":
    report = build_report()
    (MODELS_DIR / "fairness.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
