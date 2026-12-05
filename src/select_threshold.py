"""Pick the decision threshold on training data only, then report on validation.

Run after train_pipeline.py:  python src/select_threshold.py
"""
import json

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from config import MODELS_DIR, RANDOM_STATE
from data_loader import (clean_dependents, encode_target, engineer_features,
                         get_train_val_split, get_X_y, handle_credit_history,
                         load_raw_data)

FP_COST, FN_COST = 50_000, 10_000


def total_cost(y, prob, threshold):
    _, fp, fn, _ = confusion_matrix(y, prob >= threshold, labels=[0, 1]).ravel()
    return int(fp * FP_COST + fn * FN_COST)


def main():
    df, _ = load_raw_data()
    df = engineer_features(handle_credit_history(clean_dependents(encode_target(df))))
    X_train, X_val, y_train, y_val = get_train_val_split(*get_X_y(df))

    model = joblib.load(MODELS_DIR / "final_model.joblib")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(clone(model), X_train, y_train, cv=folds,
                            method="predict_proba")[:, 1]
    grid = np.round(np.arange(0.10, 0.90, 0.01), 2)
    threshold = float(min(grid, key=lambda t: total_cost(y_train, oof, t)))

    prob = model.predict_proba(X_val)[:, 1]
    pred = prob >= threshold
    metadata = {
        "threshold": threshold,
        "cv_roc_auc": round(float(roc_auc_score(y_train, oof)), 3),
        "validation": {
            "rows": len(y_val),
            "roc_auc": round(float(roc_auc_score(y_val, prob)), 3),
            "accuracy": round(float(accuracy_score(y_val, pred)), 3),
            "precision": round(float(precision_score(y_val, pred)), 3),
            "recall": round(float(recall_score(y_val, pred)), 3),
            "cost": total_cost(y_val, prob, threshold),
            "cost_at_0_5": total_cost(y_val, prob, 0.5),
        },
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
