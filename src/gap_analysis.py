"""Why do approval rates differ by gender? Prints the evidence used in the README.

Run:  python src/gap_analysis.py
"""
import joblib

from config import MODELS_DIR
from data_loader import (clean_dependents, encode_target, engineer_features,
                         get_train_val_split, get_X_y, handle_credit_history,
                         load_raw_data)


def main():
    df, _ = load_raw_data()
    df = engineer_features(handle_credit_history(clean_dependents(encode_target(df))))
    print("All records")
    print(df.assign(clean=df.Credit_History == 1).groupby("Gender")
          [["Loan_Status", "clean", "HasCoapplicant"]].mean().round(3))

    _, X_val, _, y_val = get_train_val_split(*get_X_y(df))
    score = joblib.load(MODELS_DIR / "final_model.joblib").predict_proba(X_val)[:, 1]
    table = X_val.assign(recorded=y_val, score=score)
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.82):
        rates = table.assign(approved=score >= threshold).groupby("Gender").approved.mean()
        print(f"threshold {threshold}: " + ", ".join(f"{g} {r:.0%}" for g, r in rates.items()))
    print("Validation, recorded approvals and median score")
    print(table.groupby("Gender").agg(recorded=("recorded", "mean"), median_score=("score", "median"),
                                      coapplicant=("HasCoapplicant", "mean")).round(3))


if __name__ == "__main__":
    main()
