"""Loan decision review: decision, reasons, what-if changes and a fairness check.

Talks to the FastAPI service; set API_URL to point somewhere else.
"""
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "https://loan-eligibility-prediction-4nh7.onrender.com")

LABELS = {
    "Credit_History": "Credit history", "ApplicantIncome": "Applicant income",
    "CoapplicantIncome": "Co-applicant income", "LoanAmount": "Loan amount",
    "Loan_Amount_Term": "Loan term", "TotalIncome": "Household income",
    "TotalIncomeLog": "Household income (log)", "LoanAmountLog": "Loan amount (log)",
    "LoanAmountPerIncome": "Loan to income", "IncomePerDependent": "Income per dependent",
    "EMI_to_Income_ratio": "Instalment to income", "IsHighIncome": "High income",
    "HasCoapplicant": "Has co-applicant", "IsSelfEmployedHighLoan": "Self-employed, large loan",
}


def label(feature):
    return LABELS.get(feature, feature.replace("_", " "))


def scenarios(applicant):
    """Changes an applicant could actually make. Personal traits are never varied."""
    amount, term = applicant["LoanAmount"], applicant["Loan_Amount_Term"]
    options = [
        ("Borrow 25% less", {"LoanAmount": max(1, round(amount * 0.75))}),
        ("Borrow 50% less", {"LoanAmount": max(1, round(amount * 0.5))}),
        ("Add a co-applicant earning 3,000 a month",
         {"CoapplicantIncome": applicant["CoapplicantIncome"] + 3000}),
    ]
    if term < 480:
        options.append(("Repay over 480 months", {"Loan_Amount_Term": 480}))
    if applicant["Credit_History"] != 1:
        options.append(("Have a clean credit history", {"Credit_History": 1}))
    return [(name, {**applicant, **change}) for name, change in options]


def call(method, path, **kwargs):
    response = requests.request(method, f"{API_URL}{path}", timeout=90, **kwargs)
    response.raise_for_status()
    return response.json()


def applicant_form():
    with st.form("applicant"):
        left, middle, right = st.columns(3)
        applicant = {
            "ApplicantIncome": left.number_input("Applicant income (₹ a month)", 0, 1_000_000, 5000, 500),
            "CoapplicantIncome": left.number_input("Co-applicant income (₹ a month)", 0, 1_000_000, 0, 500),
            "LoanAmount": left.number_input("Loan amount (₹ thousands)", 1, 10_000, 150, 10),
            "Loan_Amount_Term": middle.selectbox("Term (months)", [120, 180, 240, 300, 360, 480], 4),
            "Credit_History": middle.selectbox(
                "Credit history", [1, 0, -1],
                format_func={1: "Clean", 0: "Has defaults", -1: "Unknown"}.get),
            "Property_Area": middle.selectbox("Property area", ["Semiurban", "Urban", "Rural"]),
            "Gender": right.selectbox("Gender", ["Female", "Male"]),
            "Married": right.selectbox("Married", ["No", "Yes"]),
            "Dependents": right.selectbox("Dependents", ["0", "1", "2", "3+"]),
            "Education": right.selectbox("Education", ["Graduate", "Not Graduate"]),
            "Self_Employed": right.selectbox("Self-employed", ["No", "Yes"]),
        }
        submitted = st.form_submit_button("Review application", type="primary")
    return applicant, submitted


def show_decision(applicant):
    result = call("POST", "/predict", json=applicant)
    a, b, c = st.columns(3)
    a.metric("Decision", result["decision"])
    b.metric("Model score", f"{result['approval_probability']:.0%}")
    c.metric("Score needed", f"{result['threshold_used']:.0%}")
    for warning in result["warnings"]:
        st.warning(warning)

    st.subheader("Main factors")
    st.table(pd.DataFrame([
        {"Factor": label(f["feature"]),
         "Effect": "Raised the score" if f["shap_value"] > 0 else "Lowered the score",
         "Size": f"{abs(f['shap_value']):.3f}"}
        for f in result["top_factors"]
    ]).set_index("Factor"))

    st.subheader("How changes affect the score")
    options = scenarios(applicant)
    outcomes = call("POST", "/predict/batch", json=[changed for _, changed in options])
    st.table(pd.DataFrame([
        {"Change": name, "Score": f"{o['approval_probability']:.0%}", "Decision": o["decision"]}
        for (name, _), o in zip(options, outcomes)
    ]).set_index("Change"))
    st.caption("These show how the model reacts. They are not a promise of approval.")


def show_fairness():
    report = call("GET", "/fairness")
    table = pd.DataFrame(report["rows"])
    table["approval_rate"] = table["approval_rate"].map("{:.0%}".format)
    table["good_applicants_approved"] = table["good_applicants_approved"].map("{:.0%}".format)
    table.columns = ["Attribute", "Group", "Applicants", "Approved", "Approved in records, approved by model"]
    st.write("Approval rates on held-out data. "
             "The last column counts only applicants whose loan was approved in the records.")
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption("Groups are small, so treat gaps as a reason to investigate, not as proof. "
               "The model currently uses gender and marital status.")


def main():
    st.set_page_config(page_title="Loan decision review", layout="wide")
    # Hide Streamlit's coloured top stripe.
    st.markdown("<style>[data-testid='stDecoration']{display:none}</style>", unsafe_allow_html=True)
    st.title("Loan decision review")
    st.write("A demonstration on a public dataset of 614 records. Not for real lending decisions.")
    review, fairness = st.tabs(["Review an application", "Fairness check"])
    try:
        with review:
            applicant, submitted = applicant_form()
            if submitted:
                with st.spinner("Contacting the model. The first request can take a minute."):
                    show_decision(applicant)
        with fairness:
            show_fairness()
    except requests.RequestException as error:
        st.error(f"The model service did not respond: {error}")


main()
