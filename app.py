"""Loan decision review: decision, reasons, what-if changes, fairness and policy questions.

Talks to the FastAPI service; set API_URL to point somewhere else.
"""
import html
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


STYLE = """<style>
[data-testid='stDecoration'] {display:none}
.stApp {background:#f6f4ef}
.block-container {padding-top:2rem; max-width:1100px}
.banner {background:#14343f; color:#fff; padding:28px 32px; border-radius:6px; border-bottom:6px solid #d9822b}
.banner h1 {color:#fff; margin:0; padding:0; font-size:2rem}
.banner p {color:#cfe0e3; margin:6px 0 0}
[data-testid='stForm'] {background:#fff; border:1px solid #ded9ce}
.card {background:#fff; border:1px solid #ded9ce; border-radius:6px; padding:20px 24px; margin:10px 0}
.verdict {font-size:1.8rem; font-weight:700}
.track {position:relative; height:14px; background:#e8e4da; border-radius:3px; margin:14px 0 6px}
.fill {height:100%; border-radius:3px}
.mark {position:absolute; top:-5px; width:3px; height:24px; background:#1c1c1c}
.row {display:grid; grid-template-columns:220px 1fr 70px; gap:12px; align-items:center; margin:8px 0}
.bar {height:12px; border-radius:2px}
</style>"""

BANNER = """<div class='banner'><h1>Loan decision review</h1>
<p>Decision, reasons, fairness and policy answers. A demonstration on 614 public records, not for real lending.</p></div>"""

GOOD, BAD = "#2f7d5c", "#b4472f"


def verdict_card(result):
    score, needed = result["approval_probability"], result["threshold_used"]
    colour = GOOD if result["decision"] == "Approved" else BAD
    st.markdown(f"""<div class='card'>
<div class='verdict' style='color:{colour}'>{html.escape(result["decision"])}</div>
<div>Model score {score:.0%}. Score needed {needed:.0%} (black line).</div>
<div class='track'><div class='fill' style='width:{score:.1%};background:{colour}'></div>
<div class='mark' style='left:{needed:.1%}'></div></div></div>""", unsafe_allow_html=True)


def factor_card(factors):
    largest = max((abs(f["shap_value"]) for f in factors), default=0) or 1
    rows = "".join(
        f"<div class='row'><div>{html.escape(label(f['feature']))}</div>"
        f"<div><div class='bar' style='width:{abs(f['shap_value']) / largest:.0%};"
        f"background:{GOOD if f['shap_value'] > 0 else BAD}'></div></div>"
        f"<div>{f['shap_value']:+.3f}</div></div>" for f in factors)
    st.markdown(f"<div class='card'>{rows}<small>Green raised the score. Red lowered it.</small></div>",
                unsafe_allow_html=True)


def show_policy():
    st.write("Ask about the lending policy. The policy is invented for this demonstration.")
    with st.form("policy"):
        question = st.text_input("Question", placeholder="Can I appeal a rejected application?",
                                 max_chars=300)
        submitted = st.form_submit_button("Ask", type="primary")
    if not submitted or len(question.strip()) < 3:
        return
    reply = call("POST", "/ask", json={"question": question})
    if reply["answer"]:
        with st.container(border=True):
            st.text(reply["answer"])
    else:
        st.info("No language model is configured, so here are the closest policy sections.")
    for source in reply["sources"]:
        with st.expander(source["section"], expanded=not reply["answer"]):
            st.write(source["text"])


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
            "Gender": right.selectbox("Gender (not used)", ["Female", "Male"]),
            "Married": right.selectbox("Married (not used)", ["No", "Yes"]),
            "Dependents": right.selectbox("Dependents", ["0", "1", "2", "3+"]),
            "Education": right.selectbox("Education", ["Graduate", "Not Graduate"]),
            "Self_Employed": right.selectbox("Self-employed", ["No", "Yes"]),
        }
        submitted = st.form_submit_button("Review application", type="primary")
    return applicant, submitted


def show_decision(applicant):
    result = call("POST", "/predict", json=applicant)
    verdict_card(result)
    for warning in result["warnings"]:
        st.warning(warning)

    st.subheader("Main factors")
    factor_card(result["top_factors"])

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
               "The model does not use gender or marital status, yet a gap remains.")


def main():
    st.set_page_config(page_title="Loan decision review", layout="wide")
    st.markdown(STYLE + BANNER, unsafe_allow_html=True)
    review, fairness, policy = st.tabs(["Review an application", "Fairness check", "Ask the policy"])
    try:
        with review:
            applicant, submitted = applicant_form()
            if submitted:
                with st.spinner("Contacting the model. The first request can take a minute."):
                    show_decision(applicant)
        with fairness:
            show_fairness()
        with policy:
            show_policy()
    except requests.RequestException as error:
        st.error(f"The model service did not respond: {error}")


main()
