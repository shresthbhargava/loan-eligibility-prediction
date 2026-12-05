# Loan decision review

A loan approval model with the parts a reviewer would ask about: reasons for each score,
what-if changes, approval rates by group and answers from a lending policy.

A student project on a public dataset of 614 records. Not for real lending decisions.

- Website and API: https://loan-eligibility-prediction-4nh7.onrender.com (first load can be slow)
- API reference: `/docs`
- Streamlit version: https://huggingface.co/spaces/shresth0/loan-eligibility-predictor

## What it does

| Part | How |
|---|---|
| Score and decision | Random Forest behind FastAPI, single or batch (up to 100) |
| Reasons | SHAP values for each applicant |
| What-if | Re-scores the application with one change |
| Fairness check | Approval rates by group on validation data |
| Policy questions | LangChain TF-IDF retrieval, answered by a Groq model when `GROQ_API_KEY` is set |

## Results

123 validation rows.

| Model | ROC-AUC | F1 at 0.5 |
|---|---|---|
| Random Forest, constrained (served) | 0.853 | 0.910 |
| Random Forest | 0.865 | 0.904 |
| XGBoost | 0.841 | 0.867 |
| Decision Tree | 0.830 | 0.903 |
| Gradient Boosting | 0.794 | 0.867 |
| Logistic Regression | 0.750 | 0.792 |

Cross-validation AUC on the training split is 0.757, well below the validation figure.

## Decisions and what they cost

**A larger loan never raises the score.** The unconstrained model sometimes scored a smaller
loan lower. Monotonic constraints fix this; validation AUC moves from 0.865 to 0.853.

**Gender and marital status are not inputs.** The API still accepts them so groups can be checked.

**Threshold 0.82.** Chosen from out-of-fold training predictions, assuming a bad approval costs
50,000 and a wrong rejection 10,000. On validation it approves only 38.8% of the applications
the records approved (accuracy 0.553) and costs 6.7 lakh, worse than 6.4 lakh at 0.5.
It would need more data before anyone relied on it.

## Known gap: approval rates by gender

At 0.82 the model approves 12% of women (25 rows) and 34% of men (96 rows).
Run `python src/gap_analysis.py` for the evidence:

- Across all records, past approval rates are close: 67% for women, 69% for men.
- In the validation sample they are not: 56% and 73%.
- Women have a co-applicant about half as often.
- The gap is present at 0.5 (60% and 79%) and widens in relative terms as the threshold rises.

These are associations in a small sample, not proof of a cause. Removing the two columns did
not close the gap.

## A bug worth knowing about

Two flags were once computed from whatever rows were passed in, so a single live applicant was
compared with themselves. 181 of 614 rows got different features when served one at a time.
The cut-offs are now fixed from the training split, and a test covers it.

## Policy assistant limits

The policy and its 20 test questions were written for this project. The right section ranks
first for 15 and is in the top three for 16. Retrieval is keyword based, not embeddings.
The quality of the written answers has not been measured.

## Run it

Python 3.11.

```bash
git clone https://github.com/shresthbhargava/loan-eligibility-prediction
cd loan-eligibility-prediction
pip install -r requirements.txt -r requirements-dev.txt
uvicorn api.main:app --port 8000     # website on http://localhost:8000
python -m pytest -q tests
```

To rebuild the model (needs `matplotlib` and `seaborn`):

```bash
python src/train_pipeline.py
python src/select_threshold.py
python src/fairness_report.py
```

## Layout

| Path | Contents |
|---|---|
| `api/` | FastAPI service |
| `web/` | Website served by the API |
| `app.py` | Streamlit interface |
| `src/` | Data, training, threshold, fairness and retrieval code |
| `models/` | Model, threshold and fairness report |
| `data/` | Dataset and demo policy |
| `tests/` | Feature, API, model rule and retrieval tests |
| `notebooks/` | Early exploration; their numbers are older than this README |
