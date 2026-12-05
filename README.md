# 🏦 Loan Eligibility Prediction System

[![CI Pipeline](https://github.com/shresthbhargava/loan-eligibility-prediction/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/shresthbhargava/loan-eligibility-prediction/actions)
[![Live Demo](https://img.shields.io/badge/Demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/shresth0/loan-eligibility-predictor)
[![API](https://img.shields.io/badge/API-Render-blue)](https://loan-eligibility-prediction-4nh7.onrender.com/docs)
[![Python](https://img.shields.io/badge/Python-3.11-green)](https://python.org)

> End-to-end ML system for loan approval prediction with explainable AI,
> production API, and interactive dashboard.

## Live Demo

| Component | URL |
|-----------|-----|
| Interactive Dashboard | [Hugging Face Spaces](https://huggingface.co/spaces/shresth0/loan-eligibility-predictor) |
| REST API | [Render](https://loan-eligibility-prediction-4nh7.onrender.com/docs) |

> Note: First request may take 30-60s (Render free tier cold start)

## Results

| Model | Val AUC | F1 | Precision | Recall |
|-------|---------|-----|-----------|--------|
| **Random Forest** | **0.852** | **0.867** | **0.852** | **0.882** |
| XGBoost | 0.846 | 0.867 | 0.852 | 0.882 |
| Decision Tree | 0.830 | 0.903 | 0.878 | 0.929 |
| Gradient Boosting | 0.793 | 0.874 | 0.854 | 0.894 |
| Logistic Regression | 0.750 | 0.786 | 0.694 | 0.906 |

The table uses a 0.5 threshold on 123 validation rows.

**Business threshold:** 0.83, chosen from out-of-fold predictions on the training split
(cost of a bad approval ₹50k, of a wrong rejection ₹10k). On validation: precision 0.941,
recall 0.376, accuracy 0.553, cost ₹6.3L against ₹7.5L at 0.5. The model rejects many good
applicants at this setting. Cross-validation AUC is 0.743.

## Decision review and fairness

The dashboard shows the decision, its main factors, what-if changes and approval rates by group.
On 123 validation rows at the 0.83 threshold, women were approved 12% of the time (25 applicants)
and men 32% (96). The sample is small, and the model currently uses gender and marital status.

## Policy assistant

`POST /ask` retrieves sections of a demo lending policy with LangChain TF-IDF and, when
`GROQ_API_KEY` is set, has a Groq model answer from them. The policy and the 20 test questions
were written for this project. The right section is ranked first for 15 of 20 and is in the
top three for 16 of 20. Answer quality has not been measured.

## Web interface

The API also serves a web page at `/` (files in `web/`): live scoring, factors, what-if changes,
approval rates by group and policy questions. The Streamlit app remains as a second interface.

## Architecture

```
Applicant Input
      │
      ▼
Streamlit UI (HF Spaces)
      │  HTTP POST /predict
      ▼
FastAPI Backend (Render)
      │
      ├── Pydantic validation
      ├── Feature engineering (21 features)
      ├── RandomForest inference
      ├── SHAP explanation
      └── OOD detection
```

## Features

- **5 ML models** trained and compared with cross-validation
- **21 features** including engineered financial ratios (DTI, EMI burden)
- **SHAP explainability** — every prediction explained by feature contributions
- **Cost-optimized threshold** — tuned to minimize bank's financial loss
- **OOD detection** — flags inputs outside training distribution
- **FastAPI backend** — single and batch prediction with Pydantic validation
- **Streamlit dashboard** — probability gauge, SHAP waterfall, risk category
- **Docker** — containerized for reproducible deployment
- **CI/CD** — GitHub Actions runs tests on every push

## Project Structure

```
loan-eligibility-predictor/
├── src/
│   ├── config.py           # central configuration
│   ├── data_loader.py      # loading + feature engineering
│   ├── preprocessor.py     # sklearn pipeline
│   ├── trainer.py          # model definitions
│   ├── evaluator.py        # metrics and visualization
│   ├── explainer.py        # SHAP analysis
│   └── train_pipeline.py   # end-to-end training script
├── api/
│   └── main.py             # FastAPI application
├── app/
│   └── streamlit_app.py    # Streamlit dashboard
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_hyperparameter_tuning.ipynb
│   ├── 05_feature_engineering.ipynb
│   └── 06_shap_explainability.ipynb
├── Dockerfile
├── requirements.txt
└── .github/workflows/ci.yml
```

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/loan-eligibility-predictor
cd loan-eligibility-predictor
pip install -r requirements.txt

# Train model
python src/train_pipeline.py
python src/select_threshold.py
python src/fairness_report.py

# Start API
uvicorn api.main:app --port 8000

# Start dashboard (new terminal)
streamlit run app/streamlit_app.py
```

## Key Technical Decisions

**Why Random Forest?**
It had the highest validation AUC, only slightly above XGBoost. Decision Tree had higher F1.

**Why threshold 0.83 instead of 0.5?**
A bad approval is assumed to cost five times a wrong rejection. See the results above.

**Why SHAP over feature importance?**
sklearn's feature importance measures split frequency, not contribution
magnitude. SHAP provides signed, per-prediction explanations required
for regulatory compliance (GDPR Article 22, EU AI Act).

## Tech Stack

`Python` `Pandas` `Scikit-learn` `XGBoost` `SHAP`
`FastAPI` `Streamlit` `Plotly` `Docker` `GitHub Actions`
`Render` `Hugging Face Spaces`

## Author

**Shresth** — [GitHub](https://github.com/shresthbhargava) · [LinkedIn](https://linkedin.com/in/shresth-bhargava/)
