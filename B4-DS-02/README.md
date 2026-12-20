# CreditLens – Alternative-Data Credit Underwriting Platform

## 1. Project Overview

CreditLens is a data-driven credit underwriting platform designed to assess applicant credit risk and support consistent lending decisions.

The platform combines machine learning, credit scorecard development, a policy engine, explainable AI, and fairness validation to provide an integrated credit risk assessment workflow.

It provides applicant-level risk predictions, credit decisions, explanation reasons, and fairness monitoring through an interactive dashboard.

## 2. Project Objectives

- Analyze applicant financial and credit-history data.
- Perform data cleaning and feature engineering.
- Develop a credit risk prediction model.
- Build an interpretable credit scorecard.
- Implement automated credit policy rules.
- Explain model predictions using SHAP.
- Evaluate fairness across demographic groups.
- Store predictions, decisions, and explanations in PostgreSQL.
- Provide an interactive dashboard and REST API.

## 3. Technology Stack

| Component | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Scorecard Development | OptBinning |
| Explainable AI | SHAP |
| Visualization | Matplotlib, Seaborn, Plotly |
| Database | PostgreSQL |
| Backend | FastAPI |
| Dashboard | Streamlit |
| API Server | Uvicorn |

## 4. Dataset

The project uses the Home Credit Default Risk dataset.

The dataset contains applicant information and historical credit-related records.

Important data files include:

- application_train.csv
- application_test.csv
- bureau.csv
- bureau_balance.csv
- credit_card_balance.csv
- installments_payments.csv
- POS_CASH_balance.csv
- previous_application.csv

The target variable is `TARGET`:

- 0 – No recorded payment difficulties.
- 1 – Payment difficulties.

The test dataset does not contain the target variable.

## 5. Project Workflow

### Phase 1: Data Preparation
- Dataset inspection and validation.
- Missing-value treatment.
- Data cleaning.
- Feature engineering.
- Preparation of model-ready datasets.

### Phase 2: Credit Risk Modeling
- Weight of Evidence (WoE) transformations.
- Credit scorecard development.
- Calibrated logistic regression.
- Probability-based credit risk estimation.

### Phase 3: Credit Policy Engine

Applicants are categorized into four risk bands:

| Risk Category | Default Probability |
|---|---|
| Low Risk | Below 5% |
| Medium Risk | 5% to below 10% |
| High Risk | 10% to below 20% |
| Very High Risk | 20% and above |

The policy engine generates three possible decisions:

- APPROVE
- MANUAL REVIEW
- DECLINE

It also considers affordability-related indicators and eligibility issues.

### Phase 4: Explainable AI

SHAP is used to identify the factors contributing to individual model predictions.

The system generates five leading explanation reasons per applicant, distinguishing between factors that increase and decrease estimated default risk.

### Phase 5: Fairness Validation

The model is evaluated across gender and age groups using:

- Demographic Parity Difference.
- Equalized Odds Difference.

Fairness metrics are examined at multiple decision thresholds.

### Phase 6: Database Integration

PostgreSQL stores:

- Applicant information.
- Credit predictions.
- Credit decisions.
- SHAP explanation reasons.
- Fairness audit metrics.

### Phase 7: Application Development

**FastAPI Backend**

Provides REST endpoints for applicant information, predictions, decisions, explanations, and fairness metrics.

**Streamlit Dashboard**

Provides three main sections:

1. Executive Overview
2. Applicant Intelligence
3. Fairness & Governance

## 6. Database Summary

Successfully imported database records:

| Database Component | Records |
|---|---:|
| Applicants | 50,744 |
| Predictions | 48,744 |
| Credit Decisions | 48,744 |
| SHAP Explanations | 253,720 |
| Fairness Audit Records | 12 |

## 7. Credit Decision Distribution

The policy engine generated the following decisions for 48,744 applicants:

| Decision | Applicants |
|---|---:|
| APPROVE | 19,389 |
| MANUAL REVIEW | 26,389 |
| DECLINE | 2,966 |

## 8. Running the Project

### Prerequisites

- Python 3.11 or later
- PostgreSQL
- Visual Studio Code

### Step 1: Clone the Repository

```bash
git clone <your-repository-url>
cd B4-DS-02
```

### Step 2: Create and Activate Virtual Environment

```bash
python -m venv myenv
```

Windows PowerShell:

```powershell
.\myenv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure PostgreSQL

Create the `creditlens_db` database and configure the database connection in the project.

Use environment variables for database credentials. Do not commit passwords or secret keys to GitHub.

### Step 5: Start FastAPI

```bash
uvicorn api:app --app-dir src --reload
```

API documentation:

http://127.0.0.1:8000/docs

### Step 6: Start Streamlit Dashboard

Open another terminal:

```bash
streamlit run dashboard/app.py
```

Dashboard:

http://localhost:8501

## 9. Important Limitations

- The dataset primarily contains application and historical credit-related information; it does not provide direct mobile-payment or utility-payment records.
- The test dataset has no ground-truth target labels, so its applicant predictions cannot be directly evaluated against actual repayment outcomes.
- SHAP explanations describe model contributions and do not establish causation.
- Excluding protected attributes from displayed explanations does not necessarily remove their influence on model predictions.
- Fairness metrics are diagnostic measures and do not establish legal or regulatory compliance.
- The policy engine is an academic prototype and requires further validation before real lending use.

## 10. Key Outcomes

- Developed a machine-learning-based credit risk assessment workflow.
- Implemented an interpretable credit scorecard.
- Built an automated credit policy engine.
- Generated applicant-level SHAP explanations.
- Evaluated demographic fairness.
- Integrated PostgreSQL for structured data storage.
- Developed REST APIs using FastAPI.
- Created an interactive Streamlit credit intelligence dashboard.

## 11. Conclusion

CreditLens demonstrates how machine learning, explainable AI, policy-based decision-making, and fairness monitoring can be integrated into a credit underwriting platform.

The project provides an end-to-end prototype for applicant risk assessment, lending decision support, and model governance.

---

**Project:** CreditLens – Alternative-Data Credit Underwriting Platform  
**Specialization:** Data Science  
**Database:** PostgreSQL  
**Backend:** FastAPI  
**Dashboard:** Streamlit