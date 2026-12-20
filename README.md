# Data Science Internship Projects

## Overview

This repository contains two Data Science projects completed as part of my internship at **Nexvia Technologies**. The projects focus on demand forecasting, inventory optimization, credit risk prediction, explainable AI, and data-driven decision-making.

## Projects

### 1. B4-DS-01 – DemandPulse
**Hierarchical Demand Forecasting and Inventory Replenishment Optimization Platform**

DemandPulse is a data-driven platform developed using the Walmart M5 dataset to forecast product demand at multiple hierarchical levels and generate inventory replenishment recommendations.

**Key Features**
- Data preprocessing and exploratory data analysis.
- Demand forecasting using LightGBM.
- Hierarchical forecasting across product, store, category, and regional levels.
- Bottom-Up forecasting and reconciliation validation.
- Inventory optimization, safety stock, and reorder recommendations.
- Interactive Streamlit dashboard.

**Technologies:** Python, Pandas, NumPy, LightGBM, Hierarchical Forecasting, SciPy, PostgreSQL, Streamlit.

**Project Folder:** `B4-DS-01-DemandPulse/`

---

### 2. B4-DS-02 – CreditLens
**Alternative-Data Credit Underwriting Platform with Scorecards, Policy Engine, and Fairness Validation**

CreditLens is a credit risk assessment platform developed using the Home Credit Default Risk dataset. It combines machine learning, credit scorecard techniques, explainability, and a policy engine to support credit underwriting decisions.

**Key Features**
- Data cleaning and feature engineering.
- Weight of Evidence (WoE) and credit scorecard development.
- Calibrated Logistic Regression for credit risk prediction.
- Automated credit policy engine.
- SHAP-based model explainability.
- Fairness analysis and validation.
- PostgreSQL database integration.
- FastAPI backend and Streamlit dashboard.

**Technologies:** Python, Pandas, NumPy, Scikit-learn, SHAP, PostgreSQL, FastAPI, Streamlit.

**Project Folder:** `B4-DS-02-CreditLens/`

---

## Repository Structure

```text
Data-Science-Internship-Projects/
│
├── README.md
|__.gitignore
│
├── B4-DS-01-DemandPulse/
│   ├── README.md
│   ├── requirements.txt
│   └── project files
│
└── B4-DS-02-CreditLens/
    ├── README.md
    ├── requirements.txt
    └── project files
```

## How to Run the Projects

Each project has its own README file containing the project-specific installation instructions, dependencies, and execution steps.

1. Clone this repository.
2. Open the required project folder.
3. Create and activate a Python virtual environment.
4. Install the dependencies using its `requirements.txt`.
5. Follow the project's README instructions to run the application.

## Learning Outcomes

Through these projects, I gained practical experience in:

- Data preprocessing and exploratory data analysis.
- Machine learning model development and evaluation.
- Time-series and hierarchical forecasting.
- Inventory optimization and credit risk assessment.
- Model explainability and fairness evaluation.
- Database integration and API development.
- Building interactive dashboards using Streamlit.

## Acknowledgement

These projects were completed as part of the Data Science Internship Programme at **Nexvia Technologies**.

---

**Author:** Tejaswi Nimmagadda  
**Track:** Data Science  
**Organization:** Nexvia Technologies

# CreditLens raw datasets
B4-DS-02/data/*.csv

# DemandPulse large processed datasets
B4_DS_01/data/*.csv
B4_DS_01/data/*.parquet
B4_DS_01/models/*.parquet
B4_DS_01/outputs/*.parquet

# Dashboard recordings
B4-DS-02/result/*.mp4
B4_DS_01/results/*.mp4

# Model and Python environments
**/myenv/
**/venv/
**/__pycache__/
