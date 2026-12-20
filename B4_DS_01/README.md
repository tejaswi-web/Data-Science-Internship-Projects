# DemandPulse: Hierarchical Demand Forecasting and Inventory Replenishment Optimization Platform

**A Data Science project for multi-level retail demand forecasting, forecast reconciliation, and inventory replenishment optimization.**

## Project Overview

DemandPulse is a retail demand forecasting and inventory optimization platform designed to help businesses make better inventory decisions.

Retail demand varies across products, stores, categories, and regions. Forecasting demand independently at each level can lead to inconsistent predictions and inefficient inventory planning.

DemandPulse addresses this challenge by combining hierarchical demand forecasting, MinT forecast reconciliation, and inventory replenishment optimization in an interactive Streamlit dashboard.

## Objectives

- Analyze historical retail sales across products, stores, categories, and regions.
- Develop demand forecasts at multiple hierarchical levels.
- Apply MinT reconciliation to improve forecast consistency across the hierarchy.
- Calculate safety stock, reorder points, and recommended order quantities.
- Account for lead-time uncertainty and storage capacity constraints.
- Compare baseline and optimized inventory scenarios.
- Provide an interactive dashboard for exploring forecasts and inventory recommendations.

## Key Features

### 1. Data Processing and Exploratory Data Analysis
- Historical retail sales data processing.
- Data aggregation across multiple hierarchy levels.
- Trend, seasonality, and demand pattern analysis.
- Lag-based and rolling statistical feature engineering.

### 2. Hierarchical Demand Forecasting
- LightGBM-based forecasting.
- Forecasts at product-store and higher aggregation levels.
- Multi-step demand forecasting.
- Forecast performance evaluation using WAPE and RMSE.

### 3. MinT Forecast Reconciliation
- Combines forecasts across hierarchical levels.
- Uses a diagonal covariance approximation for reconciliation.
- Ensures consistency between parent-level and child-level forecasts.
- Validates hierarchical coherence.

### 4. Inventory Replenishment Optimization
- Safety stock calculation.
- Reorder point estimation.
- Lead-time demand estimation.
- Lead-time uncertainty consideration.
- Storage capacity constraints.
- Recommended replenishment quantities.
- Baseline versus optimized inventory simulation.

### 5. Interactive Streamlit Dashboard

The application contains five main pages:

| Page | Description |
|---|---|
| Overview | Project introduction, objectives, workflow, and key information |
| Model Performance | Forecast accuracy metrics and model comparison |
| Demand Forecasting | Actual versus predicted demand |
| Hierarchical Forecasting | Exploration of forecasts across hierarchy levels |
| Inventory Optimization | Replenishment recommendations, safety stock, storage utilization, and simulation results |

## Technology Stack

- **Programming:** Python
- **Data Processing:** Pandas, NumPy, PyArrow
- **Machine Learning:** LightGBM, Scikit-learn
- **Forecast Reconciliation:** HierarchicalForecast
- **Statistical Analysis:** SciPy, Statsmodels
- **Optimization:** Inventory allocation with capacity constraints
- **Visualization:** Plotly, Matplotlib, Seaborn
- **Dashboard:** Streamlit
- **Storage and Data Formats:** CSV, Parquet

## Dataset

This project uses the **M5 Forecasting dataset**, which contains historical Walmart retail sales information.

The dataset includes:
- Daily product-level sales.
- Product and department information.
- Store and state information.
- Calendar events and dates.
- Product selling prices.

**Dataset source:** [M5 Forecasting – Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)

The original dataset is not included in this repository because of its size and licensing considerations. Download it from Kaggle and prepare the processed files according to the project's data-processing scripts.

## Project Structure

```text
BS_DS_01/
│
├── dashboard/
│   └── app.py
│
├── source/
│   ├── config.py
│   ├── eda.py
│   ├── feat.py
│   ├── forecast.py
│   ├── invert.py
│   ├── mint.py
│   └── supporting scripts
│
├── data/
│   └── processed data and configuration files
│
├── models/
│   └── trained models and forecasting artifacts
│
├── outputs/
│   ├── forecast results
│   ├── reconciliation results
│   ├── inventory recommendations
│   └── evaluation metrics
│
├── documentation/
│   └── project documentation
│
├── requirements.txt
├── .gitignore
└── README.md
```

Large raw datasets, temporary files, and the local Python virtual environment are excluded from GitHub.

## Installation and Setup

### Prerequisites

- Python 3.11 or later
- Git
- Visual Studio Code (recommended)

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/DemandPulse.git
cd DemandPulse
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv myenv
```

Activate it:

```powershell
.\myenv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Prepare the data

Download the M5 dataset from Kaggle and place the required source files in the appropriate project data directory.

Run the required preprocessing and forecasting scripts in the sequence documented for the project.

**Note:** The complete forecasting pipeline requires the generated model and output artifacts. These are not all included in the GitHub repository.

### 5. Launch the dashboard

From the project root directory, run:

```powershell
streamlit run dashboard/app.py
```

Streamlit will provide a local URL, usually:

```text
http://localhost:8501
```

Open this URL in your browser to explore the DemandPulse dashboard.

## Model Performance

The following are the recorded validation results for the independently trained upper-level forecasting models.

| Hierarchy Level | WAPE | RMSE |
|---|---:|---:|
| Total | 5.52% | 3003.42 |
| Category | 6.52% | 1422.89 |
| State | 6.55% | 1205.29 |
| Department | 7.33% | 672.53 |
| Store | 7.80% | 468.14 |
| State-Category | 7.83% | 570.40 |

*These metrics represent the project's recorded validation results. They are not a comparison against every possible forecasting model.*

## Inventory Optimization Results

The recorded inventory simulation produced the following results:

| Metric | Result |
|---|---:|
| Product-store combinations | 30,490 |
| Recommended order units | 883,293 |
| Baseline projected shortage | 463,580 |
| Optimized projected shortage | 434,743 |
| Stockout reduction | 6.22% |
| Baseline fill rate | 64.83% |
| Optimized fill rate | 67.02% |
| Modeled cost savings | 143,641.76 |

### Inventory Planning Assumptions

- Average lead time: 7 days.
- Lead-time standard deviation: 2 days.
- Target service level: 95%.
- Storage availability factor: 90%.

**Important:** Storage capacities are illustrative placeholders and should be replaced with actual warehouse capacities for operational use. Inventory simulation results depend on the configured assumptions and are not guaranteed real-world savings.

## Hierarchical Reconciliation Validation

MinT reconciliation was validated to ensure that forecasts remain consistent across the supported hierarchy levels.

The maximum observed reconciliation differences were approximately \(10^{-10}\), indicating that the generated forecasts passed the project's coherence checks within numerical precision.

## Limitations and Future Improvements

Potential improvements include:

- Incorporating actual supplier lead-time and warehouse capacity data.
- Evaluating additional forecasting algorithms.
- Using a full covariance-based MinT approach.
- Improving inventory optimization with a mathematical solver.
- Performing historical inventory backtesting.
- Adding automated purchase-order generation and supplier integration.
- Deploying the dashboard to a cloud platform.
- Integrating a production database and live inventory updates.

## Testing

The Streamlit dashboard was tested across all five pages:

- Overview
- Model Performance
- Demand Forecasting
- Hierarchical Forecasting
- Inventory Optimization

Forecast reconciliation and inventory optimization outputs were also validated using project-level checks.

## Project Deliverables

- Python source code.
- Interactive Streamlit dashboard.
- Forecasting and reconciliation outputs.
- Inventory recommendations and simulation metrics.
- Technical documentation and architecture diagram.
- Testing results.
- Final project presentation.

## Author

**Tejaswi Nimmagadda**

Data Science Project  
**DemandPulse: Hierarchical Demand Forecasting and Inventory Replenishment Optimization Platform**

---

*This project was developed as part of a Data Science specialization project.*

