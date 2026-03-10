<<<<<<< HEAD
﻿# Customer Churn Prediction

End-to-end machine learning pipeline for telecom churn prediction with consistent training and inference feature contracts.

## 1. Project Objective

Predict whether a customer is likely to churn so retention teams can act early.

This project includes:

- Data cleaning and deterministic feature engineering
- Statistical feature selection (Pearson + Chi-square)
- Model training with CV and hyperparameter tuning
- Imbalance handling with SMOTE
- Holdout evaluation and reporting
- Batch inference for new customer records

## 2. Pipeline Architecture

`Raw Data -> Cleaning -> Feature Engineering -> Feature Selection -> Preprocessing -> SMOTE -> Model Tuning (CV) -> Best Model Selection -> Evaluation -> Prediction`

Candidate models:

- Logistic Regression
- Random Forest
- XGBoost

Selection rule:

- Highest cross-validated F1 (`best_cv_f1`)

## 3. Repository Structure

```text
Customer churn prediction/
|-- main.py
|-- requirements.txt
|-- README.md
|-- artifacts/
|   |-- best_model.pkl
|   |-- preprocessor.pkl
|   |-- training_summary.json
|   |-- evaluation_metrics.json
|   |-- classification_report.txt
|   |-- predictions.csv
|-- data/
|   |-- WA_Fn-UseC_-Telco-Customer-Churn.csv
|   |-- new_customers.csv
|-- src/
|   |-- data_preprocessing.py
|   |-- feature_engineering.py
|   |-- model_building.py
|   |-- model_training.py
|   |-- model_evaluation.py
|   |-- model_prediction.py
```

## 4. Environment Setup

Python version:

- Python **3.10+** recommended (tested in this project on Python **3.13**)

From project root:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Dependencies in `requirements.txt`:

- numpy
- pandas
- scikit-learn
- imbalanced-learn
- xgboost
- joblib

Note on reproducibility:

- Current `requirements.txt` is **not version-pinned**.
- For strict reproducibility, generate a lock file after install:
  - `pip freeze > requirements.lock.txt`

## 5. How To Run

Recommended entrypoint:

```powershell
python main.py --mode train
python main.py --mode evaluate
python main.py --mode predict
python main.py --mode all
```

Direct prediction script (optional):

```powershell
python src\model_prediction.py
```

Prediction with custom input/output/threshold:

```powershell
python main.py --mode predict --input data/new_customers.csv --output artifacts/predictions.csv --threshold 0.525
```

## 6. Prediction Feature Contract

### 6.1 Selected Features Used by Model (20)

These are the final selected raw features used by preprocessing + model inference:

- tenure
- MonthlyCharges
- TotalCharges
- avg_monthly_spend
- service_count
- Contract
- InternetService
- PaymentMethod
- SeniorCitizen
- Partner
- Dependents
- MultipleLines
- OnlineSecurity
- OnlineBackup
- DeviceProtection
- TechSupport
- PaperlessBilling
- is_month_to_month
- is_electronic_check
- tenure_group

### 6.2 Required Input CSV Columns

Input file (`data/new_customers.csv`) must include these raw columns:

- Customer profile:
  - `gender`, `SeniorCitizen`, `Partner`, `Dependents`
- Billing and contract:
  - `tenure`, `MonthlyCharges`, `TotalCharges`, `Contract`, `PaymentMethod`, `PaperlessBilling`
- Services:
  - `InternetService`, `PhoneService`, `MultipleLines`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`

### 6.3 Prediction Output Schema

`artifacts/predictions.csv` contains:

- 20 selected features (listed in section 6.1)
- churn_probability
- predicted_churn
- predicted_churn_label

Total output columns: **23**

### 6.4 Feature Alignment Guard

`src/model_prediction.py` performs strict alignment check between:

- current selected features from `data_preprocessing.py`
- saved preprocessor transformer feature columns in `preprocessor.pkl`

If they do not match, prediction stops with a clear error and asks to retrain.

## 7. Model Results and Selection Rationale

Sources:

- `artifacts/training_summary.json`
- `artifacts/evaluation_metrics.json`

Thresholds used:

- Evaluation metrics threshold: **0.50** (`src/model_evaluation.py`)
- Prediction default threshold: **0.525** (`src/model_prediction.py`)

Cross-validated F1 comparison (model selection basis):

- Logistic Regression: **0.6306**
- Random Forest: **0.6394**
- XGBoost: **0.6400**

Why XGBoost was selected:

- It has the highest CV F1.
- It also has the strongest holdout F1 among compared models in the latest training summary.

Current holdout metrics (evaluation at threshold 0.50):

- Accuracy: **0.7771**
- Precision: **0.5610**
- Recall: **0.7380**
- F1-score: **0.6374**
- ROC-AUC: **0.8422**

Confusion matrix:

```text
[[819, 216],
 [98, 276]]
```

## 8. Artifacts

Artifacts saved in `artifacts/`:

- `best_model.pkl`: trained best estimator
- `preprocessor.pkl`: fitted `ColumnTransformer`
- `training_summary.json`: CV params, fit diagnostics, selected model
- `evaluation_metrics.json`: holdout metrics + report dict
- `classification_report.txt`: readable evaluation report
- `predictions.csv`: batch inference output

## 9. Reproducibility Notes

- Fixed seeds (`random_state=42`) where configured
- Stratified train/test split
- SMOTE is applied inside CV folds (leakage-safe pattern)
- Feature selection is computed from training data only
- Re-run training after feature logic changes to regenerate aligned artifacts

## 10. Troubleshooting

- Error: `the following arguments are required: --mode`
  - Run with mode, for example: `python main.py --mode predict`

- Error: `Feature mismatch detected ...`
  - Rebuild artifacts using current preprocessing pipeline:
  - `python main.py --mode train`
  - Then run prediction again.

- Error: `No input CSV found`
  - Provide input path:
  - `python main.py --mode predict --input data/new_customers.csv`

- Error: module/package not found
  - Reinstall dependencies:
  - `pip install -r requirements.txt`

---
=======
# Telecom-customer-churn-prediction
Machine Learning project to predict customer churn using Python.
>>>>>>> 74b79570e8573b65f244d5a835c1648dde2e2c33
