# Customer Churn Prediction & Explainable ML System

An end-to-end **machine learning & explainability pipeline** built on the **Kaggle Telco Customer Churn** dataset (`7,043` customers, `26.54%` churn rate, `19` features) to predict customer churn, address class imbalance, optimize decision thresholds, and surface actionable retention drivers with **SHAP**.

---

## Key Highlights

- **Leakage-Free Preprocessing:** Stratified `80/20` train/test split (`5,634` train / `1,409` test) performed *before* numeric coercion, median imputation (`SimpleImputer`), feature scaling (`StandardScaler`), and `OneHotEncoder` inside `sklearn.pipeline.Pipeline` and `ColumnTransformer`.
- **Model Benchmarking:** Compares **Logistic Regression**, **Random Forest**, and **XGBoost** using **5-fold Stratified Cross-Validation** (`PR-AUC`) and held-out test metrics (`PR-AUC`, `ROC-AUC`, `F1`, `Precision`, `Recall`).
- **Imbalance & Threshold Optimization:** Evaluates models with `PR-AUC` rather than raw accuracy and sweeps probability thresholds (`0.05`–`0.95`) to align classification cutoffs with retention ROI (false-positive offer cost vs. false-negative lost customer lifetime value).
- **Explainability (TreeSHAP):** Computes both global feature importance (`mean |SHAP|`) and per-customer SHAP risk drivers aggregated back to the 19 original features and mapped to retention playbooks.

---

## Dataset Overview

- **Source:** Kaggle Telco Customer Churn (`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- **Size:** `7,043` rows (`5,634` training / `1,409` held-out test)
- **Target:** `Churn` (`Yes` → `1`, `No` → `0`; `26.54%` positive churn rate)
- **Features (`19` total):**
  - **Numeric (`4`):** `tenure`, `MonthlyCharges`, `TotalCharges` (coerced to numeric to convert 11 blank entries into missing values for median imputation), `SeniorCitizen`
  - **Categorical (`15`):** `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`

---

## Model Benchmark Results (Held-Out Test Set)

| Model | 5-Fold CV PR-AUC | Test PR-AUC | ROC-AUC | F1 (at 0.50) | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (`class_weight="balanced"`) | `0.6600 ± 0.020` | `0.6326` | `0.8413` | `0.6136` | `0.5043` | `0.7834` |
| **Random Forest** (`class_weight="balanced"`) | `0.6543 ± 0.018` | `0.6471` | `0.8376` | `0.6213` | `0.5270` | `0.7567` |
| **XGBoost (Selected Winner)** | `0.6701 ± 0.016` | **`0.6611`** | **`0.8460`** | `0.5886` | `0.6712` | `0.5241` |

### Top Global Churn Drivers (Mean |TreeSHAP|)
1. **Contract Type (`Contract`)** — `0.8111`
2. **Tenure (`tenure`)** — `0.3888`
3. **Monthly Charges (`MonthlyCharges`)** — `0.2925`
4. **Online Security (`OnlineSecurity`)** — `0.2472`
5. **Internet Service (`InternetService`)** — `0.2311`

---

## ML Pipeline Workflow

```text
data/WA_Fn-UseC_-Telco-Customer-Churn.csv (7,043 records)
        │
        ▼
Stratified 80/20 Train-Test Split (prevents data leakage)
        │
        ▼
ColumnTransformer + Pipeline
├── Numeric (4): SimpleImputer(median) [+ StandardScaler for Logistic Regression]
└── Categorical (15): OneHotEncoder(handle_unknown="ignore")
        │
        ▼
Model Benchmarking (5-Fold Stratified CV + Held-Out Test Evaluation)
├── Logistic Regression
├── Random Forest
└── XGBoost (Winner: 0.6611 PR-AUC, 0.8460 ROC-AUC)
        │
        ▼
Post-Training Analysis
├── Threshold Sweep (0.05..0.95) for cost-sensitive decision cutoffs
└── TreeSHAP Global & Customer-Level Explanations + Retention Playbooks
```

---

## Quick Start

### 1. Create & Activate Python Environment
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r ml/requirements.txt
```

### 2. Run Training, Evaluation & SHAP Pipeline
```powershell
python ml/train.py
```

This runs data cleaning/coercion, stratified 5-fold CV benchmarking, threshold sweep generation, and TreeSHAP explainability, writing summary results to `artifacts/dashboard_data.json`.

---

## Project Structure (ML)

- `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` — Kaggle Telco Customer Churn dataset
- `ml/train.py` — End-to-end preprocessing, model benchmarking, threshold sweep, and TreeSHAP pipeline
- `ml/requirements.txt` — Python dependencies (`pandas`, `numpy`, `scikit-learn`, `xgboost`, `shap`)
  
