# 🏦 LoanGuard AI — Loan Default Prediction with Fairness Audit

> A production-grade ML system for credit risk assessment with explainability and demographic fairness auditing.

## 🚀 Quick Start

```bash
# 1. Clone / unzip the project
cd loan-default-project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download dataset
# Go to: https://www.kaggle.com/c/GiveMeSomeCredit/data
# Download cs-training.csv and place it in this folder

# 4. Run the app
streamlit run app.py
```

## 📁 Project Structure

```
loan-default-project/
├── app.py              # Streamlit multi-page dashboard
├── model.py            # Logistic Regression + XGBoost training
├── preprocessing.py    # EDA, cleaning, SMOTE
├── fairness.py         # Age-group fairness audit + mitigation
├── explainability.py   # SHAP beeswarm + waterfall
├── utils/
│   └── helpers.py      # Shared utilities
├── requirements.txt
└── README.md
```

## 📊 Pages

| Page | Description |
|---|---|
| 🏠 Dashboard | Dataset overview, class imbalance, distributions |
| 📊 Model Performance | ROC curves, confusion matrix, metrics comparison |
| 🔍 Explainability | SHAP global + individual prediction explanation |
| ⚖️ Fairness Audit | Age-group bias analysis + mitigation |
| 🧠 Live Prediction | Real-time risk assessment with gauge + drivers |

## 🧠 Model Summary

- **Baseline**: Logistic Regression (AUC = 0.814)
- **Main Model**: XGBoost (AUC = 0.868)
- **Imbalance**: Handled with SMOTE
- **Explainability**: SHAP TreeExplainer
- **Fairness**: fairlearn MetricFrame + threshold adjustment

## ⚖️ Fairness Findings

Before mitigation, young applicants (<30) had a 14.8% False Positive Rate vs 4.2% for seniors — a 3.5× disparity. After per-group threshold adjustment, all groups converge to ~9% FPR.

## 📦 Key Libraries

`xgboost` · `shap` · `fairlearn` · `imbalanced-learn` · `streamlit` · `plotly`
