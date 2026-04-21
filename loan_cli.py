"""
loan_cli.py — Loan Default Prediction CLI
-----------------------------------------
A non-GUI console version of the LoanGuard AI project.
Provides training, evaluation, fairness auditing, and live prediction.

Usage:
    python loan_cli.py --demo          # Run with synthetic data
    python loan_cli.py --train --data cs-training.csv
    python loan_cli.py --predict       # Interactive prediction mode
"""

import argparse
import joblib
import os
import numpy as np
import pandas as pd
from typing import Tuple

# Project imports
from preprocessing import preprocess, load_data, FEATURES
from model import train_logistic, train_xgboost, evaluate_model, save_models, load_models
from fairness import audit_fairness, mitigate_thresholds
from explainability import get_shap_values, get_feature_importance, explain_single

def get_demo_data():
    """Simulated data generator (matching app.py logic)"""
    np.random.seed(42)
    n = 10000
    print(f"Generating {n} synthetic applicant records...")
    
    age = np.random.normal(52, 14, n).clip(18, 95).astype(int)
    income = np.random.lognormal(8.5, 0.8, n).clip(500, 50000)
    debt_ratio = np.random.beta(2, 5, n) * 2
    util = np.random.beta(2, 4, n)
    past_due_30 = np.random.poisson(0.3, n)
    past_due_90 = np.random.poisson(0.1, n)
    open_credit = np.random.poisson(8, n).clip(0, 40)
    real_estate = np.random.poisson(1, n).clip(0, 10)
    dependents = np.random.poisson(0.8, n).clip(0, 10)
    past_due_60 = np.random.poisson(0.05, n)

    # Realistic default probability
    log_odds = (-4.5
        + 1.8 * past_due_90
        + 0.9 * past_due_30
        + 0.6 * debt_ratio
        + 0.5 * util
        - 0.4 * np.log1p(income / 1000)
        - 0.02 * (age - 40))
    prob = 1 / (1 + np.exp(-log_odds))
    default = (np.random.rand(n) < prob).astype(int)

    return pd.DataFrame({
        "SeriousDlqin2yrs": default,
        "RevolvingUtilizationOfUnsecuredLines": util,
        "age": age,
        "NumberOfTime30-59DaysPastDueNotWorse": past_due_30,
        "DebtRatio": debt_ratio,
        "MonthlyIncome": income,
        "NumberOfOpenCreditLinesAndLoans": open_credit,
        "NumberOfTimes90DaysLate": past_due_90,
        "NumberRealEstateLoansOrLines": real_estate,
        "NumberOfTime60-89DaysPastDueNotWorse": past_due_60,
        "NumberOfDependents": dependents,
    })

def print_header(text):
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)

def run_training(df: pd.DataFrame):
    print_header("TRAINING PIPELINE")
    
    print("[1/4] Preprocessing data...")
    # Fix the return unpack to match what's actually in preprocessing.py
    # return X_train_sc, X_test_sc, y_train, y_test.reset_index(drop=True), scaler, FEATURES, age_test
    X_train, X_test, y_train, y_test, scaler, feature_names, age_test = preprocess(df)
    
    print("[2/4] Training models (Logistic Regression & XGBoost)...")
    lr_model = train_logistic(X_train, y_train)
    xgb_model = train_xgboost(X_train, y_train)
    
    print("[3/4] Saving models and artifacts...")
    save_models(lr_model, xgb_model, folder="models")
    joblib.dump(scaler, "models/scaler.pkl")
    
    print("[4/4] Evaluating XGBoost...")
    metrics = evaluate_model(xgb_model, X_test, y_test, "XGBoost")
    print(f"  AUC Score: {metrics['auc']:.4f}")
    print(f"  Accuracy : {metrics['accuracy']:.4f}")
    print(f"  Recall   : {metrics['recall']:.4f} (Defaulters caught)")
    
    return xgb_model, X_test, y_test, age_test, scaler

def run_audit(model, X_test, y_test, age_test):
    print_header("FAIRNESS AUDIT")
    report, dpd = audit_fairness(model, X_test, y_test, age_test)
    
    print("Metrics by Age Group:")
    print(report.to_string(index=False))
    print(f"\nDemographic Parity Difference: {dpd:.4f}")
    
    if dpd > 0.05:
        print("\n[!] Significant disparity detected. Running mitigation...")
        y_pred_mit, thresholds = mitigate_thresholds(model, X_test, y_test, age_test)
        print("Adjusted Thresholds:")
        for group, t in thresholds.items():
            print(f"  {group:7}: {t:.3f}")

def live_prediction(model, scaler):
    print_header("LIVE RISK ASSESSMENT")
    print("Enter applicant details (press Enter for defaults):")
    
    try:
        age = int(input("Age [45]: ") or 45)
        income = float(input("Monthly Income ($) [5000]: ") or 5000)
        debt = float(input("Debt Ratio (0-1) [0.3]: ") or 0.3)
        util = float(input("Credit Utilization (0-1) [0.4]: ") or 0.4)
        pd30 = int(input("Times 30-59 days past due [0]: ") or 0)
        pd90 = int(input("Times 90+ days late [0]: ") or 0)
        open_c = int(input("Open credit lines [8]: ") or 8)
        re_l = int(input("Real estate loans [1]: ") or 1)
        dep = int(input("Dependents [1]: ") or 1)
        pd60 = 0 # Defaulting for simplicity
        
        # Prepare input array
        # Order must match preprocessing.FEATURES:
        # ['RevolvingUtilizationOfUnsecuredLines', 'age', 'NumberOfTime30-59DaysPastDueNotWorse', 
        #  'DebtRatio', 'MonthlyIncome', 'NumberOfOpenCreditLinesAndLoans', 'NumberOfTimes90DaysLate', 
        #  'NumberRealEstateLoansOrLines', 'NumberOfTime60-89DaysPastDueNotWorse', 'NumberOfDependents']
        
        input_data = np.array([[
            util, age, pd30, debt, income, open_c, pd90, re_l, pd60, dep
        ]])
        
        # Scale
        input_scaled = scaler.transform(input_data)
        
        # Predict
        prob = model.predict_proba(input_scaled)[0, 1]
        risk = "LOW" if prob < 0.3 else ("MEDIUM" if prob < 0.6 else "HIGH")
        
        print(f"\n--- Result ---")
        print(f"Default Probability: {prob:.1%}")
        print(f"Risk Rating       : {risk}")
        print(f"--------------")
        
    except ValueError as e:
        print(f"Error: Invalid input. {e}")

def main():
    parser = argparse.ArgumentParser(description="LoanGuard AI CLI")
    parser.add_argument("--demo", action="store_true", help="Run with synthetic data")
    parser.add_argument("--train", action="store_true", help="Train models")
    parser.add_argument("--data", default="cs-training.csv", help="Path to data")
    parser.add_argument("--predict", action="store_true", help="Run interactive prediction")
    parser.add_argument("--audit", action="store_true", help="Run fairness audit only")
    args = parser.parse_args()

    if args.demo:
        df = get_demo_data()
        model, X_test, y_test, age_test, scaler = run_training(df)
        run_audit(model, X_test, y_test, age_test)
        if input("\nRun a prediction? (y/n): ").lower() == 'y':
            live_prediction(model, scaler)
    
    elif args.train:
        if not os.path.exists(args.data):
            print(f"Error: Data file {args.data} not found.")
            return
        df = load_data(args.data)
        model, X_test, y_test, age_test, scaler = run_training(df)
        run_audit(model, X_test, y_test, age_test)
    
    elif args.predict:
        try:
            _, xgb = load_models()
            scaler = joblib.load("models/scaler.pkl")
            live_prediction(xgb, scaler)
        except FileNotFoundError:
            print("Error: Models not found. Run with --train or --demo first.")

    else:
        parser.print_help()

if __name__ == "__main__":
    main()
