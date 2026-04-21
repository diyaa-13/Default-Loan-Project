"""
model.py
--------
Baseline (Logistic Regression) and main (XGBoost) model training + evaluation.
"""

import numpy as np
import pickle
import os
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, classification_report,
    confusion_matrix, roc_curve, accuracy_score,
    precision_score, recall_score, f1_score
)
from xgboost import XGBClassifier


def train_logistic(X_train, y_train):
    """Train logistic regression baseline."""
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    return lr


def train_xgboost(X_train, y_train):
    """Train XGBoost with recommended hyperparameters."""
    # scale_pos_weight compensates for remaining imbalance after SMOTE
    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        scale_pos_weight=3,
        eval_metric="auc",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train, verbose=False)
    return model


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """Return dict of evaluation metrics."""
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    return {
        "name": model_name,
        "auc": round(roc_auc_score(y_test, y_prob), 4),
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "y_prob": y_prob.tolist(),
        "classification_report": classification_report(y_test, y_pred),
    }


def save_models(lr_model, xgb_model, folder="models"):
    os.makedirs(folder, exist_ok=True)
    with open(f"{folder}/lr_model.pkl", "wb") as f:
        pickle.dump(lr_model, f)
    with open(f"{folder}/xgb_model.pkl", "wb") as f:
        pickle.dump(xgb_model, f)


def load_models(folder="models"):
    with open(f"{folder}/lr_model.pkl", "rb") as f:
        lr = pickle.load(f)
    with open(f"{folder}/xgb_model.pkl", "rb") as f:
        xgb = pickle.load(f)
    return lr, xgb
