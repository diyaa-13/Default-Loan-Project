"""
explainability.py
-----------------
SHAP-based explainability for the XGBoost model.
"""

import shap
import numpy as np
import pandas as pd


def get_shap_values(model, X_test, feature_names):
    """Compute SHAP values for the test set."""
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_test)
    expected_value = explainer.expected_value
    return shap_vals, expected_value, explainer


def get_feature_importance(shap_vals, feature_names):
    """Mean absolute SHAP value per feature (global importance)."""
    mean_abs = np.abs(shap_vals).mean(axis=0)
    return pd.DataFrame({
        "feature": feature_names,
        "importance": mean_abs
    }).sort_values("importance", ascending=False).reset_index(drop=True)


def explain_single(model, X_row, feature_names, explainer):
    """
    Return SHAP values + feature contributions for a single prediction.
    X_row: 2D array of shape (1, n_features)
    """
    sv = explainer.shap_values(X_row)[0]
    contributions = pd.DataFrame({
        "feature": feature_names,
        "value": X_row[0],
        "shap_value": sv,
    }).sort_values("shap_value", key=abs, ascending=False)
    return contributions
